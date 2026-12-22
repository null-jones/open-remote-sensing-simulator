"""Checks that a pack (built or loaded) is internally consistent."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import Any, Final

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray

from orss.errors import MaterialPackFormatError, PackLicenceError
from orss.materials._pack_schema import RANGE_COLUMNS, RECORD_COLUMNS
from orss.materials._spdx import LicenceSyntaxError
from orss.materials.attributions import required_attributions
from orss.materials.licence import (
    ANY_STATED,
    COMMERCIAL_REDISTRIBUTABLE,
    LicenceDecision,
    LicencePolicy,
)
from orss.materials.tiers import SCALES, reflectance_tier


def check_values(block: NDArray[np.float32], has_missing: NDArray[np.bool_], ids: Any) -> None:
    """Values in [0, 1] or NaN, and NaN exactly where the record says ``has_missing``.

    ``ids`` is indexable by row and gives the spectrum id, to name the first offending spectrum.
    """
    if block.size:
        # fmin/fmax ignore NaN and need no temporary copy of the array (a pack can be
        # hundreds of megabytes); an all-NaN array gives NaN and passes, as it should.
        low, high = np.fmin.reduce(block, axis=None), np.fmax.reduce(block, axis=None)
        if not (np.isnan(low) or (low >= 0.0 and high <= 1.0)):
            with np.errstate(invalid="ignore"):
                bad = int(np.argmax(((block < 0.0) | (block > 1.0)).any(axis=1)))
            raise MaterialPackFormatError(
                f"spectrum {ids[bad]!r}: pack values must lie in [0, 1] (or be NaN)"
            )
    has_nan = np.isnan(block).any(axis=1)
    if not np.array_equal(has_nan, has_missing):
        bad = int(np.argmax(has_nan != has_missing))
        raise MaterialPackFormatError(
            f"spectrum {ids[bad]!r}: has_missing is {bool(has_missing[bad])} but its values "
            f"{'hold' if has_nan[bad] else 'hold no'} NaN: the missing-value fields and the "
            "NaN in the values must agree"
        )


def check_columns(table: pa.Table) -> None:
    """Column-level invariants of the record columns (any encoding): no nulls where the
    record has none, finite numbers, and the parts of each range column of one length."""
    for name, kind, nullable in RECORD_COLUMNS:
        column = table.column(name)
        if not nullable and column.null_count:
            raise MaterialPackFormatError(f"column {name!r} has nulls")
        leaf = kind.value_type if pa.types.is_list(kind) else kind
        if pa.types.is_floating(leaf):
            for chunk in column.chunks:
                flat = chunk.flatten() if pa.types.is_list(kind) else chunk
                if flat.null_count and pa.types.is_list(kind):
                    raise MaterialPackFormatError(f"column {name!r} has null items")
                numbers = np.asarray(pc.fill_null(flat, 0.0).to_numpy(zero_copy_only=False))
                if not np.isfinite(numbers).all():
                    raise MaterialPackFormatError(f"column {name!r} has a non-finite number")
        elif pa.types.is_list(kind) and any(chunk.flatten().null_count for chunk in column.chunks):
            raise MaterialPackFormatError(f"column {name!r} has null items")
    for field_name, parts in RANGE_COLUMNS.items():
        first = np.asarray(pc.list_value_length(table.column(parts[0][0]).combine_chunks()))
        for part_name, _ in parts[1:]:
            other = np.asarray(pc.list_value_length(table.column(part_name).combine_chunks()))
            if not np.array_equal(first, other):
                raise MaterialPackFormatError(
                    f"columns of {field_name!r} ({parts[0][0]!r} and {part_name!r}) hold lists "
                    "of different lengths"
                )


def check_new_fields(table: pa.Table, values: NDArray[np.float32]) -> None:
    """The fields of format 2.1.0 and 2.2.0 agree with each other and with the values: the tier is
    the one the geometry gives (``B`` for an assumed laboratory geometry), a ``geometry_assumed``
    spectrum has geometry ``unknown``, kind ``reflectance_factor`` and scale ``sample``, the
    scale is a known one, the two resampling counts add up to the
    number of finite values and agree with the bin-mean share, and the point-value ranges are
    recorded in order, or not at all (a pack read from format 2.0)."""
    ids = table.column("spectrum_id").to_pylist()
    geometry = table.column("geometry").to_pylist()
    assumed = table.column("geometry_assumed").to_pylist()
    kinds = table.column("reflectance_kind").to_pylist()
    for row, (tier, scale) in enumerate(
        zip(
            table.column("reflectance_tier").to_pylist(),
            table.column("scale").to_pylist(),
            strict=True,
        )
    ):
        if assumed[row]:
            if geometry[row] != "unknown" or kinds[row] != "reflectance_factor":
                raise MaterialPackFormatError(
                    f"spectrum {ids[row]!r}: geometry_assumed is true, which needs geometry "
                    f"'unknown' and reflectance_kind 'reflectance_factor'; the record has "
                    f"{geometry[row]!r} and {kinds[row]!r}"
                )
            if scale != "sample":
                raise MaterialPackFormatError(
                    f"spectrum {ids[row]!r}: geometry_assumed is true, which gives scale "
                    f"'sample', not {scale!r}"
                )
        if tier != reflectance_tier(geometry[row], bool(assumed[row])):
            raise MaterialPackFormatError(
                f"spectrum {ids[row]!r}: reflectance_tier {tier!r} is not "
                f"{reflectance_tier(geometry[row], bool(assumed[row]))!r}, the tier of geometry "
                f"{geometry[row]!r}"
                + (" assumed to be a laboratory reflectance factor" if assumed[row] else "")
            )
        if scale not in SCALES:
            raise MaterialPackFormatError(
                f"spectrum {ids[row]!r}: scale {scale!r} is not one of {list(SCALES)}"
            )
    finite = np.isfinite(values).sum(axis=1) if values.size else np.zeros(len(ids), dtype=np.int64)
    bins = np.asarray(table.column("bin_mean_count").to_numpy(), dtype=np.int64)
    points = np.asarray(table.column("point_value_count").to_numpy(), dtype=np.int64)
    ratio = np.asarray(table.column("step_ratio").to_numpy(), dtype=np.float64)
    bad = (bins < 0) | (points < 0) | (bins + points != finite)
    if bad.any():
        row = int(np.argmax(bad))
        raise MaterialPackFormatError(
            f"spectrum {ids[row]!r}: bin_mean_count {int(bins[row])} + point_value_count "
            f"{int(points[row])} must equal its {int(finite[row])} finite values"
        )
    share = np.where(finite > 0, bins / np.maximum(finite, 1), 0.0)
    off = np.abs(share - ratio) > 1e-9
    if off.any():
        row = int(np.argmax(off))
        raise MaterialPackFormatError(
            f"spectrum {ids[row]!r}: step_ratio {ratio[row]!r} is not the bin-mean share "
            f"{share[row]!r} of its counts"
        )
    recorded = np.asarray(table.column("point_ranges_recorded").to_numpy(zero_copy_only=False))
    low = table.column("point_value_low_nm").combine_chunks()
    high = table.column("point_value_high_nm").combine_chunks()
    counts = np.asarray(pc.list_value_length(low).to_numpy(zero_copy_only=False))
    if (~recorded.astype(bool) & (counts > 0)).any():
        raise MaterialPackFormatError("point value ranges are present where they are not recorded")
    for index in np.flatnonzero(recorded.astype(bool) & (counts > 0)):
        row = int(index)
        lows, highs = low[row].values.to_numpy(), high[row].values.to_numpy()
        if not (np.all(lows < highs) and np.all(highs[:-1] <= lows[1:])):
            raise MaterialPackFormatError(
                f"spectrum {ids[row]!r}: point value ranges must be increasing, disjoint "
                "and non-empty"
            )
        if points[row] == 0:
            raise MaterialPackFormatError(
                f"spectrum {ids[row]!r}: has point value ranges but no point values"
            )


BUILT_IN_POLICIES: Final = {p.name: p for p in (COMMERCIAL_REDISTRIBUTABLE, ANY_STATED)}


def _policy_excess(stored: LicencePolicy, built_in: LicencePolicy) -> list[str]:
    """What ``stored`` admits that the built-in policy of the same name does not."""
    excess = []
    if stored.admit_any_stated and not built_in.admit_any_stated:
        excess.append("admit_any_stated is true")
    if not built_in.admit_any_stated:
        excess += [f"allowed {key!r}" for key in sorted(stored.allowed - built_in.allowed)]
        for key, pin in sorted(stored.allowed_refs.items()):
            reviewed = built_in.allowed_refs.get(key)
            if reviewed is None or reviewed.to_dict() != pin.to_dict():
                excess.append(f"allowed_refs {key!r} (not the reviewed definition)")
    return excess


def _decide(
    policy: LicencePolicy, licence: str, definitions: Mapping[str, Any], spectrum_id: str
) -> LicenceDecision:
    try:
        return policy.decide(licence, definitions)
    except LicenceSyntaxError as exc:
        raise PackLicenceError(
            f"spectrum {spectrum_id!r}: its license {licence!r} is not a valid SPDX "
            f"expression: {exc}",
            spectrum_id=spectrum_id,
        ) from exc


def verify_consistency(
    footer: Mapping[str, Any],
    sources: Any,
    exclusions: Any,
    table: pa.Table,
    caller_policy: LicencePolicy | None,
) -> None:
    """Checks that do not depend on trusting the content hash (see :meth:`MaterialPack.load`)."""
    if not isinstance(sources, list) or not sources:
        raise MaterialPackFormatError("sources must be a non-empty list")
    by_collection: dict[str, Mapping[str, Any]] = {}
    for position, source in enumerate(sources):
        shape = {"file_name", "sha256", "collection_id", "format_version", "num_rows", "footer"}
        if not isinstance(source, dict) or set(source) != shape:
            raise MaterialPackFormatError(
                f"sources[{position}] must be an object with exactly the keys {sorted(shape)}"
            )
        collection_id = source["collection_id"]
        if not isinstance(collection_id, str) or collection_id in by_collection:
            raise MaterialPackFormatError(
                f"sources[{position}] has a missing or repeated collection_id"
            )
        by_collection[collection_id] = source
    derived = derived_views(sources)
    if derived is None:
        raise MaterialPackFormatError("sources[].footer does not have the OpenSpecLib footer shape")
    definitions = derived["licence_definitions"]
    citations = derived["citations"]

    try:
        stored = LicencePolicy.from_dict(footer["licence_policy"])
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise MaterialPackFormatError(f"licence_policy is not a valid policy: {exc!r}") from exc
    built_in = BUILT_IN_POLICIES.get(stored.name)
    if built_in is not None:
        excess = _policy_excess(stored, built_in)
        if excess:
            raise MaterialPackFormatError(
                f"the recorded licence policy is named {stored.name!r} but admits more than "
                f"the built-in policy of that name: {'; '.join(excess)}"
            )

    ids = table.column("spectrum_id").to_pylist()
    collections = table.column("collection_id").to_pylist()
    licences = table.column("license").to_pylist()
    bases = [tuple(b) for b in table.column("license_basis").to_pylist()]
    datasets = table.column("dataset_id").to_pylist()
    cited = table.column("citation").to_pylist()
    files = table.column("source_file").to_pylist()

    seen: set[tuple[Any, ...]] = set()
    seen_caller: set[tuple[str, str]] = set()
    seen_citation: set[tuple[Any, ...]] = set()
    for row, spectrum_id in enumerate(ids):
        collection_id, licence, basis = collections[row], licences[row], bases[row]
        if collection_id not in by_collection:
            raise MaterialPackFormatError(
                f"spectrum {spectrum_id!r} is from collection {collection_id!r}, which is not "
                f"in sources {sorted(by_collection)}"
            )
        key = (collection_id, licence, basis)
        if key not in seen:
            decision = _decide(stored, licence, definitions[collection_id], spectrum_id)
            if not decision.admitted:
                raise PackLicenceError(
                    f"spectrum {spectrum_id!r} (license {licence!r}) is not admitted by the "
                    f"pack's recorded policy {stored.name!r}: {decision.detail}",
                    spectrum_id=spectrum_id,
                )
            if decision.basis != basis:
                raise PackLicenceError(
                    f"spectrum {spectrum_id!r}: the recorded license_basis {list(basis)} differs "
                    f"from {list(decision.basis)}, which the recorded policy {stored.name!r} "
                    f"gives for license {licence!r}",
                    spectrum_id=spectrum_id,
                )
            seen.add(key)
        if caller_policy is not None and (collection_id, licence) not in seen_caller:
            decision = _decide(caller_policy, licence, definitions[collection_id], spectrum_id)
            if not decision.admitted:
                raise PackLicenceError(
                    f"spectrum {spectrum_id!r} (license {licence!r}) is not admitted by the "
                    f"policy {caller_policy.name!r} passed to load: {decision.detail}",
                    spectrum_id=spectrum_id,
                )
            seen_caller.add((collection_id, licence))
        citation_key = (collection_id, datasets[row], cited[row])
        if citation_key not in seen_citation:
            expected = _expected_citation(citations[collection_id], datasets[row])
            if cited[row] != expected:
                raise MaterialPackFormatError(
                    f"spectrum {spectrum_id!r}: its citation differs from the one the sources "
                    f"record for collection {collection_id!r}, dataset {datasets[row]!r}"
                )
            seen_citation.add(citation_key)
        if files[row] != by_collection[collection_id]["file_name"]:
            raise MaterialPackFormatError(
                f"spectrum {spectrum_id!r}: source_file {files[row]!r} is not the file "
                f"{by_collection[collection_id]['file_name']!r} recorded for {collection_id!r}"
            )

    _verify_geometry(footer["selection"], table, ids)
    _verify_rule_matches(footer, len(ids) + len(exclusions["entries"]))

    expected_attributions = required_attributions(zip(collections, bases, strict=True), sources)
    if footer["attributions"] != expected_attributions:
        raise MaterialPackFormatError(
            "attributions disagree with the spectra: the licences of the spectra require "
            f"{[a['licence'] for a in expected_attributions]} to be recorded with their "
            "citations and notices (orss.materials.attributions.required_attributions), but "
            "the footer's 'attributions' differs; a pack must carry what its licences require"
        )

    counts = Counter(licences)
    if dict(sorted(counts.items())) != footer["licences_included"]:
        raise MaterialPackFormatError(
            "licences_included disagrees with the records' licences: "
            f"records give {dict(sorted(counts.items()))}, the footer says "
            f"{footer['licences_included']!r}"
        )
    _verify_accounting(exclusions, by_collection, ids, collections)


def _verify_geometry(selection: Any, table: pa.Table, ids: list[str]) -> None:
    """What the selection admits agrees with the rows' geometry: a row of ``unknown`` geometry
    that is not flagged needs ``unknown`` in ``geometries``; a flagged one needs
    ``assume_laboratory_geometry``, ``unknown`` not listed, no ``simulated`` flag and no imaging
    instrument. A selection that records no ``geometries`` (hand-built metadata) is not checked."""
    if not isinstance(selection, Mapping) or "geometries" not in selection:
        return
    geometries = selection["geometries"]
    if not isinstance(geometries, list):
        raise MaterialPackFormatError("selection geometries must be a list")
    listed = "unknown" in geometries
    enabled = selection.get("assume_laboratory_geometry", False) is True
    columns = zip(
        ids,
        table.column("geometry").to_pylist(),
        table.column("geometry_assumed").to_pylist(),
        table.column("simulated").to_pylist(),
        table.column("measurement_instrument_type").to_pylist(),
        strict=True,
    )
    for spectrum_id, geometry, assumed, simulated, instrument_type in columns:
        problem = None
        if not assumed:
            if geometry == "unknown" and not listed:
                problem = (
                    "has geometry 'unknown', is not flagged geometry_assumed, and the recorded "
                    "selection does not list 'unknown' in geometries"
                )
        elif not enabled:
            problem = "is geometry_assumed but the selection has assume_laboratory_geometry off"
        elif listed:
            problem = "is geometry_assumed but the selection lists 'unknown' in geometries"
        elif simulated is True:
            problem = "is geometry_assumed but flagged simulated: it is not a measurement"
        elif str(instrument_type).casefold() == "imaging_spectrometer":
            problem = "is geometry_assumed but measured by an imaging spectrometer"
        if problem is not None:
            raise MaterialPackFormatError(f"spectrum {spectrum_id!r} {problem}")


def _verify_rule_matches(footer: Mapping[str, Any], spectra: int) -> None:
    """``class_rule_matches`` has one entry per class rule: a count from 0, or null where it was
    not recorded; together no more than the spectra the build saw."""
    rules, matches = footer["class_rules"], footer["class_rule_matches"]
    if (
        not isinstance(rules, list)
        or not isinstance(matches, list)
        or len(matches) != len(rules)
        or not all(m is None or (type(m) is int and m >= 0) for m in matches)
        or sum(m or 0 for m in matches) > spectra
    ):
        raise MaterialPackFormatError(
            "class_rule_matches must hold, for each of the class_rules, the number of spectra it "
            f"matched (0 or more, or null if not recorded), {spectra} at most in all; got "
            f"{matches!r}"
        )


def _expected_citation(recorded: Mapping[str, Any], dataset_id: str | None) -> str:
    if dataset_id is not None:
        citation = recorded["datasets"].get(dataset_id)
        if isinstance(citation, str) and citation.strip():
            return citation
    collection: str = recorded["collection"]
    return collection


def _verify_accounting(
    exclusions: Any,
    by_collection: Mapping[str, Mapping[str, Any]],
    ids: list[str],
    collections: list[str],
) -> None:
    excluded = {entry[0] for entry in exclusions["entries"]}
    clash = sorted(excluded & set(ids))
    if clash:
        raise MaterialPackFormatError(
            f"spectrum {clash[0]!r} is both in the pack and in the exclusion report"
        )
    per_collection = Counter(collections)
    per_excluded = Counter(entry[1] for entry in exclusions["entries"])
    unexamined = exclusions.get("not_examined", 0)
    left = 0
    for collection_id, source in by_collection.items():
        rows = source["num_rows"]
        have = per_collection.get(collection_id, 0) + per_excluded.get(collection_id, 0)
        left += rows - have
        if have > rows or (have < rows and not unexamined):
            raise MaterialPackFormatError(
                f"collection {collection_id!r}: {per_collection.get(collection_id, 0)} spectra "
                f"plus {per_excluded.get(collection_id, 0)} exclusions is {have}, but its source "
                f"has {rows} rows: spectra or exclusion-report entries were added or removed"
            )
    if left != unexamined:
        raise MaterialPackFormatError(
            f"the exclusion report says {unexamined} rows of the sources were not examined, but "
            f"spectra and entries leave {left}"
        )
    stray = sorted(set(per_excluded) - set(by_collection))
    if stray:
        raise MaterialPackFormatError(
            f"the exclusion report names collection {stray[0]!r}, which is not in sources"
        )


def derived_views(sources: object) -> dict[str, Any] | None:
    """``licence_definitions`` and ``citations`` as derived from the sources' footers, or None
    if the sources are not in the recorded shape."""
    try:
        definitions: dict[str, Any] = {}
        citations: dict[str, Any] = {}
        for source in sources:  # type: ignore[attr-defined]
            footer = source["footer"]
            collection = footer["collection"]
            definitions[source["collection_id"]] = collection.get("license_refs", {})
            citations[source["collection_id"]] = {
                "collection": collection["citation"],
                "datasets": {
                    key: dataset.get("citation")
                    for key, dataset in sorted(footer.get("datasets", {}).items())
                },
            }
    except (KeyError, TypeError, AttributeError):
        return None
    return {"licence_definitions": definitions, "citations": citations}
