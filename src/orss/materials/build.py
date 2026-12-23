"""Building a material pack from OpenSpecLib collection files: :func:`build_pack`."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

import orss
from orss.core import SpectralGrid
from orss.errors import DuplicateCollectionError, InvalidSelectionError
from orss.materials import _spec
from orss.materials._progress import ProgressCallback
from orss.materials._progress import report as report_progress
from orss.materials.attributions import required_attributions
from orss.materials.collection import CollectionFile, SourceRow, open_collection
from orss.materials.licence import COMMERCIAL_REDISTRIBUTABLE, LicenceOutcome, LicencePolicy
from orss.materials.pack import PACK_FORMAT_VERSION, MaterialPack, SpectrumRecord
from orss.materials.processing import (
    RULE_BIN_MEAN,
    RULE_POINT_VALUE,
    Prepared,
    Rejected,
    assess_pack_row,
    axis_to_nm,
    bandpass_median_nm,
    is_sunlit,
    point_value_ranges_nm,
    prepare,
    resample_to_grid,
    summarise_rules,
)
from orss.materials.report import Exclusion, ExclusionReport, ReasonCode, truncate
from orss.materials.selection import (
    ClassRule,
    ProcessingOptions,
    Selection,
    SpectrumFacts,
    match_rule,
    reflectance_kind,
)
from orss.materials.taxonomy import load_taxonomy
from orss.materials.tiers import (
    is_laboratory_measurement,
    lacks_water_bands,
    measurement_scale,
    reflectance_tier,
)

__all__ = ["build_pack"]

#: Prepared spectra resampled together (grouped by source axis); few, to bound peak memory.
_FLUSH_ROWS: Final = 64
#: Plausible extent of a pack grid (OpenSpecLib quality rule Q4: 100 nm to 1 mm).
_GRID_LIMITS_NM: Final = (100.0, 1.0e6)

_LICENCE_REASON: Final = {
    LicenceOutcome.NOASSERTION: ReasonCode.LICENCE_NOASSERTION,
    LicenceOutcome.NOT_ALLOWED: ReasonCode.LICENCE_NOT_ALLOWED,
    LicenceOutcome.REF_MISMATCH: ReasonCode.LICENCE_REF_DEFINITION_MISMATCH,
}


def _lacks_water_bands(row: SourceRow) -> bool:
    """:func:`~orss.materials.lacks_water_bands` of a source row; False for an axis unit this
    package does not read (such a row is excluded for its unit)."""
    if row.wavelength_unit not in _spec.WAVELENGTH_UNITS:
        return False
    axis_nm, values = axis_to_nm(row.wavelengths, row.values, row.wavelength_unit, row.quantity)
    return lacks_water_bands(axis_nm, values)


_RELEASED: Final = np.empty(0, dtype=np.float32)


@dataclass(frozen=True, slots=True)
class _Pending:
    record: dict[str, Any]
    prepared: Prepared
    collection_id: str
    license: str
    rule_index: int | None


class _Builder:
    def __init__(
        self,
        grid: SpectralGrid,
        selection: Selection,
        policy: LicencePolicy,
        processing: ProcessingOptions,
        class_rules: tuple[ClassRule, ...],
        coverage: tuple[float, float] | None,
    ) -> None:
        self.grid = grid
        self.selection = selection
        self.policy = policy
        self.processing = processing
        self.class_rules = class_rules
        self.coverage = coverage
        self.exclusions: list[Exclusion] = []
        self.records: list[SpectrumRecord] = []
        self.blocks: list[NDArray[np.float32]] = []
        self.pending: list[_Pending] = []
        #: Per class rule, the number of spectra in the pack that it gave their class.
        self.rule_matches = [0] * len(class_rules)

    def exclude(
        self, row: SourceRow, source: CollectionFile, reason: ReasonCode, detail: str
    ) -> None:
        self.exclusions.append(
            Exclusion(row.id, source.collection_id, reason, row.license, truncate(detail))
        )

    def assumes_geometry(self, row: SourceRow) -> bool:
        """True if ``row`` is admitted as a laboratory reflectance factor of unknown geometry
        (``Selection.assume_laboratory_geometry``): geometry ``unknown`` and not listed in the
        selection, a measured (not simulated) laboratory spectrum."""
        return (
            row.geometry == "unknown"
            and "unknown" not in self.selection.geometries
            and self.selection.assume_laboratory_geometry
            and row.simulated is not True
            and is_laboratory_measurement(
                row.measurement_instrument_type,
                row.measurement_laboratory,
                row.measurement_venue,
                row.measurement_instrument,
                _lacks_water_bands(row),
            )
        )

    def select(
        self, row: SourceRow, source: CollectionFile, refs: dict[str, str]
    ) -> tuple[str, ...] | None:
        """Metadata checks in report order; the licence basis if the row passes."""
        sel = self.selection
        if row.quantity != sel.quantity:
            self.exclude(
                row,
                source,
                ReasonCode.QUANTITY_NOT_SELECTED,
                f"quantity {row.quantity!r}; selected {sel.quantity!r}",
            )
            return None
        if row.geometry not in sel.geometries and not self.assumes_geometry(row):
            note = (
                " (unknown geometry is admitted only for a measured laboratory spectrum, see "
                "Selection.assume_laboratory_geometry, or if the allowlist names it)"
                if (row.geometry == "unknown")
                else ""
            )
            self.exclude(
                row,
                source,
                ReasonCode.GEOMETRY_NOT_ALLOWED,
                f"geometry {row.geometry!r} not in {sorted(sel.geometries)}{note}",
            )
            return None
        if row.simulated and not sel.include_simulated:
            self.exclude(
                row,
                source,
                ReasonCode.SIMULATED_EXCLUDED,
                "the source row is flagged 'simulated' (a modelled or synthetic spectrum, not a "
                "measurement); Selection(include_simulated=True) keeps such spectra",
            )
            return None
        if sel.categories is not None and row.material_category not in sel.categories:
            self.exclude(
                row,
                source,
                ReasonCode.CATEGORY_NOT_SELECTED,
                f"material_category {row.material_category!r} not in {sorted(sel.categories)}",
            )
            return None
        if not sel.name_selected(row.material_name):
            self.exclude(
                row,
                source,
                ReasonCode.NAME_NOT_SELECTED,
                f"material_name {row.material_name!r} matches none of "
                f"{list(sel.name_patterns or ())}",
            )
            return None
        decision = self.policy.decide(row.license, refs)
        if not decision.admitted:
            self.exclude(row, source, _LICENCE_REASON[decision.outcome], decision.detail)
            return None
        if row.wavelength_unit not in _spec.WAVELENGTH_UNITS:
            self.exclude(
                row,
                source,
                ReasonCode.UNSUPPORTED_WAVELENGTH_UNIT,
                f"wavelength_unit {row.wavelength_unit!r} is not nm, um or cm-1",
            )
            return None
        return decision.basis

    def add(self, row: SourceRow, source: CollectionFile, refs: dict[str, str]) -> None:
        basis = self.select(row, source, refs)
        if basis is None:
            return
        axis, values = axis_to_nm(row.wavelengths, row.values, row.wavelength_unit, row.quantity)
        result = prepare(
            axis,
            values,
            grid=self.grid,
            coverage_nm=self.coverage,
            options=self.processing,
            sunlit=is_sunlit(row.measurement_light_source, row.geometry),
            simulated=row.simulated is True,
        )
        if isinstance(result, Rejected):
            self.exclude(row, source, result.reason, result.detail)
            return
        assumed = self.assumes_geometry(row)
        scale = measurement_scale(row.geometry, row.measurement_instrument_type, assumed)
        facts = SpectrumFacts(
            material_category=row.material_category,
            material_name=row.material_name,
            material_subcategory=row.material_subcategory,
            collection_id=source.collection_id,
            sample_description=row.sample_description,
            name=row.name,
            extra=row.extra,
            measurement_foreoptic=row.measurement_foreoptic,
            scale=scale,
        )
        rule_index = match_rule(self.class_rules, facts)
        record = {
            "spectrum_id": row.id,
            "class_name": (
                row.material_category
                if rule_index is None
                else self.class_rules[rule_index].class_name
            ),
            "collection_id": source.collection_id,
            "original_id": row.original_id,
            "name": row.name,
            "material_name": row.material_name,
            "material_category": row.material_category,
            "quantity": row.quantity,
            "geometry": row.geometry,
            "reflectance_kind": "reflectance_factor" if assumed else reflectance_kind(row.geometry),
            "geometry_assumed": assumed,
            "license": row.license,
            "license_basis": basis,
            "dataset_id": row.dataset_id,
            "citation": source.citation_for(row.dataset_id),
            "source_file": source.path.name,
            "source_wavelength_unit": row.wavelength_unit,
            "source_min_nm": result.source_min_nm,
            "source_max_nm": result.source_max_nm,
            "source_samples": int(row.wavelengths.size),
            "source_max_step_nm": result.source_max_step_nm,
            "reflectance_tier": reflectance_tier(row.geometry, assumed),
            "scale": scale,
            "measurement_instrument_type": row.measurement_instrument_type,
            "simulated": row.simulated,
            "bandpass_fwhm_nm": bandpass_median_nm(
                row.wavelengths,
                row.bandpass_fwhm,
                row.wavelength_unit,
                self.grid.start_nm,
                self.grid.stop_nm,
            ),
            "missing_ranges_nm": result.missing_ranges_nm,
            "filled_ranges_nm": result.filled_ranges_nm,
            "noise_sigma_median": result.noise_sigma_median,
            "noise_sigma_max": result.noise_sigma_max,
        }
        self.pending.append(_Pending(record, result, source.collection_id, row.license, rule_index))
        if len(self.pending) >= _FLUSH_ROWS:
            self.flush()

    def flush(self) -> None:
        """Resample pending spectra, grouped by source axis, rule by rule per pack value."""
        groups: dict[SpectralGrid, list[_Pending]] = {}
        for item in self.pending:
            groups.setdefault(item.prepared.grid, []).append(item)
        for source_grid, items in groups.items():
            stack = np.stack([item.prepared.values for item in items])
            result, rules = resample_to_grid(source_grid, stack, self.grid)
            for item, out, rule in zip(items, result, rules, strict=True):
                # Rules R4 and R5 are decided on the resampled pack values: clipping after the
                # averaging, and the measured share in nanometres.
                row = assess_pack_row(out, self.grid, self.processing)
                if isinstance(row, Rejected):
                    self.exclusions.append(
                        Exclusion(
                            item.record["spectrum_id"],
                            item.collection_id,
                            row.reason,
                            item.license,
                            truncate(row.detail),
                        )
                    )
                    continue
                resampling, bin_mean_share = summarise_rules(rule)
                bin_mean_count = int((rule == RULE_BIN_MEAN).sum())
                point_value_count = int((rule == RULE_POINT_VALUE).sum())
                self.records.append(
                    SpectrumRecord(
                        **item.record,
                        resampling=resampling,
                        step_ratio=bin_mean_share,
                        bin_mean_count=bin_mean_count,
                        point_value_count=point_value_count,
                        point_value_ranges_nm=point_value_ranges_nm(rule, self.grid),
                        measured_ranges_nm=row.measured_ranges_nm,
                        measured_fraction=row.measured_fraction,
                        clipped_samples=row.clipped_samples,
                        clip_max_excursion=row.clip_max_excursion,
                        clip_ranges_nm=row.clip_ranges_nm,
                        has_missing=bool(np.isnan(row.values).any()),
                    )
                )
                self.blocks.append(row.values.astype(np.float32))
                if item.rule_index is not None:
                    self.rule_matches[item.rule_index] += 1
        self.pending.clear()

    def finish(self) -> tuple[NDArray[np.float32], list[SpectrumRecord]]:
        self.flush()
        order = sorted(range(len(self.records)), key=lambda i: self.records[i].spectrum_id)
        values = np.empty((len(order), self.grid.size), dtype=np.float32)
        for position, index in enumerate(order):
            values[position] = self.blocks[index]
            self.blocks[index] = _RELEASED  # peak memory: the blocks are freed as they are copied
        self.blocks.clear()
        return values, [self.records[i] for i in order]


def _check_grid(grid: object) -> SpectralGrid:
    if not isinstance(grid, SpectralGrid):
        raise InvalidSelectionError(
            f"grid must be an orss.core.SpectralGrid, got {type(grid).__name__}"
        )
    lo, hi = _GRID_LIMITS_NM
    if grid.start_nm < lo or grid.stop_nm > hi:
        raise InvalidSelectionError(
            f"grid [{grid.start_nm!r}, {grid.stop_nm!r}] nm is outside {lo:g} nm to {hi:g} nm; "
            "wavelengths must be in nm (micrometres passed as nanometres?)"
        )
    return grid


def _coverage(selection: Selection, grid: SpectralGrid) -> tuple[float, float] | None:
    if selection.coverage_nm is None:
        return None
    lo, hi = selection.coverage_nm
    if lo > grid.start_nm or hi < grid.stop_nm:
        raise InvalidSelectionError(
            f"selection coverage_nm {selection.coverage_nm!r} must contain the pack grid's "
            f"span [{grid.start_nm!r}, {grid.stop_nm!r}] nm; widen it or leave it as None"
        )
    return lo, hi


def _source_entry(source: CollectionFile) -> dict[str, Any]:
    return {
        "file_name": source.path.name,
        "sha256": source.sha256,
        "collection_id": source.collection_id,
        "format_version": source.format_version,
        "num_rows": source.num_rows,
        "footer": source.footer,
    }


def _refuse_physical_models(rules: tuple[ClassRule, ...]) -> None:
    """Refuse a rule whose class the taxonomy marks as a physical model: a pack value is used as
    a diffuse albedo, which water, glass and bare metals do not have."""
    classes = load_taxonomy().classes
    for rule in rules:
        cls = classes.get(rule.class_name)
        if cls is not None and cls.model != "reflectance":
            raise InvalidSelectionError(
                f"class {rule.class_name!r} is a physical {cls.model} model in the taxonomy; a "
                "reflectance spectrum must not be used as its diffuse albedo. A metal needs "
                "optical constants and a roughness, water and glass a Fresnel model; to inspect "
                "measured spectra of it, give the rule another class name"
            )


#: rows between two reports of progress
_ROWS_PER_REPORT = 200


def build_pack(
    paths: Sequence[str | os.PathLike[str]],
    grid: SpectralGrid,
    *,
    selection: Selection | None = None,
    policy: LicencePolicy = COMMERCIAL_REDISTRIBUTABLE,
    processing: ProcessingOptions | None = None,
    class_rules: Sequence[ClassRule] = (),
    created: str | None = None,
    progress: ProgressCallback | None = None,
    spectrum_ids: Iterable[str] | None = None,
    examine_all: bool = False,
) -> MaterialPack:
    """Build a material pack from OpenSpecLib Format v1 collection files.

    Every row of every file is checked for conformance; then each spectrum passes, in
    order, the quantity, geometry, category and name filters, the licence policy, the scale,
    constant-value and out-of-range checks, the marking of untrustworthy samples as missing,
    the narrow-gap fill, resampling onto ``grid``, and the coverage floor
    (``docs/science/physics/materials.md`` section 4). A spectrum that is only partly measured is
    kept
    when its measured share of the grid span reaches ``processing.min_measured_fraction``: its
    pack values are NaN where it is not measured and its record says where. Spectra that fail
    are listed in :attr:`MaterialPack.exclusions` with a reason code.

    The result does not depend on the order of ``paths`` or of the rows in a file: files
    are processed in collection-id order and spectra are sorted by id. It contains no
    timestamp unless ``created`` is given.

    Args:
        paths: one or more collection files; each collection id may appear once.
        grid: the pack grid, nm, within 100 nm to 1 mm.
        selection: what to select; default :class:`Selection` ``()``.
        policy: licence policy; default :data:`COMMERCIAL_REDISTRIBUTABLE`.
        processing: thresholds; default :class:`ProcessingOptions` ``()``.
        class_rules: ordered rules assigning material classes; unmatched spectra take
            their ``material_category``.
        created: optional RFC 3339 timestamp to record.
        progress: called while the files are read, in bytes of them.
        spectrum_ids: build the pack of these spectra only. Unless ``examine_all``, no other
            row is selected, checked for plausibility or resampled (all rows are still checked
            for conformance); the report counts them in ``not_examined``. The kept spectra are
            the same to the bit either way. An id that no file holds is simply not in the pack.
        examine_all: with ``spectrum_ids``, the audit: examine every row and give each one
            that is not in the pack its reason in the report (much slower).

    Returns:
        The pack, spectra sorted by id.

    Raises:
        CollectionFormatError: a file does not conform to OpenSpecLib Format v1.
        UnsupportedFormatVersionError: a file is not Format 1.x.
        DuplicateCollectionError: two files hold the same collection.
        InvalidSelectionError: invalid grid, selection, policy, rules or arguments.
    """
    grid = _check_grid(grid)
    selection = Selection() if selection is None else selection
    processing = ProcessingOptions() if processing is None else processing
    for name, value, kind in (
        ("selection", selection, Selection),
        ("policy", policy, LicencePolicy),
        ("processing", processing, ProcessingOptions),
    ):
        if not isinstance(value, kind):
            raise InvalidSelectionError(f"{name} must be a {kind.__name__}, got {value!r}")
    rules = tuple(class_rules)
    if not all(isinstance(rule, ClassRule) for rule in rules):
        raise InvalidSelectionError("class_rules must be ClassRule instances")
    _refuse_physical_models(rules)
    if created is not None and (
        not isinstance(created, str) or re.fullmatch(_spec.DATE_TIME_PATTERN, created) is None
    ):
        raise InvalidSelectionError(f"created must be an RFC 3339 date-time, got {created!r}")
    if isinstance(paths, str | bytes | os.PathLike) or len(paths) == 0:
        raise InvalidSelectionError("paths must be a non-empty sequence of collection files")
    coverage = _coverage(selection, grid)
    for low, high in processing.required_ranges_nm:
        if low < grid.start_nm or high > grid.stop_nm:
            raise InvalidSelectionError(
                f"required_ranges_nm entry ({low!r}, {high!r}) must lie inside the pack grid's "
                f"span [{grid.start_nm!r}, {grid.stop_nm!r}] nm"
            )

    sources = [open_collection(path) for path in paths]
    by_id: dict[str, CollectionFile] = {}
    for source in sources:
        if source.collection_id in by_id:
            raise DuplicateCollectionError(
                f"collection {source.collection_id!r} is in both {by_id[source.collection_id].path}"
                f" and {source.path}; a collection is one file, pass it once"
            )
        by_id[source.collection_id] = source
    ordered = [by_id[key] for key in sorted(by_id)]

    wanted = None if spectrum_ids is None else frozenset(spectrum_ids)
    only = None if examine_all else wanted
    not_examined = 0
    builder = _Builder(grid, selection, policy, processing, rules, coverage)
    # Progress is counted in bytes of the files: their rows differ too much in size and cost.
    sizes = [Path(source.path).stat().st_size if progress else 0 for source in ordered]
    done = 0
    for source, size in zip(ordered, sizes, strict=True):
        refs = source.licence_ref_names
        for number, row in enumerate(source.rows()):
            if number % _ROWS_PER_REPORT == 0:
                part = size * number // max(source.num_rows, 1)
                report_progress(progress, "reading spectra", done + part, sum(sizes))
            if only is None or row.id in only:
                builder.add(row, source, refs)
            else:
                not_examined += 1
        done += size
    report_progress(progress, "reading spectra", done, sum(sizes))
    values, records = builder.finish()
    report = ExclusionReport.from_entries(builder.exclusions, not_examined)
    sources_entries = [_source_entry(source) for source in ordered]
    metadata = {
        "pack_format_version": PACK_FORMAT_VERSION,
        "software": {"name": "orss", "version": orss.__version__},
        "created": created,
        "grid_wavelength_nm": grid.wavelength_nm.tolist(),
        "selection": selection.to_dict(),
        "required_coverage_nm": list(coverage) if coverage is not None else None,
        "licence_policy": policy.to_dict(),
        "processing": processing.to_dict(),
        "class_rules": [rule.to_dict() for rule in rules],
        "class_rule_matches": list(builder.rule_matches),
        "sources": sources_entries,
        "licence_definitions": {
            s.collection_id: s.footer["collection"].get("license_refs", {}) for s in ordered
        },
        "citations": {
            s.collection_id: {
                "collection": s.footer["collection"]["citation"],
                "datasets": {
                    key: dataset.get("citation")
                    for key, dataset in sorted(s.footer.get("datasets", {}).items())
                },
            }
            for s in ordered
        },
        "licences_included": _count(r.license for r in records),
        "attributions": required_attributions(
            ((r.collection_id, r.license_basis) for r in records), sources_entries
        ),
        "exclusions": report.to_dict(),
    }
    pack = MaterialPack(grid, values, records, metadata)
    if wanted is None or not examine_all:
        return pack
    return pack.subset(wanted & set(pack.ids))


def _count(items: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        counts[item] = counts.get(item, 0) + 1
    return dict(sorted(counts.items()))
