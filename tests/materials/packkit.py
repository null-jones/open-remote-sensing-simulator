"""Helpers shared by the pack, build, report and API tests: small synthetic collections.

Built on :mod:`synthetic` (written from the OpenSpecLib specification). All collections use
the default axis, 400 to 2500 nm in 50 nm steps, so a pack grid of ``GRID`` is a plain
interpolation with no resampling error, and values are chosen by the test.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from reviewed_refs import REVIEWED_DEFINITIONS
from synthetic import DEFAULT_AXIS_NM, make_footer, make_row, write_collection

from orss.core import SpectralGrid

#: The pack grid used by most tests: the synthetic axis itself.
GRID = SpectralGrid.regular(400.0, 2500.0, 50.0)
AXIS = list(DEFAULT_AXIS_NM)
N = len(AXIS)


#: Spectra made by :func:`flat` differ from their level by at most this (a constant spectrum is
#: refused by the build as ``constant_values``).
RIPPLE = 1.0e-3


def curved(level: float, wavelength_nm: float) -> float:
    """``level`` rising 1e-5 per nm with a ripple of amplitude 1e-3 and period 107 nm: nearly a
    straight line (the curvature guard fills across it) but not on one: a perfectly straight run
    of more than 20 nm is a provider's interpolation and is marked ``interpolated_by_provider``
    (WP-1.3i)."""
    return level + 1.0e-5 * (wavelength_nm - 400.0) + 1.0e-3 * math.sin(wavelength_nm / 17.0)


def flat(level: float) -> list[float]:
    """A nearly constant spectrum on the synthetic axis: ``level`` with a ripple of at most
    :data:`RIPPLE` (every other sample is ``RIPPLE`` closer to 0.5), so it is not a constant."""
    toward = RIPPLE if level < 0.5 else -RIPPLE
    return [level + (toward if i % 2 else 0.0) for i in range(N)]


def row(
    collection_id: str, index: int, level: float | None = None, **overrides: Any
) -> dict[str, Any]:
    """A conformant row of ``collection_id`` whose values are the constant ``level`` (default:
    depends on ``index``, so that spectra are distinguishable)."""
    if level is None:
        level = 0.05 + 0.9 * ((index * 37) % 100) / 100.0
    base: dict[str, Any] = {
        "id": f"{collection_id}:s{index}",
        "collection": collection_id,
        "values": flat(level),
    }
    base.update(overrides)
    return make_row(index, **base)


def collection(
    tmp_path: Path,
    collection_id: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    file_name: str | None = None,
    footer: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> Path:
    """Write ``rows`` as collection ``collection_id`` and return the path."""
    content = dict(footer) if footer is not None else make_footer(id=collection_id)
    return write_collection(
        tmp_path / (file_name or f"{collection_id}.parquet"), rows, footer=content, **kwargs
    )


USGS = "LicenseRef-USGS-PublicDomain"
USGS_NAME = "U.S. Government work, public domain"  # the definition the default policy pins
NASA = "LicenseRef-NASA-EOSDIS-Open"

#: The category and name selection used with :func:`reasons_collection`.
REASONS_CATEGORIES = frozenset({"mineral", "vegetation", "soil"})
REASONS_NAMES = ("Mat*", "Veg*", "Soil*")


#: A 5 nm axis: one missing sample leaves a 10 nm bracket, at the default 10 nm limit.
FINE_AXIS = [400.0 + 5.0 * i for i in range(421)]


def _fine_with_gap() -> list[float]:
    values = [curved(0.4, w) for w in FINE_AXIS]  # nearly straight: curvature 3.5e-6 per nm^2
    values[FINE_AXIS.index(1000.0)] = float("nan")
    return values


def _spiky(level: float, **at: float) -> list[float]:
    values = flat(level)
    for wavelength, value in at.items():
        values[AXIS.index(int(wavelength[1:]))] = value
    return values


def reasons_collection(tmp_path: Path, collection_id: str = "reasons") -> tuple[Path, dict]:
    """One collection with at least one spectrum for every reason code a file can cause, and
    several accepted spectra (one of them partly measured, with a 50 nm hole in its axis).

    Returns the path and ``{spectrum_id: expected ReasonCode value or None if accepted}``.
    Use with ``Selection(categories=REASONS_CATEGORIES, name_patterns=REASONS_NAMES)``.
    """
    nan = float("nan")
    footer = make_footer(
        id=collection_id,
        license_refs={
            USGS: dict(REVIEWED_DEFINITIONS[USGS]),  # the reviewed definition, whole
            NASA: {"name": "Some other, unreviewed name"},
        },
    )
    footer["datasets"] = {
        "dsa": {
            "title": "Dataset A",
            "citation": "Author, A. (2020). Dataset A.",
            "spectra_included": 1,
        },
        "dsb": {"title": "Dataset B, no citation", "spectra_included": 1},
    }
    # (key, overrides, expected reason). Rows are numbered in this order.
    spec: list[tuple[str, dict[str, Any], str | None]] = [
        ("acc_mineral", {}, None),
        (
            "acc_veg_usgs",
            {"material_category": "vegetation", "material_name": "Veg grass", "license": USGS},
            None,
        ),
        (
            "acc_soil_or",
            {
                "material_category": "soil",
                "material_name": "Soil dry",
                "geometry": "directional_hemispherical",
                "license": "CC0-1.0 OR CC-BY-NC-4.0",
            },
            None,
        ),
        ("acc_dataset_a", {"dataset_id": "dsa", "license": "MIT"}, None),
        ("acc_dataset_b", {"dataset_id": "dsb"}, None),
        ("acc_clipped", {"values": _spiky(0.5, w450=1.01, w500=-0.005)}, None),
        ("acc_gap_filled", {"wavelengths": FINE_AXIS, "values": _fine_with_gap()}, None),
        (
            "acc_partly_measured",  # a 150 nm hole in the axis: still about 0.93 measured
            {
                "wavelengths": [w for w in AXIS if not 1000.0 < w < 1150.0],
                "values": [
                    v for w, v in zip(AXIS, flat(0.35), strict=True) if not 1000.0 < w < 1150.0
                ],
            },
            None,
        ),
        ("bad_quantity", {"quantity": "transmittance"}, "quantity_not_selected"),
        ("bad_geometry", {"geometry": "bidirectional"}, "geometry_not_allowed"),
        ("bad_category", {"material_category": "water"}, "category_not_selected"),
        ("bad_name", {"material_name": "Zzz"}, "name_not_selected"),
        ("bad_licence_none", {"license": "NOASSERTION"}, "licence_noassertion"),
        ("bad_licence_nc", {"license": "CC-BY-NC-4.0"}, "licence_not_allowed"),
        ("bad_licence_ref", {"license": NASA}, "licence_ref_definition_mismatch"),
        (
            "bad_coverage",  # measures 400 to 1450 nm of 2100: 0.5, below the 0.6 floor
            {"wavelengths": AXIS[:-20], "values": flat(0.3)[:-20]},
            "insufficient_coverage",
        ),
        ("bad_percent", {"values": [20.0 + i for i in range(N)]}, "scale_suspect"),
        (
            "bad_range",  # three of 43 samples (7 %), above the 5 % limit
            {"values": _spiky(0.3, w900=1.3, w1000=1.3, w1100=1.3)},
            "out_of_range",
        ),
        (
            "bad_constant",  # every value identical
            {"values": [0.4] * N},
            "constant_values",
        ),
        (
            "bad_too_few",  # 5 samples in the pack range
            {"wavelengths": AXIS[::10], "values": [0.3 + 0.01 * i for i in range(5)]},
            "too_few_samples",
        ),
        (
            "bad_gap",  # 1000 to 2100 nm missing: measured fraction 0.48, below the floor
            {
                "values": [
                    nan if 1000.0 <= w <= 2100.0 else v
                    for w, v in zip(AXIS, flat(0.4), strict=True)
                ]
            },
            "insufficient_coverage",
        ),
    ]
    rows = []
    expected: dict[str, str | None] = {}
    for index, (_key, overrides, reason) in enumerate(spec):
        rows.append(row(collection_id, index, 0.3, **overrides))
        expected[f"{collection_id}:s{index}"] = reason
    path = collection(tmp_path, collection_id, rows, footer=footer)
    return path, expected


def write_large_collection(
    path: Path,
    collection_id: str,
    n_spectra: int,
    *,
    row_group: int = 250,
    seed: int = 0,
) -> dict[str, int]:
    """Write a collection of ``n_spectra`` realistic spectra directly with pyarrow, one row
    group at a time (so the test itself never holds the whole file): 350 to 2500 nm with 500,
    1000, 2151 or 5000 samples each, smooth values in 0.1 to 0.5, every 20th spectrum under a
    non-commercial licence and every 50th a percent-scaled one (both refused by the default
    rules). Returns ``{"rows": n, "refused": number the default policy and rules refuse}``.
    """
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq
    from synthetic import CORE_COLUMN_TYPES

    rng = np.random.default_rng(seed)
    sample_counts = (500, 1000, 2151, 5000)
    categories = ("mineral", "soil", "vegetation", "rock", "water")
    schema = pa.schema(list(CORE_COLUMN_TYPES.items()))
    footer = make_footer(id=collection_id)
    refused = 0
    with pq.ParquetWriter(path, schema) as writer:
        writer.add_key_value_metadata({"openspeclib": json.dumps(footer)})
        for first in range(0, n_spectra, row_group):
            indices = range(first, min(first + row_group, n_spectra))
            columns: dict[str, list[Any]] = {name: [] for name in CORE_COLUMN_TYPES}
            for index in indices:
                n = sample_counts[index % len(sample_counts)]
                axis = np.linspace(350.0, 2500.0, n)
                phase = rng.uniform(0.0, 6.28)
                values = 0.3 + 0.2 * np.sin(axis / 200.0 + phase) + rng.normal(0, 0.0005, n)
                licence = "CC-BY-4.0"
                if index % 20 == 0:
                    licence = "CC-BY-NC-4.0"
                if index % 50 == 0:
                    values = values * 100.0  # percent-scaled: refused (or already refused)
                refused += index % 20 == 0 or index % 50 == 0
                row_values = {
                    "id": f"{collection_id}:s{index}",
                    "collection": collection_id,
                    "original_id": f"o{index}",
                    "name": f"Sample {index}",
                    "material_name": f"Material {index % 97}",
                    "material_category": categories[index % len(categories)],
                    "quantity": "reflectance",
                    "geometry": "biconical",
                    "wavelength_unit": "nm",
                    "wavelengths": axis,
                    "values": values.astype(np.float32),
                    "wavelength_min_nm": 350.0,
                    "wavelength_max_nm": 2500.0,
                    "license": licence,
                    "dataset_id": None,
                }
                for name in columns:
                    columns[name].append(row_values[name])
            writer.write_table(
                pa.table(
                    {
                        name: pa.array(columns[name], type=CORE_COLUMN_TYPES[name])
                        for name in columns
                    },
                    schema=schema,
                )
            )
    return {"rows": n_spectra, "refused": refused}


def rich_collections(tmp_path: Path) -> tuple[Path, Path]:
    """Two collections with licence definitions, dataset citations and every kind of processing.

    ``aa``: s0 mineral CC-BY-4.0; s1 vegetation under a footer-defined LicenseRef with a
    dataset citation; s2 vegetation with a dataset that has no citation of its own; s3 a 5 nm
    spectrum with a 10 nm gap and two clipped pack values; s4 soil, directional-hemispherical.
    ``bb``: three vegetation and two water spectra.
    """
    footer_a = make_footer(
        id="aa",
        license_refs={USGS: dict(REVIEWED_DEFINITIONS[USGS])},
        citation="Collection AA citation.",
    )
    footer_a["datasets"] = {
        "dsa": {"title": "A", "citation": "Dataset A citation.", "spectra_included": 1},
        "dsb": {"title": "B", "spectra_included": 1},
    }
    fine = [curved(0.3, w) for w in FINE_AXIS]  # nearly straight
    fine[FINE_AXIS.index(1000.0)] = float("nan")
    for w in range(470, 531, 5):  # a whole 50 nm pack bin above 1: clipped after averaging
        fine[FINE_AXIS.index(float(w))] = 1.015 - 0.0005 * (w // 5 % 2)  # alternating: not flat
    for w in range(570, 631, 5):  # and one below 0
        fine[FINE_AXIS.index(float(w))] = -0.01 + 0.0005 * (w // 5 % 2)
    rows_a = [
        row("aa", 0, 0.2),
        row(
            "aa",
            1,
            0.3,
            material_category="vegetation",
            material_name="Veg grass",
            license=USGS,
            dataset_id="dsa",
        ),
        row(
            "aa",
            2,
            0.4,
            material_category="vegetation",
            material_name="Veg oak",
            license="MIT",
            dataset_id="dsb",
        ),
        make_row(
            3,
            id="aa:s3",
            collection="aa",
            wavelengths=FINE_AXIS,
            values=fine,
            license="CC0-1.0",
            material_category="vegetation",
            material_name="Veg fine",
        ),
        row(
            "aa",
            4,
            0.5,
            material_category="soil",
            geometry="directional_hemispherical",
            license="Apache-2.0",
        ),
    ]
    rows_b = [
        row("bb", i, 0.1 + 0.1 * i, material_category="vegetation", material_name=f"Veg {i}")
        for i in range(3)
    ] + [
        row("bb", i, 0.6 + 0.05 * i, material_category="water", material_name=f"Lake {i}")
        for i in (3, 4)
    ]
    return (
        collection(tmp_path, "aa", rows_a, footer=footer_a),
        collection(tmp_path, "bb", rows_b),
    )


def direct_pack(
    n: int,
    grid: SpectralGrid,
    *,
    license: str = "CC-BY-4.0",
    policy: Any = None,
    n_excluded: int = 0,
    name: str = "Name",
    seed: int = 0,
    level: float | None = None,
) -> Any:
    """A consistent pack of ``n`` spectra of one collection ``sp`` made directly (no collection
    file is read): fast for large ``n``. Values are uniform in [0.1, 0.9] from ``seed`` (or all
    ``level``); the recorded policy is ``policy`` (default :data:`COMMERCIAL_REDISTRIBUTABLE`),
    every spectrum has ``license`` (which that policy must admit), and ``n_excluded`` exclusion
    entries are recorded so that spectra plus exclusions equal the source's ``num_rows``."""
    from orss.materials import COMMERCIAL_REDISTRIBUTABLE, MaterialPack
    from orss.materials.pack import SpectrumRecord
    from orss.materials.report import Exclusion, ExclusionReport, ReasonCode

    policy = COMMERCIAL_REDISTRIBUTABLE if policy is None else policy
    rng = np.random.default_rng(seed)
    values = rng.uniform(0.1, 0.9, size=(n, grid.size)).astype(np.float32)
    if level is not None:  # constant values compress to almost nothing: a small file, a big array
        values[:] = np.float32(level)
    low, high = float(grid.start_nm), float(grid.stop_nm)
    records = [
        SpectrumRecord(
            spectrum_id=f"sp:s{i:07d}",
            class_name="mineral" if i % 2 else "vegetation",
            collection_id="sp",
            original_id=f"o{i}",
            name=f"{name} {i}",
            material_name="m",
            material_category="mineral",
            quantity="reflectance",
            geometry="biconical",
            reflectance_kind="reflectance_factor",
            license=license,
            license_basis=(license,),
            dataset_id=None,
            citation="Synthetic, A. (2026). A test collection.",
            source_file="sp.parquet",
            source_wavelength_unit="nm",
            source_min_nm=low,
            source_max_nm=high,
            source_samples=grid.size,
            resampling="interpolate",
            step_ratio=1.0,
            source_max_step_nm=5.0,
            measured_ranges_nm=((low, high),),
            measured_fraction=1.0,
            missing_ranges_nm=(),
            filled_ranges_nm=(),
            clipped_samples=0,
            clip_max_excursion=0.0,
            clip_ranges_nm=(),
            noise_sigma_median=None,
            noise_sigma_max=None,
            has_missing=False,
            bin_mean_count=grid.size,
            point_value_count=0,
        )
        for i in range(n)
    ]
    excluded = ExclusionReport.from_entries(
        Exclusion(f"sp:x{i:07d}", "sp", ReasonCode.QUANTITY_NOT_SELECTED, license, "quantity 'x'")
        for i in range(n_excluded)
    )
    metadata = valid_metadata(records, policy=policy, n_excluded=n_excluded, excluded=excluded)
    return MaterialPack(grid, values, records, metadata)


def valid_metadata(
    records: Any,
    *,
    policy: Any = None,
    n_excluded: int = 0,
    excluded: Any = None,
    footers: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Metadata that makes ``MaterialPack(grid, values, records, metadata)`` valid, loadable and
    saveable: one source per collection of ``records`` (``num_rows`` = its spectra plus
    ``n_excluded`` for the collection ``sp``), the policy (default
    :data:`COMMERCIAL_REDISTRIBUTABLE`), the licence counts and an exclusion report. ``footers``
    maps a collection id to its OpenSpecLib footer if the default one will not do."""
    from collections import Counter

    from orss.materials import COMMERCIAL_REDISTRIBUTABLE
    from orss.materials.report import ExclusionReport

    policy = COMMERCIAL_REDISTRIBUTABLE if policy is None else policy
    per_collection = Counter(r.collection_id for r in records)
    files = {r.collection_id: r.source_file for r in records}
    if excluded is None:
        excluded = ExclusionReport.from_entries([])
    if not per_collection:
        per_collection["sp"] = 0
        files["sp"] = "sp.parquet"
    return {
        "software": {"name": "orss", "version": "test"},
        "created": None,
        "selection": {"quantity": "reflectance"},
        "required_coverage_nm": None,
        "licence_policy": policy.to_dict(),
        "processing": {},
        "class_rules": [],
        "class_rule_matches": [],
        "licences_included": dict(sorted(Counter(r.license for r in records).items())),
        "attributions": [],
        "sources": [
            {
                "file_name": files[cid],
                "sha256": "0" * 64,
                "collection_id": cid,
                "format_version": "1.0.0",
                "num_rows": count + (n_excluded if cid == "sp" else 0),
                "footer": (footers or {}).get(cid, _footer_for(records, cid)),
            }
            for cid, count in sorted(per_collection.items())
        ],
        "exclusions": excluded.to_dict(),
    }


def _footer_for(records: Any, collection_id: str) -> dict[str, Any]:
    """An OpenSpecLib footer whose citations are the ones ``records`` carry: the collection's
    is that of its records without a dataset, a dataset's that of its records."""
    mine = [r for r in records if r.collection_id == collection_id]
    plain = [r.citation for r in mine if r.dataset_id is None]
    return {
        "collection": {"citation": plain[0] if plain else "Synthetic, A. (2026). A collection."},
        "datasets": {
            r.dataset_id: {"citation": r.citation} for r in mine if r.dataset_id is not None
        },
    }
