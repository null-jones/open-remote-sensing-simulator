"""Helpers for the run-view and sampling tests (WP-1.3h): packs made directly from arrays.

``make_pack`` builds a consistent :class:`MaterialPack` of one collection per spectrum group
without reading collection files: each spectrum has a class, a dataset, a material name, a scale
and values on the grid (NaN where not measured). The record's measured ranges, counts and
missing flag are derived from the values by the plain rule (every finite value is a point
value), so the pack passes the constructor's invariants.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.core import SpectralGrid
from orss.materials import COMMERCIAL_REDISTRIBUTABLE, MaterialPack
from orss.materials.pack import PACK_FORMAT_VERSION, SpectrumRecord
from orss.materials.report import ExclusionReport


@dataclass(frozen=True)
class Spec:
    """One spectrum to put in a pack."""

    values: Sequence[float] | NDArray[np.float64]
    class_name: str = "vegetation"
    collection: str = "c1"
    dataset: str | None = None
    material: str = "m"
    scale: str = "sample"
    geometry: str = "biconical"


def _runs(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    start = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        if not flag and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def make_pack(grid: SpectralGrid, specs: Sequence[Spec]) -> MaterialPack:
    edges = grid.bin_edges_nm
    records = []
    block = np.empty((len(specs), grid.size), dtype=np.float32)
    counts: dict[str, int] = {}
    for i, spec in enumerate(specs):
        data = np.asarray(spec.values, dtype=np.float64)
        assert data.shape == (grid.size,)
        block[i] = data.astype(np.float32)
        finite = np.isfinite(block[i])
        ranges = tuple((float(edges[a]), float(edges[b + 1])) for a, b in _runs(finite))
        counts[spec.collection] = counts.get(spec.collection, 0) + 1
        records.append(
            SpectrumRecord(
                spectrum_id=f"{spec.collection}:s{i:04d}",
                class_name=spec.class_name,
                collection_id=spec.collection,
                original_id=f"o{i}",
                name=f"Name {i}",
                material_name=spec.material,
                material_category="vegetation",
                quantity="reflectance",
                geometry=spec.geometry,
                reflectance_kind="reflectance_factor",
                license="CC0-1.0",
                license_basis=("CC0-1.0",),
                dataset_id=spec.dataset,
                citation="Synthetic, A. (2026). A test collection.",
                source_file=f"{spec.collection}.parquet",
                source_wavelength_unit="nm",
                source_min_nm=float(grid.start_nm),
                source_max_nm=float(grid.stop_nm),
                source_samples=grid.size,
                resampling="point_value",
                step_ratio=0.0,
                source_max_step_nm=5.0,
                measured_ranges_nm=ranges,
                measured_fraction=float(sum(b - a for a, b in ranges))
                / float(grid.stop_nm - grid.start_nm),
                missing_ranges_nm=(),
                filled_ranges_nm=(),
                clipped_samples=0,
                clip_max_excursion=0.0,
                clip_ranges_nm=(),
                noise_sigma_median=None,
                noise_sigma_max=None,
                has_missing=bool((~finite).any()),
                scale=spec.scale,
                bin_mean_count=0,
                point_value_count=int(finite.sum()),
                point_value_ranges_nm=ranges,
            )
        )
    order = sorted(range(len(records)), key=lambda k: records[k].spectrum_id)
    records = [records[k] for k in order]
    block = block[order]
    metadata: dict[str, Any] = {
        "pack_format_version": PACK_FORMAT_VERSION,
        "software": {"name": "orss", "version": "test"},
        "created": None,
        "selection": {"quantity": "reflectance"},
        "required_coverage_nm": None,
        "licence_policy": COMMERCIAL_REDISTRIBUTABLE.to_dict(),
        "processing": {},
        "class_rules": [],
        "class_rule_matches": [],
        "licences_included": {"CC0-1.0": len(records)},
        "attributions": [],
        "sources": [
            {
                "file_name": f"{cid}.parquet",
                "sha256": "0" * 64,
                "collection_id": cid,
                "format_version": "1.0.0",
                "num_rows": n,
                "footer": {"collection": {"citation": "Synthetic, A. (2026). A test collection."}},
            }
            for cid, n in sorted(counts.items())
        ],
        "exclusions": ExclusionReport.from_entries([]).to_dict(),
    }
    return MaterialPack(grid, block, records, metadata)
