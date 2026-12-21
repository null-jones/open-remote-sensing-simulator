"""WP-1.3h: the per-run view and hierarchical sampling against the real OpenSpecLib release.

Set ``ORSS_OPENSPECLIB_DIR`` to the OpenSpecLib release directory (the numbers below were
measured on v0.3.0) and run ``mise exec -- uv run pytest -m external tests/materials/
test_run_view_external.py``. Without the variable the tests are skipped.

Measured on v0.3.0 (default policy, pack grid 400 to 2500 nm at 5 nm, 24,654 spectra), Sentinel-2A
view with the opaque ranges left out: vegetation 6,507, man_made 775, mixture 1,716, mineral 597,
npv 650, soil 62, water 4. Largest dataset share under uniform sampling: vegetation 0.308,
man_made 0.729. Under hierarchical sampling: vegetation 1/7 = 0.143 (largest draw share
measured 0.152), man_made 1/9 = 0.111 (0.115).
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from orss.core import SpectralGrid
from orss.materials import (
    OPAQUE_WATER_VAPOUR_NM,
    MaterialPack,
    SamplingOptions,
    build_pack,
)
from orss.services.specs.presets import load_preset

pytestmark = [
    pytest.mark.external,
    pytest.mark.skipif(not os.environ.get("ORSS_OPENSPECLIB_DIR"), reason="ORSS_OPENSPECLIB_DIR"),
]

#: Hierarchical sampling must leave no dataset above this share of a class that has at least
#: three datasets in the view (measured maxima: vegetation 0.143, man_made 0.111; the bound is
#: 1/D exactly, so 0.5 is a loose margin that still fails for uniform man_made at 0.729).
MAX_HIERARCHICAL_SHARE = 0.5
SEEDS = np.random.SeedSequence(20261221).spawn(2)
N_DRAWS = 6000


@pytest.fixture(scope="module")
def pack() -> MaterialPack:
    directory = Path(os.environ["ORSS_OPENSPECLIB_DIR"])
    files = []
    for path in sorted(directory.glob("*.parquet")):
        metadata = pq.read_schema(path).metadata or {}
        if b"openspeclib" in metadata and b"openspeclib_index" not in metadata:
            files.append(path)
    return build_pack(files, SpectralGrid.regular(400.0, 2500.0, 5.0))


def sentinel2_ranges() -> list[tuple[float, float]]:
    sensor = load_preset("sensor", "sentinel2a_msi")
    return [band.support_nm() for band in sensor.band_table()]


def label(record: object) -> str:
    return f"{record.collection_id}/{record.dataset_id}"  # type: ignore[attr-defined]


def test_sentinel2_view_has_usable_spectra_and_every_record_field(pack: MaterialPack) -> None:
    """WP-1.3h: every spectrum of the real pack has a tier in A to D and a known scale; the
    Sentinel-2A view with the opaque ranges left out keeps spectra of every large class, finite
    and in [0, 1] inside the needed ranges; leaving the opaque ranges out never loses spectra."""
    assert len(pack) > 20_000
    assert {r.reflectance_tier for r in pack.records} <= {"A", "B", "C", "D"}
    assert {r.scale for r in pack.records} <= {"sample", "canopy"}
    ranges = sentinel2_ranges()
    leave_out = OPAQUE_WATER_VAPOUR_NM
    view = pack.for_run(pack.grid, ranges, leave_out_nm=leave_out)
    strict = pack.for_run(pack.grid, ranges)
    assert len(view) >= len(strict)
    counts = Counter(r.class_name for r in view.records)
    # Margins below the measured counts (6,507; 775; 1,716; 597; 650).
    assert counts["vegetation"] >= 5000
    assert counts["man_made"] >= 500
    assert counts["mixture"] >= 1500
    assert counts["mineral"] >= 500
    assert counts["npv"] >= 500
    assert sum(
        view.skipped_by_class[c]["unmeasured_in_needed_range"] for c in view.skipped_by_class
    ) == len(pack) - len(view)
    needed = np.zeros(pack.grid.size, dtype=bool)
    w = pack.grid.wavelength_nm
    for low, high in view.needed_ranges_nm:
        needed |= (w >= low) & (w <= high)
    inside = view.values[:, needed]
    assert np.isfinite(inside).all()
    assert float(inside.min()) >= 0.0
    assert float(inside.max()) <= 1.0


def test_hierarchical_sampling_is_not_dominated_by_one_dataset(pack: MaterialPack) -> None:
    """WP-1.3h: in the Sentinel-2A view, uniform draws of man_made are dominated by one dataset
    (measured 0.52) and hierarchical draws are not: the largest dataset share of the draws is
    below MAX_HIERARCHICAL_SHARE for vegetation and man_made, and it is within 5 standard
    errors of 1/D (D datasets in the view; the share's standard error is sqrt(p(1-p)/n))."""
    view = pack.for_run(pack.grid, sentinel2_ranges(), leave_out_nm=OPAQUE_WATER_VAPOUR_NM)
    for index, class_name in enumerate(("vegetation", "man_made")):
        members = [view.records[r] for r in view.rows(class_name)]
        datasets = {label(r) for r in members}
        assert len(datasets) >= 3
        uniform_top = max(Counter(label(r) for r in members).values()) / len(members)
        sampler = view.sampler(SEEDS[index], SamplingOptions(mixed_scales=True))
        draws = sampler.draw(class_name, N_DRAWS)
        shares = Counter(label(s.record) for s in draws)
        top = max(shares.values()) / N_DRAWS
        assert top < MAX_HIERARCHICAL_SHARE
        p = 1.0 / len(datasets)
        standard_error = (p * (1.0 - p) / N_DRAWS) ** 0.5
        for name in datasets:
            assert abs(shares[name] / N_DRAWS - p) < 5.0 * standard_error, name
        if class_name == "man_made":
            # The problem the rule solves: a uniform draw gives one dataset far more than its
            # share. Measured 0.521 (0.729 before WP-1.3k admitted ECOSTRESS and SLUM).
            assert uniform_top > 2.0 * p
            assert uniform_top > 2.0 * top
