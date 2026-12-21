"""WP-1.3i item 1 on the real OpenSpecLib v0.3.0 release (``ORSS_OPENSPECLIB_DIR``).

Counts are those measured on v0.3.0 with the default options and a pack 400-2500 nm at 5 nm; each
assertion has a margin. Run with ``mise exec -- uv run pytest -m external tests/materials``.
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from orss.core import SpectralGrid
from orss.materials import open_collection
from orss.materials.processing import Rejected, axis_to_nm, is_sunlit, prepare
from orss.materials.selection import ProcessingOptions

pytestmark = pytest.mark.external

_DIRECTORY = os.environ.get("ORSS_OPENSPECLIB_DIR")
GRID = SpectralGrid.regular(400.0, 2500.0, 5.0)

#: (collection file, dataset id, spectra, sunlit spectra) as measured on v0.3.0
FIELD_DATASETS = {
    "c7b6affd": ("ecosis.parquet", 1722),
    "060d2822": ("ecosis.parquet", 844),
    "2074ef11": ("ecosis.parquet", 506),
    "dd94f09c": ("ecosis.parquet", 2384),
}


def prepare_dataset(file_name: str, dataset: str, options: ProcessingOptions) -> list:
    path = Path(_DIRECTORY or "") / file_name
    out = []
    for row in open_collection(path).rows():
        if row.dataset_id is None or not row.dataset_id.startswith(dataset):
            continue
        if row.quantity != "reflectance" or row.geometry in ("unknown",):
            continue
        axis, values = axis_to_nm(row.wavelengths, row.values, row.wavelength_unit, row.quantity)
        sunlit = is_sunlit(row.measurement_light_source, row.geometry)
        out.append(
            (
                sunlit,
                prepare(axis, values, grid=GRID, coverage_nm=None, options=options, sunlit=sunlit),
            )
        )
    return out


@pytest.fixture(scope="module")
def prepared_fields() -> dict[str, list]:
    return {d: prepare_dataset(f, d, ProcessingOptions()) for d, (f, _) in FIELD_DATASETS.items()}


@pytest.mark.skipif(not _DIRECTORY, reason="ORSS_OPENSPECLIB_DIR is not set")
@pytest.mark.parametrize("dataset", ["c7b6affd", "060d2822", "2074ef11", "dd94f09c"])
def test_no_sunlit_spectrum_has_a_measured_value_in_the_water_bands(
    prepared_fields: dict[str, list], dataset: str
) -> None:
    """Item 1a on the real data: every sunlit spectrum of the four reviewed datasets, whether or
    not the noise screen saw anything, has no measured sample in 1830-1950 nm or in 1350-1440 nm
    (the cores of the bands). The dataset has at least the spectra the review counted."""
    sunlit = [p for s, p in prepared_fields[dataset] if s and not isinstance(p, Rejected)]
    minimum = {"c7b6affd": 1600, "060d2822": 600, "2074ef11": 450, "dd94f09c": 100}[dataset]
    assert len(sunlit) >= minimum
    for p in sunlit:
        wl = p.grid.wavelength_nm
        in_band = ((wl >= 1350.0) & (wl <= 1440.0)) | ((wl >= 1830.0) & (wl <= 1950.0))
        assert in_band.any()
        assert np.isnan(p.values[in_band]).all()


@pytest.mark.skipif(not _DIRECTORY, reason="ORSS_OPENSPECLIB_DIR is not set")
def test_provider_bridges_in_hawaii_and_not_in_the_lamp_spectra(
    prepared_fields: dict[str, list],
) -> None:
    """Item 1b on the real data: Hawaii 2000 (060d2822) has bridges in at least 20 % of its
    spectra (measured 241 of 844); dd94f09c (lamp and sun, 4-decimal values) has none."""

    def share(dataset: str, reason: str) -> float:
        got = [p for _, p in prepared_fields[dataset] if not isinstance(p, Rejected)]
        return sum(1 for p in got if p.marked_samples[reason] > 0) / len(got)

    assert share("060d2822", "interpolated_by_provider") > 0.2
    assert share("dd94f09c", "interpolated_by_provider") < 0.01


@pytest.mark.skipif(not _DIRECTORY, reason="ORSS_OPENSPECLIB_DIR is not set")
def test_coarse_screen_flags_the_coarsely_sampled_field_data(
    prepared_fields: dict[str, list],
) -> None:
    """Item 1c on the real data: with the default options most spectra of 060d2822 (2 nm) and
    2074ef11 (1 nm; measured 99 % and 91 %) and more than a third of c7b6affd (10 nm; measured
    65 %) have a noisy window; switching the coarse screen off lowers each share."""
    off = ProcessingOptions(coarse_noise_lag_nm=0.0)
    for dataset, minimum in (("c7b6affd", 0.35), ("060d2822", 0.8), ("2074ef11", 0.7)):
        file_name = FIELD_DATASETS[dataset][0]
        on_rows = [p for _, p in prepared_fields[dataset] if not isinstance(p, Rejected)]
        on = np.mean([p.marked_samples["noisy"] > 0 for p in on_rows])
        off_rows = [
            p for _, p in prepare_dataset(file_name, dataset, off) if not isinstance(p, Rejected)
        ]
        off_share = np.mean([p.marked_samples["noisy"] > 0 for p in off_rows])
        assert on > minimum, dataset
        if dataset == "c7b6affd":  # 10 nm: only the coarse screen can see its noise
            assert on > off_share + 0.05, dataset
        else:
            assert on >= off_share, dataset


@pytest.mark.skipif(not _DIRECTORY, reason="ORSS_OPENSPECLIB_DIR is not set")
def test_no_narrow_mineral_feature_or_red_edge_is_flagged() -> None:
    """Item 1c on the real data: in the USGS library, the 2150-2230 nm range of the kaolinite,
    alunite, muscovite and dickite spectra is not marked noisy, spike or bridge; the red edge
    (670-760 nm) of the vegetation spectra is not marked either."""
    path = Path(_DIRECTORY or "") / "usgs_splib07.parquet"
    checked = Counter()
    for row in open_collection(path).rows():
        name = (row.material_name or "").lower()
        mineral = next(
            (m for m in ("kaolinite", "alunite", "muscovite", "dickite") if m in name), None
        )
        vegetation = row.material_category == "vegetation"
        if mineral is None and not vegetation:
            continue
        if vegetation and checked["vegetation"] >= 60:
            continue
        axis, values = axis_to_nm(row.wavelengths, row.values, row.wavelength_unit, row.quantity)
        p = prepare(
            axis, values, grid=GRID, coverage_nm=None, options=ProcessingOptions(), sunlit=False
        )
        if isinstance(p, Rejected):
            continue
        window = (2150.0, 2230.0) if mineral else (670.0, 760.0)
        for lo, hi, why in p.missing_ranges_nm:
            if why in ("noisy", "spike", "interpolated_by_provider"):
                assert hi < window[0] or lo > window[1], (row.id, why, lo, hi)
        checked[mineral or "vegetation"] += 1
    assert checked["kaolinite"] >= 3
    assert checked["vegetation"] >= 10
