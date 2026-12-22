"""WP-2.0e in a run: estimated values are recorded and noted, ``strict_spectra`` refuses them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.materials.viewkit import Spec, make_pack
from tests.services.run.conftest import RunWriter, plate_scene, sensor_document

from orss.core import SpectralGrid
from orss.errors import SpecValidationError
from orss.io import read_zarr
from orss.materials import MaterialPack
from orss.services.run import run_file
from orss.services.run.fills import fill_note

GRID = SpectralGrid(np.arange(400.0, 1001.0, 5.0))


def pack_missing(low_nm: float, high_nm: float) -> MaterialPack:
    """One flat 0.4 soil that is unmeasured from ``low_nm`` to ``high_nm``."""
    w = GRID.wavelength_nm
    values = np.where((w >= low_nm) & (w <= high_nm), np.nan, 0.4)
    return make_pack(GRID, [Spec(values, class_name="soil.dry.loam")])


def _run(write_run: RunWriter, **run: Any) -> Path:
    scene = {
        **plate_scene(),
        "materials": {"grey": {"reflectance": {"type": "class", "class": "soil.dry.loam"}}},
    }
    outputs = ["radiance", "surface_reflectance"]
    return write_run(scene, sensor_document(pixels=8), outputs=outputs, **run)


def test_a_short_gap_is_filled_recorded_noted_and_reaches_no_product_as_nan(
    write_run: RunWriter, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    run_file(_run(write_run), out, materials=pack_missing(840.0, 860.0))  # under the 850 nm band
    product = read_zarr(out / "product.zarr")
    for name in ("radiance", "surface_reflectance"):
        data = np.asarray(product[name].read_block(slice(None), slice(None)))
        assert np.isfinite(data).all(), name
    label = np.asarray(product["surface_reflectance"].read_block(slice(None), slice(None)))
    np.testing.assert_allclose(label, 0.4, rtol=0, atol=1e-6)  # a line between equal values
    provenance = product.provenance
    assert provenance is not None
    (fill,) = provenance.to_dict()["extra"]["gap_fills"]
    assert fill["class"] == "soil.dry.loam"
    assert fill["spectrum_id"] == "c1:s0000"
    assert fill["range_nm"] == [837.5, 862.5]
    assert fill["method"] == "linear"
    assert fill["typical_error_p95"] > 0
    notes = " ".join(json.loads((out / "summary.json").read_text())["warnings"])
    assert "surface_reflectance label in bands 3 hold estimated values" in notes
    assert "strict_spectra" in notes


def test_strict_spectra_refuses_instead(write_run: RunWriter, tmp_path: Path) -> None:
    with pytest.raises(SpecValidationError, match="no spectrum of class"):
        run_file(
            _run(write_run, strict_spectra=True),
            tmp_path / "out",
            materials=pack_missing(840.0, 860.0),
        )


def test_a_gap_one_step_over_the_limit_is_refused(write_run: RunWriter, tmp_path: Path) -> None:
    with pytest.raises(SpecValidationError, match="no spectrum of class"):
        run_file(_run(write_run), tmp_path / "out", materials=pack_missing(825.0, 875.0))


def test_a_complete_spectrum_gives_no_note(write_run: RunWriter, tmp_path: Path) -> None:
    out = tmp_path / "out"
    run_file(_run(write_run), out, materials=pack_missing(0.0, 0.0))
    provenance = read_zarr(out / "product.zarr").provenance
    assert provenance is not None
    assert provenance.to_dict()["extra"]["gap_fills"] == []
    assert "estimate" not in " ".join(json.loads((out / "summary.json").read_text())["warnings"])


class _Band:
    def __init__(self, low_nm: float, high_nm: float) -> None:
        self.support = (low_nm, high_nm)

    def support_nm(self, floor_log2: float) -> tuple[float, float]:
        return self.support


@pytest.mark.parametrize(("altitude_m", "said"), [(120.0, True), (2999.0, True), (8000.0, False)])
def test_a_low_sensor_is_told_which_water_vapour_bands_hold_filled_values(
    altitude_m: float, said: bool
) -> None:
    fill = {
        "class": "surface.lawn",
        "spectrum_id": "c1:s0000",
        "range_nm": [1787.5, 1972.5],
        "typical_error_p95": 0.007,
    }
    bands = [
        _Band(540.0, 560.0),
        _Band(1780.0, 1800.0),
        _Band(1870.0, 1880.0),
        _Band(1975.0, 1990.0),
    ]
    note = fill_note([fill], bands, altitude_m)
    assert note is not None
    assert "in bands 2-3 hold estimated values" in note
    assert ("water-vapour bands 2-3 are not opaque and contain filled spectra" in note) == said


def test_a_fill_that_no_band_reads_is_still_noted() -> None:
    fill = {
        "class": "surface.lawn",
        "spectrum_id": "c1:s0000",
        "range_nm": [2402.5, 2500.0],
        "typical_error_p95": None,
    }
    note = fill_note([fill], [_Band(540.0, 560.0)], 500.0)
    assert note is not None
    assert "no band reads them" in note
    assert "percentile" not in note
    assert fill_note([], [], 500.0) is None
