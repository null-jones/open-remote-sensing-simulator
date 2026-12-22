"""WP-2.7 P3: digital numbers back to radiance."""

import math

import numpy as np
import pytest

from orss.core import SpectralGrid
from orss.errors import InstrumentShapeError
from orss.instrument import (
    DetectorParameters,
    band_set_from_spec,
    calibration,
    radiance_from_dn,
    signal_electrons,
)
from orss.instrument.spec.models import SensorSpec

H_C_J_M = 6.62607015e-34 * 299792458.0
GRID = SpectralGrid.regular(400.0, 1000.0, 1.0)


def _bands() -> SensorSpec:
    return SensorSpec.model_validate(
        {
            "kind": "sensor",
            "schema_version": 0,
            "bands": {
                "type": "list",
                "items": [
                    {"id": "green", "center_nm": 560.0, "fwhm_nm": 30.0},
                    {"id": "nir", "center_nm": 840.0, "fwhm_nm": 40.0},
                ],
            },
            "camera": {
                "type": "framing",
                "focal_length_mm": 4.0,
                "pixel_pitch_um": 4.0,
                "columns": 4,
                "rows": 4,
            },
            "platform": {"altitude_m": 100.0},
        }
    )


PARAMS = DetectorParameters(
    quantum_efficiency=0.5,
    integration_time_s=1e-3,
    optics_transmission=0.8,
    aperture_area_m2=1e-5,
    pixel_solid_angle_sr=1e-6,
    full_well_electrons=1e6,
    read_noise_electrons=0.0,
    bit_depth=16,
    gain_electrons_per_dn=2.0,
    bias_dn=100.0,
    dark_current_electrons_per_s=1000.0,
)


def test_wp27_p3_calibration_matches_the_radiometric_equation_of_a_gaussian_band() -> None:
    found = calibration(GRID, band_set_from_spec(_bands(), GRID), PARAMS)
    for i, (centre, fwhm) in enumerate(((560.0, 30.0), (840.0, 40.0))):
        # flat spectrum, gaussian band: the integral of R(x) x dx is centre * width * sqrt(pi/4ln2)
        integral_nm2 = centre * fwhm * math.sqrt(math.pi / (4 * math.log(2)))
        electrons_per_radiance = 1e-3 * 0.5 * 0.8 * 1e-5 * 1e-6 * integral_nm2 * 1e-9 / H_C_J_M
        # the grid's quadrature of a gaussian is good to better than 0.1 %
        assert found.gain_w_m2_sr_nm[i] == pytest.approx(
            2.0 / electrons_per_radiance, rel=1e-3, abs=0
        )
        # bias 100 DN and 1 electron of dark charge come off
        assert found.offset_w_m2_sr_nm[i] == pytest.approx(
            -(100.0 * 2.0 + 1.0) / electrons_per_radiance, rel=1e-3, abs=0
        )


def test_wp27_p3_radiance_returns_within_half_a_dn_of_a_noiseless_reading() -> None:
    band_set = band_set_from_spec(_bands(), GRID)
    found = calibration(GRID, band_set, PARAMS)
    radiance = 0.05
    flat = np.full((1, GRID.size), radiance)
    electrons = signal_electrons(flat, GRID, band_set, PARAMS) + PARAMS.dark_electrons
    dn = np.rint(electrons / 2.0 + 100.0)
    back = radiance_from_dn(dn, found)
    assert np.all(np.abs(back - radiance) <= 0.5 * found.gain_w_m2_sr_nm * (1 + 1e-9))


def test_wp27_p3_radiance_from_dn_refuses_another_number_of_bands() -> None:
    found = calibration(GRID, band_set_from_spec(_bands(), GRID), PARAMS)
    with pytest.raises(InstrumentShapeError):
        radiance_from_dn(np.zeros((2, 3)), found)
