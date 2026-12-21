"""WP-1.6 AC6 and AC7e: analytic SNR, NEdL, and the real-sensor check.

Real-sensor check (AC7e). Published radiometric requirements exist (for example the ESA
Sentinel-2 MSI SNR at a reference radiance L_ref per band, ESA "Sentinel-2 MSI User Guide:
Radiometric Resolutions", https://sentinel.esa.int/web/sentinel/user-guides/sentinel-2-msi/
resolutions/radiometric), but they cannot be reproduced from published parameters: the
sensor document needs, and the public sources do not give together, the detector quantum
efficiency, the optics transmission, the integration time per band, the read noise and the
dark current (the pixel pitch, focal length and aperture are only partly public). Inventing
them would make the check circular. The page could not be fetched in the development
environment (no DNS), so no figure from it is asserted here. Instead the formula is checked
against a hand calculation below, and the signal chain against the shot-noise limit.
"""

from __future__ import annotations

import numpy as np
import pytest
from tests.instrument.builders import make_params

from orss.core import BandSet, SpectralGrid
from orss.errors import InvalidInstrumentParameterError, InvalidSignalError
from orss.instrument import analytic_snr, band_radiance, snr_for_radiance


def test_snr_hand_calculation() -> None:
    """S = 10000, D = 10, read 10, gain 100000/65535 = 1.52590 e-/DN:
    var = 10000 + 10 + 100 + 1.5259^2 / 12 (= 0.19403) = 10110.19403; SNR = 10000 / 100.5494 =
    99.4535. Tolerance 1e-9 relative (hand arithmetic to 10 digits)."""
    r = analytic_snr(10_000.0, make_params())
    assert float(r.total_variance_e2) == pytest.approx(10_110.19403, rel=1e-9, abs=0)
    assert float(r.snr) == pytest.approx(10_000.0 / np.sqrt(10_110.19403), rel=1e-9, abs=0)
    assert float(r.snr) == pytest.approx(99.4535, rel=1e-6, abs=0)
    assert float(r.shot_variance_e2) == 10_000.0
    assert float(r.dark_variance_e2) == pytest.approx(10.0, rel=1e-12, abs=0)
    assert float(r.read_variance_e2) == 100.0
    assert float(r.quantisation_variance_e2) == pytest.approx(0.194030, rel=1e-5, abs=0)
    assert not r.saturated


def test_limits_shot_limited_read_limited() -> None:
    """Shot-noise limit SNR -> sqrt(S) at 1e8 e- scaled well; read-noise limit SNR -> S / read."""
    big = make_params(
        full_well_electrons=1e12,
        read_noise_electrons=1.0,
        dark_current_electrons_per_s=0.0,
        gain_electrons_per_dn=1e-3,
    )
    assert float(analytic_snr(1e8, big).snr) == pytest.approx(1e4, rel=1e-6, abs=0)
    quiet = make_params(dark_current_electrons_per_s=0.0, read_noise_electrons=100.0)
    assert float(analytic_snr(1.0, quiet).snr) == pytest.approx(1.0 / 100.0, rel=1e-4, abs=0)


def test_fixed_pattern_terms() -> None:
    """PRNU 1% at S = 1e4 adds (100)^2; DSNU 5 e- adds 25; in the limit of large S the SNR
    saturates at 1 / s_prnu = 100."""
    p = make_params()
    base = analytic_snr(10_000.0, p)
    fpn = analytic_snr(10_000.0, p, prnu_relative_std=0.01, dsnu_electrons_std=5.0)
    assert float(fpn.total_variance_e2 - base.total_variance_e2) == pytest.approx(
        10_000.0 + 25.0, rel=1e-12, abs=0
    )
    huge = make_params(full_well_electrons=1e12, dark_current_electrons_per_s=0.0)
    assert float(analytic_snr(1e10, huge, prnu_relative_std=0.01).snr) == pytest.approx(
        100.0, rel=1e-3, abs=0
    )


def test_saturation_flag_and_vectors() -> None:
    r = analytic_snr(np.array([1_000.0, 99_995.0, 2e5]), make_params())
    assert r.saturated.tolist() == [False, True, True]
    assert np.isnan(r.snr[1:]).all()
    assert np.isfinite(r.snr[0])


def test_noise_equivalent_radiance_is_radiance_over_snr() -> None:
    """NEdL = L_mean / SNR; checked end to end with a flat spectrum: S is proportional to L,
    so the NEdL, converted back to electrons, equals the noise."""
    grid = SpectralGrid.regular(400.0, 900.0, 1.0)
    bands = BandSet.from_gaussians(grid, centre_nm=[600.0], fwhm_nm=20.0)
    params = make_params()
    cube = np.full(grid.size, 0.05)
    result = snr_for_radiance(cube, grid, bands, params)
    mean = band_radiance(cube, grid, bands).mean_radiance_w_m2_sr_nm
    nedl = result.noise_equivalent_radiance(mean)
    assert float(nedl[0]) == pytest.approx(0.05 / float(result.snr[0]), rel=1e-12, abs=0)
    responsivity = float(result.signal_electrons[0]) / 0.05  # electrons per unit band radiance
    assert float(nedl[0]) * responsivity == pytest.approx(
        float(result.noise_electrons[0]), rel=1e-10, abs=0
    )


def test_snr_errors() -> None:
    p = make_params()
    with pytest.raises(InvalidSignalError):
        analytic_snr(np.array([-1.0]), p)
    with pytest.raises(InvalidSignalError):
        analytic_snr(np.array([np.nan]), p)
    with pytest.raises(InvalidInstrumentParameterError, match="prnu_relative_std"):
        analytic_snr(1.0, p, prnu_relative_std=0.5)
    with pytest.raises(InvalidInstrumentParameterError, match="dsnu_electrons_std"):
        analytic_snr(1.0, p, dsnu_electrons_std=-1.0)
    r = analytic_snr(100.0, p)
    with pytest.raises(InvalidSignalError):
        r.noise_equivalent_radiance(-1.0)
