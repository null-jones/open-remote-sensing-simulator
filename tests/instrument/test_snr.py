"""WP-1.6 AC6 and AC7c: analytic SNR, NEdL, the saturation flag and the validity flag.

The real-sensor check (AC7d) is in ``test_real_sensor.py``. Here the formula is checked against
hand calculations and limits, and the flags against closed-form boundaries.
"""

from __future__ import annotations

import numpy as np
import pytest
from tests.instrument.builders import make_params

from orss.core import BandSet, SpectralGrid
from orss.errors import InvalidSignalError
from orss.instrument import (
    analytic_snr,
    band_radiance,
    detect,
    signal_electrons,
    snr_for_radiance,
)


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
        gain_electrons_per_dn=1.0,
        bit_depth=32,  # a 4.3e9 e- converter range: the S = 1e8 pixel is not clipped
    )
    assert float(analytic_snr(1e8, big).snr) == pytest.approx(1e4, rel=1e-6, abs=0)
    quiet = make_params(dark_current_electrons_per_s=0.0, read_noise_electrons=100.0)
    assert float(analytic_snr(1.0, quiet).snr) == pytest.approx(1.0 / 100.0, rel=1e-4, abs=0)


def test_fixed_pattern_terms_are_only_in_the_total_snr() -> None:
    """PRNU 1% at S = 1e4 adds (100)^2, dark non-uniformity 50% at D = 10 adds (5)^2, offset
    5 e- adds 25. The temporal SNR excludes them; the total SNR includes them; ``snr`` follows
    ``include_fixed_pattern``. In the limit of large S the total SNR saturates at 1 / s_prnu."""
    base = make_params()
    p = make_params(
        prnu_relative_std=0.01, drnu_relative_std=0.5, offset_nonuniformity_electrons=5.0
    )
    t = analytic_snr(10_000.0, base)
    off = analytic_snr(10_000.0, p)
    on = analytic_snr(10_000.0, p, include_fixed_pattern=True)
    assert float(off.total_variance_e2) == float(t.total_variance_e2)
    assert float(off.snr) == float(off.snr_temporal) == float(t.snr)
    assert float(on.total_variance_e2 - t.total_variance_e2) == pytest.approx(
        10_000.0 + 25.0 + 25.0, rel=1e-12, abs=0
    )
    assert float(on.snr) == float(on.snr_total)
    assert float(on.snr_temporal) == float(t.snr)
    assert float(on.snr_total) < float(on.snr_temporal)
    assert float(on.prnu_variance_e2) == pytest.approx(10_000.0, rel=1e-12, abs=0)
    assert float(on.drnu_variance_e2) == pytest.approx(25.0, rel=1e-12, abs=0)
    assert float(on.offset_variance_e2) == 25.0
    huge = make_params(
        full_well_electrons=1e12, dark_current_electrons_per_s=0.0, prnu_relative_std=0.01
    )
    assert float(analytic_snr(1e10, huge, include_fixed_pattern=True).snr) == pytest.approx(
        100.0, rel=1e-3, abs=0
    )


def test_saturation_flag_and_vectors() -> None:
    """Flag when S + D + 3 sigma >= the largest charge. Here (16 bit, default gain, no bias)
    the limit is FW * (65535 + 0.5) / 65535 = 100 003.8 e-: S = 1000 is far below, 99 995 and
    2e5 are above."""
    r = analytic_snr(np.array([1_000.0, 99_995.0, 2e5]), make_params())
    assert r.saturated.tolist() == [False, True, True]
    assert np.isnan(r.snr[1:]).all()
    assert np.isfinite(r.snr[0])


def _boundary_signal(limit_e: float, quant_e2: float) -> float:
    """S solving S + 3 sqrt(S + q) = limit (read noise 0, dark 0): u = sqrt(S + q) satisfies
    u^2 + 3 u - (limit + q) = 0."""
    u = (-3.0 + np.sqrt(9.0 + 4.0 * (limit_e + quant_e2))) / 2.0
    return float(u * u - quant_e2)


def test_saturation_flag_flags_early_by_three_sigma() -> None:
    """AC7c: at 99.5 ke- of a 100 ke- well the unclipped variance is already 10% low and the
    old rule (S + D >= FW) did not flag it; now S + D + 3 sigma = 99 510 + 3 * 316 > 99 990."""
    p = make_params()
    r = analytic_snr(np.array([90_000.0, 99_500.0]), p)
    assert r.saturated.tolist() == [False, True]
    assert 99_500.0 + p.dark_electrons < p.full_well_electrons  # the old rule would pass it


def test_saturation_flag_boundary_converter_limited() -> None:
    """AC7c boundary: with no read noise or dark current the flag switches exactly where
    S + 3 sqrt(S + q) = min(FW, gain (max_dn - bias + 0.5)). Margins of 1e-9 relative either
    side (no assertion turns on rounding)."""
    p = make_params(
        full_well_electrons=100_000.0,
        read_noise_electrons=0.0,
        dark_current_electrons_per_s=0.0,
        bit_depth=16,
        gain_electrons_per_dn=0.5,  # max DN range 32 767.5 e-: the converter limits below FW
    )
    limit = min(p.full_well_electrons, 0.5 * (65_535 - p.bias_dn + 0.5))
    s0 = _boundary_signal(limit, 0.5**2 / 12.0)
    below, above = analytic_snr(np.array([s0 * (1 - 1e-9), s0 * (1 + 1e-9)]), p).saturated
    assert not below
    assert above
    assert limit == 32_767.75  # the converter, not the well, limits


def test_saturation_flag_boundary_full_well_limited() -> None:
    p = make_params(read_noise_electrons=0.0, dark_current_electrons_per_s=0.0)
    limit = min(100_000.0, p.gain_e_per_dn * (65_535 + 0.5))
    assert limit == 100_000.0  # the full well limits (the converter range is just above it)
    s0 = _boundary_signal(limit, p.gain_e_per_dn**2 / 12.0)
    flags = analytic_snr(np.array([s0 * (1 - 1e-9), s0 * (1 + 1e-9)]), p).saturated
    assert flags.tolist() == [False, True]


def test_saturation_flag_uses_the_dn_range_when_the_gain_is_explicit() -> None:
    """AC7c: 8 bits at 100 e-/DN is full scale at 25 550 e-. At S = 50 ke- every pixel reads DN 255
    (clipped by the converter) while the well is half empty; the old flag said 'not saturated' and
    reported SNR 221.5. Now it is flagged and the SNR is NaN. With the bias, the range shrinks by
    bias_dn gain: bias 10 DN lowers the limit to 24 550 e-."""
    p = make_params(bit_depth=8, gain_electrons_per_dn=100.0)
    r = analytic_snr(np.array([20_000.0, 50_000.0]), p)
    assert r.saturated.tolist() == [False, True]
    assert np.isnan(r.snr[1])
    dn = detect(np.full(100, 50_000.0), p, np.random.default_rng(0))
    assert (dn == 255).all()
    biased = make_params(bit_depth=8, gain_electrons_per_dn=100.0, bias_dn=10.0)
    s0 = 24_300.0  # + dark 10 + 3 sigma (about 500) is above 24 550; without the bias it is not
    assert analytic_snr(s0, biased).saturated
    assert not analytic_snr(s0, p).saturated


def test_validity_flag_low_noise_and_near_zero() -> None:
    """Approximations fail (a) below 0.5 DN of noise before quantisation (EMVA Annex C.4) and
    (b) within 3 sigma of the DN 0 clip. 16 bit default gain 1.526 e-/DN, read 10 e- = 6.55 DN:
    valid when the signal sits above zero by more than 3 sigma + half a DN."""
    p = make_params(bias_dn=0.0)
    r = analytic_snr(np.array([0.0, 20.0, 60.0, 1000.0]), p)
    # S = 0: mean DN 0 + D/gain = 6.5 DN vs 3 sigma = 3 * 6.55 = 19.6 DN: near the clip.
    assert r.approximations_valid.tolist() == [False, False, True, True]
    biased = make_params(bias_dn=40.0)
    assert bool(analytic_snr(0.0, biased).approximations_valid)
    low_noise = make_params(read_noise_electrons=0.5, dark_current_electrons_per_s=0.0)
    flags = analytic_snr(np.array([0.0, 1.0]), low_noise).approximations_valid
    assert not flags.any()  # sigma = sqrt(S + 0.25) e- = 0.3 DN at S = 0, 0.7 e- at 1: < 0.5 DN


def test_validity_flag_at_the_default_sensor_dark_pixel_is_false() -> None:
    """The default detector (12 bit, 24.4 e-/DN, read 10 e-) has 0.41 DN of noise: below the
    0.5 DN of EMVA C.4, so the dark budget is flagged; the exact discrete variance differs from
    Sheppard's by 11% there (see test_bias.py)."""
    p = make_params(
        bit_depth=12, read_noise_electrons=10.0, dark_current_electrons_per_s=10.0, bias_dn=2.0
    )
    assert not bool(analytic_snr(0.0, p).approximations_valid)
    assert bool(analytic_snr(20_000.0, p).approximations_valid)


def test_snr_for_radiance_equals_analytic_snr_of_the_signal_with_each_term() -> None:
    """(c) ``snr_for_radiance`` is ``analytic_snr(signal_electrons(...))`` for both SNR kinds."""
    grid = SpectralGrid.regular(400.0, 900.0, 1.0)
    bands = BandSet.from_gaussians(grid, centre_nm=[500.0, 600.0, 700.0], fwhm_nm=20.0)
    params = make_params(
        prnu_relative_std=0.02,
        drnu_relative_std=0.4,
        offset_nonuniformity_electrons=7.0,
        bias_dn=3.0,
    )
    cube = np.linspace(0.02, 0.09, grid.size) * np.ones((2, grid.size))
    signal = signal_electrons(cube, grid, bands, params)
    for include in (False, True):
        direct = snr_for_radiance(cube, grid, bands, params, include_fixed_pattern=include)
        via = analytic_snr(signal, params, include_fixed_pattern=include)
        for field in (
            "signal_electrons",
            "total_variance_e2",
            "noise_electrons",
            "snr",
            "snr_temporal",
            "snr_total",
            "prnu_variance_e2",
            "drnu_variance_e2",
            "offset_variance_e2",
        ):
            assert np.array_equal(getattr(direct, field), getattr(via, field)), field
        assert np.array_equal(direct.saturated, via.saturated)
        assert np.array_equal(direct.approximations_valid, via.approximations_valid)
    on = snr_for_radiance(cube, grid, bands, params, include_fixed_pattern=True)
    off = snr_for_radiance(cube, grid, bands, params)
    assert (on.snr < off.snr).all()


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
    r = analytic_snr(100.0, p)
    with pytest.raises(InvalidSignalError):
        r.noise_equivalent_radiance(-1.0)
