"""WP-1.6a: bias (offset) level, the explicit gain of a sensor document, parameter limits and a
golden-output regression of ``detect``.

Seeds: ``ROOT = SeedSequence(160_501)`` is spawned once into ``SEEDS``; every test uses its own
named entry, and a test that needs independent renders spawns from its own entry.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import pytest
from instrument_kit import make_params, sensor_doc
from scipy.stats import norm

from orss.errors import InvalidInstrumentParameterError
from orss.instrument import (
    analytic_snr,
    detect,
    detector_parameters_from_spec,
    electrons_to_dn,
    make_dark_current_map,
    make_offset_map,
    make_prnu_map,
)
from orss.instrument.spec import SensorSpec

ROOT = np.random.SeedSequence(160_501)
(
    S_DARK_DEFAULT,
    S_DARK_VALID,
    S_NO_BIAS,
    S_GAIN_EXPLICIT,
    S_GAIN_SATURATED,
    S_LIMITS,
    S_GOLDEN,
) = ROOT.spawn(7)
Z_MAX = 5.0
N = 400_000


def default_detector_spec(**detector: Any) -> SensorSpec:
    """A sensor document whose detector is the document's default (12 bit, 100 ke- well, read
    10 e-, dark 10 e-/s, 1 ms) except for the overrides."""
    doc = sensor_doc()
    doc["detector"] = dict(detector)
    return SensorSpec.model_validate(doc)


def quantised_gaussian_moments(mean_dn: float, sigma_dn: float) -> tuple[float, float]:
    """Exact mean and variance of ``rint(X)`` for X ~ N(mean_dn, sigma_dn^2): sum over the codes
    with the normal CDF (independent of the implementation and of Sheppard's approximation)."""
    k = np.arange(math.floor(mean_dn - 12 * sigma_dn) - 1, math.ceil(mean_dn + 12 * sigma_dn) + 2)
    # rint ties are a measure-zero event for a continuous X.
    p = norm.cdf((k + 0.5 - mean_dn) / sigma_dn) - norm.cdf((k - 0.5 - mean_dn) / sigma_dn)
    mean = float((p * k).sum())
    return mean, float((p * k * k).sum() - mean**2)


def test_default_sensor_dark_frame_has_a_bias_and_almost_no_zero_pixels() -> None:
    """EMVA 1288 R4.0 2.7: fewer than about 0.5% of dark pixels at DN 0. The document default
    ``bias_dn = 2`` was chosen from the criterion: the dark pixel reads
    rint(2 + e / 24.4) with e ~ N(0.01, 10^2) and reads 0 only below -1.5 DN = 3.7 sigma of the
    0.41 DN noise (1.3e-4); bias 1 would give 0.4 sigma-fraction 2.8% > 0.5%.

    Mean: bias + D / gain, exact for a symmetric noise about an integer bias (z < 5, N = 1e6
    pixels, SE sigma / sqrt(N)). Variance: the exact variance of the rounded Gaussian (the
    analytic Sheppard figure is 11% off here, because the noise of 0.41 DN is below the 0.5 DN
    that EMVA C.4 requires; ``approximations_valid`` says so, and this is asserted)."""
    spec = default_detector_spec()
    assert spec.detector.bias_dn is None
    assert spec.detector.effective_bias_dn == 2.0
    params = detector_parameters_from_spec(spec)
    assert params.bias_dn == 2.0
    gain = params.gain_electrons_per_dn
    assert gain == pytest.approx(100_000 / 4095, rel=1e-12, abs=0)
    dn = detect(np.zeros(N), params, S_DARK_DEFAULT)
    assert (dn == 0).mean() < 0.005
    sigma_dn = math.sqrt(10.0**2 + params.dark_electrons) / gain
    mean_dn = 2.0 + params.dark_electrons / gain
    exact_mean, exact_var = quantised_gaussian_moments(mean_dn, sigma_dn)
    values = dn.astype(np.float64)
    assert abs(values.mean() - exact_mean) / math.sqrt(exact_var / N) < Z_MAX
    mu4 = 3.0 * exact_var**2  # the rounded Gaussian's fourth moment is within 20% of this
    se_var = math.sqrt((mu4 - exact_var**2) / N)
    assert abs(values.var(ddof=1) - exact_var) / se_var < Z_MAX
    budget = analytic_snr(np.array([0.0]), params)
    sheppard_dn = float(budget.total_variance_e2[0]) / gain**2
    assert abs(sheppard_dn / exact_var - 1.0) > 0.05  # the flagged discrepancy is real
    assert not bool(budget.approximations_valid[0])


def test_default_sensor_dark_frame_matches_the_analytic_budget_when_valid() -> None:
    """Same default sensor with 25 e- of read noise (1.02 DN, above the 0.5 DN of EMVA C.4) and
    the bias raised to 8 DN as the criterion asks (3.0 sigma + 0.5 DN = 6 DN, margin). The
    budget is flagged valid, fewer than 0.5% of pixels read zero, and the mean (bias + D/gain)
    and variance ((D + 25^2) / gain^2 + 1/12) match with |z| < 5: Sheppard's residual is
    e^(-2 pi^2 sigma^2) / pi^2 = 1e-10 DN^2."""
    spec = default_detector_spec(read_noise_electrons=25.0, bias_dn=8.0)
    params = detector_parameters_from_spec(spec)
    gain = params.gain_electrons_per_dn
    budget = analytic_snr(np.array([0.0]), params)
    assert bool(budget.approximations_valid[0])
    dn = detect(np.zeros(N), params, S_DARK_VALID)
    assert (dn == 0).mean() < 0.005
    values = dn.astype(np.float64)
    variance = float(budget.total_variance_e2[0]) / gain**2
    assert variance == pytest.approx((params.dark_electrons + 625.0) / gain**2 + 1 / 12, rel=1e-12)
    assert abs(values.mean() - (8.0 + params.dark_electrons / gain)) / math.sqrt(variance / N) < 5
    se_var = math.sqrt(2.0 / N) * variance  # Gaussian-like: fourth cumulant negligible
    assert abs(values.var(ddof=1) - variance) / se_var < Z_MAX


def test_without_bias_a_dark_frame_is_clipped_high_as_the_reviewers_found() -> None:
    """Regression of the finding: bias 0 at the default sensor puts half the pixels at DN 0 (the
    EMVA criterion is violated), and the mean sits above the unclipped mean."""
    params = detector_parameters_from_spec(default_detector_spec(bias_dn=0.0))
    dn = detect(np.zeros(100_000), params, S_NO_BIAS, reserve_zero=False)
    assert (dn == 0).mean() > 0.5
    # With the default reserve_zero those readings are 1 (the mean is then biased even higher).
    assert (detect(np.zeros(100_000), params, S_NO_BIAS) == 0).mean() == 0.0


def test_bias_is_added_before_rounding_and_clipping() -> None:
    """DN = clip(rint(E / g + b)): E = -1 DN with bias 3 reads 2 (bias added before the clip: a
    bias added after clipping would read 3), E = -10 DN clips to 0, E = (max - b) DN reads
    max, and above that clips to max (a bias added after clipping would exceed max)."""
    p = make_params(bit_depth=8, gain_electrons_per_dn=10.0, bias_dn=3.0)
    dn = electrons_to_dn(
        np.array([-10.0, -100.0, 2520.0, 2530.0, 1e6, 0.0, 4.0]), p, reserve_zero=False
    )
    # 4 e- / 10 = 0.4 DN + 3 = 3.4 -> 3
    assert dn.tolist() == [2, 0, 255, 255, 255, 3, 3]
    reserved = electrons_to_dn(np.array([-100.0]), p)  # -10 DN + 3 clips at 0, reserved: 1
    assert reserved.tolist() == [1]
    assert dn.dtype == np.uint8
    frac = make_params(bit_depth=8, gain_electrons_per_dn=10.0, bias_dn=2.6)
    assert electrons_to_dn(np.array([0.0]), frac, reserve_zero=False).tolist() == [
        3
    ]  # rint(2.6): bias before rounding


def test_bias_must_be_non_negative_and_below_the_largest_dn() -> None:
    with pytest.raises(InvalidInstrumentParameterError, match="bias_dn"):
        make_params(bias_dn=-0.5)
    with pytest.raises(InvalidInstrumentParameterError, match="bias_dn"):
        make_params(bit_depth=8, bias_dn=255.0)
    assert make_params(bit_depth=8, bias_dn=254.999).bias_dn == 254.999
    with pytest.raises(InvalidInstrumentParameterError, match="bias_dn"):
        make_params(bias_dn=float("nan"))


# --------------------------------------------------------- explicit gain of a sensor document


def test_explicit_gain_of_a_sensor_document_reaches_the_dn() -> None:
    """(b) ``detector.gain_electrons_per_dn = 4`` is used: params carry it, and the DN of a flat
    signal has mean bias + (S + D) / 4 and variance (S + D + read^2) / 16 + 1/12 (|z| < 5)."""
    spec = default_detector_spec(gain_electrons_per_dn=4.0, bit_depth=16, bias_dn=40.0)
    params = detector_parameters_from_spec(spec)
    assert params.gain_electrons_per_dn == 4.0
    signal, dark = 2000.0, params.dark_electrons
    renders = [
        detect(np.full(100_000, signal), params, s).astype(np.float64)
        for s in S_GAIN_EXPLICIT.spawn(10)
    ]
    mean = 40.0 + (signal + dark) / 4.0
    variance = (signal + dark + 100.0) / 16.0 + 1.0 / 12.0
    pooled_mean = np.mean([r.mean() for r in renders])
    assert abs(pooled_mean - mean) / math.sqrt(variance / (100_000 * 10)) < Z_MAX
    kappa4 = (signal + dark) / 4.0**4
    mu4 = kappa4 + 3 * variance**2
    se_var = math.sqrt((mu4 - variance**2) / 100_000 / 10)
    assert abs(np.mean([r.var(ddof=1) for r in renders]) - variance) / se_var < Z_MAX
    spec_default = default_detector_spec(bit_depth=16)
    assert spec_default.detector.gain_electrons_per_dn is None  # the document leaves it open
    default_gain = detector_parameters_from_spec(spec_default)
    # Item 7: the one field holds the *resolved* float (full well / (2^bits - 1)).
    assert isinstance(default_gain.gain_electrons_per_dn, float)
    assert default_gain.gain_electrons_per_dn == pytest.approx(100_000 / 65_535, rel=1e-12, abs=0)


def test_explicit_large_gain_at_saturation_dn_spread_is_read_noise_over_gain() -> None:
    """(d) 12 bit, 100 e-/DN: the full well (100 ke-) is DN 1000, below the largest code 4095, so
    a saturated pixel's charge is exactly the full well and the DN scatter is only read noise:
    sigma_DN = sqrt((300/100)^2 + 1/12) = 3.0092 (Sheppard, sigma = 3 DN > 0.5 DN). N = 1e6; the
    std's SE is sigma / sqrt(2 N) (Gaussian)."""
    params = make_params(
        bit_depth=12,
        gain_electrons_per_dn=100.0,
        read_noise_electrons=300.0,
        dark_current_electrons_per_s=0.0,
        bias_dn=0.0,
    )
    dn = detect(np.full(N, 5e6), params, S_GAIN_SATURATED).astype(np.float64)
    sigma = math.sqrt(3.0**2 + 1.0 / 12.0)
    assert abs(dn.mean() - 1000.0) / (sigma / math.sqrt(N)) < Z_MAX
    assert abs(dn.std(ddof=1) - sigma) / (sigma / math.sqrt(2 * N)) < Z_MAX
    assert dn.std(ddof=1) == pytest.approx(300.0 / 100.0, rel=0.01, abs=0)


# ------------------------------------------------------------------------------- boundaries


def test_qe_and_transmission_of_exactly_one_are_accepted_just_above_refused() -> None:
    assert make_params(quantum_efficiency=1.0).quantum_efficiency == 1.0
    assert make_params(optics_transmission=1.0).optics_transmission == 1.0
    for name in ("quantum_efficiency", "optics_transmission"):
        with pytest.raises(InvalidInstrumentParameterError, match=name):
            make_params(**{name: math.nextafter(1.0, 2.0)})
        with pytest.raises(InvalidInstrumentParameterError, match=name):
            make_params(**{name: 0.0})
    doc = sensor_doc(quantum_efficiency=1.0)
    doc["optics"]["transmission"] = 1.0
    spec = SensorSpec.model_validate(doc)
    assert detector_parameters_from_spec(spec).quantum_efficiency == 1.0
    assert detector_parameters_from_spec(spec).optics_transmission == 1.0


def test_prnu_and_drnu_limits_accepted_at_the_limit_refused_just_above() -> None:
    assert make_params(prnu_relative_std=0.1).prnu_relative_std == 0.1
    assert make_params(drnu_relative_std=2.0).drnu_relative_std == 2.0
    with pytest.raises(InvalidInstrumentParameterError, match="prnu_relative_std"):
        make_params(prnu_relative_std=0.1000001)
    with pytest.raises(InvalidInstrumentParameterError, match="drnu_relative_std"):
        make_params(drnu_relative_std=2.0000001)
    with pytest.raises(InvalidInstrumentParameterError, match="prnu_relative_std"):
        make_params(prnu_relative_std=-0.01)
    assert make_prnu_map((3,), relative_std=0.1, seed=S_LIMITS).shape == (3,)
    with pytest.raises(InvalidInstrumentParameterError, match="relative_std"):
        make_prnu_map((3,), relative_std=0.1000001, seed=S_LIMITS)
    doc = sensor_doc(prnu_relative_std=0.1, drnu_relative_std=2.0)
    spec = SensorSpec.model_validate(doc)
    assert detector_parameters_from_spec(spec).prnu_relative_std == 0.1
    for field, value in (("prnu_relative_std", 0.1000001), ("drnu_relative_std", 2.0000001)):
        with pytest.raises(ValueError, match=field):
            SensorSpec.model_validate(sensor_doc(**{field: value}))


@pytest.mark.parametrize(
    "field",
    [
        "quantum_efficiency",
        "integration_time_s",
        "optics_transmission",
        "aperture_area_m2",
        "pixel_solid_angle_sr",
        "full_well_electrons",
        "read_noise_electrons",
        "dark_current_electrons_per_s",
        "bias_dn",
        "prnu_relative_std",
        "drnu_relative_std",
        "offset_nonuniformity_electrons",
        "gain_electrons_per_dn",
    ],
)
def test_a_bool_is_refused_as_a_number(field: str) -> None:
    with pytest.raises(InvalidInstrumentParameterError, match=field):
        make_params(**{field: True})


def test_bool_is_refused_for_bit_depth() -> None:
    with pytest.raises(InvalidInstrumentParameterError, match="bit_depth"):
        make_params(bit_depth=True)


def test_sensor_document_fixed_pattern_and_bias_fields_defaults_and_validation() -> None:
    d = SensorSpec.model_validate(sensor_doc()).detector
    assert d.bias_dn is None
    # 16 bit, gain 100000 / 65535 = 1.5259 e-/DN, sigma = sqrt(10^2 + 10) = 10.488 e- = 6.873 DN:
    # ceil(0.5 + 3 * 6.873) = ceil(21.12) = 22 (WP-1.6c item 2; a fixed 2 clipped 41%).
    assert d.effective_bias_dn == 22.0
    assert (d.prnu_relative_std, d.drnu_relative_std, d.offset_nonuniformity_electrons) == (0, 0, 0)
    with pytest.raises(ValueError, match="bias_dn"):
        SensorSpec.model_validate(sensor_doc(bias_dn=-1.0))
    with pytest.raises(ValueError, match="bias_dn"):
        SensorSpec.model_validate(sensor_doc(bit_depth=8, bias_dn=255.0))
    one_bit = SensorSpec.model_validate(sensor_doc(bit_depth=1)).detector
    assert one_bit.effective_bias_dn == 0.0  # the default 2 DN does not fit a 1-bit code
    assert SensorSpec.model_validate(sensor_doc(bit_depth=2)).detector.effective_bias_dn == 2.0
    assert SensorSpec.model_validate(sensor_doc(bit_depth=1, bias_dn=0.0)).detector.bias_dn == 0.0
    with pytest.raises(ValueError, match="offset_nonuniformity_electrons"):
        SensorSpec.model_validate(sensor_doc(offset_nonuniformity_electrons=-1.0))
    params = detector_parameters_from_spec(
        SensorSpec.model_validate(
            sensor_doc(
                bias_dn=7.5,
                prnu_relative_std=0.02,
                drnu_relative_std=0.3,
                offset_nonuniformity_electrons=4.0,
            )
        )
    )
    assert (params.bias_dn, params.prnu_relative_std) == (7.5, 0.02)
    assert (params.drnu_relative_std, params.offset_nonuniformity_electrons) == (0.3, 4.0)


# --------------------------------------------------------------------------- golden output


def test_golden_detect_output_for_fixed_seeds() -> None:
    """Regression of the exact output of ``detect`` for fixed inputs and seeds (item 1).

    **Why the golden value changed again (WP-1.6c).** Every stream key now starts with the
    instrument domain constant ``0x4F525353494E5354``, frame noise is addressed by column group
    (``(4, frame, row, group, component)``, group 0 for these 6 columns) and the number of
    entropy words is appended to the seed's entropy, so the same seeds draw different numbers
    (``docs/science/physics/instrument.md``, section 3a); the model is unchanged, so only the
    realisation
    moved. The new constants were taken from this run after the derivation oracle in
    ``test_streaming.py`` (literal keys) reproduced the streams independently.

    **Why the golden value changed (WP-1.6b).** WP-1.6 drew shot, dark and read noise for the
    whole array in turn from one sequential ``Generator``, and the maps from their own
    ``Generator``s. WP-1.6b derives an independent stream per detector row from the seed, the
    frame and the row (and the three noise components and the three maps get separate keys), so
    the same seeds now give different numbers: the old hash cannot be kept, and the new one is
    the value of the new, block-size-independent scheme (``docs/science/physics/instrument.md``,
    section 3). The hash changes again only if the derivation, the draw order within a row or
    the algorithm changes, which must be a deliberate decision: then update the constants below
    and say so in the commit. Cross-platform: the draws come from PCG64 and are bit-exact; the
    DN differ from a platform's rounding only by an exact half, which has probability zero for
    continuous read noise.
    """
    params = make_params(
        bit_depth=12,
        read_noise_electrons=12.0,
        dark_current_electrons_per_s=5_000.0,
        bias_dn=6.0,
        prnu_relative_std=0.02,
    )
    seeds = S_GOLDEN.spawn(5)
    shape = (8, 6, 3)
    signal = np.random.default_rng(seeds[0]).uniform(0.0, 90_000.0, shape)
    maps = {
        "prnu_gain": make_prnu_map(shape, relative_std=0.02, seed=seeds[1]),
        "dark_current_gain": make_dark_current_map(shape, relative_std=0.5, seed=seeds[2]),
        "offset_electrons": make_offset_map(shape, std_electrons=5.0, seed=seeds[3]),
    }
    dn = detect(signal, params, seeds[4], **maps)
    digest = hashlib.sha256(np.ascontiguousarray(dn).tobytes()).hexdigest()
    assert dn.dtype == np.uint16
    assert (int(dn.sum()), digest[:16]) == GOLDEN


GOLDEN = (279338, "abb19ddcffcde5c2")  # (sum of DN, first 16 hex digits of the SHA-256)
