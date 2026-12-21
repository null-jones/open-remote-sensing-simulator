"""WP-1.6 AC3, AC4, AC5: temporal noise, fixed-pattern noise, saturation, quantisation.

Monte Carlo tests compare the mean and the variance of independent renders with the analytic
values. Seeds: ``ROOT = SeedSequence(160_103)`` is spawned **once** into the named ``S_...`` entries
(one per test that needs a single seed); the renders of a parametrised test are seeded by
explicit keys, ``SeedSequence(ROOT.entropy, spawn_key=(test_id, case_index, render))``
(``instrument_kit.explicit_seed``), so that one case reproduces under ``-k`` and in any order.
A z-score bound of 5 is applied to the mean and to the sample variance, whose standard error
includes the fourth moment (variance of the sample variance), not only the variance of the mean.

The frame-noise functions take a seed and derive one stream per detector row (axis 0), so
signals here are laid out ``(pixel, frame)`` with each pixel a row: the many frames of a pixel
are then one row's draw, which is both fast and a valid independent sample.
"""

from __future__ import annotations

import numpy as np
import pytest
from instrument_kit import explicit_seed, make_params, se_ratio_bounds

from orss.errors import (
    InstrumentShapeError,
    InvalidInstrumentParameterError,
    InvalidSignalError,
)
from orss.instrument import (
    MAX_DRNU_RELATIVE_STD,
    add_offset_pattern,
    add_read_noise,
    analytic_snr,
    collect_charge,
    detect,
    electrons_to_dn,
    make_dark_current_map,
    make_offset_map,
    make_prnu_map,
)

ROOT = np.random.SeedSequence(160_103)  # the one root of every seed in this module
(
    S_ELECTRON,
    S_DN,
    S_MAPS,
    S_MULTIPLICATIVE,
    S_OFFSET,
    S_PIXEL_BUDGET,
    S_LARGE,
    S_QUANT,
    S_READ_AFTER_SAT,
    S_MISC,
    S_DRNU_LIMIT,
) = ROOT.spawn(11)
N_PIXELS = 50_000
N_RENDERS = 10
Z_MAX = 5.0

# (mean signal electrons) from read-noise limited to near the full well (100 ke-).
SIGNALS_E = [0.0, 60.0, 1_000.0, 20_000.0, 95_000.0]


def sample_stats(
    sample: np.ndarray,
) -> tuple[float, float]:
    return float(sample.mean()), float(sample.var(ddof=1))


def z_scores(
    renders: list[np.ndarray], mean: float, variance: float, kappa4: float
) -> tuple[float, float, float]:
    """z of the pooled mean, z of the pooled sample variance, and the ratio of the analytic to
    the empirical standard error of the per-render variances (cross-check of the formula).

    Var(s^2) = (mu4 - sigma^4 (N - 3) / (N - 1)) / N with mu4 = kappa4 + 3 sigma^4, where
    kappa4 is the fourth cumulant of the noise (a Poisson contributes its mean).
    """
    n = renders[0].size
    r = len(renders)
    means = np.array([x.mean() for x in renders])
    variances = np.array([x.var(ddof=1) for x in renders])
    se_mean = np.sqrt(variance / n / r)
    mu4 = kappa4 + 3.0 * variance**2
    var_of_var = (mu4 - variance**2 * (n - 3) / (n - 1)) / n
    se_var = np.sqrt(var_of_var / r)
    z_mean = (means.mean() - mean) / se_mean
    z_var = (variances.mean() - variance) / se_var
    empirical_se_var = variances.std(ddof=1) / np.sqrt(r)
    return float(z_mean), float(z_var), float(se_var / empirical_se_var)


@pytest.mark.parametrize("signal_e", SIGNALS_E)
def test_electron_mean_and_variance_match_analytic(signal_e: float) -> None:
    """AC3 / AC7a: charge + read noise. mean = S + D; variance = S + D + sigma_read^2.

    D = 5000 e-/s * 2 ms = 10 e-. Shot and dark are independent Poissons, so their sum is a
    Poisson with the summed mean (fourth cumulant S + D); read noise is Gaussian (cumulant 0).
    """
    params = make_params()
    renders = []
    case = SIGNALS_E.index(signal_e)
    for seed in (explicit_seed(ROOT, 1, case, i) for i in range(N_RENDERS)):
        charge = collect_charge(np.full(N_PIXELS, signal_e), params, seed)
        renders.append(add_read_noise(charge, params, seed))
    mean = signal_e + 10.0
    variance = signal_e + 10.0 + 100.0
    z_mean, z_var, se_ratio = z_scores(renders, mean, variance, kappa4=signal_e + 10.0)
    assert abs(z_mean) < Z_MAX
    assert abs(z_var) < Z_MAX
    # The analytic SE should agree with the spread of independent renders. The empirical SE
    # comes from 10 renders (9 degrees of freedom); the bounds are the 5-sigma-equivalent ones
    # derived from the chi-squared distribution in ``se_ratio_bounds``. A cross-check of the
    # formula: the |z| bounds above carry the test.
    low, high = se_ratio_bounds(N_RENDERS)
    assert low < se_ratio < high


@pytest.mark.parametrize("signal_e", SIGNALS_E[1:])
def test_dn_mean_and_variance_match_analytic(signal_e: float) -> None:
    """AC7a for DN: mean = (S + D) / g; variance = (S + D + sigma_read^2) / g^2 + 1/12.

    16 bit: g = 100000 / 65535 = 1.526 e-/DN, so sigma >= 6.8 DN and the rounding error is
    uniform and uncorrelated with the signal (Sheppard's correction is exact to e^(-2 pi^2
    sigma^2)). The lowest signal (60 e-) sits 5.4 sigma above the DN 0 clip, so clipping is
    negligible (2e-8 of pixels). SE of the variance uses the DN-scale fourth cumulant.
    """
    params = make_params()
    gain = params.gain_electrons_per_dn
    case = SIGNALS_E[1:].index(signal_e)
    renders = [
        detect(np.full(N_PIXELS, signal_e), params, explicit_seed(ROOT, 2, case, i)).astype(
            np.float64
        )
        for i in range(N_RENDERS)
    ]
    mean = (signal_e + 10.0) / gain
    variance = (signal_e + 10.0 + 100.0) / gain**2 + 1.0 / 12.0
    kappa4 = (signal_e + 10.0) / gain**4
    z_mean, z_var, _ = z_scores(renders, mean, variance, kappa4=kappa4)
    assert abs(z_mean) < Z_MAX
    assert abs(z_var) < Z_MAX


def test_mean_signal_zero_gives_dark_only_statistics() -> None:
    """S = 0: only dark and read noise; mean D, variance D + sigma_read^2 (covered above too,
    this one checks DN is a plain unsigned type and not all zero)."""
    params = make_params(read_noise_electrons=0.0, dark_current_electrons_per_s=5e5)
    dn = detect(np.zeros(1000), params, S_MISC)
    assert dn.dtype == np.uint16
    assert dn.mean() > 0


def mixed_poisson_central_moments(
    raw_lambda: tuple[float, float, float, float],
) -> tuple[float, float, float]:
    """Mean, variance and fourth central moment of N ~ Poisson(Lambda) with a random mean.

    ``raw_lambda`` = (E L, E L^2, E L^3, E L^4). Factorial moments of N equal the raw moments
    of Lambda; raw moments of N follow from Stirling numbers of the second kind:
    E N = f1, E N^2 = f2 + f1, E N^3 = f3 + 3 f2 + f1, E N^4 = f4 + 6 f3 + 7 f2 + f1.
    Independent of the implementation: pure algebra on the map's distribution.
    """
    f1, f2, f3, f4 = raw_lambda
    m1 = f1
    m2 = f2 + f1
    m3 = f3 + 3 * f2 + f1
    m4 = f4 + 6 * f3 + 7 * f2 + f1
    mu2 = m2 - m1**2
    mu4 = m4 - 4 * m3 * m1 + 6 * m2 * m1**2 - 3 * m1**4
    return m1, mu2, mu4


def lognormal_raw_moments(rel_std: float, scale: float) -> tuple[float, float, float, float]:
    """E[(scale k)^j], j = 1..4, for k log-normal with mean 1: E k^j = exp(s_ln^2 j (j-1) / 2)."""
    s_ln2 = np.log1p(rel_std**2)
    return tuple(float(scale**j * np.exp(s_ln2 * j * (j - 1) / 2)) for j in (1, 2, 3, 4))  # type: ignore[return-value]


def gaussian_gain_raw_moments(rel_std: float, scale: float) -> tuple[float, float, float, float]:
    """E[(scale g)^j] for g = 1 + s z: factors 1, 1 + s^2, 1 + 3 s^2, 1 + 6 s^2 + 3 s^4."""
    s2 = rel_std**2
    return (
        scale,
        scale**2 * (1 + s2),
        scale**3 * (1 + 3 * s2),
        scale**4 * (1 + 6 * s2 + 3 * s2**2),
    )


def test_fixed_pattern_maps_statistics() -> None:
    """AC4: PRNU is multiplicative with mean 1 and the requested relative std; the offset map is
    additive with mean 0 and the requested std; the dark-current map is a non-negative factor
    with mean 1 and the requested relative std (log-normal, so exactly). N = 1e6 values; the SE of
    the mean is s/sqrt(N) and of the std sqrt((mu4 - s^4 (N-3)/(N-1)) / N) / (2 s) with mu4 the
    distribution's fourth central moment (3 s^4 for a Gaussian, from the log-normal moments for
    the dark-current map); |z| < 5."""
    child = S_MAPS.spawn(3)
    s_prnu, s_off, s_drnu, n = 0.02, 3.5, 0.5, 1_000_000
    f64 = {"dtype": np.float64}  # float64 here: the statistics are those of the distribution
    prnu = make_prnu_map((1000, 1000), relative_std=s_prnu, seed=child[0], **f64)
    offset = make_offset_map((1000, 1000), std_electrons=s_off, seed=child[1], **f64)
    drnu = make_dark_current_map((1000, 1000), relative_std=s_drnu, seed=child[2], **f64)
    assert abs(prnu.mean() - 1.0) / (s_prnu / np.sqrt(n)) < Z_MAX
    assert abs(prnu.std(ddof=1) - s_prnu) / (s_prnu / np.sqrt(2 * n)) < Z_MAX
    assert abs(offset.mean()) / (s_off / np.sqrt(n)) < Z_MAX
    assert abs(offset.std(ddof=1) - s_off) / (s_off / np.sqrt(2 * n)) < Z_MAX
    # Log-normal factor: central moments from the raw moments E k^j, mean 1.
    _, m2, m3, m4 = lognormal_raw_moments(s_drnu, 1.0)
    mu4 = m4 - 4 * m3 + 6 * m2 - 3
    se_std = np.sqrt((mu4 - s_drnu**4 * (n - 3) / (n - 1)) / n) / (2 * s_drnu)
    assert abs(drnu.mean() - 1.0) / (s_drnu / np.sqrt(n)) < Z_MAX
    assert abs(drnu.std(ddof=1) - s_drnu) / se_std < Z_MAX
    assert prnu.min() > 0
    assert drnu.min() > 0  # a factor on a rate cannot be negative, whatever the std


def test_dark_current_map_cannot_be_negative_at_its_limit() -> None:
    drnu = make_dark_current_map((200_000,), relative_std=MAX_DRNU_RELATIVE_STD, seed=S_DRNU_LIMIT)
    assert drnu.min() > 0
    assert np.isfinite(drnu).all()


def test_fixed_pattern_maps_are_reusable_and_reproducible() -> None:
    """AC4: a map depends only on its own seed; drawing frames does not change it; with a
    standard deviation of 0 it is exactly uniform."""
    a = make_prnu_map((8, 8, 2), relative_std=0.01, seed=5)
    detect(np.full((8, 8, 2), 100.0), make_params(), 6, prnu_gain=a)
    b = make_prnu_map((8, 8, 2), relative_std=0.01, seed=5)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, make_prnu_map((8, 8, 2), relative_std=0.01, seed=6))
    assert np.array_equal(make_prnu_map((4, 4), relative_std=0.0, seed=1), np.ones((4, 4)))
    assert np.array_equal(make_offset_map((4, 4), std_electrons=0.0, seed=1), np.zeros((4, 4)))
    assert np.array_equal(
        make_dark_current_map((4, 4), relative_std=0.0, seed=1),
        np.ones((4, 4)),
    )


def test_prnu_and_dark_factor_are_multiplicative_in_the_frame_statistics() -> None:
    """AC4: with fixed maps the temporal mean of a pixel's charge is g S + k D (PRNU multiplies the
    signal, the dark factor multiplies the dark mean). 4000 frames of 16 pixels; |z| < 5 against
    the per-pixel Poisson standard error sqrt(mean / frames). Additive-gain and additive-offset
    alternatives differ by far more than 5 SE (asserted)."""
    params = make_params(read_noise_electrons=0.0, dark_current_electrons_per_s=20_000.0)  # D = 40
    seeds = S_MULTIPLICATIVE.spawn(3)
    prnu = make_prnu_map((16, 1), relative_std=0.1, seed=seeds[0], dtype=np.float64)
    drnu = make_dark_current_map((16, 1), relative_std=1.0, seed=seeds[1], dtype=np.float64)
    signal, frames, dark = 400.0, 4000, 40.0
    # Layout (pixel, frame): 16 rows (pixels) of 4000 frames; the maps are per row.
    charge = collect_charge(
        np.full((16, frames), signal), params, seeds[2], prnu_gain=prnu, dark_current_gain=drnu
    )
    mean = charge.mean(axis=1)
    expected = signal * prnu[:, 0] + dark * drnu[:, 0]
    se = np.sqrt(expected / frames)
    assert np.all(np.abs(mean - expected) / se < Z_MAX)
    wrong_additive_gain = signal + (prnu[:, 0] - 1.0) + dark * drnu[:, 0]
    wrong_additive_dark = signal * prnu[:, 0] + dark + (drnu[:, 0] - 1.0)
    assert np.abs(wrong_additive_gain - expected).max() > 20 * se.max()
    assert np.abs(wrong_additive_dark - expected).max() > 20 * se.max()


def test_offset_is_added_after_read_noise_unsampled_unfloored_and_may_be_negative() -> None:
    """AC4: the offset pattern is neither Poisson-sampled nor floored. At S = 0 and a tiny dark
    mean (D = 0.5 e-), pixels with offset -30..+30 e- have temporal mean D + o (negative for
    negative o) and temporal variance D + sigma_read^2 *independent of o*. A Poisson-sampled
    offset would add variance |o|; a floor would make the mean of negative-offset pixels D.
    20000 frames x 8 pixels; |z| < 5 on mean and on the sample variance (fourth cumulant D)."""
    params = make_params(dark_current_electrons_per_s=250.0)  # D = 0.5 e-
    offsets = np.array([-30.0, -20.0, -10.0, -5.0, 0.0, 5.0, 20.0, 30.0])
    frames = 20_000
    # Layout (pixel, frame): one row of 20000 frames per offset value.
    charge = collect_charge(np.zeros((8, frames)), params, S_OFFSET)
    noisy = add_offset_pattern(add_read_noise(charge, params, S_OFFSET), offsets[:, np.newaxis])
    assert noisy.min() < -30.0  # negative electrons survive: no floor
    variance = 0.5 + 100.0
    for i, o in enumerate(offsets):
        z_mean, z_var, _ = z_scores(list(noisy[i].reshape(10, -1)), 0.5 + o, variance, kappa4=0.5)
        assert abs(z_mean) < Z_MAX, (o, z_mean)
        assert abs(z_var) < Z_MAX, (o, z_var)


@pytest.mark.parametrize(
    ("case", "signal", "dark_rate"),
    [(0, 5_000.0, 20_000.0), (1, 100.0, 1_000.0), (2, 0.0, 20_000.0)],
    ids=["bright", "low-dark-reviewer-case", "dark-frame"],
)
def test_pixel_to_pixel_statistics_match_the_fixed_pattern_budget(
    case: int, signal: float, dark_rate: float
) -> None:
    """AC4/AC6: one frame of many pixels with independent PRNU (Gaussian s = 0.02), dark-current
    (log-normal s = 0.5) and offset (6 e-) maps: mean S + D; variance
    S + (s_p S)^2 + D + (s_d D)^2 + s_o^2 + sigma_read^2. The fourth central moment is exact: the
    two mixed-Poisson parts from the maps' raw moments (independent algebra) plus the
    Gaussian parts. The D = 2 e-, offset 6 e- case is the one the previous floor-based model
    got wrong by +76% in the dark mean. The analytic budget is also checked against the formula.
    """
    s_p, s_d, s_o = 0.02, 0.5, 6.0
    params = make_params(
        dark_current_electrons_per_s=dark_rate,
        prnu_relative_std=s_p,
        drnu_relative_std=s_d,
        offset_nonuniformity_electrons=s_o,
    )
    dark = dark_rate * 2e-3
    n = 50_000
    renders = []
    for i in range(N_RENDERS):
        child = explicit_seed(ROOT, 3, case, i).spawn(4)
        f64 = {"dtype": np.float64}
        prnu = make_prnu_map((n,), relative_std=s_p, seed=child[0], **f64)
        drnu = make_dark_current_map((n,), relative_std=s_d, seed=child[1], **f64)
        offset = make_offset_map((n,), std_electrons=s_o, seed=child[2], **f64)
        charge = collect_charge(
            np.full(n, signal), params, child[3], prnu_gain=prnu, dark_current_gain=drnu
        )
        renders.append(add_offset_pattern(add_read_noise(charge, params, child[3]), offset))
    mean = signal + dark
    variance = signal + (s_p * signal) ** 2 + dark + (s_d * dark) ** 2 + s_o**2 + 100.0
    _, var_sig, mu4_sig = mixed_poisson_central_moments(gaussian_gain_raw_moments(s_p, signal))
    _, var_dark, mu4_dark = mixed_poisson_central_moments(lognormal_raw_moments(s_d, dark))
    assert var_sig + var_dark + s_o**2 + 100.0 == pytest.approx(variance, rel=1e-12, abs=0)
    kappa4 = (mu4_sig - 3 * var_sig**2) + (mu4_dark - 3 * var_dark**2)
    z_mean, z_var, se_ratio = z_scores(renders, mean, variance, kappa4=kappa4)
    assert abs(z_mean) < Z_MAX
    assert abs(z_var) < Z_MAX
    low, high = se_ratio_bounds(N_RENDERS)  # 5-sigma equivalent for 9 degrees of freedom
    assert low < se_ratio < high  # cross-check of the formula
    budget = analytic_snr(np.array([signal]), params, include_fixed_pattern=True)
    spatial_and_temporal = float(budget.total_variance_e2[0] - budget.quantisation_variance_e2[0])
    assert spatial_and_temporal == pytest.approx(variance, rel=1e-12, abs=0)


def test_dark_current_gain_negative_or_non_finite_refused() -> None:
    params = make_params()
    seed = 0
    with pytest.raises(InvalidInstrumentParameterError, match="non-negative"):
        collect_charge(np.ones(4), params, seed, dark_current_gain=np.array([1, 1, -0.1, 1.0]))
    with pytest.raises(InvalidInstrumentParameterError, match="finite"):
        collect_charge(np.ones(4), params, seed, prnu_gain=np.array([1, 1, np.nan, 1.0]))
    with pytest.raises(InstrumentShapeError, match="offset_electrons"):
        add_offset_pattern(np.ones((4, 4)), np.ones((5, 4)))
    assert np.array_equal(add_offset_pattern(np.ones(3), None), np.ones(3))


def test_large_poisson_mean_is_fast_and_correct() -> None:
    """AC3: a mean of 1e12 electrons (full wells are at most 1e9) neither overflows nor is slow;
    the result is the full well after clipping, and unclipped statistics at 5e8 match
    sqrt(mean): mean within z < 5 of 5e8, std within 5 SE of sqrt(5e8)."""
    params = make_params(full_well_electrons=1e9)
    seed = S_LARGE
    big = collect_charge(np.full(50_000, 5e8), params, seed)
    n = big.size
    assert abs(big.mean() - (5e8 + 10.0)) / np.sqrt(5e8 / n) < Z_MAX
    assert abs(big.std(ddof=1) - np.sqrt(5e8)) / (np.sqrt(5e8) / np.sqrt(2 * n)) < Z_MAX
    clipped = collect_charge(np.full(10, 1e12), params, seed)
    assert np.all(clipped == 1e9)


def test_poisson_mean_above_limit_refused() -> None:
    with pytest.raises(InvalidSignalError, match="cannot be sampled"):
        collect_charge(np.array([1e19]), make_params(), 0)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0])
def test_collect_charge_refuses_invalid_signal(bad: float) -> None:
    with pytest.raises(InvalidSignalError, match="finite and non-negative"):
        collect_charge(np.array([1.0, bad]), make_params(), 0)


def test_same_seed_same_output_and_a_different_seed_differs() -> None:
    """AC3: identical inputs and seed give identical output; different seeds differ."""
    params = make_params()
    signal = np.linspace(0, 90_000, 5000).reshape(50, 100)
    first = detect(signal, params, 42)
    second = detect(signal, params, 42)
    other = detect(signal, params, 43)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_global_numpy_state_is_not_used() -> None:
    params = make_params()
    signal = np.full(100, 1000.0)
    np.random.seed(0)
    a = detect(signal, params, 7)
    np.random.seed(999)
    b = detect(signal, params, 7)
    assert np.array_equal(a, b)


@pytest.mark.parametrize(
    "bad_seed",
    [np.random.default_rng(1), np.random.RandomState(1), None, 1.5, "7", True, -1, []],
    ids=["Generator", "RandomState", "None", "float", "str", "bool", "negative", "empty"],
)
def test_noise_seed_must_be_a_seed(bad_seed: object) -> None:
    """Item 1: a stateful generator (or None, a float, ...) is refused, naming ``noise_seed``."""
    with pytest.raises(InvalidInstrumentParameterError, match="noise_seed"):
        collect_charge(np.ones(3), make_params(), bad_seed)  # type: ignore[arg-type]
    with pytest.raises(InvalidInstrumentParameterError, match="noise_seed"):
        add_read_noise(np.ones(3), make_params(), bad_seed)  # type: ignore[arg-type]


def test_map_shape_errors_and_parameter_errors() -> None:
    params = make_params()
    seed = 0
    with pytest.raises(InstrumentShapeError, match="prnu_gain"):
        collect_charge(np.ones((4, 4)), params, seed, prnu_gain=np.ones((5, 4)))
    with pytest.raises(InstrumentShapeError, match="dark_current_gain"):
        collect_charge(np.ones(4), params, seed, dark_current_gain=np.ones((2, 4)))
    assert collect_charge(np.ones((4, 3)), params, seed, prnu_gain=np.ones(3)).shape == (4, 3)
    with pytest.raises(InstrumentShapeError, match="shape"):
        make_prnu_map((), relative_std=0.01, seed=seed)
    with pytest.raises(InstrumentShapeError, match="shape"):
        make_prnu_map((3, 0), relative_std=0.01, seed=seed)
    with pytest.raises(InstrumentShapeError, match="sequence of positive integers"):
        make_offset_map(5, std_electrons=1.0, seed=seed)  # type: ignore[arg-type]
    with pytest.raises(InvalidInstrumentParameterError, match="relative_std"):
        make_prnu_map((2,), relative_std=0.5, seed=seed)
    with pytest.raises(InvalidInstrumentParameterError, match="std_electrons"):
        make_offset_map((2,), std_electrons=-1.0, seed=seed)
    with pytest.raises(InvalidInstrumentParameterError, match="relative_std"):
        make_dark_current_map((2,), relative_std=MAX_DRNU_RELATIVE_STD * 1.0001, seed=seed)
    with pytest.raises(InvalidInstrumentParameterError, match="relative_std"):
        make_prnu_map((2,), relative_std=float("nan"), seed=seed)


# ------------------------------------------------------------------ saturation, gain, quantisation


def test_saturation_clips_at_exactly_the_full_well() -> None:
    """AC5 / AC7c: charge never exceeds the full well; a hugely overexposed pixel is exactly
    the full well (no noise margin: the clip is applied to the integer charge)."""
    params = make_params(full_well_electrons=50_000.0)
    charge = collect_charge(np.array([49_000.0, 1e7, 1e7, 5e4]), params, 3)
    assert charge.max() <= 50_000.0
    assert np.all(charge[1:3] == 50_000.0)


def test_dn_saturates_at_largest_code_with_default_gain() -> None:
    """AC5 / AC7c: with the default gain (FW / (2^bits - 1)) a full well is exactly the
    largest DN. Read noise is zero here so the electrons are exactly the full well, 100000 /
    (100000 / 65535) = 65535 up to a rounding error of 1e-11 DN, which rint removes (margin
    0.5 DN)."""
    params = make_params(read_noise_electrons=0.0)
    dn = detect(np.full(10, 1e9), params, 0)
    assert dn.dtype == np.uint16
    assert np.all(dn == 65_535)


@pytest.mark.parametrize(
    ("bits", "dtype", "max_dn"),
    [
        (1, np.uint8, 1),
        (8, np.uint8, 255),
        (9, np.uint16, 511),
        (12, np.uint16, 4095),
        (16, np.uint16, 65_535),
        (17, np.uint32, 131_071),
        (32, np.uint32, 4_294_967_295),
    ],
)
def test_dtype_and_largest_code(bits: int, dtype: type, max_dn: int) -> None:
    params = make_params(bit_depth=bits, read_noise_electrons=0.0)
    dn = electrons_to_dn(np.array([-1e9, 0.0, 1e15]), params, reserve_zero=False)
    assert dn.dtype == dtype
    assert params.max_dn == max_dn
    assert dn.tolist() == [0, 0, max_dn]


def test_dn_clips_below_zero_and_above_largest_code_with_explicit_gain() -> None:
    """AC5 / AC7c: a gain smaller than FW / (2^bits - 1) maps the full well beyond the range:
    codes clip at 2^bits - 1 before the well is full; negative electrons (read noise) clip to 0.
    Inputs are chosen far (>= 1 DN) from the limits so rounding does not matter."""
    params = make_params(bit_depth=8, gain_electrons_per_dn=100.0)
    electrons = np.array([-500.0, -0.4 * 100, 25_400.0, 30_000.0])
    assert electrons_to_dn(electrons, params, reserve_zero=False).tolist() == [0, 0, 254, 255]
    assert electrons_to_dn(electrons, params).tolist() == [1, 1, 254, 255]  # 0 is reserved


def test_rounding_is_half_to_even_and_nearest() -> None:
    """AC5: round to nearest, ties to even. Ties are exact in binary (k + 0.5, gain 1)."""
    params = make_params(bit_depth=8, gain_electrons_per_dn=1.0)
    dn = electrons_to_dn(
        np.array([0.5, 1.5, 2.5, 3.5, 2.4, 2.6, 0.49, 0.51]), params, reserve_zero=False
    )
    assert dn.tolist() == [0, 2, 2, 4, 2, 3, 0, 1]


def test_quantisation_is_unbiased_with_variance_one_twelfth() -> None:
    """AC5/AC6: for electrons uniform over many DN steps, E[DN * g - E] = 0 and the error
    variance is g^2/12. N = 1e6: SE of the mean error g/sqrt(12 N) = 2.9e-4 g, of the variance
    g^2 sqrt(4/(5 N))/12... bounded here with |z| < 5 using the uniform's fourth moment."""
    gain = 2.0
    params = make_params(bit_depth=16, gain_electrons_per_dn=gain)
    e = np.random.default_rng(S_QUANT).uniform(1000.0, 3000.0, 1_000_000)
    err = electrons_to_dn(e, params).astype(np.float64) * gain - e
    n = err.size
    var = gain**2 / 12.0
    mu4 = gain**4 / 80.0  # fourth central moment of U(-g/2, g/2)
    assert abs(err.mean()) / np.sqrt(var / n) < Z_MAX
    assert abs(err.var(ddof=1) - var) / np.sqrt((mu4 - var**2) / n) < Z_MAX


def test_electrons_to_dn_refuses_non_finite() -> None:
    with pytest.raises(InvalidSignalError, match="finite"):
        electrons_to_dn(np.array([1.0, np.nan]), make_params())


def test_read_noise_added_after_saturation() -> None:
    """Order of operations (documented): a saturated pixel with zero dark and large read
    noise has electrons full_well + sigma z, i.e. exceeds the well about half the time; if the
    noise were added before the clip, no value would exceed the well."""
    params = make_params(read_noise_electrons=500.0, dark_current_electrons_per_s=0.0)
    charge = collect_charge(np.full(20_000, 1e8), params, S_READ_AFTER_SAT)
    noisy = add_read_noise(charge, params, S_READ_AFTER_SAT)
    above = float((noisy > 100_000.0).mean())
    assert abs(above - 0.5) < 5 * np.sqrt(0.25 / 20_000)
