"""WP-1.6 AC3, AC4, AC5: temporal noise, fixed-pattern noise, saturation, quantisation.

Monte Carlo tests compare the mean and the variance of independent renders with the analytic
values. Seeds: ``np.random.SeedSequence(ROOT_SEED).spawn(...)``; the root seeds are recorded
as constants. A z-score bound of 5 is applied to the mean and to the sample variance, whose
standard error includes the fourth moment (variance of the sample variance), not only the
variance of the mean.
"""

from __future__ import annotations

import numpy as np
import pytest
from tests.instrument.builders import make_params

from orss.errors import (
    InstrumentShapeError,
    InvalidInstrumentParameterError,
    InvalidSignalError,
)
from orss.instrument import (
    add_read_noise,
    collect_charge,
    detect,
    electrons_to_dn,
    make_dsnu_map,
    make_prnu_map,
)

ELECTRON_SEED = 160_101  # root SeedSequence entropy, electron-level Monte Carlo
DN_SEED = 160_102
FPN_SEED = 160_103
N_PIXELS = 100_000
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
    seeds = np.random.SeedSequence(ELECTRON_SEED).spawn(N_RENDERS)
    renders = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        charge = collect_charge(np.full(N_PIXELS, signal_e), params, rng)
        renders.append(add_read_noise(charge, params, rng))
    mean = signal_e + 10.0
    variance = signal_e + 10.0 + 100.0
    z_mean, z_var, se_ratio = z_scores(renders, mean, variance, kappa4=signal_e + 10.0)
    assert abs(z_mean) < Z_MAX
    assert abs(z_var) < Z_MAX
    assert 0.4 < se_ratio < 2.5  # the analytic SE agrees with the spread of independent renders


@pytest.mark.parametrize("signal_e", SIGNALS_E[1:])
def test_dn_mean_and_variance_match_analytic(signal_e: float) -> None:
    """AC7a for DN: mean = (S + D) / g; variance = (S + D + sigma_read^2) / g^2 + 1/12.

    16 bit: g = 100000 / 65535 = 1.526 e-/DN, so sigma >= 6.8 DN and the rounding error is
    uniform and uncorrelated with the signal (Sheppard's correction is exact to e^(-2 pi^2
    sigma^2)). The lowest signal (60 e-) sits 5.4 sigma above the DN 0 clip, so clipping is
    negligible (2e-8 of pixels). SE of the variance uses the DN-scale fourth cumulant.
    """
    params = make_params()
    gain = params.gain_e_per_dn
    seeds = np.random.SeedSequence(DN_SEED).spawn(N_RENDERS)
    renders = [
        detect(np.full(N_PIXELS, signal_e), params, np.random.default_rng(s)).astype(np.float64)
        for s in seeds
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
    dn = detect(np.zeros(1000), params, np.random.default_rng(1))
    assert dn.dtype == np.uint16
    assert dn.mean() > 0


def test_fixed_pattern_maps_statistics() -> None:
    """AC4: PRNU is multiplicative with mean 1 and the requested relative std; DSNU additive
    with mean 0 and the requested std. N = 1e6 values: SE of the mean s/1000 and of the std
    s/sqrt(2e6) = 7e-4 s; |z| < 5 on both."""
    root = np.random.SeedSequence(FPN_SEED)
    s_prnu, s_dsnu, n = 0.02, 3.5, 1_000_000
    prnu = make_prnu_map(
        (1000, 1000), relative_std=s_prnu, rng=np.random.default_rng(root.spawn(2)[0])
    )
    dsnu = make_dsnu_map(
        (1000, 1000), std_electrons=s_dsnu, rng=np.random.default_rng(root.spawn(2)[1])
    )
    assert abs(prnu.mean() - 1.0) / (s_prnu / np.sqrt(n)) < Z_MAX
    assert abs(prnu.std(ddof=1) - s_prnu) / (s_prnu / np.sqrt(2 * n)) < Z_MAX
    assert abs(dsnu.mean()) / (s_dsnu / np.sqrt(n)) < Z_MAX
    assert abs(dsnu.std(ddof=1) - s_dsnu) / (s_dsnu / np.sqrt(2 * n)) < Z_MAX
    assert prnu.min() > 0


def test_fixed_pattern_maps_are_reusable_and_reproducible() -> None:
    """AC4: a map depends only on its own generator; drawing frames does not change it."""
    a = make_prnu_map((8, 8, 2), relative_std=0.01, rng=np.random.default_rng(5))
    frames_rng = np.random.default_rng(6)
    detect(np.full((8, 8, 2), 100.0), make_params(), frames_rng, prnu_gain=a)
    b = make_prnu_map((8, 8, 2), relative_std=0.01, rng=np.random.default_rng(5))
    assert np.array_equal(a, b)
    zero = make_prnu_map((4, 4), relative_std=0.0, rng=np.random.default_rng(1))
    assert np.array_equal(zero, np.ones((4, 4)))
    zero_d = make_dsnu_map((4, 4), std_electrons=0.0, rng=np.random.default_rng(1))
    assert np.array_equal(zero_d, np.zeros((4, 4)))


def test_prnu_is_multiplicative_and_dsnu_additive_in_the_frame_statistics() -> None:
    """AC4: with a fixed map, the temporal mean of each pixel is g S + D + d (not S + g or
    S g + D g): average many frames of a 4 x 4 patch with large PRNU/DSNU and compare, with
    |z| < 5 against the per-pixel Poisson standard error."""
    params = make_params(read_noise_electrons=0.0)
    rng_map = np.random.default_rng(np.random.SeedSequence(FPN_SEED + 1))
    prnu = make_prnu_map((16,), relative_std=0.1, rng=rng_map)
    dsnu = make_dsnu_map((16,), std_electrons=4.0, rng=rng_map)
    signal = 400.0
    frames = 4000
    rng = np.random.default_rng(np.random.SeedSequence(FPN_SEED + 2))
    total = np.zeros(16)
    for _ in range(frames):
        total += collect_charge(
            np.full(16, signal), params, rng, prnu_gain=prnu, dsnu_electrons=dsnu
        )
    mean = total / frames
    expected = signal * prnu + np.maximum(10.0 + dsnu, 0.0)
    se = np.sqrt(expected / frames)
    assert np.all(np.abs(mean - expected) / se < Z_MAX)
    # Distinguish from the wrong models: the additive-gain model differs by far more than 5 SE.
    assert np.abs(signal + prnu - 1.0 + 10.0 + dsnu - expected).max() > 20 * se.max()


def test_pixel_to_pixel_variance_with_fixed_pattern() -> None:
    """AC4/AC6: one frame, many pixels with an independent map: variance S + (s S)^2 (+ D, +
    s_dsnu^2, + read); mean S + D. Large map so the tolerance is statistical."""
    params = make_params()
    s_p, s_d, signal, n = 0.02, 6.0, 5_000.0, 400_000
    seeds = np.random.SeedSequence(FPN_SEED + 3).spawn(N_RENDERS)
    renders = []
    for seed in seeds:
        child = seed.spawn(3)
        prnu = make_prnu_map((n,), relative_std=s_p, rng=np.random.default_rng(child[0]))
        dsnu = make_dsnu_map((n,), std_electrons=s_d, rng=np.random.default_rng(child[1]))
        rng = np.random.default_rng(child[2])
        charge = collect_charge(
            np.full(n, signal), params, rng, prnu_gain=prnu, dsnu_electrons=dsnu
        )
        renders.append(add_read_noise(charge, params, rng))
    variance = signal + (s_p * signal) ** 2 + 10.0 + s_d**2 + 100.0
    # kappa4: Poisson part (S + D) plus the fourth cumulant of the Gaussian map terms (0).
    z_mean, z_var, _ = z_scores(renders, signal + 10.0, variance, kappa4=signal + 10.0)
    assert abs(z_mean) < Z_MAX
    assert abs(z_var) < Z_MAX


def test_dsnu_negative_mean_dark_is_floored_at_zero() -> None:
    params = make_params(dark_current_electrons_per_s=0.0)
    charge = collect_charge(
        np.zeros(100), params, np.random.default_rng(0), dsnu_electrons=np.full(100, -50.0)
    )
    assert charge.min() == 0.0
    assert charge.max() == 0.0


def test_large_poisson_mean_is_fast_and_correct() -> None:
    """AC3: a mean of 1e12 electrons (full wells are at most 1e9) neither overflows nor is slow;
    the result is the full well after clipping, and unclipped statistics at 5e8 match
    sqrt(mean): mean within z < 5 of 5e8, std within 5 SE of sqrt(5e8)."""
    params = make_params(full_well_electrons=1e9)
    rng = np.random.default_rng(np.random.SeedSequence(FPN_SEED + 4))
    big = collect_charge(np.full(50_000, 5e8), params, rng)
    n = big.size
    assert abs(big.mean() - (5e8 + 10.0)) / np.sqrt(5e8 / n) < Z_MAX
    assert abs(big.std(ddof=1) - np.sqrt(5e8)) / (np.sqrt(5e8) / np.sqrt(2 * n)) < Z_MAX
    clipped = collect_charge(np.full(10, 1e12), params, rng)
    assert np.all(clipped == 1e9)


def test_poisson_mean_above_limit_refused() -> None:
    with pytest.raises(InvalidSignalError, match="cannot be sampled"):
        collect_charge(np.array([1e19]), make_params(), np.random.default_rng(0))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0])
def test_collect_charge_refuses_invalid_signal(bad: float) -> None:
    with pytest.raises(InvalidSignalError, match="finite and non-negative"):
        collect_charge(np.array([1.0, bad]), make_params(), np.random.default_rng(0))


def test_determinism_same_generator_state_same_output() -> None:
    """AC3: identical inputs and generator state give identical output; different seeds differ."""
    params = make_params()
    signal = np.linspace(0, 90_000, 5000).reshape(50, 100)
    first = detect(signal, params, np.random.default_rng(42))
    second = detect(signal, params, np.random.default_rng(42))
    other = detect(signal, params, np.random.default_rng(43))
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_global_numpy_state_is_not_used() -> None:
    params = make_params()
    signal = np.full(100, 1000.0)
    np.random.seed(0)
    a = detect(signal, params, np.random.default_rng(7))
    np.random.seed(999)
    b = detect(signal, params, np.random.default_rng(7))
    assert np.array_equal(a, b)


def test_rng_must_be_a_generator() -> None:
    with pytest.raises(InvalidInstrumentParameterError, match=r"numpy\.random\.Generator"):
        collect_charge(np.ones(3), make_params(), 5)  # type: ignore[arg-type]
    with pytest.raises(InvalidInstrumentParameterError, match="rng"):
        add_read_noise(np.ones(3), make_params(), np.random.RandomState(1))  # type: ignore[arg-type]


def test_map_shape_errors_and_parameter_errors() -> None:
    params = make_params()
    rng = np.random.default_rng(0)
    with pytest.raises(InstrumentShapeError, match="prnu_gain"):
        collect_charge(np.ones((4, 4)), params, rng, prnu_gain=np.ones((5, 4)))
    with pytest.raises(InstrumentShapeError, match="dsnu_electrons"):
        collect_charge(np.ones(4), params, rng, dsnu_electrons=np.ones((2, 4)))
    assert collect_charge(np.ones((4, 3)), params, rng, prnu_gain=np.ones(3)).shape == (4, 3)
    with pytest.raises(InstrumentShapeError, match="shape"):
        make_prnu_map((), relative_std=0.01, rng=rng)
    with pytest.raises(InstrumentShapeError, match="shape"):
        make_prnu_map((3, 0), relative_std=0.01, rng=rng)
    with pytest.raises(InstrumentShapeError, match="sequence of integers"):
        make_dsnu_map(5, std_electrons=1.0, rng=rng)  # type: ignore[arg-type]
    with pytest.raises(InvalidInstrumentParameterError, match="relative_std"):
        make_prnu_map((2,), relative_std=0.5, rng=rng)
    with pytest.raises(InvalidInstrumentParameterError, match="std_electrons"):
        make_dsnu_map((2,), std_electrons=-1.0, rng=rng)
    with pytest.raises(InvalidInstrumentParameterError, match="relative_std"):
        make_prnu_map((2,), relative_std=float("nan"), rng=rng)


# ------------------------------------------------------------------ saturation, gain, quantisation


def test_saturation_clips_at_exactly_the_full_well() -> None:
    """AC5 / AC7d: charge never exceeds the full well; a hugely overexposed pixel is exactly
    the full well (no noise margin: the clip is applied to the integer charge)."""
    params = make_params(full_well_electrons=50_000.0)
    charge = collect_charge(np.array([49_000.0, 1e7, 1e7, 5e4]), params, np.random.default_rng(3))
    assert charge.max() <= 50_000.0
    assert np.all(charge[1:3] == 50_000.0)


def test_dn_saturates_at_largest_code_with_default_gain() -> None:
    """AC5 / AC7d: with the default gain (FW / (2^bits - 1)) a full well is exactly the
    largest DN. Read noise is zero here so the electrons are exactly the full well, 100000 /
    (100000 / 65535) = 65535 up to a rounding error of 1e-11 DN, which rint removes (margin
    0.5 DN)."""
    params = make_params(read_noise_electrons=0.0)
    dn = detect(np.full(10, 1e9), params, np.random.default_rng(0))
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
    dn = electrons_to_dn(np.array([-1e9, 0.0, 1e15]), params)
    assert dn.dtype == dtype
    assert params.max_dn == max_dn
    assert dn.tolist() == [0, 0, max_dn]


def test_dn_clips_below_zero_and_above_largest_code_with_explicit_gain() -> None:
    """AC5 / AC7d: a gain smaller than FW / (2^bits - 1) maps the full well beyond the range:
    codes clip at 2^bits - 1 before the well is full; negative electrons (read noise) clip to 0.
    Inputs are chosen far (>= 1 DN) from the limits so rounding does not matter."""
    params = make_params(bit_depth=8, gain_electrons_per_dn=100.0)
    dn = electrons_to_dn(np.array([-500.0, -0.4 * 100, 25_400.0, 30_000.0]), params)
    assert dn.tolist() == [0, 0, 254, 255]


def test_rounding_is_half_to_even_and_nearest() -> None:
    """AC5: round to nearest, ties to even. Ties are exact in binary (k + 0.5, gain 1)."""
    params = make_params(bit_depth=8, gain_electrons_per_dn=1.0)
    dn = electrons_to_dn(np.array([0.5, 1.5, 2.5, 3.5, 2.4, 2.6, 0.49, 0.51]), params)
    assert dn.tolist() == [0, 2, 2, 4, 2, 3, 0, 1]


def test_quantisation_is_unbiased_with_variance_one_twelfth() -> None:
    """AC5/AC6: for electrons uniform over many DN steps, E[DN * g - E] = 0 and the error
    variance is g^2/12. N = 1e6: SE of the mean error g/sqrt(12 N) = 2.9e-4 g, of the variance
    g^2 sqrt(4/(5 N))/12... bounded here with |z| < 5 using the uniform's fourth moment."""
    gain = 2.0
    params = make_params(bit_depth=16, gain_electrons_per_dn=gain)
    rng = np.random.default_rng(np.random.SeedSequence(FPN_SEED + 5))
    e = rng.uniform(1000.0, 3000.0, 1_000_000)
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
    rng = np.random.default_rng(11)
    charge = collect_charge(np.full(20_000, 1e8), params, rng)
    noisy = add_read_noise(charge, params, rng)
    above = float((noisy > 100_000.0).mean())
    assert abs(above - 0.5) < 5 * np.sqrt(0.25 / 20_000)
