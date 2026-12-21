"""WP-1.6 AC7b: photon-transfer curve recovers the configured gain and read noise.

Method (Janesick 2007, *Photon Transfer*, SPIE Press): flat fields at 20 signal levels, two
frames each with the same fixed pattern (PRNU 1.5 %, DSNU 4 e-). Mean from the average of the
two frames; temporal variance from var(f1 - f2) / 2, which cancels the fixed pattern. Model in
DN: var = mean / g + (sigma_read^2 / g^2 + 1/12). Weighted least squares (weights from a first
unweighted fit); tolerances are 5 standard errors from the fit covariance, with the per-point
relative error of a variance estimated from N pixels, sqrt(2 / N).
"""

from __future__ import annotations

import numpy as np
from tests.instrument.builders import make_params

from orss.instrument import detect, make_dark_current_map, make_offset_map, make_prnu_map

BIAS_DN = 100.0
SEED = 160_201
SIDE = 128
N = SIDE * SIDE
GAIN = 3.0
READ = 12.0


def fit_ptc(means: np.ndarray, variances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    design = np.column_stack([means, np.ones_like(means)])
    coef = np.linalg.lstsq(design, variances, rcond=None)[0]
    fitted = design @ coef
    weights = 1.0 / (fitted * np.sqrt(2.0 / (N - 1))) ** 2
    cov = np.linalg.inv(design.T @ (design * weights[:, None]))
    coef = cov @ (design.T @ (weights * variances))
    return coef, cov


def flat_field_pairs(single_frames: bool = False) -> tuple[np.ndarray, np.ndarray]:
    params = make_params(
        gain_electrons_per_dn=GAIN,
        read_noise_electrons=READ,
        full_well_electrons=120_000.0,
        dark_current_electrons_per_s=10_000.0,  # D = 20 e-
        bias_dn=BIAS_DN,
    )
    root = np.random.SeedSequence(SEED)
    maps_seed, frames_seed = root.spawn(2)
    m1, m2, m3 = maps_seed.spawn(3)
    prnu = make_prnu_map((SIDE, SIDE), relative_std=0.015, rng=np.random.default_rng(m1))
    offset = make_offset_map((SIDE, SIDE), std_electrons=4.0, rng=np.random.default_rng(m2))
    drnu = make_dark_current_map((SIDE, SIDE), relative_std=0.5, rng=np.random.default_rng(m3))
    levels = np.geomspace(60.0, 90_000.0, 20)
    means, variances = [], []
    for level, seed in zip(levels, frames_seed.spawn(20), strict=True):
        rng = np.random.default_rng(seed)
        signal = np.full((SIDE, SIDE), level)
        maps = {"prnu_gain": prnu, "dark_current_gain": drnu, "offset_electrons": offset}
        f1 = detect(signal, params, rng, **maps).astype(np.float64)
        f2 = detect(signal, params, rng, **maps).astype(np.float64)
        # The mean above the bias level: the PTC's linear relation is in signal DN.
        means.append(0.5 * (f1.mean() + f2.mean()) - BIAS_DN)
        variances.append(f1.var(ddof=1) if single_frames else np.var(f1 - f2, ddof=1) / 2.0)
    return np.array(means), np.array(variances)


def test_photon_transfer_recovers_gain_and_read_noise() -> None:
    means, variances = flat_field_pairs()
    coef, cov = fit_ptc(means, variances)
    slope, intercept = coef
    se_slope, se_intercept = np.sqrt(np.diag(cov))
    # Derived tolerances are meaningful only if the fit is tight.
    assert se_slope / slope < 0.01
    assert abs(slope - 1.0 / GAIN) < 5 * se_slope
    gain_est = 1.0 / slope
    assert abs(gain_est - GAIN) < 5 * se_slope * gain_est**2
    read_var_dn = READ**2 / GAIN**2 + 1.0 / 12.0
    assert abs(intercept - read_var_dn) < 5 * se_intercept
    read_est = GAIN * np.sqrt(intercept - 1.0 / 12.0)
    # delta method: d sigma_read = g * d(intercept) / (2 sqrt(intercept - 1/12))
    se_read = GAIN * se_intercept / (2 * np.sqrt(intercept - 1.0 / 12.0))
    assert abs(read_est - READ) < 5 * se_read + 5 * (se_slope * gain_est**2) * READ / GAIN
    assert se_read / READ < 0.05


def test_single_frame_variance_is_biased_by_fixed_pattern() -> None:
    """The standard method needs frame differences: single-frame variances include PRNU^2 mean^2
    and the fit's gain is off by far more than its statistical error (negative control)."""
    means, variances = flat_field_pairs(single_frames=True)
    coef, cov = fit_ptc(means, variances)
    assert abs(coef[0] - 1.0 / GAIN) > 20 * np.sqrt(cov[0, 0])
