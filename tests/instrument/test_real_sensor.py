"""WP-1.6 AC7d: the published design SNR of a real sensor, HYPSO-1, from a sensor document.

Source. J. Grøtte, R. Birkeland, ... T. A. Johansen et al., "Ocean Color Hyperspectral Remote
Sensing With High Resolution and Low Latency - The HYPSO-1 CubeSat Mission", IEEE Trans.
Geoscience and Remote Sensing (2021), doi:10.1109/TGRS.2021.3080175; the instrument parameters
are also tabulated at https://eoportal.org/satellite-missions/hypso (focal length 50 mm,
entrance pupil 17.9 mm, pixel 5.86 um, optics efficiencies 0.8 x 0.8 x 0.8, grating efficiency
0.73 at 500 nm, grating angle 10.37 degrees, QE 0.77 at 500 nm, dark current 0.95 e-/s, read
noise 6.93 e-, 12 bits, theoretical bandpass 3.33 nm, maximum SNR per pixel 181.6).

Provenance of the two numbers that matter most (Grøtte et al. 2021): the **integration time of
51.6 ms** and the radiance **L = 0.042 W m^-2 sr^-1 nm^-1, which gives an SNR of about 133**, are
in Section III-C-2 (the SNR calculation); the **full-well depth of 33,022 e-** is in Section
III-B (the detector). Note that 55.6 ms is the frame period at 18 frames per second, **not** the
exposure: the exposure (51.6 ms) is shorter than the period. (The section numbers and values are
those the scientific reviewers took from the paper; WP-1.6c did not re-read the paper.)

This is the mission's **design-model prediction**, computed from the paper's equations with
nominal component values, not an on-orbit measurement. The paper's second case (L = 0.0725,
SNR about 182) is not used: it is inconsistent with the paper's own equations (175.0).

Assumptions made to express the paper's model in a sensor document:

* wavelength 500 nm, where the efficiencies are given; one band centred there;
* the grating's obliquity factor cos(beta) = cos(10.37 deg) = 0.984 is folded into the
  transmission: tau = 0.8^3 x 0.73 x cos(beta) = 0.3677;
* the band is an order-8 super-Gaussian whose equivalent width is the 3.33 nm bandpass (a flat-top
  band is how a slit-limited spectrometer behaves; a Gaussian of FWHM 3.33 nm, whose equivalent
  width is 3.55 nm, gives 137.4: the band-shape assumption is worth +3%);
* pixel solid angle (p/f)^2 and aperture pi D^2/4 as in the paper's geometric factor.

The paper quantises with full well / 2^bits as the step (8.06 e-/DN), set explicitly below.

Oracle. The expected SNR is also written out by hand from the paper's equations, independent of
``orss.instrument``; the package agrees with it to 1e-6 (measured 8e-11: the order-8 band's
equivalent width on the 0.01 nm grid is 3.3299999995 nm). Tolerance 1% on the published value
133 (rounded to an integer, 0.4% resolution; the model's analytic value is 133.1) and a Monte
Carlo agreement at |z| < 5.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from orss.core import SpectralGrid
from orss.instrument import (
    analytic_snr,
    band_set_from_spec,
    detect,
    detector_parameters_from_spec,
    signal_electrons,
)
from orss.instrument.spec import SensorSpec

H_J_S = 6.62607015e-34
C_M_S = 299_792_458.0

WAVELENGTH_NM = 500.0
BANDPASS_NM = 3.33
ORDER = 8.0
RADIANCE = 0.042  # W m^-2 sr^-1 nm^-1, the paper's stated case
PUBLISHED_SNR = 133.0
FULL_WELL = 33_022.0
BITS = 12
READ = 6.93
DARK_RATE = 0.95
INTEGRATION_S = 0.0516
BETA_RAD = math.radians(10.37)
TRANSMISSION = 0.8**3 * 0.73 * math.cos(BETA_RAD)  # 0.3677
MC_SEED = 160_401


def band_fwhm_nm() -> float:
    """FWHM of an order-8 super-Gaussian of equivalent width 3.33 nm:
    EW = FWHM * Gamma(1 + 1/n) / (ln 2)^(1/n)."""
    return BANDPASS_NM * math.log(2.0) ** (1.0 / ORDER) / math.gamma(1.0 + 1.0 / ORDER)


def hypso_document() -> dict[str, object]:
    return {
        "kind": "sensor",
        "schema_version": 0,
        "bands": {
            "type": "list",
            "items": [
                {
                    "id": "b500",
                    "center_nm": WAVELENGTH_NM,
                    "fwhm_nm": band_fwhm_nm(),
                    "shape": {"type": "super_gaussian", "order": ORDER},
                }
            ],
        },
        "camera": {
            "type": "framing",
            "focal_length_mm": 50,
            "pixel_pitch_um": 5.86,
            "columns": 1,
            "rows": 1,
        },
        "platform": {"altitude_m": 500_000.0},
        "detector": {
            "quantum_efficiency": 0.77,
            "integration_time_s": INTEGRATION_S,
            "full_well_electrons": FULL_WELL,
            "read_noise_electrons": READ,
            "dark_current_electrons_per_s": DARK_RATE,
            "bit_depth": BITS,
            "gain_electrons_per_dn": FULL_WELL / 2**BITS,
            "bias_dn": 0.0,
        },
        "optics": {"aperture_diameter_mm": 17.9, "transmission": TRANSMISSION},
    }


def hand_calculation_snr(radiance: float) -> float:
    """The paper's model by hand: electrons per pixel C = QE * Phi * t, with the photon rate
    Phi = L * tau * A * Omega * W * lambda / (h c), then
    SNR = C / sqrt(C + dark t + read^2 + (FW / (2^bits sqrt(12)))^2)."""
    area = math.pi * 0.0179**2 / 4.0
    omega = (5.86e-6 / 0.050) ** 2
    photons = (
        radiance
        * TRANSMISSION
        * area
        * omega
        * BANDPASS_NM
        * (WAVELENGTH_NM * 1e-9)
        / (H_J_S * C_M_S)
    )
    c = 0.77 * photons * INTEGRATION_S
    quant = FULL_WELL / (2**BITS * math.sqrt(12.0))
    return c / math.sqrt(c + DARK_RATE * INTEGRATION_S + READ**2 + quant**2)


def build() -> tuple[SensorSpec, SpectralGrid]:
    spec = SensorSpec.model_validate(hypso_document())
    return spec, SpectralGrid.regular(480.0, 520.0, 0.01)


def test_transmission_value_includes_the_grating_obliquity() -> None:
    assert pytest.approx(0.3677, abs=5e-5, rel=0) == TRANSMISSION  # 0.512 * 0.73 * 0.98366
    assert math.cos(BETA_RAD) == pytest.approx(0.984, abs=5e-4, rel=0)


def test_hypso1_design_snr_is_133_at_the_stated_radiance() -> None:
    """AC7d: SNR = 133 +- 1% at L = 0.042 from the sensor document; equals the hand calculation."""
    spec, grid = build()
    params = detector_parameters_from_spec(spec)
    bands = band_set_from_spec(spec, grid)
    assert float(bands.equivalent_width_nm[0]) == pytest.approx(BANDPASS_NM, rel=1e-6, abs=0)
    electrons = signal_electrons(np.full(grid.size, RADIANCE), grid, bands, params)
    result = analytic_snr(electrons, params)
    snr = float(result.snr[0])
    assert snr == pytest.approx(PUBLISHED_SNR, rel=0.01, abs=0)
    # The package agrees with the hand calculation to 1e-6 (measured 8e-11).
    assert snr == pytest.approx(hand_calculation_snr(RADIANCE), rel=1e-6, abs=0)
    assert not bool(result.saturated[0])
    assert bool(result.approximations_valid[0])


def test_hypso1_without_the_obliquity_factor_misses_the_published_value() -> None:
    """Negative control: without cos(beta) in the transmission the SNR is 0.8% too high (134.2),
    inside the +-1% window around the rounded published 133 but outside the 0.3% agreement with
    the hand calculation that the main test also requires; this asserts the 0.3% test can see it."""
    document = hypso_document()
    document["optics"] = {"aperture_diameter_mm": 17.9, "transmission": 0.8**3 * 0.73}  # type: ignore[dict-item]
    spec = SensorSpec.model_validate(document)
    grid = SpectralGrid.regular(480.0, 520.0, 0.01)
    params = detector_parameters_from_spec(spec)
    bands = band_set_from_spec(spec, grid)
    electrons = signal_electrons(np.full(grid.size, RADIANCE), grid, bands, params)
    snr = float(analytic_snr(electrons, params).snr[0])
    assert abs(snr / hand_calculation_snr(RADIANCE) - 1.0) > 0.005


def test_hypso1_full_well_snr_is_181_6() -> None:
    """The eoportal page states a maximum SNR per pixel of 181.6 (45.2 dB): the full-well signal
    with shot, read and quantisation noise, 33022 / sqrt(33022 + 6.93^2 + (33022/4096)^2/12)."""
    spec, _ = build()
    params = detector_parameters_from_spec(spec)
    result = analytic_snr(np.array([FULL_WELL]), params)
    expected = FULL_WELL / math.sqrt(FULL_WELL + READ**2 + (FULL_WELL / 2**BITS) ** 2 / 12.0)
    # The saturation margin flags a full well (the design figure is the idealised limit), so the
    # unflagged variance budget is compared through its components.
    assert float(
        result.signal_electrons[0] / np.sqrt(result.temporal_variance_e2[0] - 0.95 * INTEGRATION_S)
    ) == pytest.approx(expected, rel=1e-9, abs=0)
    assert expected == pytest.approx(181.6, abs=0.1, rel=0)


def test_hypso1_monte_carlo_matches_the_analytic_snr() -> None:
    """The simulated pixel-to-pixel SNR at L = 0.042 equals the analytic one: mean and standard
    deviation of 400000 pixels over 10 independent renders, |z| < 5 on the variance (fourth
    cumulant S + D for the Poisson part)."""
    spec, grid = build()
    params = detector_parameters_from_spec(spec)
    bands = band_set_from_spec(spec, grid)
    s = float(signal_electrons(np.full(grid.size, RADIANCE), grid, bands, params)[0])
    result = analytic_snr(np.array([s]), params)
    gain = params.gain_electrons_per_dn
    variance_dn = float(result.total_variance_e2[0]) / gain**2
    renders = []
    for seed in np.random.SeedSequence(MC_SEED).spawn(10):
        dn = detect(np.full(100_000, s), params, seed)
        renders.append(dn.astype(np.float64))
    n, r = renders[0].size, len(renders)
    means = np.array([x.mean() for x in renders])
    variances = np.array([x.var(ddof=1) for x in renders])
    kappa4 = (s + params.dark_electrons) / gain**4
    mu4 = kappa4 + 3 * variance_dn**2
    se_var = math.sqrt((mu4 - variance_dn**2 * (n - 3) / (n - 1)) / n / r)
    assert abs(variances.mean() - variance_dn) / se_var < 5.0
    mean_dn = (s + params.dark_electrons) / gain
    assert abs(means.mean() - mean_dn) / math.sqrt(variance_dn / n / r) < 5.0
    snr_mc = (means.mean() - params.dark_electrons / gain) / math.sqrt(variances.mean())
    assert snr_mc == pytest.approx(float(result.snr[0]), rel=5e-3, abs=0)
