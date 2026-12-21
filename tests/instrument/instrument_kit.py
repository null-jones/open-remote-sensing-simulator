"""Shared helpers for the instrument model tests (imported via ``conftest.py``)."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
from scipy.stats import chi2, norm

from orss.instrument import DetectorParameters
from orss.instrument.spec import SensorSpec

# Independent copies of the exact SI constants (2019 redefinition), so that the tests do not
# lean on the implementation's SciPy constants.
H_J_S = 6.62607015e-34
C_M_S = 299_792_458.0

FRAMING_CAMERA = {
    "type": "framing",
    "focal_length_mm": 500,
    "pixel_pitch_um": 10,
    "columns": 64,
    "rows": 48,
}
GSD_CAMERA = {"type": "gsd", "gsd_m": 10, "swath_m": 640}


def explicit_seed(
    root: np.random.SeedSequence, test_id: int, param_index: int, i: int
) -> np.random.SeedSequence:
    """The seed of render ``i`` of case ``param_index`` of test ``test_id``, built by an explicit
    key (``SeedSequence(root.entropy, spawn_key=(test_id, param_index, i))``), so a failing case
    reproduces under ``-k`` and in any test order. ``SeedSequence.spawn`` on a module-level
    object would hand out different children depending on how many cases ran before."""
    return np.random.SeedSequence(root.entropy, spawn_key=(test_id, param_index, i))


def se_ratio_bounds(n_renders: int = 10, sigmas: float = 5.0) -> tuple[float, float]:
    """Bounds on ``se_ratio`` = (analytic SE of the variance) / (empirical SE from the spread of
    ``n_renders`` per-render variances), equivalent to ``sigmas`` standard deviations.

    Derivation: the per-render variances are (nearly) normal with the analytic SE ``sigma_v``,
    so the sample variance ``s^2`` of ``n_renders`` of them obeys ``(n-1) s^2 / sigma_v^2 ~
    chi2(n - 1)`` and ``se_ratio = sigma_v / s``. A two-sided ``sigmas``-sigma event has
    probability ``p = 2 * norm.sf(sigmas)`` (5.7e-7 at 5), so ``s / sigma_v`` lies within
    ``[sqrt(q_lo / (n-1)), sqrt(q_hi / (n-1))]`` with ``q_lo`` and ``q_hi`` the chi2 quantiles
    at ``p / 2`` and ``1 - p / 2``; ``se_ratio`` is the reciprocal. For 10 renders (9 degrees of
    freedom) and 5 sigma: 0.434 to 7.23.
    """
    dof = n_renders - 1
    p = 2.0 * float(norm.sf(sigmas))
    low = float(np.sqrt(chi2.ppf(p / 2.0, dof) / dof))
    high = float(np.sqrt(chi2.isf(p / 2.0, dof) / dof))
    return 1.0 / high, 1.0 / low


def sensor_doc(
    *,
    camera: str = "framing",
    centres_nm: tuple[float, ...] = (600.0,),
    fwhm_nm: float = 20.0,
    aperture_diameter_mm: float | None = 100.0,
    altitude_m: float = 800_000.0,
    **detector: Any,
) -> dict[str, Any]:
    """A sensor document as a dict; keyword arguments override detector fields."""
    doc: dict[str, Any] = {
        "kind": "sensor",
        "schema_version": 0,
        "bands": {
            "type": "list",
            "items": [
                {"id": f"b{i:02d}", "center_nm": c, "fwhm_nm": fwhm_nm}
                for i, c in enumerate(centres_nm)
            ],
        },
        "camera": copy.deepcopy(FRAMING_CAMERA if camera == "framing" else GSD_CAMERA),
        "platform": {"altitude_m": altitude_m},
        "detector": {
            "quantum_efficiency": 0.8,
            "integration_time_s": 2e-3,
            "full_well_electrons": 100_000,
            "read_noise_electrons": 10,
            "dark_current_electrons_per_s": 5_000,
            "bit_depth": 16,
            **detector,
        },
        "optics": {"transmission": 0.9},
    }
    if aperture_diameter_mm is not None:
        doc["optics"]["aperture_diameter_mm"] = aperture_diameter_mm
    return doc


def sensor_spec(**kwargs: Any) -> SensorSpec:
    return SensorSpec.model_validate(sensor_doc(**kwargs))


def make_params(**changes: Any) -> DetectorParameters:
    """A plain detector: 100 ke- well, 10 e- read, 10 e- dark, 16 bit, gain 1.5259 e-/DN, and a
    bias of 0 DN (pass ``bias_dn=None`` for the rule-based default bias)."""
    base: dict[str, Any] = {
        "quantum_efficiency": 0.8,
        "integration_time_s": 2e-3,
        "optics_transmission": 0.9,
        "aperture_area_m2": 7.853981633974483e-3,
        "pixel_solid_angle_sr": 4e-10,
        "full_well_electrons": 100_000.0,
        "read_noise_electrons": 10.0,
        "dark_current_electrons_per_s": 5_000.0,
        "bit_depth": 16,
        "bias_dn": 0.0,
    }
    base.update(changes)
    return DetectorParameters(**base)
