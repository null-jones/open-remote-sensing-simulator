"""Scientific review of WP-8.1b, finding M4: Mobley et al.'s problems 2 and 6 with the particle
phase function that they use, Petzold's average particle.

Both tables are from C. D. Mobley et al., "Comparison of numerical models for computing
underwater light fields", Appl. Opt. 32, 7484 (1993), read on the publisher's page
https://opg.optica.org/ao/abstract.cfm?uri=ao-32-36-7484 on 2026-12-23: Table 2 (the particle
phase function, sr^-1) and Table 5 (the mean of the codes and the spread between them). The
sun's angle of 60 degrees and n = 1.34 are those of the problems as tabulated in the AOMC
documentation (see test_water_solver). The product keeps Fournier and Forand's function as its
particle; this table is for the comparison alone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pytest
from tests.render.test_water_solver import fields

#: Table 2: scattering angle (degrees) and phase function (sr^-1)
_ANGLE_DEG = (
    0.1, 0.12589, 0.15849, 0.19953, 0.25119, 0.31623, 0.39811, 0.50119, 0.63096, 0.79433, 1.0,
    1.2589, 1.5849, 1.9953, 2.5119, 3.1623, 3.9811, 5.0119, 6.3096, 7.9433, 10, 15, 20, 25, 30,
    35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 135,
    140, 145, 150, 155, 160, 165, 170, 175, 180,
)  # fmt: skip
_PER_SR = (
    1766.61, 1295.64, 950.172, 699.092, 513.687, 376.373, 276.318, 218.839, 144.369, 102.241,
    71.6082, 49.5803, 33.9511, 22.8129, 15.1622, 10.0154, 6.57957, 4.2953, 2.8069, 1.81927,
    1.15257, 0.489344, 0.244424, 0.147151, 0.0860848, 0.0593075, 0.0420985, 0.0306722, 0.0227533,
    0.0169904, 0.0131254, 0.0104625, 0.00848826, 0.00697601, 0.00584232, 0.00495306, 0.00429232,
    0.00378161, 0.00340405, 0.00311591, 0.00291222, 0.00279696, 0.00268568, 0.00257142,
    0.00247603, 0.00237667, 0.00232898, 0.00231308, 0.00236475, 0.00250584, 0.00266183,
    0.00283472, 0.00303046, 0.00309206, 0.00315366,
)  # fmt: skip
_LOG_ANGLE = np.log(np.radians(_ANGLE_DEG))
_LOG_P = np.log(4 * math.pi * np.array(_PER_SR))


def _as_read(angle_rad: np.ndarray) -> np.ndarray:
    """Linear in the logarithms between the table's angles, and the power law of its first two
    below them (Mobley's rule)."""
    at = np.log(np.maximum(angle_rad, 1e-9))
    slope = (_LOG_P[1] - _LOG_P[0]) / (_LOG_ANGLE[1] - _LOG_ANGLE[0])
    below = _LOG_P[0] + slope * (at - _LOG_ANGLE[0])
    return np.exp(np.where(at < _LOG_ANGLE[0], below, np.interp(at, _LOG_ANGLE, _LOG_P)))


def _integral() -> float:
    """``1/2 int p sin`` of the table as read, on ``angle = pi s^4``."""
    x, w = np.polynomial.legendre.leggauss(1500)
    s, w = (x + 1) / 2, w / 2
    angle = math.pi * s**4
    return float(np.sum(0.5 * w * 4 * math.pi * s**3 * np.sin(angle) * _as_read(angle)))


@dataclass(frozen=True)
class Petzold:
    norm: float

    def at_angle(self, angle_rad):
        return _as_read(np.asarray(angle_rad, np.float64)) / self.norm

    def __call__(self, cos_angle):
        return self.at_angle(np.arccos(np.clip(cos_angle, -1.0, 1.0)))


#: Table 5: ``{albedo: {optical depth: ((Ed, spread), (Eou, spread), (Lu, spread))}}``
PROBLEM_2 = {
    0.9: {
        1: ((0.413, 0.001), (0.0931, 0.021), (0.00699, 0.063)),
        5: ((0.187, 0.005), (0.0463, 0.017), (0.00326, 0.055)),
        10: ((0.0685, 0.01), (0.0165, 0.014), (0.00121, 0.109)),
    },
    0.2: {
        1: ((0.162, 0.0), (9.66e-4, 0.023), (5.47e-5, 0.06)),
        5: ((2.27e-3, 0.002), (1.37e-5, 0.063), (6.24e-7, 0.355)),
        10: ((1.3e-5, 0.047), (7.28e-8, 0.187), (4.02e-9, 0.248)),
    },
}
#: albedo 0.2 over a Lambertian bottom of reflectance 0.5 at optical depth 5
PROBLEM_6 = {
    1: ((0.162, 0.0), (9.81e-4, 0.01), (6.84e-5, 0.02)),
    5: ((2.28e-3, 0.003), (2.28e-3, 0.002), (3.6e-4, 0.01)),
}


def _compare(got: tuple[float, ...], row: tuple[tuple[float, float], ...], at: object) -> None:
    """Within twice the published spread, at least 1 % (ADR-0009, section 9), and 0.5 % for the
    three printed digits."""
    for value, (published, spread) in zip(got, row, strict=True):
        tolerance = max(2 * spread, 0.01) + 0.005
        assert value == pytest.approx(published, rel=tolerance, abs=0), at


@pytest.mark.parametrize("albedo", [0.9, 0.2])
def test_review81b_m4_mobley_problem_2_published_means(albedo: float) -> None:
    phase = Petzold(_integral())
    assert phase.norm == pytest.approx(1.0, rel=0.02, abs=0)  # the table is a phase function
    for tau, row in PROBLEM_2[albedo].items():
        _compare(fields(1.0, albedo / (1 - albedo), phase, tau, 30.0), row, (albedo, tau))


def test_review81b_m4_mobley_problem_6_published_means() -> None:
    phase = Petzold(_integral())
    for tau, row in PROBLEM_6.items():
        _compare(fields(1.0, 0.25, phase, tau, 5.0, 0.5), row, tau)
