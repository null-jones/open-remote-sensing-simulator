"""Synthetic spectral lines and tables built from them: the tests' own line-by-line model,
independent of the library's interpolation and averaging."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import constants
from scipy.special import voigt_profile

from orss.atmosphere.gas import GasTable

C2_CM_K = constants.h * constants.c / constants.k * 100.0
P_NODES = np.geomspace(0.01, 1100.0, 30)
T_NODES = np.arange(150.0, 351.0, 20.0)
X_NODES = np.array([0.0, 0.02, 0.04, 0.06])


@dataclass(frozen=True)
class Line:
    centre_cm: float
    strength: float  # cm per molecule at 296 K
    gamma_air: float  # cm-1 at 1013.25 hPa, 296 K
    gamma_self: float
    exponent: float  # temperature exponent of the width
    lower_energy_cm: float
    shift: float  # cm-1 at 1013.25 hPa
    mass_u: float


def cross_section(wavenumber_cm, pressure_hpa, temperature_k, lines, water=0.0):
    """Voigt cross-section, cm2 per molecule, of independent lines at one state."""
    wavenumber = np.asarray(wavenumber_cm, dtype=float)
    total = np.zeros_like(wavenumber)
    t = temperature_k
    for line in lines:
        strength = (
            line.strength
            * (296.0 / t)
            * np.exp(-C2_CM_K * line.lower_energy_cm * (1.0 / t - 1.0 / 296.0))
        )
        doppler = (
            line.centre_cm
            / constants.c
            * np.sqrt(constants.k * t / (line.mass_u * constants.atomic_mass))
        )
        lorentz = (
            (296.0 / t) ** line.exponent
            * pressure_hpa
            / 1013.25
            * (line.gamma_air * (1 - water) + line.gamma_self * water)
        )
        offset = wavenumber - line.centre_cm - line.shift * pressure_hpa / 1013.25
        total += strength * voigt_profile(offset, doppler, lorentz)
    return total


def build_table(edges_nm, points_cm, weights, lines_by_gas, **overrides):
    """A table holding the lines' cross-sections at the given wavenumber points.

    ``points_cm`` and ``weights`` are lists, one array per cell, cells in increasing
    wavelength.
    """
    cell = np.concatenate([np.full(len(p), c) for c, p in enumerate(points_cm)])
    nu = np.concatenate([np.asarray(p, dtype=float) for p in points_cm])
    weight = np.concatenate([np.asarray(w, dtype=float) for w in weights])
    cross = {}
    for gas, lines in lines_by_gas.items():
        waters = X_NODES if gas == "H2O" else [0.0]
        block = np.array(
            [
                [[cross_section(nu, p, t, lines, x) for t in T_NODES] for p in P_NODES]
                for x in waters
            ]
        )
        cross[gas] = block if gas == "H2O" else block[0]
    fields = {
        "cell_edges_nm": edges_nm,
        "point_cell": cell,
        "wavelength_nm": 1e7 / nu,
        "weight": weight,
        "pressure_hpa": P_NODES,
        "temperature_k": T_NODES,
        "water_mole_fraction": X_NODES,
        "cross_section_cm2": cross,
        "wavelength_medium": "vacuum",
        "provenance": "synthetic Voigt lines (test)",
        "source_terms": "none; invented",
        "absent": ("H2O continuum",),
    }
    fields.update(overrides)
    return GasTable(**fields)


def uniform_points(low_nm, high_nm, step_cm):
    """Midpoint wavenumbers covering a wavelength cell, and equal weights."""
    nu_low, nu_high = 1e7 / high_nm, 1e7 / low_nm
    n = int(np.ceil((nu_high - nu_low) / step_cm))
    nu = nu_low + (np.arange(n) + 0.5) * (nu_high - nu_low) / n
    return nu, np.full(n, 1.0 / n)
