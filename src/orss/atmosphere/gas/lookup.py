"""Layer optical depth at the representative points of a table.

This is the interface a radiative-transfer solver uses: give it the layer boundaries, add
:attr:`GasOpticalDepth.optical_depth` to its own extinction, and solve once per point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.atmosphere.gas.profiles import AtmosphereProfile, layer_columns
from orss.atmosphere.gas.table import CROSS_SECTION_FLOOR_CM2, GasTable
from orss.errors import InvalidGasArgumentError, OutsideGasTableError

__all__ = ["GasOpticalDepth", "cross_sections", "layer_optical_depth"]

FloatArray = NDArray[np.float64]


def _linear_weights(nodes: FloatArray, value: float) -> tuple[slice, FloatArray]:
    if nodes.size == 1:
        return slice(0, 1), np.ones(1)
    i = int(np.clip(np.searchsorted(nodes, value) - 1, 0, nodes.size - 2))
    f = (value - nodes[i]) / (nodes[i + 1] - nodes[i])
    return slice(i, i + 2), np.array([1.0 - f, f])


def _cubic_weights(nodes: FloatArray, value: float) -> tuple[slice, FloatArray]:
    """Lagrange weights of the four nodes around ``value`` (one-sided at the ends)."""
    i = int(np.clip(np.searchsorted(nodes, value) - 2, 0, nodes.size - 4))
    x = nodes[i : i + 4]
    weights = np.ones(4)
    for j in range(4):
        for k in range(4):
            if k != j:
                weights[j] *= (value - x[k]) / (x[j] - x[k])
    return slice(i, i + 4), weights


def cross_sections(
    table: GasTable,
    gas: str,
    pressure_hpa: ArrayLike,
    temperature_k: ArrayLike,
    water_mole_fraction: ArrayLike = 0.0,
) -> FloatArray:
    """Cross-sections of ``gas`` at each state, cm2 per molecule, shape ``(n_states, n_points)``.

    ``ln sigma`` is interpolated with a four-point cubic in ``ln p`` (exact where sigma is a
    power of ``p``, as in line centres and wings) and in ``T``, bilinearly where a stencil
    holds a floored (absent) value. For H2O, ``sigma`` is then interpolated linearly in the
    water-vapour mole fraction. A pressure below the lowest node
    takes the lowest node's value (there the line shape is Doppler's and no longer depends on
    pressure, and the column above is negligible).

    Raises:
        OutsideGasTableError: pressure above the highest node, temperature outside the nodes,
            or water fraction above the highest node (when more than one is tabulated).
        InvalidGasArgumentError: unknown gas, or non-finite or non-positive states.
    """
    if gas not in table.cross_section_cm2:
        raise InvalidGasArgumentError(
            f"the table holds no {gas!r}; it holds {', '.join(table.cross_section_cm2)}"
        )
    p, t, x = np.broadcast_arrays(
        np.atleast_1d(np.asarray(pressure_hpa, dtype=np.float64)),
        np.atleast_1d(np.asarray(temperature_k, dtype=np.float64)),
        np.atleast_1d(np.asarray(water_mole_fraction, dtype=np.float64)),
    )
    if p.ndim != 1 or not (np.isfinite(p).all() and np.isfinite(t).all() and np.isfinite(x).all()):
        raise InvalidGasArgumentError("states must be finite scalars or 1-D arrays")
    if (p <= 0).any() or (x < 0).any():
        raise InvalidGasArgumentError("pressure must be > 0 and mole fraction >= 0")

    p_nodes, t_nodes = table.pressure_hpa, table.temperature_k
    x_nodes = table.water_mole_fraction if gas == "H2O" else np.zeros(1)
    log_p = np.log(p_nodes)
    logs = table.log_cross_section[gas]
    if gas != "H2O":
        logs = logs[np.newaxis]

    result = np.empty((p.size, table.n_points))
    for m in range(p.size):
        if p[m] > p_nodes[-1] * (1 + 1e-9):
            raise OutsideGasTableError(
                f"pressure {p[m]:.6g} hPa is above the table's {p_nodes[-1]:g}"
            )
        if not t_nodes[0] <= t[m] <= t_nodes[-1]:
            raise OutsideGasTableError(
                f"temperature {t[m]:.6g} K is outside the table's [{t_nodes[0]:g}, {t_nodes[-1]:g}]"
            )
        if x_nodes.size > 1 and x[m] > x_nodes[-1] * (1 + 1e-9):
            raise OutsideGasTableError(
                f"water mole fraction {x[m]:.4g} is above the table's {x_nodes[-1]:g}"
            )
        ln_p = float(np.log(np.clip(p[m], p_nodes[0], p_nodes[-1])))
        i_p, w_p = _cubic_weights(log_p, ln_p)
        i_t, w_t = _cubic_weights(t_nodes, float(t[m]))
        i_x, w_x = _linear_weights(x_nodes, float(min(x[m], x_nodes[-1])))
        block = logs[i_x, i_p, i_t]
        log_sigma = np.einsum("j,k,ijkn->in", w_p, w_t, block)
        # A cubic through the logarithm of an absent (floored) value can overshoot by orders
        # of magnitude; where the stencil holds one, interpolate linearly instead.
        floored = (block <= math.log(CROSS_SECTION_FLOOR_CM2) + 1e-3).any(axis=(1, 2))
        if floored.any():
            j_p, v_p = _linear_weights(log_p, ln_p)
            j_t, v_t = _linear_weights(t_nodes, float(t[m]))
            linear = np.einsum("j,k,ijkn->in", v_p, v_t, logs[i_x, j_p, j_t])
            log_sigma = np.where(floored, linear, log_sigma)
        result[m] = w_x @ np.exp(log_sigma)
    return result


@dataclass(frozen=True)
class GasOpticalDepth:
    """Vertical gas absorption optical depth per layer at each representative point.

    Attributes:
        level_altitude_m: ``n_layers + 1`` boundaries, m above the surface, **top first**.
        optical_depth: ``(n_layers, n_points)``, top layer first, >= 0, dimensionless,
            summed over gases.
        wavelength_nm: ``n_points`` wavelengths (vacuum or air as the table states).
        weight: ``n_points`` weights within a cell.
        point_cell: ``n_points`` cell indices.
    """

    level_altitude_m: FloatArray
    optical_depth: FloatArray
    wavelength_nm: FloatArray
    weight: FloatArray
    point_cell: NDArray[np.int64]

    def below(self, altitude_m: float) -> FloatArray:
        """Vertical optical depth between the surface and a level, shape ``(n_points,)``.

        Raises:
            InvalidGasArgumentError: ``altitude_m`` is not one of the levels and is below the
                top (a layer cannot be split after the fact; request the level).
        """
        levels = self.level_altitude_m
        if altitude_m >= levels[0]:
            return np.asarray(self.optical_depth.sum(axis=0))
        match = np.flatnonzero(np.abs(levels - altitude_m) <= 1e-3)
        if match.size == 0:
            raise InvalidGasArgumentError(f"{altitude_m!r} m is not one of the layer boundaries")
        return np.asarray(self.optical_depth[match[0] :].sum(axis=0))


def layer_optical_depth(
    table: GasTable, profile: AtmosphereProfile, level_altitude_m: ArrayLike | None = None
) -> GasOpticalDepth:
    """Gas optical depth of the layers between the requested levels.

    Each layer is the sum of the profile's own (thinner) layers inside it; every thin layer uses
    the cross-section at its Curtis-Godson pressure and temperature. So the solver may use a few
    thick layers without losing the vertical structure of the absorption column.

    Args:
        table: the absorption table.
        profile: the atmosphere. Its gases that the table does not hold are ignored.
        level_altitude_m: layer boundaries, m above the surface, in any order; they must
            include 0 (the surface). Every requested layer is returned; the part of a layer
            above the profile's top holds no gas. ``None`` uses the profile's own levels.

    Returns:
        Layers ordered from the top down.

    Raises:
        InvalidGasArgumentError: fewer than two distinct levels, or no level at 0.
        OutsideGasTableError: a layer state outside the table's grid.
    """
    if level_altitude_m is None:
        wanted = np.array(profile.altitude_m)
    else:
        wanted = np.array(level_altitude_m, dtype=np.float64)
        if wanted.ndim != 1 or not np.isfinite(wanted).all() or (wanted < 0).any():
            raise InvalidGasArgumentError("level_altitude_m must be 1-D, finite and >= 0")
        wanted = np.unique(wanted)
    if wanted.size < 2 or wanted[0] != 0.0:
        raise InvalidGasArgumentError("level_altitude_m needs the surface (0) and a higher level")
    fine = profile.with_levels(wanted)
    columns = layer_columns(fine)

    thin = np.zeros((fine.altitude_m.size - 1, table.n_points))
    water = columns.mole_fraction.get("H2O", np.zeros(thin.shape[0]))
    for gas, amount in columns.gas_per_cm2.items():
        if gas not in table.cross_section_cm2:
            continue
        # A layer without the gas contributes nothing and may lie outside the table.
        use = amount > 0
        if not use.any():
            continue
        sigma = cross_sections(
            table,
            gas,
            columns.pressure_hpa[gas][use],
            columns.temperature_k[gas][use],
            water[use] if gas == "H2O" else 0.0,
        )
        thin[use] += amount[use, np.newaxis] * sigma

    # Which requested layer each thin layer belongs to (levels were inserted exactly, up to
    # the 1 mm merging of with_levels).
    middle = 0.5 * (fine.altitude_m[:-1] + fine.altitude_m[1:])
    owner = np.searchsorted(wanted, middle) - 1
    inside = (owner >= 0) & (owner < wanted.size - 1)
    total = np.zeros((wanted.size - 1, table.n_points))
    np.add.at(total, owner[inside], thin[inside])
    return GasOpticalDepth(
        level_altitude_m=wanted[::-1].copy(),
        optical_depth=total[::-1].copy(),
        wavelength_nm=table.wavelength_nm,
        weight=table.weight,
        point_cell=table.point_cell,
    )
