"""Label alignment: do the abundances describe the same pixels as the radiance?

On flat, shadow-free ground ``K = g * sum over materials of abundance x reflectance`` in every
pixel, with ``g = cos(solar zenith) / pi`` for the sun and 1 for an isotropic sky.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from validation.l1.cases import Case
from validation.l1.geometry import FloatArray, View
from validation.l1.oracles import reflectance, sun_direction

#: Shifts are searched in steps of 1 / OVERSAMPLE pixel up to REACH pixels, then refined.
OVERSAMPLE = 4
REACH = 2


def mixture(case: Case, abundance: Mapping[str, FloatArray]) -> FloatArray:
    """``K_dir`` that the abundances imply, sr^-1, ``(rows, columns, bands)``."""
    gain = sun_direction(case.scene)[2] / math.pi
    first = next(iter(abundance.values()))
    total = np.zeros((*first.shape, len(case.wavelength_nm)))
    for material, fraction in abundance.items():
        total += fraction[..., None] * reflectance(case.scene, material, case.wavelength_nm)
    return np.asarray(gain * total, dtype=np.float64)


@dataclass(frozen=True)
class Shift:
    """How far a layer's content is displaced from where it should be, in pixels.

    Positive ``rows`` is down, positive ``columns`` right. ``rms`` is the residual left at the
    best shift, in the units of the layer.
    """

    rows: float
    columns: float
    rms: float

    def aligned(self, tolerance_px: float = 0.1) -> bool:
        """Whether both displacements are within a tolerance."""
        return max(abs(self.rows), abs(self.columns)) <= tolerance_px


def displaced(view: View, rows: float, columns: float) -> View:
    """A nadir view in which flat ground appears displaced by ``(rows, columns)`` pixels."""
    right, up, _ = view.axes
    target = np.asarray(view.target_m) + view.nadir_gsd_m * (rows * up - columns * right)
    return replace(view, target_m=(float(target[0]), float(target[1]), float(target[2])))


class ShiftFinder:
    """Measures the displacement of radiance or abundance layers of a flat, nadir case."""

    def __init__(self, case: Case) -> None:
        view = case.view
        if view.view_zenith_deg != 0:
            raise ValueError("needs a nadir view")
        fine = replace(
            view,
            rows=(view.rows + 2 * REACH) * OVERSAMPLE,
            columns=(view.columns + 2 * REACH) * OVERSAMPLE,
            nadir_gsd_m=view.nadir_gsd_m / OVERSAMPLE,
        )
        self._case = case
        self._fine = replace(case, view=fine, sky=()).oracle().abundance

    def _expected(self, layer: FloatArray, rows: int, columns: int) -> FloatArray:
        """Exact layer for a displacement in units of 1 / OVERSAMPLE pixel."""
        view, n = self._case.view, OVERSAMPLE
        r, c = REACH * n - rows, REACH * n - columns
        part = layer[r : r + view.rows * n, c : c + view.columns * n]
        blocks = part.reshape(view.rows, n, view.columns, n, *layer.shape[2:])
        return np.asarray(blocks.mean(axis=(1, 3)), dtype=np.float64)

    def _find(self, observed: FloatArray, fine: FloatArray) -> Shift:
        span = REACH * OVERSAMPLE
        axis = np.arange(-span, span + 1)
        error = np.array(
            [
                [np.mean((observed - self._expected(fine, int(r), int(c))) ** 2) for c in axis]
                for r in axis
            ]
        )
        i, j = np.unravel_index(int(np.argmin(error)), error.shape)

        def refine(values: FloatArray, k: int) -> float:
            if k in (0, len(axis) - 1):
                return float(axis[k])
            low, mid, high = values[k - 1 : k + 2]
            bend = low - 2 * mid + high
            return float(axis[k] + (0.5 * (low - high) / bend if bend > 0 else 0.0))

        return Shift(
            refine(error[:, j], int(i)) / OVERSAMPLE,
            refine(error[i], int(j)) / OVERSAMPLE,
            math.sqrt(float(error[i, j])),
        )

    def of_radiance(self, k_dir_per_sr: FloatArray) -> Shift:
        """Displacement of a ``K_dir`` image."""
        return self._find(k_dir_per_sr, mixture(self._case, self._fine))

    def of_abundance(self, abundance: Mapping[str, FloatArray]) -> Shift:
        """Displacement of abundance maps, one ``(rows, columns)`` map per material."""
        names = sorted(abundance)
        return self._find(
            np.stack([abundance[name] for name in names], axis=-1),
            np.stack([self._fine[name] for name in names], axis=-1),
        )


def mixture_residual(
    case: Case, k_dir_per_sr: FloatArray, abundance: Mapping[str, FloatArray]
) -> FloatArray:
    """Radiance minus the mixture its own labels imply, sr^-1.

    Zero up to rounding if radiance and labels come from the same paths; otherwise compare it
    with a standard error. This needs no knowledge of where the panels are, so it also works
    on a real product, but unlike :class:`ShiftFinder` it cannot say which layer moved, and it
    is blind to a shift common to both.
    """
    return np.asarray(k_dir_per_sr - mixture(case, abundance), dtype=np.float64)
