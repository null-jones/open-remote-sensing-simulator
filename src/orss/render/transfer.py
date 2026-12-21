"""The renderer's output contract: one block of per-pixel scene transfer (ADR-0001).

A renderer turns a scene into :class:`TransferBlock` tiles; :mod:`orss.render.assembly` turns
them into at-sensor radiance. Nothing about the atmosphere or the sensor is in a block.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.core import SpectralGrid
from orss.errors import InvalidTransferError, SpectralError

__all__ = ["TransferBlock"]

FloatArray = NDArray[np.float64]


def _array(name: str, value: ArrayLike, ndim: int, axes: str) -> FloatArray:
    """A private read-only float64 copy of ``value``; NaN allowed, inf and negative refused."""
    if isinstance(value, np.ma.MaskedArray):
        raise InvalidTransferError(f"{name} is a masked array; use NaN for missing values")
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise InvalidTransferError(f"{name} must be an array of real numbers: {exc}") from exc
    if raw.dtype.kind not in "fiu":
        raise InvalidTransferError(f"{name} must be an array of real numbers, got {raw.dtype}")
    if raw.ndim != ndim or 0 in raw.shape:
        raise InvalidTransferError(
            f"{name} must be a non-empty array with axes {axes}, got {raw.shape}"
        )
    array = np.array(raw, dtype=np.float64)
    if np.isinf(array).any() or (array < 0.0).any():
        raise InvalidTransferError(f"{name} must be >= 0 and finite, or NaN for a missing value")
    array.flags.writeable = False
    return array


def _offset(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < 0:
        raise InvalidTransferError(f"{name} must be an integer >= 0, got {value!r}")
    return int(value)


@dataclass(frozen=True, eq=False, kw_only=True)
class TransferBlock:
    """Scene transfer of a rectangular block of pixels.

    With ``L_surf`` the radiance leaving the surface towards the sensor, under a sun of
    irradiance ``E_dir`` (on a plane normal to the beam) and a sky of radiance
    ``sum_j E_sky_j basis_j``::

        L_surf(x, lambda) = E_dir K_dir(x, lambda) + sum_j E_sky_j K_sky_j(x, lambda)

    Attributes:
        wavelength_nm: transfer grid, nm, shape ``(n,)``, strictly increasing.
        k_dir: shape ``(rows, cols, n)``, sr^-1: radiance per unit irradiance on a plane normal
            to the beam (``rho cos(theta_sun) / pi`` for a flat Lambertian surface).
        k_sky: shape ``(basis, rows, cols, n)``, dimensionless: radiance per unit *radiance*
            of sky basis ``j`` (``rho`` for a flat, open Lambertian surface under the
            isotropic basis). Basis 0 is always the isotropic one.
        row_offset: image row of the block's first row.
        col_offset: image column of the block's first column.

    **For renderers.** The last transfer node must lie at or beyond the end of the tables'
    grid, and the first at or before its start: assembly never extrapolates and refuses a grid
    that stops short. A pixel whose rays miss the scene is NaN, not 0 (0 is a black surface
    and would enter the environment mean).

    Arrays are copied to read-only float64. NaN marks a missing value; infinities and negative
    values are refused.

    Raises:
        InvalidTransferError: a wrong shape, type, offset, grid or value.
    """

    wavelength_nm: FloatArray
    k_dir: FloatArray
    k_sky: FloatArray
    row_offset: int = 0
    col_offset: int = 0

    def __post_init__(self) -> None:
        try:
            grid = SpectralGrid(self.wavelength_nm)
        except SpectralError as exc:
            raise InvalidTransferError(f"wavelength_nm: {exc}") from exc
        k_dir = _array("k_dir", self.k_dir, 3, "(rows, cols, n)")
        k_sky = _array("k_sky", self.k_sky, 4, "(basis, rows, cols, n)")
        if k_dir.shape[2] != grid.size:
            raise InvalidTransferError(
                f"k_dir has {k_dir.shape[2]} wavelengths, wavelength_nm has {grid.size}"
            )
        if k_sky.shape[1:] != k_dir.shape:
            raise InvalidTransferError(
                f"k_sky must have shape (basis, {', '.join(map(str, k_dir.shape))}), "
                f"got {k_sky.shape}"
            )
        object.__setattr__(self, "wavelength_nm", grid.wavelength_nm)
        object.__setattr__(self, "k_dir", k_dir)
        object.__setattr__(self, "k_sky", k_sky)
        object.__setattr__(self, "row_offset", _offset("row_offset", self.row_offset))
        object.__setattr__(self, "col_offset", _offset("col_offset", self.col_offset))

    @property
    def shape(self) -> tuple[int, int]:
        """``(rows, cols)`` of the block."""
        return (self.k_dir.shape[0], self.k_dir.shape[1])
