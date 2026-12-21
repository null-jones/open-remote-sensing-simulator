"""Radiance assembly: scene transfer plus atmosphere tables give at-sensor radiance.

Implements ADR-0001, Amendment 1 (``docs/physics/assembly.md``)::

    L_surf    = E_dir K_dir + sum_j E_sky_j K_sky_j
    E_g       = E_dir mu0 + E_diff
    rho_env   = pi <L_surf> / E_g
    c         = 1 / (1 - s rho_env)
    dL_sky    = s rho_env E_g c / pi  =  s c <L_surf>
    L_surf'   = L_surf + dL_sky K_sky_iso
    L_sensor  = L_path + T_dir L_surf' + t_d <L_surf'>

``<.>`` is the mean over the image (the first approximation of the point-spread average), and
``T_dir E_dir``, ``T_dir E_sky_j`` are the backend's two-way fields. ``K`` is interpolated
linearly from the transfer grid onto the tables' grid. All arrays are on the tables' grid.

An image is assembled in two passes so that it never has to be in memory: add every block to an
:class:`EnvironmentAccumulator`, call :meth:`~EnvironmentAccumulator.finalize`, then call
:func:`assemble_block` on every block. The sums are exact fixed-point integers, so the result
does not depend on the tiling.

**Missing values.** A NaN stays NaN in its own pixel. A pixel whose surface radiance is missing
at a wavelength is left out of the mean at that wavelength (the mean is over the valid pixels);
if no pixel is valid there, everything is NaN at that wavelength.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.model import AtmosphereTables
from orss.core import interpolate_array
from orss.core.grid import SpectralGrid
from orss.errors import AssemblyMismatchError, InvalidTransferError, UnphysicalEnvironmentError
from orss.render.transfer import TransferBlock
from orss.specs.issues import Issue

__all__ = [
    "MAX_IMAGE_PIXELS",
    "AssemblyProvenance",
    "Environment",
    "EnvironmentAccumulator",
    "RadianceBlock",
    "assemble_block",
    "assemble_radiance",
    "combine_provenance",
    "surface_leaving_radiance",
]

FloatArray = NDArray[np.float64]

#: Largest image the exact mean can sum without integer overflow, pixels.
MAX_IMAGE_PIXELS = 2**28
# The mean is summed in fixed point, high part in units of 2^-24 and remainder in units of
# 2^-56: with values below 1024 and at most 2^28 pixels neither int64 sum can overflow.
_HIGH_SCALE = 2.0**24
_LOW_SCALE = 2.0**32
_MAX_VALUE = 1024.0

# Backends known to hold no gas absorption. For any other the provenance says it is not stated.
_GAS_FREE_BACKENDS = frozenset({"analytic-single-scattering", "no-atmosphere"})


@dataclass(frozen=True, kw_only=True)
class AssemblyProvenance:
    """What an assembled radiance was made with.

    Attributes:
        approximation: the tables' text naming the method and, for the analytic backend, its
            estimated accuracy. Prose: do not parse it.
        min_transmittance: smallest direct transmittance, sun or view path, on the tables' grid,
            fraction. It ranks how unfavourable a spectral chunk is (the slant depth behind the
            accuracy estimate is its negative logarithm).
        backend_name, backend_version: the atmosphere backend.
        solar_label: the solar spectrum; ``solar_is_synthetic`` if not a measurement.
        sky: ``(name, spec)`` of every sky basis used.
        gas_absorption: ``"none: no gas absorption"`` or ``"not stated by the tables"``.
        environment: how the environment average was formed.
        two_way_resolved: whether the two-way products were formed at higher resolution.
        tables_sha256: :meth:`AtmosphereTables.content_hash` of each set of tables used.
        warnings: warnings from resolving the documents (see ``orss.services.atmosphere``).
    """

    approximation: str
    min_transmittance: float
    backend_name: str
    backend_version: str
    solar_label: str
    solar_is_synthetic: bool
    sky: tuple[tuple[str, dict[str, Any]], ...]
    gas_absorption: str
    environment: str
    two_way_resolved: bool
    tables_sha256: tuple[str, ...]
    warnings: tuple[Issue, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form, for ``orss.io.Provenance.extra``."""
        return {
            "approximation": self.approximation,
            "min_transmittance": self.min_transmittance,
            "backend_name": self.backend_name,
            "backend_version": self.backend_version,
            "solar_label": self.solar_label,
            "solar_is_synthetic": self.solar_is_synthetic,
            "sky": [{"name": name, "spec": spec} for name, spec in self.sky],
            "gas_absorption": self.gas_absorption,
            "environment": self.environment,
            "two_way_resolved": self.two_way_resolved,
            "tables_sha256": list(self.tables_sha256),
            "warnings": [issue.to_dict() for issue in self.warnings],
        }


def _provenance(tables: AtmosphereTables, warnings: tuple[Issue, ...]) -> AssemblyProvenance:
    gas = (
        "none: no gas absorption"
        if tables.backend_name in _GAS_FREE_BACKENDS
        else "not stated by the tables"
    )
    toa = tables.solar_irradiance_toa_w_m2_nm
    lit = toa > 0.0
    down = tables.direct_irradiance_normal_w_m2_nm[lit] / toa[lit]
    return AssemblyProvenance(
        approximation=tables.approximation,
        min_transmittance=float(min(down.min(initial=1.0), tables.transmittance_up.min())),
        backend_name=tables.backend_name,
        backend_version=tables.backend_version,
        solar_label=tables.solar_label,
        solar_is_synthetic=tables.solar_is_synthetic,
        sky=tuple((basis.name, basis.to_spec()) for basis in tables.sky_bases),
        gas_absorption=gas,
        environment="scene mean",
        two_way_resolved=tables.two_way_resolved,
        tables_sha256=(tables.content_hash(),),
        warnings=warnings,
    )


def combine_provenance(parts: Sequence[AssemblyProvenance]) -> AssemblyProvenance:
    """One provenance for radiance assembled in spectral chunks, each with its own tables.

    The chunks must share the backend, solar spectrum, sky, gas statement, environment and
    two-way flag. ``approximation`` may differ (the analytic backend's accuracy estimate depends
    on the chunk's wavelengths): the one of the least favourable chunk (smallest
    ``min_transmittance``) is kept. Table hashes and warnings are collected without repeats.

    Raises:
        AssemblyMismatchError: no parts, or parts that differ in anything else.
    """
    if not parts:
        raise AssemblyMismatchError("combine_provenance needs at least one provenance")
    shared = (
        "backend_name",
        "backend_version",
        "solar_label",
        "solar_is_synthetic",
        "sky",
        "gas_absorption",
        "environment",
        "two_way_resolved",
    )
    for name in shared:
        if any(getattr(part, name) != getattr(parts[0], name) for part in parts):
            raise AssemblyMismatchError(f"the chunks differ in {name}")
    worst = min(parts, key=lambda part: part.min_transmittance)
    return replace(
        worst,
        tables_sha256=tuple(dict.fromkeys(h for part in parts for h in part.tables_sha256)),
        warnings=tuple(dict.fromkeys(w for part in parts for w in part.warnings)),
    )


@dataclass(frozen=True, eq=False, kw_only=True)
class Environment:
    """The environment terms of one image, per wavelength of the tables' grid (all ``(n,)``).

    Attributes:
        mean_surface_radiance_w_m2_sr_nm: ``<L_surf>``, before coupling.
        mean_sky_transfer_iso: ``<K_sky_iso>``, dimensionless.
        valid_pixels: number of pixels in the mean.
        reflectance: ``rho_env`` (0 where ``E_g`` is 0).
        coupling_gain: ``c = 1 / (1 - s rho_env)``.
        sky_increment_w_m2_sr_nm: ``dL_sky``, the extra isotropic sky radiance.
    """

    wavelength_nm: FloatArray
    transfer_wavelength_nm: FloatArray
    image_shape: tuple[int, int]
    mean_surface_radiance_w_m2_sr_nm: FloatArray
    mean_sky_transfer_iso: FloatArray
    valid_pixels: NDArray[np.int64]
    reflectance: FloatArray
    coupling_gain: FloatArray
    sky_increment_w_m2_sr_nm: FloatArray
    provenance: AssemblyProvenance
    tables_sha256: str


@dataclass(frozen=True, eq=False, kw_only=True)
class RadianceBlock:
    """At-sensor spectral radiance of one block, W m^-2 sr^-1 nm^-1, ``(rows, cols, n)``."""

    wavelength_nm: FloatArray
    radiance_w_m2_sr_nm: FloatArray
    row_offset: int
    col_offset: int
    provenance: AssemblyProvenance


def _to_tables_grid(block: TransferBlock, tables: AtmosphereTables) -> tuple[FloatArray, ...]:
    """``(k_dir (r, c, n), k_sky (b, r, c, n))`` on the tables' grid."""
    n_basis = block.k_sky.shape[0]
    if not tables.sky_bases or tables.sky_bases[0].name != "isotropic":
        raise AssemblyMismatchError("sky basis 0 of the tables must be the isotropic basis")
    if n_basis != len(tables.sky_bases):
        raise AssemblyMismatchError(
            f"k_sky has {n_basis} sky bases, the tables have {len(tables.sky_bases)}"
        )
    target = tables.grid
    source = SpectralGrid(block.wavelength_nm)
    if target.start_nm < source.start_nm or target.stop_nm > source.stop_nm:
        raise AssemblyMismatchError(
            f"the transfer grid [{source.start_nm}, {source.stop_nm}] nm does not cover the "
            f"tables' grid [{target.start_nm}, {target.stop_nm}] nm"
        )
    if source == target:
        return block.k_dir, block.k_sky
    k_dir = interpolate_array(block.k_dir, source, target)
    k_sky = np.stack([interpolate_array(k, source, target) for k in block.k_sky])
    return k_dir, k_sky


def _surface(k_dir: FloatArray, k_sky: FloatArray, tables: AtmosphereTables) -> FloatArray:
    radiance: FloatArray = k_dir * tables.direct_irradiance_normal_w_m2_nm
    for j, coefficient in enumerate(tables.sky_radiance_coeff_w_m2_sr_nm):
        radiance += k_sky[j] * coefficient
    return radiance


def surface_leaving_radiance(block: TransferBlock, tables: AtmosphereTables) -> FloatArray:
    """``L_surf = E_dir K_dir + sum_j E_sky_j K_sky_j``, before coupling.

    Args:
        block: the scene transfer.
        tables: supplies ``E_dir`` (W m^-2 nm^-1) and ``E_sky_j`` (radiances, W m^-2 sr^-1
            nm^-1) on their grid.

    Returns:
        W m^-2 sr^-1 nm^-1, shape ``(rows, cols, n)`` on the tables' grid; NaN where missing.

    Validity: any Lambertian or other scene whose response is linear in the illumination.
    Reference: ADR-0001, Amendment 1.
    """
    k_dir, k_sky = _to_tables_grid(block, tables)
    return _surface(k_dir, k_sky, tables)


class _ExactSum:
    """Order-independent sum over pixels of non-negative ``(pixels, n)`` arrays, NaN skipped."""

    def __init__(self, n: int) -> None:
        self.high = np.zeros(n, dtype=np.int64)
        self.low = np.zeros(n, dtype=np.int64)

    def add(self, values: FloatArray) -> None:
        scaled = np.where(np.isnan(values), 0.0, values) * _HIGH_SCALE
        high = np.floor(scaled)
        self.high += high.astype(np.int64).sum(axis=0)
        self.low += np.rint((scaled - high) * _LOW_SCALE).astype(np.int64).sum(axis=0)

    def mean(self, count: NDArray[np.int64]) -> FloatArray:
        total = self.high.astype(np.float64) + self.low.astype(np.float64) / _LOW_SCALE
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(count > 0, total / _HIGH_SCALE / count, np.nan)


class EnvironmentAccumulator:
    """First pass: the image mean of the surface-leaving radiance, block by block.

    Every pixel of the image must be added exactly once.

    Args:
        tables: the atmosphere tables the image will be assembled with.
        image_shape: ``(rows, cols)`` of the whole image.
        warnings: warnings to carry into the provenance.

    Raises:
        AssemblyMismatchError: a shape that is not two positive integers, or more than
            :data:`MAX_IMAGE_PIXELS` pixels.
    """

    def __init__(
        self,
        tables: AtmosphereTables,
        image_shape: tuple[int, int],
        *,
        warnings: Iterable[Issue] = (),
    ) -> None:
        rows, cols = image_shape
        if rows < 1 or cols < 1 or rows * cols > MAX_IMAGE_PIXELS:
            raise AssemblyMismatchError(
                f"image_shape must be positive with at most {MAX_IMAGE_PIXELS} pixels, "
                f"got {image_shape}"
            )
        self._tables = tables
        self._shape = (int(rows), int(cols))
        self._warnings = tuple(warnings)
        self._covered = np.zeros(self._shape, dtype=np.bool_)
        n = tables.grid.size
        self._surface = _ExactSum(n)
        self._iso = _ExactSum(n)
        self._count = np.zeros(n, dtype=np.int64)
        self._transfer: FloatArray | None = None

    def add(self, block: TransferBlock) -> None:
        """Add one block.

        Raises:
            AssemblyMismatchError: outside the image, overlapping an earlier block, on another
                transfer grid, or with sky bases that differ from the tables'.
            InvalidTransferError: a value too large to be a radiance (1024 W m^-2 sr^-1 nm^-1
                or a sky response of 1024).
        """
        rows, cols = block.shape
        r0, c0 = block.row_offset, block.col_offset
        if r0 + rows > self._shape[0] or c0 + cols > self._shape[1]:
            raise AssemblyMismatchError(
                f"block {rows}x{cols} at ({r0}, {c0}) is outside the image {self._shape}"
            )
        region = self._covered[r0 : r0 + rows, c0 : c0 + cols]
        if region.any():
            raise AssemblyMismatchError(f"block at ({r0}, {c0}) overlaps an earlier block")
        if self._transfer is not None and not np.array_equal(self._transfer, block.wavelength_nm):
            raise AssemblyMismatchError("all blocks of an image must share one transfer grid")
        k_dir, k_sky = _to_tables_grid(block, self._tables)
        n = self._tables.grid.size
        surface = _surface(k_dir, k_sky, self._tables).reshape(-1, n)
        valid = ~np.isnan(surface)
        iso = np.where(valid, k_sky[0].reshape(-1, n), 0.0)
        if (surface >= _MAX_VALUE).any() or (iso >= _MAX_VALUE).any():
            raise InvalidTransferError(
                f"surface radiance and sky transfer must be below {_MAX_VALUE:g}"
            )
        self._surface.add(surface)
        self._iso.add(iso)
        self._count += valid.sum(axis=0)
        region[...] = True
        self._transfer = block.wavelength_nm

    def finalize(self) -> Environment:
        """The environment terms once every pixel has been added.

        Raises:
            AssemblyMismatchError: pixels are missing.
            UnphysicalEnvironmentError: ``s rho_env >= 1`` at some wavelength.
        """
        if self._transfer is None or not self._covered.all():
            missing = int((~self._covered).sum())
            raise AssemblyMismatchError(f"{missing} image pixels have not been added")
        tables = self._tables
        mean = self._surface.mean(self._count)
        iso = self._iso.mean(self._count)
        e_ground = tables.global_horizontal_irradiance_w_m2_nm()
        s = tables.spherical_albedo
        with np.errstate(invalid="ignore", divide="ignore"):
            rho = np.where(e_ground > 0.0, math.pi * mean / e_ground, 0.0 * mean)
        loop = s * rho
        if (loop >= 1.0).any():
            raise UnphysicalEnvironmentError(
                f"spherical albedo times environment reflectance reaches "
                f"{float(np.nanmax(loop))!r} (must be below 1); check the transfer values"
            )
        gain = 1.0 / (1.0 - loop)
        return Environment(
            wavelength_nm=tables.grid.wavelength_nm,
            transfer_wavelength_nm=self._transfer,
            image_shape=self._shape,
            mean_surface_radiance_w_m2_sr_nm=mean,
            mean_sky_transfer_iso=iso,
            valid_pixels=self._count.copy(),
            reflectance=rho,
            coupling_gain=gain,
            sky_increment_w_m2_sr_nm=s * gain * mean,
            provenance=_provenance(tables, self._warnings),
            tables_sha256=tables.content_hash(),
        )


def assemble_block(
    block: TransferBlock, tables: AtmosphereTables, environment: Environment
) -> RadianceBlock:
    """Second pass: at-sensor radiance of one block.

    Equation (ADR-0001, Amendment 1)::

        L = L_path + (T E_dir) K_dir + sum_j (T E_sky_j) K_sky_j + T_dir dL_sky K_sky_iso
            + t_d (<L_surf> + dL_sky <K_sky_iso>)

    ``(T E)`` are the two-way fields of the tables; ``dL_sky = s <L_surf> / (1 - s rho_env)``.

    Args:
        block: a block that was added to the accumulator.
        tables: the same tables (checked by content hash).
        environment: from :meth:`EnvironmentAccumulator.finalize`.

    Returns:
        Radiance, W m^-2 sr^-1 nm^-1, on the tables' grid.

    Raises:
        AssemblyMismatchError: other tables or transfer grid than the environment's, or a
            block outside the image.

    Validity: uniform environment (scene mean) rather than the point-spread function; ``t_d``
    and the coupling term are products of band values, exact only without gas line structure;
    flat mean reflectance in the coupling gain. Reference: ADR-0001, Amendment 1.
    """
    if tables.content_hash() != environment.tables_sha256:
        raise AssemblyMismatchError("the environment was accumulated with other tables")
    if not np.array_equal(block.wavelength_nm, environment.transfer_wavelength_nm):
        raise AssemblyMismatchError("the environment was accumulated on another transfer grid")
    rows, cols = block.shape
    if (
        block.row_offset + rows > environment.image_shape[0]
        or block.col_offset + cols > environment.image_shape[1]
    ):
        raise AssemblyMismatchError("the block is outside the environment's image")
    k_dir, k_sky = _to_tables_grid(block, tables)
    increment = environment.sky_increment_w_m2_sr_nm
    mean_coupled = (
        environment.mean_surface_radiance_w_m2_sr_nm + increment * environment.mean_sky_transfer_iso
    )
    radiance: FloatArray = k_dir * tables.two_way_direct_w_m2_nm
    for j, two_way in enumerate(tables.two_way_sky_w_m2_sr_nm):
        radiance += k_sky[j] * two_way
    radiance += k_sky[0] * (tables.transmittance_up * increment)
    radiance += tables.path_radiance_w_m2_sr_nm + tables.transmittance_up_diffuse * mean_coupled
    return RadianceBlock(
        wavelength_nm=tables.grid.wavelength_nm,
        radiance_w_m2_sr_nm=radiance,
        row_offset=block.row_offset,
        col_offset=block.col_offset,
        provenance=environment.provenance,
    )


def assemble_radiance(
    transfer: TransferBlock, tables: AtmosphereTables, *, warnings: Iterable[Issue] = ()
) -> RadianceBlock:
    """Both passes for an image that is one block (offset zero).

    For tiled images use :class:`EnvironmentAccumulator` and :func:`assemble_block`, which
    give the same result. Arguments and equation as there.

    Raises:
        AssemblyMismatchError: a non-zero offset, or as for the two passes.
        UnphysicalEnvironmentError: ``s rho_env >= 1``.
    """
    if transfer.row_offset or transfer.col_offset:
        raise AssemblyMismatchError("assemble_radiance takes a whole image at offset (0, 0)")
    accumulator = EnvironmentAccumulator(tables, transfer.shape, warnings=warnings)
    accumulator.add(transfer)
    return assemble_block(transfer, tables, accumulator.finalize())
