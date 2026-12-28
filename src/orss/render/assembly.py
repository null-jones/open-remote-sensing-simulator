"""Radiance assembly: scene transfer plus atmosphere tables give at-sensor radiance.

Implements ADR-0001, Amendment 1 as corrected on 2026-12-21 (``docs/science/physics/assembly.md``)::

    L_surf    = E_dir K_dir + sum_j E_sky_j K_sky_j
    <L_surf>  = E_dir <K_dir> + sum_j E_sky_j <K_sky_j>
    K_bounce  = sum_j w_j K_sky_j
    dL_sky    = s <L_surf> / (1 - s <K_bounce>)
    L_surf'   = L_surf + dL_sky K_bounce
    L_sensor  = L_path + T_dir L_surf' + t_d <L_surf'>

``K_bounce`` is the transfer of the light the ground throws up and the air sends back down, which
is brighter towards the horizon; ``w_j`` are the tables' ``sky_bounce_weights`` (tables without
them: a level sky, ``K_bounce = K_sky_iso``). ``dL_sky`` is the radiance of the level sky with the
same light on level ground.

``<.>`` is the environment: by default the mean over the image, or one the caller supplies.
``T_dir E_dir``, ``T_dir E_sky_j`` are the backend's two-way fields. ``K`` is interpolated
linearly from its transfer grid onto the tables' grid.

The environment is kept as mean *transfer* (:class:`MeanTransfer`), which holds no atmosphere:
one pass over the blocks serves any tables of the same sun and view geometry. An image is
assembled in two passes so that it never has to be in memory: add every block to an
:class:`EnvironmentAccumulator`, call :meth:`~EnvironmentAccumulator.finalize` with the
tables, then call :func:`assemble_block` on every block. The sums are exact fixed-point
integers, so the result does not depend on the tiling.

**Missing values.** A NaN stays NaN in its own pixel. Validity for the mean is decided per
pixel and transfer node: a pixel counts at a node only if ``K_dir`` and every ``K_sky_j`` are
present there, so all the means at a node are over the same pixels. A node at which no pixel
is valid has a NaN mean, and everything that interpolates from it is NaN.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.model import AtmosphereTables
from orss.atmosphere.sky import provenance_spec
from orss.core import interpolate_array
from orss.core.grid import SpectralGrid
from orss.errors import (
    AssemblyMismatchError,
    InvalidTransferError,
    SpectralError,
    UnphysicalEnvironmentError,
)
from orss.render.transfer import TransferBlock
from orss.specs.codes import IssueCode, Severity
from orss.specs.issues import Issue

__all__ = [
    "DIFFUSE_LIMIT_SR",
    "MAX_IMAGE_PIXELS",
    "MAX_TRANSFER_VALUE",
    "AssemblyProvenance",
    "ClippedTransfer",
    "Environment",
    "EnvironmentAccumulator",
    "MeanTransfer",
    "RadianceBlock",
    "ReflectanceBackground",
    "assemble_block",
    "assemble_radiance",
    "combine_provenance",
    "environment_from",
    "environment_share_inside",
    "largest_bounced",
    "surface_leaving_radiance",
]

FloatArray = NDArray[np.float64]

#: Largest image the exact mean can sum without integer overflow, pixels.
MAX_IMAGE_PIXELS = 2**28
#: Transfer values must be below this for the exact mean (sun glint can reach thousands).
MAX_TRANSFER_VALUE = 16384.0
#: ``K_dir`` of a white matt surface facing the sun, ``1/pi`` sr^-1, with room for float32.
#: Above it a pixel glints.
DIFFUSE_LIMIT_SR = (1.0 + 1e-6) / math.pi
# The mean is summed in fixed point, high part in units of 2^-20 and remainder in units of
# 2^-52: with values below 2^14 and at most 2^28 pixels neither int64 sum can overflow.
_HIGH_SCALE = 2.0**20
_LOW_SCALE = 2.0**32
# 6S environment functions, sensor above the atmosphere (Vermote et al. 1997, IEEE TGRS 35,
# 675): F(r) = 1 - sum a_i exp(-b_i r), r in km.
_MOLECULAR_TERMS = ((0.930, 0.080), (0.070, 1.100))
_AEROSOL_TERMS = ((0.448, 0.270), (0.552, 2.83))
# Below this share of the neighbour light from inside the image, its own mean is warned about.
_ENOUGH_SHARE = 0.9
# What ``largest_bounced`` puts on the tables' grid at once, at most (one row of pixels at least).
_BOUND_BYTES = 32 * 2**20

# Backends known to hold no gas absorption. For any other the provenance says it is not stated.
_GAS_FREE_BACKENDS = frozenset(
    {"analytic-single-scattering", "discrete-ordinates", "no-atmosphere"}
)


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
        environment: where the environment mean came from: ``"image mean"``,
            ``"supplied: <label>"`` or ``"background reflectance: <name>"``.
        two_way_resolved: whether the two-way products were formed at higher resolution.
        tables_sha256: :meth:`AtmosphereTables.content_hash` of each set of tables used.
        warnings: warnings from resolving the documents (see ``orss.services.atmosphere``)
            and about the environment.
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


def _provenance(
    tables: AtmosphereTables, environment: str, warnings: tuple[Issue, ...]
) -> AssemblyProvenance:
    if tables.line_products is not None:
        gas = tables.line_products.gas_absorption
    elif tables.backend_name in _GAS_FREE_BACKENDS:
        gas = "none: no gas absorption"
    else:
        gas = "not stated by the tables"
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
        sky=tuple((basis.name, provenance_spec(basis)) for basis in tables.sky_bases),
        gas_absorption=gas,
        environment=environment,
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


def _spectrum(name: str, value: object, shape: tuple[int, ...]) -> FloatArray:
    """A read-only float64 copy, ``shape``, >= 0 and finite or NaN."""
    try:
        array = np.array(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InvalidTransferError(f"{name} must be real numbers: {exc}") from exc
    if array.shape != shape:
        raise InvalidTransferError(f"{name} must have shape {shape}, got {array.shape}")
    if np.isinf(array).any() or (array < 0.0).any():
        raise InvalidTransferError(f"{name} must be >= 0 and finite, or NaN for a missing value")
    array.flags.writeable = False
    return array


def _grid(wavelength_nm: object) -> SpectralGrid:
    try:
        return SpectralGrid(wavelength_nm)  # type: ignore[arg-type]
    except SpectralError as exc:
        raise InvalidTransferError(f"wavelength_nm: {exc}") from exc


@dataclass(frozen=True, eq=False, kw_only=True)
class MeanTransfer:
    """Mean scene transfer over some area: an environment, free of any atmosphere.

    Valid for tables of the same sun and view geometry as the render it came from.

    Attributes:
        wavelength_nm: transfer grid, nm, ``(n,)``.
        k_dir: ``<K_dir>``, sr^-1, ``(n,)``.
        k_sky: ``<K_sky_j>``, dimensionless, ``(basis, n)``; basis 0 isotropic.
        label: what area this is the mean of; goes into provenance.

    Raises:
        InvalidTransferError: a wrong shape, grid or value, or an empty label.
    """

    wavelength_nm: FloatArray
    k_dir: FloatArray
    k_sky: FloatArray
    label: str

    def __post_init__(self) -> None:
        grid = _grid(self.wavelength_nm)
        bases = np.shape(self.k_sky)[0] if np.ndim(self.k_sky) == 2 else 0
        if bases < 1:
            raise InvalidTransferError("k_sky must have shape (basis, n)")
        if not self.label.strip():
            raise InvalidTransferError("label must say what the mean is over")
        object.__setattr__(self, "wavelength_nm", grid.wavelength_nm)
        object.__setattr__(self, "k_dir", _spectrum("k_dir", self.k_dir, (grid.size,)))
        object.__setattr__(self, "k_sky", _spectrum("k_sky", self.k_sky, (bases, grid.size)))


@dataclass(frozen=True, eq=False, kw_only=True)
class ReflectanceBackground:
    """Surroundings described by one reflectance spectrum: flat, open and Lambertian.

    Its transfer is ``K_dir = rho cos(sun zenith) / pi`` and ``K_sky_j = rho F_j / pi``
    (``F_j`` the basis's horizontal irradiance factor, ``pi`` for the isotropic one).

    Attributes:
        name: what it is (``"dry grass"``); goes into provenance.
        wavelength_nm: nm, ``(n,)``; must cover the tables' grid.
        reflectance: fraction in [0, 1], ``(n,)``, NaN where missing.

    Raises:
        InvalidTransferError: a wrong shape, grid or value, or an empty name.
    """

    name: str
    wavelength_nm: FloatArray
    reflectance: FloatArray

    def __post_init__(self) -> None:
        grid = _grid(self.wavelength_nm)
        reflectance = _spectrum("reflectance", self.reflectance, (grid.size,))
        if (reflectance > 1.0).any():
            raise InvalidTransferError("reflectance must be a fraction in [0, 1]")
        if not self.name.strip():
            raise InvalidTransferError("name must not be empty")
        object.__setattr__(self, "wavelength_nm", grid.wavelength_nm)
        object.__setattr__(self, "reflectance", reflectance)


@dataclass(frozen=True, eq=False, kw_only=True)
class Environment:
    """The environment of one image for one set of tables, on the tables' grid.

    Attributes:
        wavelength_nm: the tables' grid, nm, ``(n,)``.
        image_shape: ``(rows, cols)``.
        k_dir: ``<K_dir>``, sr^-1, ``(n,)``.
        k_sky: ``<K_sky_j>``, ``(basis, n)``.
        coupling_gain: ``1 / (1 - s <K_bounce>)``, ``(n,)``.
        sky_increment_w_m2_sr_nm: ``dL_sky``, the extra sky radiance as a level sky, ``(n,)``.
        provenance: what the radiance will be made with.
        tables_sha256: of the tables these terms belong to.
    """

    wavelength_nm: FloatArray
    image_shape: tuple[int, int]
    k_dir: FloatArray
    k_sky: FloatArray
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


def _check_bases(n_basis: int, tables: AtmosphereTables) -> None:
    if not tables.sky_bases or tables.sky_bases[0].name != "isotropic":
        raise AssemblyMismatchError("sky basis 0 of the tables must be the isotropic basis")
    if n_basis != len(tables.sky_bases):
        raise AssemblyMismatchError(
            f"k_sky has {n_basis} sky bases, the tables have {len(tables.sky_bases)}"
        )


def _resample(
    wavelength_nm: FloatArray, arrays: Sequence[FloatArray], target: SpectralGrid
) -> list[FloatArray]:
    """Each ``(..., n)`` array interpolated from ``wavelength_nm`` onto ``target``."""
    source = SpectralGrid(wavelength_nm)
    if target.start_nm < source.start_nm or target.stop_nm > source.stop_nm:
        raise AssemblyMismatchError(
            f"the transfer grid [{source.start_nm}, {source.stop_nm}] nm does not cover the "
            f"tables' grid [{target.start_nm}, {target.stop_nm}] nm"
        )
    if source == target:
        return list(arrays)
    return [interpolate_array(array, source, target) for array in arrays]


def _to_tables_grid(block: TransferBlock, tables: AtmosphereTables) -> tuple[FloatArray, ...]:
    """``(k_dir (r, c, n), k_sky_0, k_sky_1, ...)`` on the tables' grid."""
    _check_bases(block.k_sky.shape[0], tables)
    return tuple(_resample(block.wavelength_nm, [block.k_dir, *block.k_sky], tables.grid))


def _bounced(k_sky: Sequence[FloatArray] | FloatArray, tables: AtmosphereTables) -> FloatArray:
    """``K`` of the light the surroundings throw back, ``sum_j w_j K_sky_j`` with the tables'
    ``sky_bounce_weights``; ``K_sky_iso`` for tables without them."""
    weights = tables.sky_bounce_weights
    if weights is None:
        return k_sky[0]
    used = np.flatnonzero(weights.any(axis=1))
    result: FloatArray = k_sky[used[0]] * weights[used[0]]
    for j in used[1:]:
        result += k_sky[j] * weights[j]
    return result


def largest_bounced(block: TransferBlock, tables: AtmosphereTables) -> float:
    """The largest ``K`` of the light thrown back by the surroundings (``K_bounce``,
    :attr:`AtmosphereTables.sky_bounce_weights`) over the pixels of ``block`` and the tables'
    wavelengths; 0 if every value is missing.

    The block is put on the tables' grid a few rows at a time, and only the bases the weights
    use: all of a tile at once would take gigabytes.
    """
    weights = tables.sky_bounce_weights
    if weights is None:
        return float(np.fmax.reduce(block.k_sky[0], axis=None, initial=0.0))
    _check_bases(block.k_sky.shape[0], tables)
    used = np.flatnonzero(weights.any(axis=1))
    rows, columns = block.shape
    # the used bases on the tables' grid, their sum and what resampling holds meanwhile
    step = max(1, _BOUND_BYTES // (columns * tables.grid.size * 8 * (used.size + 3)))
    largest = 0.0
    for start in range(0, rows, step):
        part = slice(start, start + step)
        k_sky = _resample(block.wavelength_nm, [block.k_sky[j][part] for j in used], tables.grid)
        bounced = k_sky[0] * weights[used[0]]
        for j, k in zip(used[1:], k_sky[1:], strict=True):
            bounced += k * weights[j]
        largest = float(np.fmax.reduce(bounced, axis=None, initial=largest))
    return largest


def _surface(
    k_dir: FloatArray, k_sky: Sequence[FloatArray], tables: AtmosphereTables
) -> FloatArray:
    radiance: FloatArray = k_dir * tables.direct_irradiance_normal_w_m2_nm
    for k, coefficient in zip(k_sky, tables.sky_radiance_coeff_w_m2_sr_nm, strict=True):
        radiance += k * coefficient
    return radiance


def surface_leaving_radiance(block: TransferBlock, tables: AtmosphereTables) -> FloatArray:
    """``L_surf = E_dir K_dir + sum_j E_sky_j K_sky_j``, before coupling.

    Args:
        block: the scene transfer.
        tables: supplies ``E_dir`` (W m^-2 nm^-1) and ``E_sky_j`` (radiances, W m^-2 sr^-1
            nm^-1) on their grid.

    Returns:
        W m^-2 sr^-1 nm^-1, shape ``(rows, cols, n)`` on the tables' grid; NaN where missing.

    Validity: any scene whose response is linear in the illumination. Reference: ADR-0001,
    Amendment 1.
    """
    k_dir, *k_sky = _to_tables_grid(block, tables)
    return _surface(k_dir, k_sky, tables)


def environment_from(
    tables: AtmosphereTables,
    source: MeanTransfer | ReflectanceBackground,
    *,
    image_shape: tuple[int, int],
    warnings: Iterable[Issue] = (),
) -> Environment:
    """The environment terms from surroundings the caller supplies; needs no first pass.

    Equations::

        <L_surf> = E_dir <K_dir> + sum_j E_sky_j <K_sky_j>
        dL_sky   = s <L_surf> / (1 - s <K_bounce>)

    The light the atmosphere returns to the ground arrives from the sky with the shape the
    tables give (``K_bounce = sum_j w_j K_sky_j``; a level sky, ``K_sky_iso``, without
    weights), so each further bounce multiplies by ``s <K_bounce>``.

    Args:
        tables: the atmosphere tables.
        source: mean transfer (for example of a larger or coarser render, from
            :meth:`EnvironmentAccumulator.mean_transfer`) or a background reflectance.
        image_shape: ``(rows, cols)`` of the image to be assembled.
        warnings: warnings to carry into the provenance.

    Raises:
        AssemblyMismatchError: sky bases or grids that do not fit the tables.
        UnphysicalEnvironmentError: ``s <K_bounce> >= 1``.
    """
    if isinstance(source, ReflectanceBackground):
        mu0 = tables.geometry.cos_solar_zenith
        rho = source.reflectance
        factors = [basis.horizontal_irradiance_factor for basis in tables.sky_bases]
        description = f"background reflectance: {source.name}"
        arrays = [rho * mu0 / math.pi, *(rho * f / math.pi for f in factors)]
    else:
        _check_bases(source.k_sky.shape[0], tables)
        description = source.label if source.label == "image mean" else f"supplied: {source.label}"
        arrays = [source.k_dir, *source.k_sky]
    k_dir, *k_sky = _resample(source.wavelength_nm, arrays, tables.grid)
    _check_bases(len(k_sky), tables)
    s = tables.spherical_albedo
    loop = s * _bounced(k_sky, tables)
    if (loop >= 1.0).any():
        raise UnphysicalEnvironmentError(
            f"spherical albedo times the environment's sky response reaches "
            f"{float(np.nanmax(loop))!r} (must be below 1); check the transfer values"
        )
    gain = 1.0 / (1.0 - loop)
    return Environment(
        wavelength_nm=tables.grid.wavelength_nm,
        image_shape=image_shape,
        k_dir=k_dir,
        k_sky=np.stack(k_sky),
        coupling_gain=gain,
        sky_increment_w_m2_sr_nm=s * gain * _surface(k_dir, k_sky, tables),
        provenance=_provenance(tables, description, tuple(warnings)),
        tables_sha256=tables.content_hash(),
    )


def environment_share_inside(image_extent_m: tuple[float, float]) -> tuple[float, float]:
    """Share of the scattered neighbour light that starts inside an image of this size.

    6S environment functions ``F(r)`` at ``r = sqrt(height * width) / 2`` (half the side of
    a square image), for a sensor above the atmosphere::

        F_molecules(r) = 1 - 0.930 exp(-0.080 r) - 0.070 exp(-1.100 r)
        F_aerosol(r)   = 1 - 0.448 exp(-0.270 r) - 0.552 exp(-2.83 r)        (r in km)

    Args:
        image_extent_m: ``(height, width)`` of the image on the ground, metres, > 0.

    Returns:
        ``(molecular, aerosol)`` shares, fractions.

    Validity: a disc stands for the rectangle; nadir view. Reference: Vermote et al. 1997,
    IEEE Trans. Geosci. Remote Sens. 35(3), 675.

    Raises:
        AssemblyMismatchError: not two positive finite lengths.
    """
    height, width = image_extent_m
    if not (0.0 < height < math.inf and 0.0 < width < math.inf):
        raise AssemblyMismatchError(f"image_extent_m must be two lengths > 0, got {image_extent_m}")
    r_km = math.sqrt(height * width) / 2000.0
    molecular, aerosol = (
        1.0 - sum(a * math.exp(-b * r_km) for a, b in terms)
        for terms in (_MOLECULAR_TERMS, _AEROSOL_TERMS)
    )
    return molecular, aerosol


def _extent_warnings(
    tables: AtmosphereTables, image_extent_m: tuple[float, float] | None
) -> tuple[Issue, ...]:
    """A warning when the image's own mean stands for surroundings it mostly does not hold."""
    if not (tables.transmittance_up_diffuse.any() or tables.spherical_albedo.any()):
        return ()
    if image_extent_m is None:
        share = "an unknown share (image_extent_m was not given)"
    else:
        molecular, aerosol = environment_share_inside(image_extent_m)
        if molecular >= _ENOUGH_SHARE and aerosol >= _ENOUGH_SHARE:
            return ()
        share = f"only about {100 * molecular:.0f}% (molecules) to {100 * aerosol:.0f}% (aerosol)"
    message = (
        f"the image's own mean is used as its surroundings, but {share} of the scattered "
        "neighbour light comes from inside the image; supply the environment if the "
        "surroundings differ from the image"
    )
    return (Issue("run", "", IssueCode.APPROXIMATED, message, severity=Severity.WARNING),)


#: values summed at a time by the environment accumulator (about 8 bytes each, several copies)
_CHUNK_VALUES = 2**22


class _ExactSum:
    """Order-independent sum over pixels of non-negative ``(pixels, m)`` arrays."""

    def __init__(self) -> None:
        self.high: NDArray[np.int64] | np.int64 = np.int64(0)
        self.low: NDArray[np.int64] | np.int64 = np.int64(0)

    def add(self, values: FloatArray) -> None:
        scaled = values * _HIGH_SCALE
        high = np.floor(scaled)
        self.high = self.high + high.astype(np.int64).sum(axis=0)
        self.low = self.low + np.rint((scaled - high) * _LOW_SCALE).astype(np.int64).sum(axis=0)

    def merge(self, other: _ExactSum) -> None:
        self.high = self.high + other.high
        self.low = self.low + other.low

    def mean(self, count: NDArray[np.int64]) -> FloatArray:
        total = np.float64(self.high) + np.float64(self.low) / _LOW_SCALE
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(count > 0, total / _HIGH_SCALE / count, np.nan)


@dataclass(frozen=True, eq=False)
class ClippedTransfer:
    """What a ``diffuse_limit`` took out of the image mean of ``K_dir``.

    Attributes:
        wavelength_nm: the transfer grid, nm, ``(n,)``.
        pixels: valid pixels above the limit at any wavelength.
        removed_k_dir: mean over the image of what was above the limit, sr^-1, ``(n,)``.
        removed_share: the same as a share of the unclipped mean, fraction, ``(n,)``.
        glinting: the pixels counted in ``pixels``, ``(rows, cols)``.
        beyond: of those, the pixels at or above :data:`MAX_TRANSFER_VALUE`, which count only
            up to it in ``removed_k_dir`` and ``removed_share`` (both are then lower bounds).
    """

    wavelength_nm: FloatArray
    pixels: int
    removed_k_dir: FloatArray
    removed_share: FloatArray
    glinting: NDArray[np.bool_]
    beyond: int = 0


class EnvironmentAccumulator:
    """First pass: the image mean of the scene transfer, block by block. No atmosphere.

    Every pixel of the image must be added exactly once.

    Args:
        image_shape: ``(rows, cols)`` of the whole image.
        diffuse_limit: if given, ``K_dir`` above it, sr^-1, enters the mean as the limit. For
            scenes with glass or metal (ADR-0004): a glint is not diffuse light, and one
            windscreen would otherwise light its whole surroundings. The pixels themselves
            are not changed. :meth:`clipped` says what was left out.

    Raises:
        AssemblyMismatchError: a shape that is not two positive integers, or more than
            :data:`MAX_IMAGE_PIXELS` pixels.
    """

    def __init__(self, image_shape: tuple[int, int], *, diffuse_limit: float | None = None) -> None:
        rows, cols = image_shape
        self._limit = diffuse_limit
        self._removed = _ExactSum()
        self._beyond = 0
        if rows < 1 or cols < 1 or rows * cols > MAX_IMAGE_PIXELS:
            raise AssemblyMismatchError(
                f"image_shape must be positive with at most {MAX_IMAGE_PIXELS} pixels, "
                f"got {image_shape}"
            )
        self._shape = (int(rows), int(cols))
        self._covered = np.zeros(self._shape, dtype=np.bool_)
        self._glinting = None if diffuse_limit is None else np.zeros(self._shape, dtype=np.bool_)
        self._sum = _ExactSum()
        self._count: NDArray[np.int64] | np.int64 = np.int64(0)
        self._grid: FloatArray | None = None
        self._bases = 0

    def add(self, block: TransferBlock) -> None:
        """Add one block.

        Raises:
            AssemblyMismatchError: outside the image, overlapping an earlier block, or on
                another transfer grid or number of sky bases.
            InvalidTransferError: a value of :data:`MAX_TRANSFER_VALUE` or more, except
                ``K_dir`` with a ``diffuse_limit``: a glint of any size is clipped.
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
        if self._grid is not None and (
            not np.array_equal(self._grid, block.wavelength_nm)
            or block.k_sky.shape[0] != self._bases
        ):
            raise AssemblyMismatchError(
                "all blocks of an image must share one transfer grid and number of sky bases"
            )
        n = block.wavelength_nm.size
        channels = 1 + block.k_sky.shape[0]
        # A few rows at a time, so that the temporaries stay small whatever the block's size.
        # The sum is exact, so the pieces do not change the result.
        step = max(1, _CHUNK_VALUES // (cols * channels * n))
        total = _ExactSum()
        count: NDArray[np.int64] | np.int64 = np.int64(0)
        for top in range(0, rows, step):
            part = slice(top, min(rows, top + step))
            # (pixels, 1 + bases, n)
            stacked = np.stack([block.k_dir[part], *block.k_sky[:, part]], axis=2)
            stacked = stacked.reshape(-1, channels, n)
            valid = ~np.isnan(stacked).any(axis=1)
            values = np.where(valid[:, np.newaxis, :], stacked, 0.0)
            if self._limit is not None:
                # a glint may be brighter than the sum can take: it is clipped, not refused
                direct = values[:, 0, :]
                over = direct > self._limit
                assert self._glinting is not None  # noqa: S101 - made with the limit
                mask = self._glinting[r0 : r0 + rows, c0 : c0 + cols]
                mask[part] = over.any(axis=1).reshape(-1, cols)
                self._beyond += int((direct >= MAX_TRANSFER_VALUE).any(axis=1).sum())
                summable = np.minimum(direct, np.nextafter(MAX_TRANSFER_VALUE, 0.0))
                self._removed.add(np.where(over, summable - self._limit, 0.0))
                values[:, 0, :] = np.minimum(direct, self._limit)
            if (values >= MAX_TRANSFER_VALUE).any():
                raise InvalidTransferError(
                    f"a transfer value of {float(values.max())!r} is beyond the "
                    f"{MAX_TRANSFER_VALUE:g} that the image mean can sum, even for sun glint"
                )
            total.add(values.reshape(len(values), -1))
            count = count + valid.sum(axis=0)
        self._sum.merge(total)
        self._count = self._count + count
        region[...] = True
        self._grid = block.wavelength_nm
        self._bases = block.k_sky.shape[0]

    def mean_transfer(self, *, label: str = "image mean") -> MeanTransfer:
        """The image's mean transfer once every pixel has been added.

        Pass ``label`` when it will serve as the environment of another image.

        Raises:
            AssemblyMismatchError: pixels are missing.
        """
        if self._grid is None or not self._covered.all():
            missing = int((~self._covered).sum())
            raise AssemblyMismatchError(f"{missing} image pixels have not been added")
        count = np.broadcast_to(self._count, (1 + self._bases, self._grid.size))
        mean = self._sum.mean(count.reshape(-1)).reshape(count.shape)
        return MeanTransfer(wavelength_nm=self._grid, k_dir=mean[0], k_sky=mean[1:], label=label)

    def clipped(self) -> ClippedTransfer | None:
        """What ``diffuse_limit`` left out of the mean; None without one.

        Raises:
            AssemblyMismatchError: pixels are missing.
        """
        if self._limit is None:
            return None
        mean = self.mean_transfer().k_dir
        assert self._grid is not None  # noqa: S101 - mean_transfer refuses an empty image
        count = np.broadcast_to(self._count, (1 + self._bases, self._grid.size))[0]
        removed = self._removed.mean(count)
        removed = np.where(np.isfinite(removed), removed, 0.0)
        whole = removed + np.nan_to_num(mean)
        share = removed / np.where(whole > 0, whole, 1.0)
        assert self._glinting is not None  # noqa: S101 - made with the limit
        return ClippedTransfer(
            self._grid,
            int(self._glinting.sum()),
            removed,
            share,
            self._glinting,
            self._beyond,
        )

    def finalize(
        self,
        tables: AtmosphereTables,
        *,
        image_extent_m: tuple[float, float] | None = None,
        warnings: Iterable[Issue] = (),
    ) -> Environment:
        """The environment terms with the image's own mean as surroundings.

        Cheap, and may be called again with other tables of the same geometry.

        Args:
            tables: the atmosphere tables.
            image_extent_m: ``(height, width)`` of the image on the ground, metres. A warning
                is added when it is too small for its own mean to stand for its surroundings.
            warnings: warnings to carry into the provenance.

        Raises:
            AssemblyMismatchError, UnphysicalEnvironmentError: as :meth:`mean_transfer` and
                :func:`environment_from`.
        """
        return environment_from(
            tables,
            self.mean_transfer(),
            image_shape=self._shape,
            warnings=(*warnings, *_extent_warnings(tables, image_extent_m)),
        )


def _adjacency_products(tables: AtmosphereTables) -> tuple[FloatArray, FloatArray]:
    """``(t_d E_dir (n,), t_d E_sky_j (basis, n))``: the backend's own where the tables carry
    them (gas lines, ADR-0001, note of 2026-12-21), else products of the tabulated values."""
    lines = tables.line_products
    if lines is not None:
        return lines.adjacent_direct_w_m2_nm, lines.adjacent_sky_w_m2_sr_nm
    t_d = tables.transmittance_up_diffuse
    return (
        t_d * tables.direct_irradiance_normal_w_m2_nm,
        t_d * tables.sky_radiance_coeff_w_m2_sr_nm,
    )


def _coupling(tables: AtmosphereTables, environment: Environment) -> tuple[FloatArray, FloatArray]:
    """``(T_dir dL_sky, t_d dL_sky)``, the coupled sky increment as the sensor sees it.

    With line products these are the means of the products, from the series in
    ``r - r0`` (``r`` the environment's ``<K_bounce>``), not products of band values.
    """
    lines = tables.line_products
    if lines is None:
        increment = environment.sky_increment_w_m2_sr_nm
        return tables.transmittance_up * increment, tables.transmittance_up_diffuse * increment
    mean = np.vstack([environment.k_dir, *environment.k_sky])
    step = _bounced(environment.k_sky, tables) - lines.reference_reflectance
    powers = step ** np.arange(len(lines.coupling_direct))[:, np.newaxis]
    return (
        np.einsum("mkn,mn,kn->n", lines.coupling_direct, powers, mean),
        np.einsum("mkn,mn,kn->n", lines.coupling_diffuse, powers, mean),
    )


def assemble_block(
    block: TransferBlock, tables: AtmosphereTables, environment: Environment
) -> RadianceBlock:
    """Second pass: at-sensor radiance of one block.

    Equation (ADR-0001, Amendment 1)::

        L = L_path + (T E_dir) K_dir + sum_j (T E_sky_j) K_sky_j + T_dir dL_sky K_bounce
            + (t_d E_dir) <K_dir> + sum_j (t_d E_sky_j) <K_sky_j> + t_d dL_sky <K_bounce>

    ``(T E)`` are the two-way fields of the tables.

    Args:
        block: scene transfer.
        tables: the tables the environment was formed with (checked by content hash).
        environment: from :meth:`EnvironmentAccumulator.finalize` or :func:`environment_from`.

    Returns:
        Radiance, W m^-2 sr^-1 nm^-1, on the tables' grid.

    Raises:
        AssemblyMismatchError: other tables than the environment's, a block outside the image,
            or sky bases or a grid that do not fit.

    Validity: one environment for the whole image rather than the point-spread function; the
    ``t_d`` and coupling terms are products of band values, exact only without gas line
    structure, unless the tables carry line products. Reference: ADR-0001, Amendment 1.
    """
    if tables.content_hash() != environment.tables_sha256:
        raise AssemblyMismatchError("the environment was formed with other tables")
    rows, cols = block.shape
    if (
        block.row_offset + rows > environment.image_shape[0]
        or block.col_offset + cols > environment.image_shape[1]
    ):
        raise AssemblyMismatchError("the block is outside the environment's image")
    k_dir, *k_sky = _to_tables_grid(block, tables)
    seen_direct, seen_diffuse = _coupling(tables, environment)
    adjacent_direct, adjacent_sky = _adjacency_products(tables)
    around = adjacent_direct * environment.k_dir + seen_diffuse * _bounced(
        environment.k_sky, tables
    )
    for product, mean in zip(adjacent_sky, environment.k_sky, strict=True):
        around = around + product * mean
    radiance: FloatArray = k_dir * tables.two_way_direct_w_m2_nm
    for k, two_way in zip(k_sky, tables.two_way_sky_w_m2_sr_nm, strict=True):
        radiance += k * two_way
    radiance += _bounced(k_sky, tables) * seen_direct
    radiance += tables.path_radiance_w_m2_sr_nm + around
    return RadianceBlock(
        wavelength_nm=tables.grid.wavelength_nm,
        radiance_w_m2_sr_nm=radiance,
        row_offset=block.row_offset,
        col_offset=block.col_offset,
        provenance=environment.provenance,
    )


def assemble_radiance(
    transfer: TransferBlock,
    tables: AtmosphereTables,
    *,
    environment: Environment | MeanTransfer | ReflectanceBackground | None = None,
    image_extent_m: tuple[float, float] | None = None,
    warnings: Iterable[Issue] = (),
) -> RadianceBlock:
    """Both passes for an image that is one block (offset zero).

    For tiled images use :class:`EnvironmentAccumulator` and :func:`assemble_block`, which
    give the same result.

    Args:
        transfer: the whole image.
        tables: the atmosphere tables.
        environment: the surroundings, or a prepared :class:`Environment`; ``None`` takes the
            image's own mean.
        image_extent_m: ``(height, width)`` on the ground, metres; used only with the image's
            own mean, see :meth:`EnvironmentAccumulator.finalize`.
        warnings: warnings to carry into the provenance; a prepared :class:`Environment`
            already carries its own.

    Raises:
        AssemblyMismatchError: a non-zero offset, or as for the two passes.
        UnphysicalEnvironmentError: ``s <K_bounce> >= 1``.
    """
    if transfer.row_offset or transfer.col_offset:
        raise AssemblyMismatchError("assemble_radiance takes a whole image at offset (0, 0)")
    if environment is None:
        accumulator = EnvironmentAccumulator(transfer.shape)
        accumulator.add(transfer)
        terms = accumulator.finalize(tables, image_extent_m=image_extent_m, warnings=warnings)
    elif isinstance(environment, Environment):
        terms = environment
    else:
        terms = environment_from(tables, environment, image_shape=transfer.shape, warnings=warnings)
    return assemble_block(transfer, tables, terms)
