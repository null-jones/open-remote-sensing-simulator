"""The materials the path-history renderer handles.

Every material is a sum of terms, each a wavelength-independent factor times a spectrum, so a
path can be traced once and the spectra multiplied in afterwards (spike S1d). A spectrum is a
:class:`Curve`; curves with equal keys share one *symbol*, a row of the spectra table.

* :class:`Lambertian`: ``f = s rho / pi``, ``s`` an optional greyscale map with ``s rho <= 1``.
  Reflects from whichever side is hit (opaque, two-sided).
* :class:`BiLambertian`: a thin leaf, ``rho/pi`` to the side the light came from and ``tau/pi``
  to the other, ``rho + tau <= 1``.
* :class:`Mixture`: ``f = ((1 - m) rho_1 + m rho_2) / pi``, ``m`` a number or a map.
* :class:`Gloss`: an isotropic GGX lobe with Schlick's Fresnel term over a diffuse substrate
  that gets what the lobe leaves it,
  ``f = D G (F0 (1 - s) + s) / (4 cos_i cos_o) + rho g(cos_i) g(cos_o) / (pi n)``,
  ``s = (1 - wo.h)^5``; ``g`` and ``n`` are in :mod:`orss.render.gloss` (Schlick, Comput. Graph.
  Forum 13, 233, 1994; Walter et al., EGSR 2007, eqs. 33-34).

* :class:`Specular`: Fresnel reflection on a rough surface, for bare metal and for panes of
  glass over a dark interior, tabulated at angle nodes (:mod:`orss.render.specular`).

Anything else (dispersive refraction, wavelength-dependent roughness, media) does not fit and is
refused.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.errors import RenderError
from orss.render.fresnel import ANGLE_NODES, node_reflectance, node_slab
from orss.render.gloss import TABLE_SIZE, diffuse_table
from orss.render.optical_constants import OpticalConstants
from orss.render.specular import (
    CAUSTIC_ALPHA,
    lost_albedo_table,
    mean_reflectance,
    multiple_cdf,
)

__all__ = [
    "BiLambertian",
    "Curve",
    "Gloss",
    "Lambertian",
    "Material",
    "MaterialTable",
    "Mixture",
    "Specular",
    "Texture",
    "constant_curve",
    "mixed_curve",
    "sample_texture",
]

FloatArray = NDArray[np.float64]

LAMBERT, LEAF, GLOSS, SPECULAR = 0, 1, 2, 3
NO_SYMBOL = -1
"""The white term of the gloss lobe: a spectrum identically 1."""
MAX_SYMBOLS = 65_535
MIN_ALPHA = 0.01
NOISE_FLOOR = 0.05
"""Negative values no larger than this are read as 0 (measurement noise)."""


@dataclass(frozen=True, eq=False)
class Curve:
    """A spectrum: ``values`` at ``wavelength_nm``, or one value everywhere.

    Linearly interpolated, never extrapolated: outside its range, and where the table holds NaN
    (missing data), the value is NaN.
    """

    key: str
    wavelength_nm: FloatArray | None
    values: FloatArray

    def __post_init__(self) -> None:
        values = np.atleast_1d(np.array(self.values, np.float64))
        # measurement noise makes some dark transmittances slightly negative: they are zero
        values[(values < 0) & (values >= -NOISE_FLOOR)] = 0.0
        finite = values[~np.isnan(values)]
        if finite.size and (finite.min() < 0 or finite.max() > 1):
            raise RenderError(f"{self.key}: reflectance and transmittance must lie in [0, 1]")
        object.__setattr__(self, "values", values)
        if self.wavelength_nm is None:
            if values.shape != (1,):
                raise RenderError(f"{self.key}: a constant curve has one value")
            return
        wavelength = np.array(self.wavelength_nm, np.float64)
        if wavelength.shape != values.shape or np.any(np.diff(wavelength) <= 0):
            raise RenderError(
                f"{self.key}: wavelength_nm must be strictly increasing, one for each value"
            )
        object.__setattr__(self, "wavelength_nm", wavelength)

    def same_values(self, other: Curve) -> bool:
        """Whether both are the same function: same wavelengths and values (NaN equal NaN)."""
        if (self.wavelength_nm is None) != (other.wavelength_nm is None):
            return False
        if self.wavelength_nm is not None and not np.array_equal(
            self.wavelength_nm, np.asarray(other.wavelength_nm)
        ):
            return False
        return np.array_equal(self.values, other.values, equal_nan=True)

    def evaluate(self, wavelength_nm: ArrayLike) -> FloatArray:
        """Values at ``wavelength_nm`` (nm); NaN where unknown."""
        wanted = np.asarray(wavelength_nm, np.float64)
        if self.wavelength_nm is None:
            return np.full(wanted.shape, self.values[0])
        out: FloatArray = np.interp(
            wanted, self.wavelength_nm, self.values, left=np.nan, right=np.nan
        )
        return out


def constant_curve(value: float) -> Curve:
    """A grey spectrum."""
    return Curve(f"constant:{value!r}", None, np.array([value]))


@dataclass(frozen=True, eq=False)
class Texture:
    """A greyscale map over a surface's (u, v): row 0 is v = 1, column 0 is u = 0; repeats.

    ``values`` are the texels, ``(height, width)``. With ``table`` they are 8-bit levels and a
    texel stands for ``table[level]``: one decoded image then serves every use of it, and takes
    a byte a texel.
    """

    values: np.ndarray
    table: NDArray[np.float32] | None = None
    #: the largest value any texel stands for
    peak: float = field(init=False)

    def __post_init__(self) -> None:
        if self.table is None:
            values = np.array(self.values, np.float32)
        else:
            values = np.asarray(self.values)
            table = np.array(self.table, np.float32)
            if values.dtype != np.uint8 or table.shape != (256,):
                raise RenderError("a texture with a table needs uint8 texels and 256 entries")
            if not np.isfinite(table).all() or table.min() < 0:
                raise RenderError("a texture's values must be finite and not negative")
            object.__setattr__(self, "table", table)
        if values.ndim != 2 or not values.size or not np.isfinite(values).all():
            raise RenderError("a texture must be a finite (height, width) array")
        if values.min() < 0:
            raise RenderError("a texture's values must not be negative")
        object.__setattr__(self, "values", values)
        levels = values if self.table is None else self.table[np.unique(values)]
        object.__setattr__(self, "peak", float(levels.max()))


def sample_texture(texture: Texture, uv: np.ndarray) -> NDArray[np.float32]:
    """Bilinear look-up at ``(n, 2)`` texture coordinates, repeating outside [0, 1]."""
    values, table = texture.values, texture.table
    height, width = values.shape
    x = uv[:, 0].astype(np.float64) * width - 0.5
    y = (1.0 - uv[:, 1].astype(np.float64)) * height - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    c0, r0 = x0.astype(np.int64) % width, y0.astype(np.int64) % height
    c1, r1 = (c0 + 1) % width, (r0 + 1) % height

    def at(r: np.ndarray, c: np.ndarray) -> NDArray[np.float32]:
        out: NDArray[np.float32] = values[r, c] if table is None else table[values[r, c]]
        return out

    top = at(r0, c0) * (1 - fx) + at(r0, c1) * fx
    bottom = at(r1, c0) * (1 - fx) + at(r1, c1) * fx
    out: NDArray[np.float32] = (top * (1 - fy) + bottom * fy).astype(np.float32)
    return out


def mixed_curve(paint: Curve, dirt: Curve, amount: float) -> Curve:
    """``(1 - amount) paint + amount dirt`` per wavelength, unknown (NaN) where either
    spectrum with a share is.

    For opaque Lambertian materials in fixed shares, the radiance is linear in each bounce's
    reflectance and the choices at different bounces are independent, so reflecting with this
    mean gives the same expected radiance as choosing one of the two for each path, without
    the noise of choosing.
    """
    if amount <= 0:
        return paint
    if amount >= 1:
        return dirt
    key = f"mix:{paint.key}:{amount!r}:{dirt.key}"
    grids = [c.wavelength_nm for c in (paint, dirt) if c.wavelength_nm is not None]
    if not grids:
        return Curve(key, None, (1 - amount) * paint.values + amount * dirt.values)
    grid = np.unique(np.concatenate(grids))
    grid = grid[(grid >= max(g[0] for g in grids)) & (grid <= min(g[-1] for g in grids))]
    if not grid.size:  # no wavelength in common: unknown everywhere
        grid, values = grids[0], np.full(grids[0].shape, np.nan)
    else:
        values = (1 - amount) * paint.evaluate(grid) + amount * dirt.evaluate(grid)
    return Curve(key, grid, values)


@dataclass(frozen=True, eq=False)
class Lambertian:
    """Opaque diffuse reflector, optionally scaled by a greyscale map."""

    reflectance: Curve
    scale: Texture | None = None


@dataclass(frozen=True, eq=False)
class BiLambertian:
    """A thin diffuse leaf with its own reflectance and transmittance."""

    reflectance: Curve
    transmittance: Curve


@dataclass(frozen=True, eq=False)
class Mixture:
    """Two diffuse materials mixed below the pixel, ``weight`` of the second (0 to 1). ``scale``
    multiplies the reflectance of the first only (a brick pattern beside its windows)."""

    first: Curve
    second: Curve
    weight: float | Texture
    scale: Texture | None = None


@dataclass(frozen=True, eq=False)
class Gloss:
    """A diffuse substrate under Schlick GGX gloss (:mod:`orss.render.gloss`); ``alpha`` is the
    roughness, ``f0`` the normal reflectance. Coupled so that it never reflects more than it
    receives, at any angle."""

    diffuse: Curve
    f0: Curve
    alpha: float
    #: a map over the substrate only; the lobe is not changed by it
    scale: Texture | None = None
    #: what the surface-reflectance truth reads, if not the substrate: of a coated paint its
    #: whole reflectance (:mod:`orss.render.coat`)
    albedo: Curve | None = None
    #: the factor on the lobe: the share of the surface that no dirt covers
    clear: float = 1.0
    #: the part of ``albedo`` that is the lobe's: no map over the substrate changes it
    coat_albedo: float = 0.0
    #: what a path meets after a diffuse bounce, of a coat smoother than CAUSTIC_ALPHA
    rough: Gloss | None = None


@dataclass(frozen=True, eq=False)
class Specular:
    """A Fresnel surface with GGX roughness: bare metal, or a pane over an interior.

    Attributes:
        key: names the spectra; two materials with one key must be equal.
        wavelength_nm: the grid of the spectra, nm, strictly increasing.
        reflectance_nodes: ``(24, wavelengths)``, the reflectance at each angle node, fractions.
        alpha: GGX roughness: 0 (perfectly smooth) or [0.01, 1]. Between the two the lobe
            and the sun's disc are of like width, which neither way of sampling handles.
        transmittance_nodes: of a pane, as ``reflectance_nodes``; None for an opaque surface.
        interior: the reflectance behind a pane; None exactly when opaque.

    Node values must lie in [0, 1] (to 1e-9); NaN marks a missing value.
    """

    key: str
    wavelength_nm: FloatArray
    reflectance_nodes: FloatArray
    alpha: float
    transmittance_nodes: FloatArray | None = None
    interior: Curve | None = None

    def __post_init__(self) -> None:
        wavelength = np.array(self.wavelength_nm, np.float64)
        shape = (ANGLE_NODES, wavelength.size)
        if (self.transmittance_nodes is None) != (self.interior is None):
            raise RenderError(f"{self.key}: a pane needs both transmittance_nodes and interior")
        for name in ("reflectance_nodes", "transmittance_nodes"):
            value = getattr(self, name)
            if value is None:
                continue
            table = np.array(value, np.float64)
            if table.shape != shape:
                raise RenderError(f"{self.key}: {name} must have shape {shape}, got {table.shape}")
            _check_fractions(table, f"{self.key}: {name}")
            object.__setattr__(self, name, table)
        if self.transmittance_nodes is not None:
            total = self.reflectance_nodes + self.transmittance_nodes
            if np.nanmax(total, initial=0.0) > 1 + 1e-9:
                raise RenderError(f"{self.key}: reflectance plus transmittance exceeds 1")
        object.__setattr__(self, "wavelength_nm", wavelength)

    @classmethod
    def metal(
        cls, key: str, constants: OpticalConstants, alpha: float, wavelength_nm: ArrayLike
    ) -> Specular:
        """A bare metal (or any opaque smooth solid) from its refractive index."""
        wavelength = np.array(wavelength_nm, np.float64)
        n, k = constants.evaluate(wavelength)
        return cls(key, wavelength, node_reflectance(n, k), alpha)

    @classmethod
    def pane(
        cls,
        key: str,
        constants: OpticalConstants,
        alpha: float,
        wavelength_nm: ArrayLike,
        *,
        thickness_mm: float,
        interior: Curve,
    ) -> Specular:
        """A pane of ``thickness_mm`` over a diffuse ``interior``, opaque to rays."""
        wavelength = np.array(wavelength_nm, np.float64)
        n, k = constants.evaluate(wavelength)
        reflected, through = node_slab(wavelength, n, k, thickness_mm)
        return cls(key, wavelength, reflected, alpha, through, interior)

    def mean_reflectance(self) -> FloatArray:
        """``2 int F mu dmu``, the reflectance for diffuse light, on :attr:`wavelength_nm`."""
        return mean_reflectance(self.reflectance_nodes)

    def normal_incidence(self) -> Curve:
        """The reflectance for view and light both head-on, the interior included.

        For a pane ``R0 + T0^2 rho / (1 - rho Rm)``, on the grid of the material and that of
        the interior together, within the material's range.
        """
        wavelength = self.wavelength_nm
        if self.interior is None or self.transmittance_nodes is None:
            return Curve(f"{self.key}:normal_incidence", wavelength, self.reflectance_nodes[-1])
        both = _union_grid(wavelength, self.interior)
        rho = self.interior.evaluate(both)
        reflected, through, inner = (
            np.interp(both, wavelength, values)
            for values in (
                self.reflectance_nodes[-1],
                self.transmittance_nodes[-1],
                self.mean_reflectance(),
            )
        )
        value = reflected + through**2 * rho / (1.0 - rho * inner)
        return Curve(f"{self.key}:normal_incidence", both, np.clip(value, 0.0, 1.0))


def _union_grid(wavelength: FloatArray, curve: Curve) -> FloatArray:
    """``wavelength`` with the curve's own wavelengths inside its range."""
    own = curve.wavelength_nm
    if own is None:
        return wavelength
    inside = own[(own >= wavelength[0]) & (own <= wavelength[-1])]
    return np.union1d(wavelength, inside)


def _check_fractions(values: np.ndarray, what: str) -> None:
    """Refuse values outside [0, 1] (to 1e-9) and infinities; NaN (missing) passes."""
    bad = np.isinf(values) | (values < -1e-9) | (values > 1 + 1e-9)
    if bad.any():
        worst = values[bad][0]
        raise RenderError(f"{what} must lie in [0, 1] (NaN where missing), got {worst:g}")


Material = Lambertian | BiLambertian | Mixture | Gloss | Specular


@dataclass(eq=False)
class MaterialTable:
    """Materials packed into arrays for vectorised shading."""

    materials: Sequence[Material]
    #: a name per material, for error messages
    names: Sequence[str] | None = None

    def __post_init__(self) -> None:
        given = len(self.materials)
        # after a diffuse bounce a sharp Fresnel surface is traced with a rougher twin
        # (ADR-0004, section 2); twins follow the materials in every array below
        sharp = [
            i
            for i, x in enumerate(self.materials)
            if (isinstance(x, Specular) and x.alpha < CAUSTIC_ALPHA)
            or (isinstance(x, Gloss) and x.rough is not None)
        ]
        packed: list[Material] = list(self.materials)
        for i in sharp:
            twin = self.materials[i]
            if isinstance(twin, Gloss):
                assert twin.rough is not None  # noqa: S101 - by the filter above
                packed.append(twin.rough)
            else:
                assert isinstance(twin, Specular)  # noqa: S101 - by the filter above
                packed.append(replace(twin, alpha=CAUSTIC_ALPHA))
        n = len(packed)
        self.caustic_twin = np.arange(n)
        self.caustic_twin[sharp] = np.arange(given, n)
        self.kind = np.zeros(n, np.int8)
        self.first = np.zeros(n, np.int64)
        self.second = np.full(n, NO_SYMBOL, np.int64)
        self.alpha = np.zeros(n, np.float32)
        self.lobe = np.ones(n, np.float32)  # gloss: the factor on the lobe
        self.has_coat = any(isinstance(m, Gloss) and m.albedo is not None for m in packed)
        self.mix = np.zeros(n, np.float32)
        self.mix_texture = np.full(n, -1, np.int64)
        self.scale_texture = np.full(n, -1, np.int64)
        self.tint_texture = np.full(n, -1, np.int64)  # a mixture's scale: the first spectrum's
        self.textures: list[Texture] = []
        self._texture_index: dict[tuple[int, bytes | None], int] = {}
        # gloss: the largest f0 each material was built for, and its substrate weighting
        self.f0_max = np.zeros(n)
        self.gloss_row = np.zeros(n, np.int64)
        tables: list[np.ndarray] = []
        norms: list[float] = []
        # Fresnel surfaces: the symbols of each one's node spectra
        self.spec_row = np.zeros(n, np.int64)
        specular = sum(isinstance(m, Specular) for m in packed)
        self.has_specular = specular > 0
        self.node_reflect = np.full((specular, ANGLE_NODES), NO_SYMBOL, np.int64)
        self.node_through = np.full((specular, ANGLE_NODES), NO_SYMBOL, np.int64)
        self.interior_symbol = np.full(specular, NO_SYMBOL, np.int64)
        self.multiple_symbol = np.full(specular, NO_SYMBOL, np.int64)
        self.multiple_cdf = np.zeros((specular, TABLE_SIZE))
        self.interior_scale = np.ones(specular)
        self._n_specular = 0
        self.curves: list[Curve] = []
        self._symbols: dict[str, int] = {}
        self._uses: list[str] = []  # who first used each symbol
        self._names = list(self.names or [f"material_{i}" for i in range(given)])
        self._names += [self._names[i] for i in sharp]
        # twins last, after the other Fresnel surfaces: no other symbol number moves
        order = sorted(range(n), key=lambda i: (i >= given, isinstance(packed[i], Specular)))
        for i in order:
            material = packed[i]
            if isinstance(material, Specular):
                g, norm = lost_albedo_table(float(material.alpha))
                self.gloss_row[i] = len(tables)
                tables.append(g)
                norms.append(norm)
                self._pack_specular(i, material, g, norm)
                continue
            self._pack(i, material)
            if isinstance(material, Gloss):
                f0 = material.f0.values[np.isfinite(material.f0.values)]
                self.f0_max[i] = float(f0.max(initial=0.0))
                g, norm = diffuse_table(float(material.alpha), float(self.f0_max[i]))
                self.gloss_row[i] = len(tables)
                tables.append(g)
                norms.append(norm)
        #: the symbol the surface-reflectance truth reads as each material's first spectrum
        self.truth_first = self.first.copy()
        #: of a coat, the symbol of the constant its lobe adds to that, else NO_SYMBOL
        self.coat_symbol = np.full(n, NO_SYMBOL, np.int64)
        for i, material in enumerate(packed):
            if isinstance(material, Gloss) and material.albedo is not None:
                whole, lobe = material.albedo, material.coat_albedo
                under = Curve(
                    f"{whole.key}:under:{lobe!r}",
                    whole.wavelength_nm,
                    np.clip(whole.values - lobe, 0.0, 1.0),
                )
                self.truth_first[i] = self._symbol(i, "reflectance", under)
                if lobe > 0:
                    self.coat_symbol[i] = self._symbol(i, "coat", constant_curve(lobe))
        self.gloss_g = np.array(tables).reshape(len(tables), TABLE_SIZE)
        self.gloss_norm = np.array(norms)

    def _symbol(self, i: int, role: str, curve: Curve) -> int:
        use = f"the {role} of material {self._names[i]!r}"
        symbol = self._symbols.get(curve.key)
        if symbol is not None and not self.curves[symbol].same_values(curve):
            raise RenderError(
                f"two different spectra have the key {curve.key!r}: {self._uses[symbol]} and "
                f"{use}. A key names one spectrum; give the resolver's curves distinct keys"
            )
        if symbol is None:
            symbol = self._symbols[curve.key] = len(self.curves)
            self.curves.append(curve)
            self._uses.append(use)
            if len(self.curves) > MAX_SYMBOLS:
                raise RenderError(f"a scene may use at most {MAX_SYMBOLS} distinct spectra")
        return symbol

    def _pack_specular(self, i: int, material: Specular, g: np.ndarray, norm: float) -> None:
        if material.alpha != 0 and not MIN_ALPHA <= material.alpha <= 1:
            raise RenderError(
                f"specular alpha must be 0 (perfectly smooth) or lie in [{MIN_ALPHA}, 1]: "
                f"{material.alpha}. Between 0 and {MIN_ALPHA} the lobe is about as narrow as the "
                "sun's disc, which neither way of sampling handles without very bright noise"
            )
        row = self.spec_row[i] = self._n_specular
        self._n_specular += 1
        self.kind[i] = SPECULAR
        self.alpha[i] = material.alpha
        if norm > 1e-6:
            self.multiple_cdf[row] = multiple_cdf(g)
        key, wavelength = material.key, material.wavelength_nm

        def symbol(role: str, values: np.ndarray) -> int:
            curve = Curve(f"{key}:{role}", wavelength, np.clip(values, 0.0, 1.0))
            return self._symbol(i, role, curve)

        for node in range(ANGLE_NODES):
            self.node_reflect[row, node] = symbol(f"R{node}", material.reflectance_nodes[node])
        mean = material.mean_reflectance()
        if material.transmittance_nodes is not None and material.interior is not None:
            self._pack_interior(i, row, material, mean, symbol)
        lost = mean**2 * (1 - norm) / np.maximum(1 - mean * norm, 1e-12)
        self.multiple_symbol[row] = symbol(f"multiple:{material.alpha!r}", lost)
        # what the surface-reflectance truth reads
        self.first[i] = self._symbol(i, "normal_incidence", material.normal_incidence())

    def _pack_interior(
        self,
        i: int,
        row: int,
        material: Specular,
        mean: np.ndarray,
        symbol: Callable[[str, np.ndarray], int],
    ) -> None:
        """The pane's interior, ``T(o) T(i) rho / (1 - rho Rm)``, as ``c`` times three spectra
        in [0, 1]: ``T / sqrt(c (1 - Rm))`` twice and ``rho (1 - Rm) / (1 - rho Rm)``. ``c``,
        at least 1, does not depend on wavelength (it is above 1 only for indices below
        about 1.5)."""
        interior, through = material.interior, material.transmittance_nodes
        assert interior is not None  # noqa: S101
        assert through is not None  # noqa: S101
        passed = np.maximum(1.0 - mean, 1e-12)
        ratio = through**2 / passed
        scale = max(1.0, float(np.max(ratio[np.isfinite(ratio)], initial=0.0)))
        self.interior_scale[row] = scale
        for node in range(ANGLE_NODES):
            values = through[node] / np.sqrt(scale * passed)
            self.node_through[row, node] = symbol(f"T{node}", values)
        wavelength = _union_grid(material.wavelength_nm, interior)
        rho = interior.evaluate(wavelength)
        inner = np.interp(wavelength, material.wavelength_nm, mean)
        value = rho * (1.0 - inner) / np.maximum(1.0 - rho * inner, 1e-12)
        curve = Curve(f"{material.key}:interior", wavelength, np.clip(value, 0.0, 1.0))
        self.interior_symbol[row] = self._symbol(i, "interior", curve)

    def _texture(self, texture: Texture) -> int:
        # the same texels read the same way are sampled once per batch of hits
        key = (id(texture.values), None if texture.table is None else texture.table.tobytes())
        if key not in self._texture_index:
            self._texture_index[key] = len(self.textures)
            self.textures.append(texture)
        return self._texture_index[key]

    def _pack(self, i: int, material: Material) -> None:
        if isinstance(material, Lambertian):
            self.first[i] = self._symbol(i, "reflectance", material.reflectance)
            if material.scale is not None:
                self.scale_texture[i] = self._texture(material.scale)
        elif isinstance(material, BiLambertian):
            self.kind[i] = LEAF
            self.first[i] = self._symbol(i, "reflectance", material.reflectance)
            self.second[i] = self._symbol(i, "transmittance", material.transmittance)
        elif isinstance(material, Mixture):
            self.first[i] = self._symbol(i, "first spectrum", material.first)
            self.second[i] = self._symbol(i, "second spectrum", material.second)
            if material.scale is not None:
                self.tint_texture[i] = self._texture(material.scale)
            if isinstance(material.weight, Texture):
                if material.weight.peak > 1:
                    raise RenderError("a mixture's weight map must lie in [0, 1]")
                self.mix_texture[i] = self._texture(material.weight)
            else:
                if not 0 <= material.weight <= 1:
                    raise RenderError(f"a mixture's weight must lie in [0, 1]: {material.weight}")
                self.mix[i] = material.weight
        elif isinstance(material, Gloss):
            if not MIN_ALPHA <= material.alpha <= 1:
                raise RenderError(f"gloss alpha must lie in [{MIN_ALPHA}, 1]: {material.alpha}")
            self.kind[i] = GLOSS
            self.first[i] = self._symbol(i, "diffuse reflectance", material.diffuse)
            self.second[i] = self._symbol(i, "f0", material.f0)
            self.alpha[i] = material.alpha
            if not 0 <= material.clear <= 1:
                raise RenderError(f"gloss clear must lie in [0, 1]: {material.clear}")
            self.lobe[i] = material.clear
            if material.scale is not None:
                self.tint_texture[i] = self._texture(material.scale)
        else:
            raise RenderError(
                f"material {type(material).__name__!r} is not supported; use Lambertian, "
                "BiLambertian, Mixture, Gloss or Specular"
            )

    @property
    def n_symbols(self) -> int:
        """Rows of the spectra table."""
        return len(self.curves)

    def spectra(self, wavelength_nm: ArrayLike) -> FloatArray:
        """``(n_symbols, n)`` at ``wavelength_nm``, checked: see :meth:`check_spectra`."""
        out = np.array([c.evaluate(wavelength_nm) for c in self.curves])
        out = out.reshape(len(self.curves), -1)
        self.check_spectra(out)
        return out

    def check_spectra(self, spectra: np.ndarray) -> None:
        """Refuse spectra that break energy conservation at any wavelength.

        ``rho + tau <= 1`` for leaves; ``s rho <= 1`` for scaled materials (the product cannot be
        clipped afterwards: it would not be linear in ``rho``). NaN (missing) passes.
        """
        if spectra.shape[0] != self.n_symbols:
            raise RenderError(f"spectra needs {self.n_symbols} rows, one for each symbol")
        finite = np.nan_to_num(spectra)
        if finite.size and (finite.min() < 0 or finite.max() > 1):
            raise RenderError("spectra must lie in [0, 1]")
        for i in range(len(self.materials)):
            if self.kind[i] == LEAF:
                total = finite[self.first[i]] + finite[self.second[i]]
                if total.max(initial=0) > 1 + 1e-6:
                    raise RenderError(
                        f"leaf reflectance plus transmittance reaches {total.max():.6g}; "
                        "it must not exceed 1"
                    )
            if self.kind[i] == GLOSS:
                peak = finite[self.second[i]].max(initial=0)
                if peak > self.f0_max[i] + 1e-6:
                    raise RenderError(
                        f"a gloss f0 spectrum reaches {peak:.6g} but the material was built "
                        f"for at most {self.f0_max[i]:.6g}; build the scene again with it"
                    )
            scaled = max(self.scale_texture[i], self.tint_texture[i])
            if scaled >= 0:
                scale = self.textures[scaled].peak
                peak = scale * finite[self.first[i]].max(initial=0)
                if peak > 1 + 1e-6:
                    raise RenderError(
                        f"a scale map makes the reflectance reach {peak:.6g}; "
                        "scale times reflectance must not exceed 1"
                    )
