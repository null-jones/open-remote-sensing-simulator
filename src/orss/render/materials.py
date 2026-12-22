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

Anything else (dispersion, wavelength-dependent roughness, exact conductor Fresnel, media) does
not fit and is refused.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.errors import RenderError
from orss.render.gloss import TABLE_SIZE, diffuse_table

__all__ = [
    "BiLambertian",
    "Curve",
    "Gloss",
    "Lambertian",
    "Material",
    "MaterialTable",
    "Mixture",
    "Texture",
    "constant_curve",
    "sample_texture",
]

FloatArray = NDArray[np.float64]

LAMBERT, LEAF, GLOSS = 0, 1, 2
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


Material = Lambertian | BiLambertian | Mixture | Gloss


@dataclass(eq=False)
class MaterialTable:
    """Materials packed into arrays for vectorised shading."""

    materials: Sequence[Material]
    #: a name per material, for error messages
    names: Sequence[str] | None = None

    def __post_init__(self) -> None:
        n = len(self.materials)
        self.kind = np.zeros(n, np.int8)
        self.first = np.zeros(n, np.int64)
        self.second = np.full(n, NO_SYMBOL, np.int64)
        self.alpha = np.zeros(n, np.float32)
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
        self.curves: list[Curve] = []
        self._symbols: dict[str, int] = {}
        self._uses: list[str] = []  # who first used each symbol
        self._names = list(self.names or [f"material_{i}" for i in range(n)])
        for i, material in enumerate(self.materials):
            self._pack(i, material)
            if isinstance(material, Gloss):
                f0 = material.f0.values[np.isfinite(material.f0.values)]
                self.f0_max[i] = float(f0.max(initial=0.0))
                g, norm = diffuse_table(float(material.alpha), float(self.f0_max[i]))
                self.gloss_row[i] = len(tables)
                tables.append(g)
                norms.append(norm)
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
        else:
            raise RenderError(
                f"material {type(material).__name__!r} is not supported; use Lambertian, "
                "BiLambertian, Mixture or Gloss"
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
