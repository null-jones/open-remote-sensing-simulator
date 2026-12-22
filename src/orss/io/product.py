"""The in-memory product: an ordered set of named, typed layers that share rows and columns.

A :class:`Product` carries every output of a simulation (radiance cubes, reflectance truth,
the renderer's transfer cubes, digital numbers, label masks) together with its
:class:`~orss.io.provenance.Provenance`. Array conventions:

* a layer is ``(rows, cols)`` or ``(rows, cols, bands)``; row 0 is the top (first) image
  line, column 0 the left (first) sample;
* all layers of a product share ``rows`` and ``cols``; band counts may differ;
* spectral layers carry a :class:`BandTable` (centre and FWHM in nm, optional names);
* arrays are stored read-only; their dtype is never changed;
* missing values are NaN in float layers and a stated integer (``nodata``) in integer
  layers; never a float sentinel.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import InitVar, dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.errors import InvalidProductError, MissingProvenanceError
from orss.io._json import JSONValue, check_text, freeze_json
from orss.io.provenance import Provenance

if TYPE_CHECKING:
    from orss.core import BandSet, SpectralGrid

__all__ = [
    "ALLOWED_DTYPES",
    "LAYER_NAME_PATTERN",
    "UNITS",
    "BandTable",
    "Layer",
    "LayerKind",
    "LayerSource",
    "Product",
    "ProductSource",
    "check_layer_metadata",
    "check_layer_name",
    "check_layer_source",
    "read_block_checked",
    "require_provenance",
]

LAYER_NAME_PATTERN = re.compile(r"[a-z][a-z0-9_]{0,62}")
"""Layer names: a lowercase letter, then lowercase letters, digits or ``_``; 1-63 characters.

Names become directory and file names (Zarr arrays, ENVI files), so the rule admits no
separators, dots, spaces or case differences."""

MAX_BAND_NAME_LENGTH = 64
MAX_DESCRIPTION_LENGTH = 1024
_BAND_NAME_FORBIDDEN = frozenset("{},;")


class LayerKind(StrEnum):
    """What a layer holds. The kind constrains its unit, dtype and shape (see ``KIND_RULES``)."""

    RADIANCE = "radiance"
    """Spectral radiance, W m-2 sr-1 nm-1."""
    REFLECTANCE = "reflectance"
    """Reflectance factor, fraction 0-1."""
    TRANSFER = "transfer"
    """Renderer scene-transfer cube (ADR-0001): ``K_dir`` in sr-1 per unit irradiance, or a
    dimensionless ``K_sky,j`` per unit sky radiance."""
    DIGITAL_NUMBER = "digital_number"
    """Quantised sensor output, DN."""
    MASK = "mask"
    """Labels or flags: class ids, instance ids, validity or saturation masks."""
    TRUTH = "truth"
    """Any other ground-truth layer (abundances, heights, irradiance, angles, ...)."""
    OTHER = "other"
    """Anything else, including layers read from third-party files with unknown units."""


UNITS: Mapping[str, str] = {
    "W m-2 sr-1 nm-1": "spectral radiance",
    "W m-2 nm-1": "spectral irradiance",
    "sr-1": "radiance per unit irradiance (direct-sun transfer)",
    "1": "dimensionless: fractions, ratios, ids, flags",
    "DN": "digital number",
    "e-": "electrons",
    "m": "metres",
    "deg": "degrees",
    "K": "kelvin",
    "unknown": "unit not known (kind 'other' only, for third-party files)",
}
"""The unit vocabulary. Unit strings must be one of these keys exactly."""


@dataclass(frozen=True)
class _KindRule:
    units: frozenset[str]
    dtype_kinds: frozenset[str]  # numpy dtype.kind letters
    ndims: frozenset[int]
    needs_bands: bool


_FLOAT = frozenset("f")
_INT = frozenset("iu")
_ANY = frozenset("biuf")

KIND_RULES: Mapping[LayerKind, _KindRule] = {
    LayerKind.RADIANCE: _KindRule(frozenset({"W m-2 sr-1 nm-1"}), _FLOAT, frozenset({3}), True),
    LayerKind.REFLECTANCE: _KindRule(frozenset({"1"}), _FLOAT, frozenset({3}), True),
    LayerKind.TRANSFER: _KindRule(frozenset({"sr-1", "1"}), _FLOAT, frozenset({3}), True),
    LayerKind.DIGITAL_NUMBER: _KindRule(frozenset({"DN"}), _INT, frozenset({3}), True),
    LayerKind.MASK: _KindRule(frozenset({"1"}), _INT | frozenset("b"), frozenset({2, 3}), False),
    LayerKind.TRUTH: _KindRule(frozenset(UNITS) - {"unknown"}, _ANY, frozenset({2, 3}), False),
    LayerKind.OTHER: _KindRule(frozenset(UNITS), _ANY, frozenset({2, 3}), False),
}
"""Per kind: allowed units, dtype kinds (f float, i/u integer, b bool), dimensions, and
whether a band table is required."""

ALLOWED_DTYPES = frozenset(
    {
        "bool",
        "uint8",
        "int8",
        "uint16",
        "int16",
        "uint32",
        "int32",
        "uint64",
        "int64",
        "float32",
        "float64",
    }
)
"""Layer dtypes (either byte order). Others (float16, complex, objects, strings) are refused."""


def check_layer_name(name: object) -> str:
    """Return ``name`` if it follows :data:`LAYER_NAME_PATTERN`.

    Raises:
        InvalidProductError: otherwise, stating the rule.
    """
    if not isinstance(name, str) or not LAYER_NAME_PATTERN.fullmatch(name):
        raise InvalidProductError(
            f"invalid layer name {name!r}: use 1-63 characters, a lowercase letter first, "
            "then lowercase letters, digits or '_' (for example 'radiance' or 'k_sky_0')"
        )
    return name


def _float_tuple(values: ArrayLike, field_name: str) -> tuple[float, ...]:
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InvalidProductError(f"{field_name} must be real numbers: {exc}") from exc
    if array.ndim != 1 or array.size == 0:
        raise InvalidProductError(
            f"{field_name} must be a non-empty 1-D sequence, got shape {array.shape}"
        )
    if not (np.isfinite(array).all() and (array > 0.0).all()):
        raise InvalidProductError(f"{field_name} values must be finite and > 0")
    return tuple(float(v) for v in array)


@dataclass(frozen=True, slots=True)
class BandTable:
    """Per-band metadata of a spectral layer.

    Args:
        centre_nm: band centres, nm, finite and positive, one per band. Not required to be
            increasing (overlapping spectrometers exist).
        fwhm_nm: band full widths at half maximum, nm, finite and positive, or ``None``
            when not defined (for example the nodes of a renderer's transfer grid).
        names: band names, or ``None``: 1-64 printable ASCII characters each, without
            ``{ } , ;`` or surrounding spaces (they go into ENVI headers).
        native_gsd_m: side on the ground of each band's own pixel, m, finite and positive;
            a band coarser than the image grid holds whole blocks of one value. ``None`` when
            every band is on the grid's own pixels, or not stated.

    Raises:
        InvalidProductError: invalid values or lengths that differ.
    """

    centre_nm: tuple[float, ...]
    fwhm_nm: tuple[float, ...] | None = None
    names: tuple[str, ...] | None = None
    native_gsd_m: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        centres = _float_tuple(self.centre_nm, "band centre_nm")
        object.__setattr__(self, "centre_nm", centres)
        if self.fwhm_nm is not None:
            fwhm = _float_tuple(self.fwhm_nm, "band fwhm_nm")
            if len(fwhm) != len(centres):
                raise InvalidProductError(
                    f"band fwhm_nm has {len(fwhm)} values for {len(centres)} bands"
                )
            object.__setattr__(self, "fwhm_nm", fwhm)
        if self.native_gsd_m is not None:
            native = _float_tuple(self.native_gsd_m, "band native_gsd_m")
            if len(native) != len(centres):
                raise InvalidProductError(
                    f"band native_gsd_m has {len(native)} values for {len(centres)} bands"
                )
            object.__setattr__(self, "native_gsd_m", native)
        if self.names is not None:
            raw: object = self.names
            if isinstance(raw, str) or not isinstance(raw, Sequence):
                raise InvalidProductError("band names must be a sequence of strings")
            names = tuple(raw)
            if len(names) != len(centres):
                raise InvalidProductError(
                    f"band names has {len(names)} entries for {len(centres)} bands"
                )
            for index, band_name in enumerate(names):
                _check_band_name(band_name, index)
            object.__setattr__(self, "names", names)

    def __len__(self) -> int:
        return len(self.centre_nm)

    @classmethod
    def from_grid(cls, grid: SpectralGrid, names: Sequence[str] | None = None) -> BandTable:
        """Bands at the nodes of a wavelength grid (for example a transfer grid); no FWHM."""
        return cls(tuple(float(v) for v in grid.wavelength_nm), None, _opt_names(names))

    @classmethod
    def from_band_set(cls, band_set: BandSet, names: Sequence[str] | None = None) -> BandTable:
        """Bands of a sensor: centre = each response's centroid (``∫λR dλ / ∫R dλ``), FWHM =
        each response's FWHM; ``fwhm_nm`` is ``None`` if any response has no defined FWHM
        (a tabulated response that does not fall to half its peak on both sides)."""
        centres = tuple(float(r.centroid_nm) for r in band_set.responses)
        widths = tuple(float(w) for w in band_set.fwhm_nm)
        fwhm = widths if all(math.isfinite(w) and w > 0.0 for w in widths) else None
        return cls(centres, fwhm, _opt_names(names))

    def nearest_band(self, wavelength_nm: float) -> int:
        """Index of the band whose centre is nearest ``wavelength_nm``; on a tie, the lower
        index. Any finite positive wavelength is accepted, even outside the bands' span.

        Raises:
            InvalidProductError: a non-finite or non-positive wavelength.
        """
        if isinstance(wavelength_nm, bool) or not isinstance(wavelength_nm, int | float):
            raise InvalidProductError(f"wavelength_nm must be a number, got {wavelength_nm!r}")
        target = float(wavelength_nm)
        if not (math.isfinite(target) and target > 0.0):
            raise InvalidProductError(f"wavelength_nm must be finite and > 0, got {target!r}")
        distances = np.abs(np.asarray(self.centre_nm) - target)
        return int(np.argmin(distances))

    def to_dict(self) -> dict[str, Any]:
        """JSON form: ``{"centre_nm": [...], "fwhm_nm": [...] | null, "names": [...] | null}``,
        with ``"native_gsd_m": [...]`` only when stated."""
        native = {} if self.native_gsd_m is None else {"native_gsd_m": list(self.native_gsd_m)}
        return native | {
            "centre_nm": list(self.centre_nm),
            "fwhm_nm": None if self.fwhm_nm is None else list(self.fwhm_nm),
            "names": None if self.names is None else list(self.names),
        }

    @classmethod
    def from_dict(cls, data: object) -> BandTable:
        """Inverse of :meth:`to_dict`, strict about keys and types.

        Raises:
            InvalidProductError: on any deviation.
        """
        keys = {"centre_nm", "fwhm_nm", "names"}
        if not isinstance(data, Mapping) or set(data) - {"native_gsd_m"} != keys:
            raise InvalidProductError(
                "band table must be an object with exactly 'centre_nm', 'fwhm_nm', 'names'"
            )
        centre, fwhm, names = data["centre_nm"], data["fwhm_nm"], data["names"]
        for key, value in (("centre_nm", centre), ("fwhm_nm", fwhm), ("names", names)):
            if value is not None and not isinstance(value, list):
                raise InvalidProductError(f"band table {key} must be a list or null")
            if key != "names" and value is not None:
                for item in value:
                    if isinstance(item, bool) or not isinstance(item, int | float):
                        raise InvalidProductError(f"band table {key} must hold numbers")
        if centre is None:
            raise InvalidProductError("band table centre_nm must not be null")
        native = data.get("native_gsd_m")
        if native is not None and not (
            isinstance(native, list)
            and all(isinstance(v, int | float) and not isinstance(v, bool) for v in native)
        ):
            raise InvalidProductError("band table native_gsd_m must be a list of numbers")
        return cls(
            tuple(centre),
            None if fwhm is None else tuple(fwhm),
            names,
            None if native is None else tuple(native),
        )


def _opt_names(names: Sequence[str] | None) -> tuple[str, ...] | None:
    return None if names is None else tuple(names)


def _check_band_name(name: object, index: int) -> None:
    what = f"band name {index}"
    text = check_text(name, what, max_length=MAX_BAND_NAME_LENGTH)
    if not text.isascii() or text != text.strip() or any(ch in _BAND_NAME_FORBIDDEN for ch in text):
        raise InvalidProductError(
            f"{what} {text!r}: use printable ASCII without '{{', '}}', ',', ';' or "
            "leading/trailing spaces"
        )


def _check_nodata(nodata: object, dtype: np.dtype[Any], name: str) -> int | float | None:
    if nodata is None:
        return None
    if dtype.kind == "f":
        if isinstance(nodata, float) and math.isnan(nodata):
            return math.nan
        raise InvalidProductError(
            f"layer {name!r}: a float layer's nodata can only be NaN (missing values are NaN, "
            f"never a sentinel), got {nodata!r}"
        )
    if dtype.kind == "b":
        raise InvalidProductError(f"layer {name!r}: a bool layer cannot have a nodata value")
    if isinstance(nodata, bool) or not isinstance(nodata, int | np.integer):
        raise InvalidProductError(
            f"layer {name!r}: an integer layer's nodata must be an int, got {nodata!r}"
        )
    info = np.iinfo(dtype)
    value = int(nodata)
    if not info.min <= value <= info.max:
        raise InvalidProductError(
            f"layer {name!r}: nodata {value} is outside the range of {dtype.name} "
            f"[{info.min}, {info.max}]"
        )
    return value


_ALL = slice(None)


@dataclass(frozen=True, eq=False)
class Layer:
    """One named array of a product.

    Args:
        name: follows :data:`LAYER_NAME_PATTERN`.
        data: a NumPy array ``(rows, cols)`` or ``(rows, cols, bands)``, every dimension at
            least 1, dtype in :data:`ALLOWED_DTYPES` (either byte order). Never converted.
        kind: a :class:`LayerKind` (or its string value).
        unit: a key of :data:`UNITS` allowed for the kind.
        bands: a :class:`BandTable` of length ``bands``; required for radiance, reflectance,
            transfer and digital-number layers (which are 3-D), optional for other 3-D
            layers, and not allowed for 2-D layers.
        nodata: ``None``, NaN (float layers), or an int in the dtype's range (integer layers).
        description: free text, at most 1024 printable characters, no braces.
        copy: ``True`` (default) stores a private read-only copy, so later changes to the
            caller's array cannot reach the product. ``False`` stores a read-only *view*
            without copying (for large or memory-mapped cubes); the caller must then not
            modify the original. Either way at most one copy is made.

    Raises:
        InvalidProductError: any rule broken (the message names the layer and the rule).
    """

    name: str
    data: NDArray[Any]
    kind: LayerKind
    unit: str
    bands: BandTable | None = None
    nodata: int | float | None = None
    description: str = ""
    copy: InitVar[bool] = True

    def __post_init__(self, copy: bool) -> None:
        name = check_layer_name(self.name)
        try:
            kind = LayerKind(self.kind)
        except ValueError as exc:
            raise InvalidProductError(
                f"layer {name!r}: kind {self.kind!r} is not one of {[k.value for k in LayerKind]}"
            ) from exc
        object.__setattr__(self, "kind", kind)
        rule = KIND_RULES[kind]
        if not isinstance(self.unit, str) or self.unit not in rule.units:
            raise InvalidProductError(
                f"layer {name!r}: unit {self.unit!r} is not allowed for kind {kind.value!r}; "
                f"use one of {sorted(rule.units)}"
            )
        data = self.data
        if not isinstance(data, np.ndarray):
            raise InvalidProductError(
                f"layer {name!r}: data must be a numpy.ndarray, got {type(data).__name__}"
            )
        if data.dtype.name not in ALLOWED_DTYPES or data.dtype.fields is not None:
            raise InvalidProductError(
                f"layer {name!r}: dtype {data.dtype} is not supported; use one of "
                f"{sorted(ALLOWED_DTYPES)}"
            )
        if data.dtype.kind not in rule.dtype_kinds:
            raise InvalidProductError(
                f"layer {name!r}: kind {kind.value!r} needs a "
                f"{_kind_words(rule.dtype_kinds)} dtype, got {data.dtype.name}"
            )
        if data.ndim not in rule.ndims:
            raise InvalidProductError(
                f"layer {name!r}: kind {kind.value!r} needs "
                f"{' or '.join(f'{n}-D' for n in sorted(rule.ndims))} data "
                f"(rows, cols[, bands]), got shape {data.shape}"
            )
        if min(data.shape) < 1:
            raise InvalidProductError(
                f"layer {name!r}: every dimension must be at least 1, got shape {data.shape}"
            )
        bands = self.bands
        if bands is not None and not isinstance(bands, BandTable):
            raise InvalidProductError(
                f"layer {name!r}: bands must be a BandTable, got {type(bands).__name__}"
            )
        if data.ndim == 2 and bands is not None:
            raise InvalidProductError(f"layer {name!r}: a 2-D layer cannot have a band table")
        if rule.needs_bands and bands is None:
            raise InvalidProductError(
                f"layer {name!r}: kind {kind.value!r} needs a band table "
                "(BandTable.from_band_set, BandTable.from_grid or BandTable(centre_nm=...))"
            )
        if bands is not None and len(bands) != data.shape[2]:
            raise InvalidProductError(
                f"layer {name!r}: band table has {len(bands)} bands, data has {data.shape[2]}"
            )
        object.__setattr__(self, "nodata", _check_nodata(self.nodata, data.dtype, name))
        check_text(
            self.description,
            f"layer {name!r} description",
            max_length=MAX_DESCRIPTION_LENGTH,
            allow_empty=True,
        )
        if "{" in self.description or "}" in self.description:
            raise InvalidProductError(f"layer {name!r}: description must not contain braces")
        if copy:
            # A view of a read-only private copy: NumPy refuses to make such a view writeable
            # again (a plain read-only copy could be re-enabled with ``flags.writeable = True``).
            private = data.copy()
            private.flags.writeable = False
            stored = private.view()
        else:
            stored = data.view()
        stored.flags.writeable = False
        object.__setattr__(self, "data", stored)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(n) for n in self.data.shape)

    @property
    def dtype(self) -> np.dtype[Any]:
        return self.data.dtype

    @property
    def n_bands(self) -> int | None:
        """Number of bands of a 3-D layer, ``None`` for a 2-D layer."""
        return int(self.data.shape[2]) if self.data.ndim == 3 else None

    def read_block(self, rows: slice, cols: slice = _ALL, bands: slice = _ALL) -> NDArray[Any]:
        """The :class:`LayerSource` read: a read-only view of the selected block (no copy)."""
        if self.data.ndim == 2:
            if bands != _ALL:
                raise InvalidProductError(f"layer {self.name!r} is 2-D and has no bands to select")
            return self.data[rows, cols]
        return self.data[rows, cols, bands]


class LayerSource(Protocol):
    """What a writer needs from a layer: shape, dtype, metadata, and block reads.

    Satisfied by the in-memory :class:`Layer` and by the lazy
    :class:`~orss.io.zarr_io.ZarrLayer`. ``read_block`` returns the block
    ``layer[rows, cols, bands]`` (a 2-D layer has no ``bands``; pass the default) as a NumPy
    array of the layer's ``dtype``; the caller must not modify it (it may be a view of the
    layer's own data). ``rows``, ``cols`` and ``bands`` are step-1 slices within the layer's
    shape; the default selects everything. A lazy layer's read may raise any
    :class:`~orss.errors.ProductReadError`, and does so rather than return data of a store that
    changed. The ``dtype`` of a lazy layer is the one stored (a layer narrowed to float32 on
    writing reports float32).
    """

    @property
    def name(self) -> str: ...
    @property
    def kind(self) -> LayerKind: ...
    @property
    def unit(self) -> str: ...
    @property
    def bands(self) -> BandTable | None: ...
    @property
    def nodata(self) -> int | float | None: ...
    @property
    def description(self) -> str: ...
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> np.dtype[Any]: ...

    def read_block(self, rows: slice, cols: slice = ..., bands: slice = ...) -> NDArray[Any]: ...


class ProductSource(Protocol):
    """What a writer needs from a product: an in-memory :class:`Product` or a lazy
    :class:`~orss.io.zarr_io.ZarrProduct`."""

    @property
    def layers(self) -> Sequence[LayerSource]: ...
    @property
    def names(self) -> tuple[str, ...]: ...
    @property
    def provenance(self) -> Provenance | None: ...
    @property
    def georeference(self) -> Mapping[str, JSONValue] | None: ...

    def __getitem__(self, name: str) -> LayerSource: ...
    def __contains__(self, name: object) -> bool: ...


def require_provenance(product: ProductSource) -> Provenance:
    """Return the product's provenance (the check every writer calls).

    Raises:
        InvalidProductError: ``product`` is not a product.
        MissingProvenanceError: it has none.
    """
    if not (hasattr(product, "layers") and hasattr(product, "provenance")):
        raise InvalidProductError(f"expected a Product, got {type(product).__name__}")
    provenance = product.provenance
    if provenance is None:
        raise MissingProvenanceError(
            "the product has no provenance; every written product needs one "
            "(product.with_provenance(Provenance(...)))"
        )
    return provenance


def check_layer_metadata(
    name: object,
    shape: object,
    dtype: np.dtype[Any],
    kind: object,
    unit: object,
    bands: BandTable | None,
    nodata: object,
    description: object,
) -> None:
    """Refuse a layer's declared metadata exactly as :class:`Layer` would: name, kind, unit,
    dtype, shape, band table, nodata, description, and the rules that tie them together (an
    int16 layer of kind ``radiance`` is refused, a 2-D layer has no bands, ...).

    Writers call it on what they are about to write and readers on what they read, so the two
    can never accept different things. It builds a zero-stride stand-in of the declared shape,
    so it allocates nothing proportional to the layer.

    Raises:
        InvalidProductError: any rule broken (the message names the layer and the rule).
    """
    try:
        dims: tuple[Any, ...] = tuple(shape)  # type: ignore[arg-type]
        if not all(type(n) is int and n >= 1 for n in dims):
            raise ValueError("every dimension must be a positive int")
        stand_in = np.broadcast_to(np.zeros((1,) * len(dims), dtype=dtype), dims)
    except (TypeError, ValueError) as exc:
        raise InvalidProductError(
            f"layer {name!r}: invalid shape {shape!r} or dtype {dtype!r}: {exc}"
        ) from exc
    Layer(name, stand_in, kind, unit, bands, nodata, description, copy=False)  # type: ignore[arg-type]


def check_layer_source(layer: LayerSource) -> None:
    """:func:`check_layer_metadata` for a layer a writer is given (a :class:`Layer` or a lazy
    layer), so a source that reports what no reader would accept is refused before anything is
    written.

    Raises:
        InvalidProductError: the layer's declared metadata breaks a rule.
    """
    try:
        check_layer_metadata(
            layer.name,
            layer.shape,
            layer.dtype,
            layer.kind,
            layer.unit,
            layer.bands,
            layer.nodata,
            layer.description,
        )
    except AttributeError as exc:
        raise InvalidProductError(f"a layer source lacks an attribute: {exc}") from exc


def _extent(selection: slice, size: int) -> int:
    return len(range(*selection.indices(size)))


def read_block_checked(
    layer: LayerSource, rows: slice, cols: slice, bands: slice | None = None
) -> NDArray[Any]:
    """``layer.read_block(rows, cols[, bands])``, refusing a block that is not what was asked.

    A writer trusts nothing a source returns: the block must be a NumPy array of exactly the
    requested shape and of the layer's declared dtype (byte order aside); it is never converted
    here. ``bands`` is ``None`` for a 2-D layer.

    Raises:
        InvalidProductError: the shape or dtype differs (the message gives both).
    """
    block = layer.read_block(rows, cols) if bands is None else layer.read_block(rows, cols, bands)
    shape = layer.shape
    expected: tuple[int, ...] = (_extent(rows, shape[0]), _extent(cols, shape[1]))
    if bands is not None:
        expected = (*expected, _extent(bands, shape[2]))
    where = f"rows {rows.start}:{rows.stop}, columns {cols.start}:{cols.stop}" + (
        "" if bands is None else f", bands {bands.start}:{bands.stop}"
    )
    if not isinstance(block, np.ndarray):
        raise InvalidProductError(
            f"layer {layer.name!r}: reading {where} returned a {type(block).__name__}, "
            "not a numpy.ndarray"
        )
    if tuple(block.shape) != expected:
        raise InvalidProductError(
            f"layer {layer.name!r}: reading {where} returned shape {tuple(block.shape)}, "
            f"expected {expected}; the source's declared shape is {tuple(shape)}"
        )
    if block.dtype.newbyteorder("=") != layer.dtype.newbyteorder("="):
        raise InvalidProductError(
            f"layer {layer.name!r}: reading {where} returned dtype {block.dtype.name}, but the "
            f"layer declares {layer.dtype.name}; a writer does not convert what a source "
            "returns"
        )
    return block


def _kind_words(kinds: frozenset[str]) -> str:
    words = {"f": "float", "i": "integer", "u": "integer", "b": "bool"}
    return " or ".join(sorted({words[k] for k in kinds}))


@dataclass(frozen=True, eq=False)
class Product:
    """An ordered set of layers sharing rows and columns, with provenance.

    Args:
        layers: one or more :class:`Layer`, unique names, equal ``(rows, cols)``. Order is
            kept and written.
        provenance: required by every writer; may be ``None`` in memory (for example while a
            pipeline is assembling the product).
        georeference: reserved for the geometry work packages (WP-3.x): an opaque
            JSON-serialisable mapping stored and returned unchanged, or ``None``.

    Raises:
        InvalidProductError: on any inconsistency.
    """

    layers: tuple[Layer, ...]
    provenance: Provenance | None = None
    georeference: Mapping[str, JSONValue] | None = field(default=None)

    def __post_init__(self) -> None:
        if isinstance(self.layers, Layer):
            raise InvalidProductError("layers must be a sequence of Layer, not a single Layer")
        try:
            layers = tuple(self.layers)
        except TypeError as exc:
            raise InvalidProductError("layers must be a sequence of Layer") from exc
        if not layers:
            raise InvalidProductError("a product needs at least one layer")
        seen: set[str] = set()
        for index, layer in enumerate(layers):
            if not isinstance(layer, Layer):
                raise InvalidProductError(
                    f"layers[{index}] must be a Layer, got {type(layer).__name__}"
                )
            if layer.name in seen:
                raise InvalidProductError(f"duplicate layer name {layer.name!r}")
            seen.add(layer.name)
        rows, cols = layers[0].shape[:2]
        for layer in layers[1:]:
            if layer.shape[:2] != (rows, cols):
                raise InvalidProductError(
                    f"layer {layer.name!r} has (rows, cols) {layer.shape[:2]}, but layer "
                    f"{layers[0].name!r} has {(rows, cols)}; all layers share rows and cols"
                )
        object.__setattr__(self, "layers", layers)
        if self.provenance is not None and not isinstance(self.provenance, Provenance):
            raise InvalidProductError(
                f"provenance must be a Provenance, got {type(self.provenance).__name__}"
            )
        if self.georeference is not None:
            if not isinstance(self.georeference, Mapping):
                raise InvalidProductError("georeference must be a mapping or None")
            object.__setattr__(self, "georeference", freeze_json(self.georeference, "georeference"))

    @property
    def rows(self) -> int:
        return self.layers[0].shape[0]

    @property
    def cols(self) -> int:
        return self.layers[0].shape[1]

    @property
    def names(self) -> tuple[str, ...]:
        """Layer names in order."""
        return tuple(layer.name for layer in self.layers)

    def __getitem__(self, name: str) -> Layer:
        for layer in self.layers:
            if layer.name == name:
                return layer
        raise KeyError(f"no layer {name!r}; layers are {list(self.names)}")

    def __contains__(self, name: object) -> bool:
        return name in self.names

    def __iter__(self) -> Iterator[Layer]:
        return iter(self.layers)

    def __len__(self) -> int:
        return len(self.layers)

    def with_provenance(self, provenance: Provenance) -> Product:
        """The same layers (not copied) with ``provenance``."""
        return Product(self.layers, provenance, self.georeference)
