"""Detector noise, saturation, gain, bias and quantisation: mean electrons to digital numbers.

Order of operations, one exposure (each step's reason is in ``docs/science/physics/instrument.md``;
the
split of dark variance into a Poisson part and an offset part follows EMVA 1288 Release 4.0
Linear, section 3.1, ``sigma_d^2 = sigma_d0^2 + mu_I t``):

1. **Photo-response non-uniformity** (PRNU) multiplies the mean signal electrons of each pixel
   and band by its gain (the pixel collects a different fraction of the light).
2. **Photon shot noise**: Poisson draw on that mean signal.
3. **Dark current**: Poisson draw on ``dark rate * t * k``, where ``k`` is the pixel's
   **dark-current non-uniformity** (DRNU) factor, mean 1, never negative.
4. **Saturation**: the collected charge (signal + dark) is clipped at the full well.
5. **Read noise**: Gaussian electrons added by the readout electronics, after charge collection.
6. **Offset non-uniformity**: a fixed additive per-pixel offset in electrons (EMVA's DSNU), added
   after read noise; it is not Poisson-sampled and may be negative.
7. **Bias, gain and quantisation**: ``DN = clip(rint(E / gain + bias_dn), 0, 2**bits - 1)``,
   cast to the smallest unsigned integer type. There is no other clip or floor in the model.

**Randomness.** Axis 0 of every array is the detector *row*; a 1-D array is one row. Each row
draws its shot, dark and read noise from its own streams, derived from the caller's seed, the
frame number and the absolute row index (:mod:`orss.instrument.streams`), so the result is
bit-identical whatever the block size, block order or thread. The fixed-pattern maps are
generated the same way from their own seeds, row by row. Same inputs and seed give the same
output.

**Thread safety.** Every function here is pure: it reads its arguments and allocates its
result, shares no state and creates its generators locally, so any of them may be called from
several threads at once. Arrays passed in are not modified.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.random import SeedSequence
from numpy.typing import ArrayLike, DTypeLike, NDArray

from orss.errors import InstrumentShapeError, InvalidInstrumentParameterError, InvalidSignalError
from orss.instrument._validate import (
    as_real_array,
    check_output_bytes,
    finite_non_negative,
    integer,
    require_instance,
    shape_tuple,
)
from orss.instrument.limits import (
    DEFAULT_MAX_OUTPUT_BYTES,
    MAX_DRNU_RELATIVE_STD,
    MAX_POISSON_MEAN,
    MAX_PRNU_RELATIVE_STD,
)
from orss.instrument.params import DetectorParameters
from orss.instrument.streams import (
    COMPONENT_DARK,
    COMPONENT_READ,
    COMPONENT_SHOT,
    STREAM_DARK_CURRENT,
    STREAM_FRAME,
    STREAM_OFFSET,
    STREAM_PRNU,
    SeedLike,
    as_seed_sequence,
    check_column_start,
    column_groups,
    row_generator,
)

__all__ = [
    "MAX_DRNU_RELATIVE_STD",
    "MAX_PRNU_RELATIVE_STD",
    "NO_DATA_DN",
    "DnResult",
    "FixedPatternMap",
    "add_offset_pattern",
    "add_read_noise",
    "collect_charge",
    "dark_current_pattern",
    "detect",
    "detect_block",
    "electrons_to_dn",
    "make_dark_current_map",
    "make_offset_map",
    "make_prnu_map",
    "offset_pattern",
    "prnu_pattern",
]

FloatArray = NDArray[np.float64]

#: Digital number written where a pixel is invalid (NaN radiance, or masked by the caller).
#: By default (``reserve_zero=True``) valid readings are clipped to at least 1, so 0 means
#: "no data" and nothing else, as in Sentinel-2 Level 1C; with ``reserve_zero=False`` a valid
#: dark pixel can also read 0 and **the mask returned beside the DN is authoritative**. 0
#: rather than the largest code because the largest code is what a *saturated* pixel reads, so
#: filling with it would make missing data look like the brightest data; 0 is also the
#: conventional fill of integer rasters.
NO_DATA_DN = 0

_MapKind = Literal["prnu", "dark_current", "offset"]
_STREAM_OF_KIND = {
    "prnu": STREAM_PRNU,
    "dark_current": STREAM_DARK_CURRENT,
    "offset": STREAM_OFFSET,
}


@dataclass(frozen=True)
class DnResult:
    """Digital numbers beside the masks of valid and saturated elements.

    Mapping onto an :mod:`orss.io` product (``docs/science/physics/instrument.md``, section 3c):
    ``dn``
    is a ``LayerKind.DIGITAL_NUMBER`` layer with unit ``"DN"`` and ``nodata=0`` only when
    ``zero_reserved`` is True (otherwise a valid reading can be 0 and no value may be declared
    no-data); ``valid`` and ``saturated`` are ``LayerKind.MASK`` layers (``bool`` for Zarr,
    ``uint8`` for ENVI, which cannot store bool). DN of 17 to 31 bits are stored as ``int32`` in
    ENVI and 32-bit DN cannot be stored in ENVI.

    Attributes:
        dn: unsigned integer DN, same shape as the electrons; :data:`NO_DATA_DN` where invalid.
        valid: boolean, same shape; True where the DN is a simulated reading. False where the
            radiance was NaN (missing) or the caller's ``valid`` mask said so.
        saturated: boolean, same shape; True where the full-well clip or the converter's upper
            clip acted on the reading (recorded when the clip happens, not inferred from the DN:
            read noise can bring a clipped well back below the largest DN). False where invalid.
        zero_reserved: whether valid readings were clipped to at least 1 so that DN 0 means no
            data only (the ``reserve_zero`` option).
    """

    dn: NDArray[np.unsignedinteger[Any]]
    valid: NDArray[np.bool_]
    saturated: NDArray[np.bool_]
    zero_reserved: bool


# --------------------------------------------------------------------------- fixed patterns


def _float_dtype(dtype: object) -> type[np.floating[Any]]:
    try:
        if dtype is None:
            raise TypeError("None")
        resolved = np.dtype(dtype)  # type: ignore[call-overload]
    except TypeError as exc:
        raise InvalidInstrumentParameterError(
            f"dtype must be numpy.float32 or numpy.float64, got {dtype!r}"
        ) from exc
    if resolved not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise InvalidInstrumentParameterError(
            f"dtype must be numpy.float32 or numpy.float64, got {resolved}"
        )
    return np.float32 if resolved == np.dtype(np.float32) else np.float64


_AMOUNT_LIMIT: dict[str, float | None] = {
    "prnu": MAX_PRNU_RELATIVE_STD,
    "dark_current": MAX_DRNU_RELATIVE_STD,
    "offset": None,
}


@dataclass(frozen=True)
class FixedPatternMap:
    """A fixed-pattern map that is generated block by block, never stored whole.

    The value in a pixel depends only on ``seed``, the map's kind, the pixel's absolute row,
    its absolute column group (256 columns) and its position within the group, so a block of
    rows (and, from a column that is a multiple of 256, of columns) can be generated on its own
    and equals the same part of the whole map, bit for bit (:mod:`orss.instrument.streams`).
    Build one with :func:`prnu_pattern`, :func:`dark_current_pattern` or :func:`offset_pattern`
    (or directly: the fields are validated exactly as the factories validate their arguments);
    pass it wherever a map array is accepted (:func:`detect_block`,
    :func:`~orss.instrument.simulate_dn`).

    **Pushbroom sensors.** A pushbroom detector is one row of pixels that every image line
    reads again, so its pattern is the same on every line. A ``FixedPatternMap`` is generated
    per image row (axis 0 of the cube), so it would give every line its own pattern, which is
    a framing camera's. For a pushbroom give the array of one detector row, shape ``(1,
    columns, n_bands)`` (``make_prnu_map((1, columns, n_bands), ...)``), which broadcasts over
    the lines; ``FixedPatternMap.block(0, 1)`` generates the same row lazily.

    Attributes:
        kind: ``"prnu"`` (gain, mean 1), ``"dark_current"`` (factor, mean 1) or ``"offset"``
            (electrons, mean 0).
        amount: relative standard deviation (PRNU, dark current; at most 0.1 and 2) or standard
            deviation in electrons (offset); finite and non-negative.
        seed: the root seed sequence (an int or a sequence of ints is converted).
        row_shape: shape of one row, normally ``(columns, n_bands)``; the first axis is the
            column axis.
        dtype: storage type of generated blocks, ``float32`` (default) or ``float64``. The
            values are computed in float64 and rounded once, so float32 holds each to a relative
            error of at most 2^-24 = 6e-8: about 6e-5 of the spread of a PRNU of 0.1 % and far
            below any larger pattern (a standard deviation of exactly 0 gives exactly 1 or 0).

    Raises:
        InvalidInstrumentParameterError: unknown ``kind``, ``amount`` outside its range or not
            finite, an invalid seed or dtype. InstrumentShapeError: an invalid ``row_shape``.
    """

    kind: _MapKind
    amount: float
    seed: SeedSequence
    row_shape: tuple[int, ...]
    dtype: type[np.floating[Any]] = np.float32

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        if self.kind not in _AMOUNT_LIMIT:
            raise InvalidInstrumentParameterError(
                f"kind must be one of {sorted(_AMOUNT_LIMIT)}, got {self.kind!r}"
            )
        limit = _AMOUNT_LIMIT[self.kind]
        set_(self, "amount", finite_non_negative("amount", self.amount, maximum=limit))
        set_(self, "seed", as_seed_sequence("seed", self.seed))
        set_(self, "row_shape", shape_tuple("row_shape", self.row_shape))
        set_(self, "dtype", _float_dtype(self.dtype))

    def block(
        self,
        row_start: int,
        n_rows: int,
        *,
        column_start: int = 0,
        n_columns: int | None = None,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ) -> NDArray[np.floating[Any]]:
        """Rows ``row_start`` to ``row_start + n_rows`` of the map, shape ``(n_rows, *row_shape)``.

        With ``column_start`` (a multiple of 256) and ``n_columns`` the block holds those
        columns only, shape ``(n_rows, n_columns, *row_shape[1:])``; ``n_columns`` defaults to
        all the columns from ``column_start`` on.

        Raises:
            InstrumentOutputTooLargeError: the block would exceed ``max_output_bytes``.
            InvalidInstrumentParameterError: invalid ``row_start``, ``n_rows``,
                ``column_start`` or ``n_columns`` (outside the map's columns).
        """
        start = integer("row_start", row_start, minimum=0)
        count = integer("n_rows", n_rows, minimum=1)
        col0 = check_column_start(column_start)
        total = self.row_shape[0]
        n_cols = total - col0 if n_columns is None else integer("n_columns", n_columns, minimum=1)
        if n_cols < 1 or col0 + n_cols > total:
            raise InvalidInstrumentParameterError(
                f"columns {col0} to {col0 + n_cols} are outside the map's {total} columns "
                "(row_shape[0])"
            )
        shape = (n_cols, *self.row_shape[1:])
        itemsize = int(np.dtype(self.dtype).itemsize)
        check_output_bytes(
            f"the {self.kind} map block", count * math.prod(shape), itemsize, max_output_bytes
        )
        out = np.empty((count, *shape), dtype=self.dtype)
        stream = _STREAM_OF_KIND[self.kind]
        sigma2 = math.log1p(self.amount**2)
        for i in range(count):
            for group, sel in column_groups(n_cols, col0):
                shape_g = (sel.stop - sel.start, *shape[1:])
                z = row_generator(self.seed, stream, start + i, group).standard_normal(shape_g)
                if self.kind == "prnu":
                    out[i, sel] = 1.0 + self.amount * z
                elif self.kind == "offset":
                    out[i, sel] = self.amount * z
                else:
                    out[i, sel] = np.exp(-0.5 * sigma2 + math.sqrt(sigma2) * z)
        return out


def _pattern(
    kind: _MapKind,
    amount: float,
    seed: object,
    row_shape: object,
    dtype: object,
) -> FixedPatternMap:
    return FixedPatternMap(
        kind=kind,
        amount=amount,
        seed=as_seed_sequence("seed", seed),
        row_shape=shape_tuple("row_shape", row_shape),
        dtype=_float_dtype(dtype),
    )


def prnu_pattern(
    row_shape: tuple[int, ...],
    *,
    relative_std: float,
    seed: SeedLike,
    dtype: DTypeLike = np.float32,
) -> FixedPatternMap:
    """A lazily generated PRNU gain map; see :func:`make_prnu_map` for the equation.

    Equation ``g = 1 + s z`` (dimensionless gain, mean 1); validity and reference as for
    :func:`make_prnu_map` (J. R. Janesick, *Photon Transfer*, 2007, chapter 4).

    Args:
        row_shape: shape of one detector row, normally ``(columns, n_bands)``.
        relative_std: ``s``, 0 to :data:`MAX_PRNU_RELATIVE_STD`.
        seed: the map's seed (int, sequence of ints or ``SeedSequence``).
        dtype: ``numpy.float32`` (default) or ``numpy.float64`` storage.
    """
    s = finite_non_negative("relative_std", relative_std, maximum=MAX_PRNU_RELATIVE_STD)
    return _pattern("prnu", s, seed, row_shape, dtype)


def dark_current_pattern(
    row_shape: tuple[int, ...],
    *,
    relative_std: float,
    seed: SeedLike,
    dtype: DTypeLike = np.float32,
) -> FixedPatternMap:
    """A lazily generated dark-current factor map; see :func:`make_dark_current_map`.

    Equation ``k = exp(-sigma^2/2 + sigma z)`` (dimensionless factor, mean 1); validity and
    reference as for :func:`make_dark_current_map` (EMVA Standard 1288, Release 4.0 Linear,
    section 3.1).
    """
    s = finite_non_negative("relative_std", relative_std, maximum=MAX_DRNU_RELATIVE_STD)
    return _pattern("dark_current", s, seed, row_shape, dtype)


def offset_pattern(
    row_shape: tuple[int, ...],
    *,
    std_electrons: float,
    seed: SeedLike,
    dtype: DTypeLike = np.float32,
) -> FixedPatternMap:
    """A lazily generated offset map; see :func:`make_offset_map`.

    Equation ``o = s z`` (electrons, mean 0); validity and reference as for
    :func:`make_offset_map` (EMVA Standard 1288, Release 4.0 Linear, sections 3.1 and 6.5).
    """
    s = finite_non_negative("std_electrons", std_electrons)
    return _pattern("offset", s, seed, row_shape, dtype)


def _whole_map(
    pattern_factory: Any,
    shape: object,
    max_output_bytes: object,
    dtype: object,
    **kwargs: Any,
) -> NDArray[np.floating[Any]]:
    dims = shape_tuple("shape", shape)
    one_row = len(dims) == 1  # a 1-D map is one row of that many elements
    pattern = pattern_factory(dims if one_row else dims[1:], dtype=dtype, **kwargs)
    n_rows = 1 if one_row else dims[0]
    block = pattern.block(0, n_rows, max_output_bytes=max_output_bytes)
    result: NDArray[np.floating[Any]] = block[0] if one_row else block
    return result


def make_prnu_map(
    shape: tuple[int, ...],
    *,
    relative_std: float,
    seed: SeedLike,
    dtype: DTypeLike = np.float32,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> NDArray[np.floating[Any]]:
    """A photo-response non-uniformity gain map, generated once and reused for every frame.

    Equation: ``g = 1 + s z`` with ``z`` standard normal, so the gain has mean 1 and relative
    standard deviation ``s``; the pixel's mean signal is ``g`` times the nominal mean
    (multiplicative, not additive). ``z`` of a pixel comes from the stream of its row
    (:mod:`orss.instrument.streams`), so the whole map equals the concatenation of
    :meth:`FixedPatternMap.block` calls over any split of the rows (:func:`prnu_pattern`).

    Args:
        shape: map shape ``(rows, columns, n_bands)`` (axis 0 is the row axis); a 1-D shape
            such as ``(n_bands,)`` is a single row, which broadcasts over the image.
        relative_std: ``s``, dimensionless, 0 to :data:`MAX_PRNU_RELATIVE_STD` (0.1). Typical
            silicon area arrays: 0.005 to 0.02.
        seed: the map's seed (int, sequence of ints or ``numpy.random.SeedSequence``), not a
            ``Generator``. The same seed may be shared with other maps and the frames; the
            streams are separated by kind.
        dtype: ``numpy.float32`` (default; see :class:`FixedPatternMap` for the precision) or
            ``numpy.float64``.
        max_output_bytes: refuse a map larger than this many bytes (default 8 GiB).

    Returns:
        Gains of ``dtype``, mean 1 (up to sampling error), all positive.

    Raises:
        InvalidInstrumentParameterError: ``relative_std`` or ``seed`` or ``dtype`` invalid.
        InstrumentShapeError: an invalid shape.
        InstrumentOutputTooLargeError: the map would exceed ``max_output_bytes``.

    Reference: J. R. Janesick, *Photon Transfer* (SPIE Press, 2007), chapter 4 (PRNU).
    """
    return _whole_map(
        prnu_pattern, shape, max_output_bytes, dtype, relative_std=relative_std, seed=seed
    )


def make_dark_current_map(
    shape: tuple[int, ...],
    *,
    relative_std: float,
    seed: SeedLike,
    dtype: DTypeLike = np.float32,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> NDArray[np.floating[Any]]:
    """A dark-current non-uniformity factor map, generated once and reused for every frame.

    Equation: ``k = exp(-sigma^2/2 + sigma z)`` with ``z`` standard normal and
    ``sigma^2 = ln(1 + s^2)``: a log-normal factor with mean exactly 1 and relative standard
    deviation exactly ``s``. It multiplies the mean dark electrons of the pixel (before the
    Poisson draw), so the pixel's dark rate is ``k`` times the nominal rate.

    Why log-normal: a multiplicative factor on a rate must not be negative, which a Gaussian
    ``1 + s z`` cannot guarantee for large ``s``; dark current of real arrays is right-skewed
    (a few hot pixels), which the log-normal reproduces, and it has closed-form moments
    (``E k^j = exp(sigma^2 j (j-1) / 2)``) for the analytic budget and the tests.

    Args:
        shape, seed, dtype, max_output_bytes: as for :func:`make_prnu_map`.
        relative_std: ``s``, dimensionless, 0 to :data:`MAX_DRNU_RELATIVE_STD` (2).

    Returns:
        Factors of ``dtype``, mean 1 (up to sampling error), all positive; exactly 1 when
        ``s = 0``.

    Raises:
        InvalidInstrumentParameterError, InstrumentShapeError, InstrumentOutputTooLargeError:
            as for :func:`make_prnu_map`.

    Reference: EMVA Standard 1288, Release 4.0 Linear (2021), section 3.1 (dark current);
    a heavy-tailed right-skewed dark-current distribution is described in J. R. Janesick,
    *Photon Transfer* (SPIE Press, 2007), chapter 4.
    """
    return _whole_map(
        dark_current_pattern,
        shape,
        max_output_bytes,
        dtype,
        relative_std=relative_std,
        seed=seed,
    )


def make_offset_map(
    shape: tuple[int, ...],
    *,
    std_electrons: float,
    seed: SeedLike,
    dtype: DTypeLike = np.float32,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> NDArray[np.floating[Any]]:
    """An offset non-uniformity map (EMVA 1288 DSNU), generated once and reused for every frame.

    Equation: ``o = s z`` with ``z`` standard normal: an additive per-pixel offset in electrons,
    mean 0 and standard deviation ``s``. It is added after read noise and is neither
    Poisson-sampled nor floored: the offset is electronic, not collected charge.

    Args:
        shape, seed, dtype, max_output_bytes: as for :func:`make_prnu_map`.
        std_electrons: ``s``, electrons, >= 0 and finite.

    Returns:
        Offsets of ``dtype``, electrons.

    Raises:
        InvalidInstrumentParameterError, InstrumentShapeError, InstrumentOutputTooLargeError:
            as for :func:`make_prnu_map`.

    Reference: EMVA Standard 1288, Release 4.0 Linear (2021), sections 3.1 and 6.5 (DSNU1288).
    """
    return _whole_map(
        offset_pattern, shape, max_output_bytes, dtype, std_electrons=std_electrons, seed=seed
    )


# --------------------------------------------------------------------------- argument checks


def _stream_args(
    noise_seed: object, row_start: object, frame: object, column_start: object = 0
) -> tuple[SeedSequence, int, int, int]:
    root = as_seed_sequence("noise_seed", noise_seed)
    return (
        root,
        integer("row_start", row_start, minimum=0),
        integer("frame", frame, minimum=0),
        check_column_start(column_start),
    )


def _signal(
    name: str,
    value: object,
    *,
    bytes_per_element: int = 0,
    max_output_bytes: object = None,
    label: str | None = None,
) -> FloatArray:
    """A validated float64 signal of at least one dimension (NaN allowed, checked by caller).

    With ``bytes_per_element`` the output-size guard runs on the raw array *before* the float64
    conversion, so an oversized input is refused without being copied.
    """
    array = as_real_array(name, value)
    if array.ndim == 0:
        raise InstrumentShapeError(
            f"{name} must have at least one dimension (axis 0 is the detector row axis); "
            "use shape (1,) for a single value"
        )
    if bytes_per_element:
        check_output_bytes(
            label or f"the result for {name}", array.size, bytes_per_element, max_output_bytes
        )
    result: FloatArray = np.asarray(array, dtype=np.float64)
    return result


def _rows(array: NDArray[Any]) -> NDArray[Any]:
    """The array with a leading row axis: a 1-D array is one row."""
    return array if array.ndim >= 2 else array[np.newaxis]


def _resolve_map(
    name: str,
    map_: object,
    kind: _MapKind,
    shape: tuple[int, ...],
    row_start: int,
    column_start: int = 0,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> FloatArray | None:
    """A map as an array broadcast to ``shape`` (a view, no copy), or None.

    Accepts an array that broadcasts to ``shape``, or a :class:`FixedPatternMap` (its rows
    ``row_start`` onward and columns ``column_start`` onward are generated here). NaN and
    infinity are refused in every map; negative values in the PRNU and dark-current maps
    (offsets may be negative).
    """
    if map_ is None:
        return None
    if isinstance(map_, FixedPatternMap):
        if map_.kind != kind:
            raise InvalidInstrumentParameterError(
                f"{name} is a {map_.kind!r} FixedPatternMap but a {kind!r} map is needed"
            )
        rest = shape[1:] if len(shape) >= 2 else shape
        if (
            len(map_.row_shape) != len(rest)
            or map_.row_shape[1:] != rest[1:]
            or column_start + rest[0] > map_.row_shape[0]
        ):
            raise InstrumentShapeError(
                f"{name} has row shape {map_.row_shape}, but the rows of the signal have shape "
                f"{rest} starting at column {column_start}; build the map with the image's "
                "(columns, n_bands) as row_shape"
            )
        n_rows = shape[0] if len(shape) >= 2 else 1
        generated = map_.block(
            row_start,
            n_rows,
            column_start=column_start,
            n_columns=rest[0],
            max_output_bytes=max_output_bytes,
        )
        array: NDArray[Any] = generated if len(shape) >= 2 else generated[0]
    else:
        array = as_real_array(name, map_, error=InvalidInstrumentParameterError)
    if not np.isfinite(array).all():
        raise InvalidInstrumentParameterError(f"{name} must be finite; it contains NaN or infinity")
    if kind != "offset" and (array < 0).any():
        raise InvalidInstrumentParameterError(
            f"{name} must be non-negative (a multiplicative factor); build it with make_{kind}_map"
        )
    try:
        ok = np.broadcast_shapes(array.shape, shape) == shape
    except ValueError:
        ok = False
    if not ok:
        raise InstrumentShapeError(
            f"{name} has shape {array.shape}, which does not broadcast to the signal's shape "
            f"{shape}; generate it with the signal's (rows, columns, n_bands) shape"
        )
    return np.broadcast_to(array, shape)


# --------------------------------------------------------------------------- stages

#: Bytes allocated per element by the charge stage: the float64 copy of the input and the
#: float64 charge (plus the boolean clip flag of the pipeline, which is counted by its caller).
_CHARGE_BYTES = 16


def _collect(
    signal: FloatArray,
    params: DetectorParameters,
    root: SeedSequence,
    row_start: int,
    frame: int,
    gain: FloatArray | None,
    dark_factor: FloatArray | None,
    column_start: int = 0,
) -> tuple[FloatArray, NDArray[np.bool_]]:
    """Shot + dark charge, clipped at the full well, and where the clip acted.

    ``signal`` validated, rows on axis 0, columns on axis 1 (axis 0 of a 1-D array).
    """
    sig = _rows(signal)
    gain_rows = None if gain is None else _rows(gain)
    dark_rows = None if dark_factor is None else _rows(dark_factor)
    dark_mean = params.dark_electrons
    charge = np.empty(sig.shape, dtype=np.float64)
    clipped = np.zeros(sig.shape, dtype=np.bool_)
    for i in range(sig.shape[0]):
        row = row_start + i
        mean = sig[i] if gain_rows is None else sig[i] * gain_rows[i]
        if (mean > MAX_POISSON_MEAN).any():
            raise InvalidSignalError(
                f"mean signal above {MAX_POISSON_MEAN:g} electrons cannot be sampled; check the "
                "radiance units (W m^-2 sr^-1 nm^-1) and the aperture"
            )
        dark_lam = None
        if dark_rows is not None:
            dark_lam = dark_mean * dark_rows[i]
            if (dark_lam > MAX_POISSON_MEAN).any():
                raise InvalidInstrumentParameterError(
                    f"dark_current_gain times the dark electrons ({dark_mean:g}) exceeds "
                    f"{MAX_POISSON_MEAN:g}, which cannot be sampled; check "
                    "dark_current_electrons_per_s and integration_time_s"
                )
        for group, sel in column_groups(mean.shape[0], column_start):
            mean_g = mean[sel]
            shot = row_generator(root, STREAM_FRAME, frame, row, group, COMPONENT_SHOT).poisson(
                mean_g
            )
            if dark_lam is None and dark_mean == 0.0:
                dark: Any = 0.0  # Poisson(0) draws nothing: skip creating the stream
            else:
                dark_gen = row_generator(root, STREAM_FRAME, frame, row, group, COMPONENT_DARK)
                if dark_lam is None:
                    dark = dark_gen.poisson(dark_mean, size=mean_g.shape)
                else:
                    dark = dark_gen.poisson(dark_lam[sel])
            raw = shot.astype(np.float64) + dark
            charge[i][sel] = np.minimum(raw, params.full_well_electrons)
            clipped[i][sel] = raw > params.full_well_electrons
    if signal.ndim >= 2:
        return charge, clipped
    return charge[0], clipped[0]


def collect_charge(
    mean_signal_electrons: ArrayLike,
    params: DetectorParameters,
    noise_seed: SeedLike,
    *,
    row_start: int = 0,
    column_start: int = 0,
    frame: int = 0,
    prnu_gain: ArrayLike | FixedPatternMap | None = None,
    dark_current_gain: ArrayLike | FixedPatternMap | None = None,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> FloatArray:
    """Charge in the well after one exposure: fixed pattern, shot noise, dark current, saturation.

    Equations, per pixel and band::

        N_sig  ~ Poisson(g * S)                  S = mean signal electrons, g = PRNU gain
        N_dark ~ Poisson(k * D)                  D = dark rate * t, k = DRNU factor (>= 0)
        Q      = min(N_sig + N_dark, full_well)  [electrons]

    Row ``r`` and column group ``c`` (absolute: ``row_start`` plus the index of the row,
    ``(column_start + column) // 256``) draw ``N_sig`` and ``N_dark`` from two independent
    streams of ``(noise_seed, frame, r, c)`` (:mod:`orss.instrument.streams`), so the result
    for a row and group does not depend on the other rows or groups in the array: tiles
    computed separately, in any order, equal the whole (tiles start at a column that is a
    multiple of 256).

    Poisson draws use ``numpy.random.Generator.poisson``: for a mean below 10 it multiplies
    uniforms (exact), and for a mean of 10 or more it uses the PTRS transformed-rejection
    algorithm, whose cost does not depend on the mean, so a mean of 1e9 electrons is as fast
    as a mean of 10 and cannot overflow (counts are int64; means above 9e18 are refused).

    Args:
        mean_signal_electrons: ``S``, electrons, finite and >= 0, shape ``(rows, columns,
            ...)`` (normally ``(rows, columns, n_bands)``); a 1-D array is one row of columns.
        params: detector values.
        noise_seed: seed of the frame noise (int, sequence of ints or ``SeedSequence``).
        row_start: absolute index of the first row of the array within the image.
        column_start: absolute index of the first column of the array; a multiple of 256.
        frame: exposure number (independent noise per frame); default 0.
        prnu_gain: optional ``g`` from :func:`make_prnu_map` (array broadcasting to the
            signal's shape) or a :func:`prnu_pattern`; default none (g = 1). Finite,
            non-negative.
        dark_current_gain: optional ``k``, as above; default none (k = 1).
        max_output_bytes: refuse an input above this many bytes at 16 bytes per element (the
            float64 copy and the charge), before allocating anything (default 8 GiB).

    Returns:
        Electrons, float64 holding integers, same shape as the signal, at most the full well.

    Raises:
        InvalidSignalError: the signal is NaN, infinite, negative, not real (complex, strings,
            masked) or above 9e18 electrons.
        InstrumentShapeError: a 0-d or empty signal; a map that does not broadcast to it.
        InvalidInstrumentParameterError: a map is negative or not finite; ``params`` or the
            seed is of the wrong type; ``column_start`` not a multiple of 256;
            ``dark_current_gain`` times ``D`` above 9e18.
        InstrumentOutputTooLargeError: the arrays would exceed ``max_output_bytes``.

    Validity: the Poisson model assumes independent photon arrivals and photo-conversions
    (no photon-number squeezing, no charge-transfer or blooming effects).

    Thread safety: pure; safe to call concurrently.

    Reference: J. R. Janesick, *Photon Transfer* (SPIE Press, 2007), chapters 3 and 4.
    """
    require_instance("params", params, DetectorParameters, "see detector_parameters_from_spec")
    root, row0, frame_no, col0 = _stream_args(noise_seed, row_start, frame, column_start)
    signal = _signal(
        "mean_signal_electrons",
        mean_signal_electrons,
        bytes_per_element=_CHARGE_BYTES,
        max_output_bytes=max_output_bytes,
    )
    if not np.isfinite(signal).all() or (signal < 0).any():
        raise InvalidSignalError(
            "mean_signal_electrons must be finite and non-negative; NaN marks a missing value "
            "(use detect_block, which masks it) and negative radiance has no Poisson "
            "distribution: mask or fix those pixels first"
        )
    gain = _resolve_map("prnu_gain", prnu_gain, "prnu", signal.shape, row0, col0, max_output_bytes)
    dark_factor = _resolve_map(
        "dark_current_gain",
        dark_current_gain,
        "dark_current",
        signal.shape,
        row0,
        col0,
        max_output_bytes,
    )
    return _collect(signal, params, root, row0, frame_no, gain, dark_factor, col0)[0]


def _add_read_noise(
    values: FloatArray,
    sigma: float,
    root: SeedSequence,
    row_start: int,
    frame: int,
    column_start: int = 0,
) -> None:
    """In place: ``values += sigma z``, one stream per row and column group."""
    if sigma == 0.0:
        return
    rows = _rows(values)
    for i in range(rows.shape[0]):
        for group, sel in column_groups(rows.shape[1], column_start):
            gen = row_generator(root, STREAM_FRAME, frame, row_start + i, group, COMPONENT_READ)
            part = rows[i][sel]
            part += sigma * gen.standard_normal(part.shape)


def add_read_noise(
    charge_electrons: ArrayLike,
    params: DetectorParameters,
    noise_seed: SeedLike,
    *,
    row_start: int = 0,
    column_start: int = 0,
    frame: int = 0,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> FloatArray:
    """Add Gaussian read noise: ``E = Q + sigma_read z`` with ``z`` standard normal.

    ``z`` of row ``r`` and column group ``c`` comes from its own stream of ``(noise_seed,
    frame, r, c)`` (:mod:`orss.instrument.streams`), independent of the shot and dark streams
    and of other rows and groups.

    Args:
        charge_electrons: ``Q``, electrons, finite, shape ``(rows, columns, ...)``; a 1-D array
            is one row.
        params: detector values (``read_noise_electrons`` is ``sigma_read``, electrons).
        noise_seed, row_start, column_start, frame: as for :func:`collect_charge`.
        max_output_bytes: refuse an input above this many bytes at 16 bytes per element.

    Returns:
        Electrons, float64, a new array of the input's shape; may be below 0 or above the full
        well by the read noise.

    Raises:
        InvalidSignalError: the charge is not finite or not real.
        InstrumentShapeError: a 0-d or empty array.
        InvalidInstrumentParameterError: ``params`` or the seed is of the wrong type.
        InstrumentOutputTooLargeError: the arrays would exceed ``max_output_bytes``.

    Validity: Gaussian, signal-independent and uncorrelated between pixels (no 1/f or row noise).

    Thread safety: pure; safe to call concurrently.

    Reference: J. R. Janesick, *Photon Transfer* (SPIE Press, 2007), chapter 3.
    """
    require_instance("params", params, DetectorParameters, "see detector_parameters_from_spec")
    root, row0, frame_no, col0 = _stream_args(noise_seed, row_start, frame, column_start)
    charge = _signal(
        "charge_electrons",
        charge_electrons,
        bytes_per_element=_CHARGE_BYTES,
        max_output_bytes=max_output_bytes,
    )
    if not np.isfinite(charge).all():
        raise InvalidSignalError("charge_electrons must be finite; it contains NaN or infinity")
    result = charge.copy()
    _add_read_noise(result, params.read_noise_electrons, root, row0, frame_no, col0)
    return result


def add_offset_pattern(
    electrons: ArrayLike,
    offset_electrons: ArrayLike | FixedPatternMap | None,
    *,
    row_start: int = 0,
    column_start: int = 0,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> FloatArray:
    """Add the fixed per-pixel offset (offset non-uniformity).

    Equation: ``E' = E + o``, with ``E`` the reading and ``o`` the offset, both in electrons.

    The offset is electronic, so it is applied after read noise, is not Poisson-sampled and may
    be negative about the bias level; there is no floor.

    Args:
        electrons: ``E``, shape ``(rows, ...)``.
        offset_electrons: ``o`` from :func:`make_offset_map` (broadcasting to ``electrons``) or
            an :func:`offset_pattern`; ``None`` means no offset pattern. Finite.
        row_start, column_start: absolute index of the first row and column (used by a
            ``FixedPatternMap``; ``column_start`` is a multiple of 256).
        max_output_bytes: refuse an input above this many bytes at 16 bytes per element.

    Returns:
        Electrons, float64, a new array.

    Raises:
        InstrumentShapeError: the map does not broadcast to the shape of ``electrons``.
        InvalidInstrumentParameterError: the map is not finite or not real.
        InvalidSignalError: ``electrons`` is not real.
        InstrumentOutputTooLargeError: the arrays would exceed ``max_output_bytes``.

    Validity: an additive electronic offset, independent of the signal and of the frame.

    Thread safety: pure; safe to call concurrently.

    Reference: EMVA Standard 1288, Release 4.0 Linear (2021), section 3.1.
    """
    values = _signal(
        "electrons", electrons, bytes_per_element=_CHARGE_BYTES, max_output_bytes=max_output_bytes
    )
    offset = _resolve_map(
        "offset_electrons",
        offset_electrons,
        "offset",
        values.shape,
        integer("row_start", row_start, minimum=0),
        check_column_start(column_start),
        max_output_bytes,
    )
    if offset is None:
        return values.copy()
    result: FloatArray = values + offset
    return result


def _dn_dtype(bit_depth: int) -> Any:
    if bit_depth <= 8:
        return np.uint8
    if bit_depth <= 16:
        return np.uint16
    return np.uint32


def _reserve_zero_flag(reserve_zero: object, params: DetectorParameters) -> bool:
    if not isinstance(reserve_zero, bool | np.bool_):
        raise InvalidInstrumentParameterError(
            f"reserve_zero must be True or False, got {reserve_zero!r}"
        )
    if reserve_zero and params.bit_depth < 2:
        raise InvalidInstrumentParameterError(
            "reserve_zero=True needs a bit_depth of at least 2 (a 1-bit detector has only the "
            "codes 0 and 1, so reserving 0 for no-data would leave one code); pass "
            "reserve_zero=False"
        )
    return bool(reserve_zero)


def electrons_to_dn(
    electrons: ArrayLike,
    params: DetectorParameters,
    *,
    reserve_zero: bool = True,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> NDArray[np.unsignedinteger[Any]]:
    """Electrons to digital numbers: gain, rounding, clipping, unsigned integer type.

    Equation::

        DN = clip(rint(E / gain + bias_dn), lo, 2**bits - 1)     gain in electrons per DN

    ``E`` is the reading in electrons (charge plus read noise plus offset, electrons), ``gain``
    ``params.gain_electrons_per_dn`` in electrons per DN, ``bias_dn`` the electronics offset in
    DN, ``bits`` the bit depth, ``lo`` the lowest valid code: **1 when ``reserve_zero`` is True
    (the default), else 0**. Reserving 0 makes DN 0 mean no-data and nothing else (as
    Sentinel-2 Level 1C does: its DN 0 is no-data and valid readings are at least 1); a valid
    reading that would be 0 reads 1, a bias of 1 DN lower than the unclipped model, which with
    the default bias (:func:`~orss.instrument.default_bias_dn`) affects fewer than 0.5 % of
    dark pixels. ``bias_dn`` is added before rounding and clipping so that read noise on a dark
    pixel is not clipped at the lowest code (EMVA 1288 Release 4.0, 2.7 and 6.5).
    ``rint`` rounds half to even (``numpy.rint``). Reason: round-to-nearest has zero mean
    error, so the quantiser adds no bias and its noise is the Δ²/12 of a uniform error, where
    ``floor`` would bias every reading by -0.5 DN; half-to-even (not half-up) keeps the
    remaining bias on exact halves at zero as well. Values below ``lo`` clip to it and values
    above the largest code clip to it; these are the only clips, and the analytic SNR flags the
    regimes where they bite.

    Args:
        electrons: ``E``, electrons, finite, any non-empty array.
        params: detector values (``gain_electrons_per_dn``, ``bias_dn`` and ``bit_depth``).
        reserve_zero: clip valid readings to at least 1 (default); needs ``bit_depth >= 2``.
        max_output_bytes: refuse an input whose float64 working copy plus output would exceed
            this many bytes (default 8 GiB), before allocating anything.

    Returns:
        Unsigned integer array, ``uint8`` for up to 8 bits, ``uint16`` up to 16, else
        ``uint32``.

    Raises:
        InvalidSignalError: non-finite or non-real electrons.
        InvalidInstrumentParameterError: ``params`` is not a :class:`DetectorParameters`;
            ``reserve_zero`` not a bool, or True with a 1-bit detector.
        InstrumentOutputTooLargeError: the arrays would exceed ``max_output_bytes``.

    Validity: the uniform-error quantisation model needs noise of at least 0.5 DN (see
    :class:`~orss.instrument.SnrResult`); the conversion itself is exact for any input.

    Thread safety: pure; safe to call concurrently.

    Reference: EMVA Standard 1288, Release 4.0 Linear (2021), sections 2.7 and 6.5;
    W. F. Sheppard (1898), Proc. London Math. Soc. 29, 353 (quantisation error).
    """
    require_instance("params", params, DetectorParameters, "see detector_parameters_from_spec")
    reserve = _reserve_zero_flag(reserve_zero, params)
    raw = as_real_array("electrons", electrons)
    check_output_bytes(
        "the digital-number array",
        raw.size,
        8 + int(np.dtype(_dn_dtype(params.bit_depth)).itemsize),
        max_output_bytes,
    )
    values: FloatArray = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(values).all():
        raise InvalidSignalError("electrons must be finite to be converted to digital numbers")
    return _to_dn(values, params, reserve)[0]


def _to_dn(
    values: FloatArray, params: DetectorParameters, reserve_zero: bool
) -> tuple[NDArray[np.unsignedinteger[Any]], NDArray[np.bool_]]:
    """Digital numbers and where the converter's upper clip acted; ``values`` is consumed."""
    codes = values / params.gain_electrons_per_dn
    codes += params.bias_dn
    np.rint(codes, out=codes)
    over = codes > params.max_dn
    np.clip(codes, 1.0 if reserve_zero else 0.0, float(params.max_dn), out=codes)
    result: NDArray[np.unsignedinteger[Any]] = codes.astype(_dn_dtype(params.bit_depth))
    return result, over


def _as_mask(name: str, value: object, shape: tuple[int, ...]) -> NDArray[np.bool_]:
    if isinstance(value, np.ma.MaskedArray):
        raise InstrumentShapeError(f"{name} must be an ordinary boolean array, not a masked array")
    array = np.asanyarray(value)
    if array.dtype != np.bool_:
        raise InvalidInstrumentParameterError(
            f"{name} must be a boolean array (True marks a usable pixel), got dtype {array.dtype}"
        )
    if array.ndim != len(shape):
        raise InstrumentShapeError(
            f"{name} has {array.ndim} dimension(s) but the signal has {len(shape)} (shape "
            f"{shape}); give one flag per pixel and band (add a trailing axis of length 1 for a "
            "pixel mask)"
        )
    try:
        ok = np.broadcast_shapes(array.shape, shape) == shape
    except ValueError:
        ok = False
    if not ok:
        raise InstrumentShapeError(
            f"{name} has shape {array.shape}, which does not broadcast to the signal's shape "
            f"{shape}; give one flag per pixel and band (add a trailing axis for a pixel mask)"
        )
    return np.broadcast_to(array, shape)


def detect_block(
    mean_signal_electrons: ArrayLike,
    params: DetectorParameters,
    noise_seed: SeedLike,
    *,
    row_start: int = 0,
    column_start: int = 0,
    frame: int = 0,
    prnu_gain: ArrayLike | FixedPatternMap | None = None,
    dark_current_gain: ArrayLike | FixedPatternMap | None = None,
    offset_electrons: ArrayLike | FixedPatternMap | None = None,
    valid: ArrayLike | None = None,
    invalid: Literal["mask", "raise"] = "mask",
    reserve_zero: bool = True,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    out_dn: NDArray[np.unsignedinteger[Any]] | None = None,
    out_valid: NDArray[np.bool_] | None = None,
    out_saturated: NDArray[np.bool_] | None = None,
) -> DnResult:
    """Mean signal electrons of a tile to digital numbers, with validity and saturation masks.

    Equations: those of the stages, ``Q = min(N_sig + N_dark, full_well)``, ``E = Q + sigma_read z
    + o`` (electrons) and ``DN = clip(rint(E / gain + bias_dn), lo, 2**bits - 1)`` with ``lo``
    1 (``reserve_zero``, default) or 0. The chain is (:func:`collect_charge`,
    :func:`add_read_noise`, :func:`add_offset_pattern`, :func:`electrons_to_dn`; the module
    docstring gives the order and reasons) on rows ``row_start`` onward and columns
    ``column_start`` onward of an image. **The result for a row and column group depends only
    on its inputs, the seeds, ``frame`` and the absolute row and group**, so any split of the
    image into tiles that start at a multiple of 256 columns, processed in any order or in
    parallel, gives bit-identical DN.

    **No-data pixels.** A pixel is invalid where the signal is NaN (missing radiance) or where
    the caller's ``valid`` is False. ``valid`` is applied first: an invalid element may hold
    any value, including negative or infinite. It is simulated as a signal of 0, its DN is then
    replaced by :data:`NO_DATA_DN`, and the returned ``valid`` is False there. With
    ``invalid="raise"`` any invalid pixel raises before anything is simulated (strict mode).
    The noise of the *other* elements: those of other rows, other column groups and other
    frames are unchanged; within the same row and column group the later elements' draws shift
    (a Poisson draw uses a number of uniforms that depends on its mean), so they are
    statistically equivalent but not bitwise equal to those of the unmasked image. Masking a
    pixel gives exactly the DN of the same image with 0 electrons at that pixel on every valid
    element.

    Args:
        mean_signal_electrons: ``S``, electrons, ``(rows, columns, ...)`` (normally ``(rows,
            columns, n_bands)``), non-negative where valid; NaN marks missing values. A 1-D
            array is one row.
        params: detector values.
        noise_seed: seed of the frame noise (int, sequence of ints or ``SeedSequence``).
        row_start: absolute index of the first row of the tile within the image.
        column_start: absolute index of the first column of the tile; a multiple of 256.
        frame: exposure number; default 0.
        prnu_gain, dark_current_gain, offset_electrons: optional fixed-pattern maps for this
            tile (arrays broadcasting to its shape) or :class:`FixedPatternMap` objects (their
            rows and columns from ``row_start`` and ``column_start`` on are generated).
        valid: optional boolean array with the signal's number of dimensions (size-1 axes
            broadcast); False marks an invalid element. Add a trailing axis of length 1 for one
            flag per pixel. A mask of another number of dimensions is refused.
        invalid: ``"mask"`` (default) or ``"raise"``.
        reserve_zero: clip valid readings to at least 1 so that DN 0 means no-data only
            (default; see :func:`electrons_to_dn`). Recorded on the result.
        max_output_bytes: refuse a tile whose DN plus masks exceed this many bytes.
        out_dn, out_valid, out_saturated: optional preallocated outputs of the tile's shape and
            of the DN dtype / bool / bool; written in place and returned (a caller fills a
            memory-mapped or stored array block by block).

    Returns:
        :class:`DnResult` with ``dn`` (unsigned integer), ``valid`` and ``saturated`` (bool;
        True where the full-well or the converter clip acted) and ``zero_reserved``.

    Raises:
        InvalidSignalError: infinite or negative signal on a valid element; strict mode and an
            invalid pixel (the message gives the count).
        InstrumentShapeError, InvalidInstrumentParameterError: as for :func:`collect_charge`;
            a ``valid`` of the wrong number of dimensions or shape.
        InstrumentOutputTooLargeError: the tile would exceed ``max_output_bytes``.

    Validity: see :func:`collect_charge`, :func:`add_read_noise` and :func:`electrons_to_dn`.

    Thread safety: pure; safe to call concurrently on different or the same inputs. Output
    arrays passed as ``out_dn`` / ``out_valid`` / ``out_saturated`` must not be shared between
    concurrent calls.

    Reference: see the functions named above.
    """
    require_instance("params", params, DetectorParameters, "see detector_parameters_from_spec")
    root, row0, frame_no, col0 = _stream_args(noise_seed, row_start, frame, column_start)
    if invalid not in ("mask", "raise"):
        raise InvalidInstrumentParameterError(f"invalid must be 'mask' or 'raise', got {invalid!r}")
    reserve = _reserve_zero_flag(reserve_zero, params)
    dn_dtype = _dn_dtype(params.bit_depth)
    signal = _signal(
        "mean_signal_electrons",
        mean_signal_electrons,
        bytes_per_element=int(np.dtype(dn_dtype).itemsize) + 2,
        max_output_bytes=max_output_bytes,
        label="the digital-number block",
    )
    ok = ~np.isnan(signal)
    if valid is not None:
        ok &= _as_mask("valid", valid, signal.shape)
    n_invalid = int(ok.size - np.count_nonzero(ok))
    if n_invalid and invalid == "raise":
        raise InvalidSignalError(
            f"{n_invalid} of {ok.size} elements are invalid (NaN signal or masked out by "
            "valid); pass invalid='mask' to simulate the rest and get a validity mask"
        )
    if (ok & (np.isinf(signal) | (signal < 0))).any():
        raise InvalidSignalError(
            "mean_signal_electrons must be non-negative and finite where valid (NaN, or "
            "valid=False, marks a missing pixel); negative radiance has no Poisson "
            "distribution and infinity cannot be sampled"
        )
    if n_invalid:
        signal = np.where(ok, signal, 0.0)
    gain = _resolve_map("prnu_gain", prnu_gain, "prnu", signal.shape, row0, col0, max_output_bytes)
    dark_factor = _resolve_map(
        "dark_current_gain",
        dark_current_gain,
        "dark_current",
        signal.shape,
        row0,
        col0,
        max_output_bytes,
    )
    offset = _resolve_map(
        "offset_electrons", offset_electrons, "offset", signal.shape, row0, col0, max_output_bytes
    )
    electrons, well_clipped = _collect(
        signal, params, root, row0, frame_no, gain, dark_factor, col0
    )
    _add_read_noise(electrons, params.read_noise_electrons, root, row0, frame_no, col0)
    if offset is not None:
        electrons += offset
    dn, converter_clipped = _to_dn(electrons, params, reserve)
    saturated = well_clipped | converter_clipped
    if n_invalid:
        dn[~ok] = NO_DATA_DN
        saturated &= ok
    if out_dn is not None:
        _check_out("out_dn", out_dn, signal.shape, dn_dtype)
        out_dn[...] = dn
        dn = out_dn
    if out_valid is not None:
        _check_out("out_valid", out_valid, signal.shape, np.bool_)
        out_valid[...] = ok
        ok = out_valid
    if out_saturated is not None:
        _check_out("out_saturated", out_saturated, signal.shape, np.bool_)
        out_saturated[...] = saturated
        saturated = out_saturated
    return DnResult(dn=dn, valid=ok, saturated=saturated, zero_reserved=reserve)


def _check_out(name: str, array: object, shape: tuple[int, ...], dtype: Any) -> None:
    if not isinstance(array, np.ndarray) or array.shape != shape or array.dtype != np.dtype(dtype):
        got = (
            f"shape {array.shape}, dtype {array.dtype}"
            if isinstance(array, np.ndarray)
            else type(array).__name__
        )
        raise InstrumentShapeError(
            f"{name} must be a numpy array of shape {shape} and dtype {np.dtype(dtype)}, got {got}"
        )


def detect(
    mean_signal_electrons: ArrayLike,
    params: DetectorParameters,
    noise_seed: SeedLike,
    *,
    row_start: int = 0,
    column_start: int = 0,
    frame: int = 0,
    prnu_gain: ArrayLike | FixedPatternMap | None = None,
    dark_current_gain: ArrayLike | FixedPatternMap | None = None,
    offset_electrons: ArrayLike | FixedPatternMap | None = None,
    reserve_zero: bool = True,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> NDArray[np.unsignedinteger[Any]]:
    """Mean signal electrons to digital numbers for one exposure: the whole detector chain.

    Equations: the chain of :func:`detect_block` (shot and dark Poisson draws, full-well clip,
    Gaussian read noise, additive offset, ``DN = clip(rint(E / gain + bias_dn), lo,
    2**bits-1)``), with electrons for ``S``, ``E`` and the offset, gain in electrons per DN and
    bias in DN; ``lo`` is 1 with ``reserve_zero`` (default), else 0. Strict: a NaN signal
    raises (use :func:`detect_block` to mask missing pixels).

    Args:
        mean_signal_electrons: ``S``, electrons, finite and >= 0, shape ``(rows, ...)``.
        params, noise_seed, row_start, column_start, frame, prnu_gain, dark_current_gain,
            offset_electrons, reserve_zero, max_output_bytes: as for :func:`detect_block`.

    Returns:
        Unsigned integer DN array, same shape as ``mean_signal_electrons``.

    Raises:
        As :func:`detect_block`; NaN or infinite signal is ``InvalidSignalError``.

    Validity: see :func:`collect_charge`, :func:`add_read_noise` and :func:`electrons_to_dn`.

    Thread safety: pure; safe to call concurrently.

    Reference: J. R. Janesick, *Photon Transfer* (SPIE Press, 2007), chapters 3 and 4; EMVA
    Standard 1288, Release 4.0 Linear (2021), sections 2.7, 3.1 and 6.5.
    """
    return detect_block(
        mean_signal_electrons,
        params,
        noise_seed,
        row_start=row_start,
        column_start=column_start,
        frame=frame,
        prnu_gain=prnu_gain,
        dark_current_gain=dark_current_gain,
        offset_electrons=offset_electrons,
        invalid="raise",
        reserve_zero=reserve_zero,
        max_output_bytes=max_output_bytes,
    ).dn
