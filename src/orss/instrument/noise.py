"""Detector noise, saturation, gain, bias and quantisation: mean electrons to digital numbers.

Order of operations, one exposure (each step's reason is in ``docs/physics/instrument.md``; the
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
#: **The mask returned beside the DN is authoritative**: a valid pixel can also read 0 (a dark
#: pixel on a detector with zero bias). 0 rather than the largest code because the largest code
#: is what a *saturated* pixel reads, so filling with it would make missing data look like the
#: brightest data; 0 is also the conventional fill of integer rasters.
NO_DATA_DN = 0

_MapKind = Literal["prnu", "dark_current", "offset"]
_STREAM_OF_KIND = {
    "prnu": STREAM_PRNU,
    "dark_current": STREAM_DARK_CURRENT,
    "offset": STREAM_OFFSET,
}


@dataclass(frozen=True)
class DnResult:
    """Digital numbers beside the mask of valid pixels.

    Attributes:
        dn: unsigned integer DN, same shape as the electrons; :data:`NO_DATA_DN` where invalid.
        valid: boolean, same shape; True where the DN is a simulated reading. False where the
            radiance was NaN (missing) or the caller's ``valid`` mask said so.
    """

    dn: NDArray[np.unsignedinteger[Any]]
    valid: NDArray[np.bool_]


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


@dataclass(frozen=True)
class FixedPatternMap:
    """A fixed-pattern map that is generated block by block, never stored whole.

    The value in a pixel depends only on ``seed``, the map's kind, the pixel's absolute row and
    its position within the row, so a block of rows can be generated on its own and equals the
    same rows of the whole map, bit for bit (:mod:`orss.instrument.streams`). Build one with
    :func:`prnu_pattern`, :func:`dark_current_pattern` or :func:`offset_pattern`; pass it
    wherever a map array is accepted (:func:`detect_block`, :func:`~orss.instrument.simulate_dn`).

    Attributes:
        kind: ``"prnu"`` (gain, mean 1), ``"dark_current"`` (factor, mean 1) or ``"offset"``
            (electrons, mean 0).
        amount: relative standard deviation (PRNU, dark current) or standard deviation in
            electrons (offset).
        seed: the root seed sequence.
        row_shape: shape of one row, normally ``(columns, n_bands)``.
        dtype: storage type of generated blocks, ``float32`` (default) or ``float64``. The
            values are computed in float64 and rounded once, so float32 holds each to a relative
            error of at most 2^-24 = 6e-8: about 6e-5 of the spread of a PRNU of 0.1 % and far
            below any larger pattern (a standard deviation of exactly 0 gives exactly 1 or 0).
    """

    kind: _MapKind
    amount: float
    seed: SeedSequence
    row_shape: tuple[int, ...]
    dtype: type[np.floating[Any]] = np.float32

    def block(
        self,
        row_start: int,
        n_rows: int,
        *,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ) -> NDArray[np.floating[Any]]:
        """Rows ``row_start`` to ``row_start + n_rows`` of the map, shape ``(n_rows, *row_shape)``.

        Raises:
            InstrumentOutputTooLargeError: the block would exceed ``max_output_bytes``.
            InvalidInstrumentParameterError: invalid ``row_start`` or ``n_rows``.
        """
        start = integer("row_start", row_start, minimum=0)
        count = integer("n_rows", n_rows, minimum=1)
        itemsize = int(np.dtype(self.dtype).itemsize)
        check_output_bytes(
            f"the {self.kind} map block",
            count * math.prod(self.row_shape),
            itemsize,
            max_output_bytes,
        )
        out = np.empty((count, *self.row_shape), dtype=self.dtype)
        stream = _STREAM_OF_KIND[self.kind]
        sigma2 = math.log1p(self.amount**2)
        for i in range(count):
            z = row_generator(self.seed, stream, start + i).standard_normal(self.row_shape)
            if self.kind == "prnu":
                out[i] = 1.0 + self.amount * z
            elif self.kind == "offset":
                out[i] = self.amount * z
            else:
                out[i] = np.exp(-0.5 * sigma2 + math.sqrt(sigma2) * z)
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
    noise_seed: object, row_start: object, frame: object
) -> tuple[SeedSequence, int, int]:
    root = as_seed_sequence("noise_seed", noise_seed)
    return (
        root,
        integer("row_start", row_start, minimum=0),
        integer("frame", frame, minimum=0),
    )


def _signal(
    name: str, value: object, *, bytes_per_element: int = 0, max_output_bytes: object = None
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
            "the digital-number block", array.size, bytes_per_element, max_output_bytes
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
) -> FloatArray | None:
    """A map as an array broadcast to ``shape`` (a view, no copy), or None.

    Accepts an array that broadcasts to ``shape``, or a :class:`FixedPatternMap` (its rows
    ``row_start`` onward are generated here). NaN and infinity are refused in every map;
    negative values in the PRNU and dark-current maps (offsets may be negative).
    """
    if map_ is None:
        return None
    if isinstance(map_, FixedPatternMap):
        if map_.kind != kind:
            raise InvalidInstrumentParameterError(
                f"{name} is a {map_.kind!r} FixedPatternMap but a {kind!r} map is needed"
            )
        rest = shape[1:] if len(shape) >= 2 else shape
        if map_.row_shape != rest:
            raise InstrumentShapeError(
                f"{name} has row shape {map_.row_shape}, but the rows of the signal have shape "
                f"{rest}"
            )
        n_rows = shape[0] if len(shape) >= 2 else 1
        generated = map_.block(row_start, n_rows)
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


def _collect(
    signal: FloatArray,
    params: DetectorParameters,
    root: SeedSequence,
    row_start: int,
    frame: int,
    gain: FloatArray | None,
    dark_factor: FloatArray | None,
) -> FloatArray:
    """Shot + dark charge, clipped at the full well; ``signal`` validated, rows on axis 0."""
    sig = _rows(signal)
    gain_rows = None if gain is None else _rows(gain)
    dark_rows = None if dark_factor is None else _rows(dark_factor)
    dark_mean = params.dark_electrons
    charge = np.empty(sig.shape, dtype=np.float64)
    row_shape = sig.shape[1:]
    for i in range(sig.shape[0]):
        row = row_start + i
        mean = sig[i] if gain_rows is None else sig[i] * gain_rows[i]
        if (mean > MAX_POISSON_MEAN).any():
            raise InvalidSignalError(
                f"mean signal above {MAX_POISSON_MEAN:g} electrons cannot be sampled; check the "
                "radiance units (W m^-2 sr^-1 nm^-1) and the aperture"
            )
        shot = row_generator(root, STREAM_FRAME, frame, row, COMPONENT_SHOT).poisson(mean)
        dark_gen = row_generator(root, STREAM_FRAME, frame, row, COMPONENT_DARK)
        if dark_rows is None:
            dark = dark_gen.poisson(dark_mean, size=row_shape)
        else:
            dark_lam = dark_mean * dark_rows[i]
            if (dark_lam > MAX_POISSON_MEAN).any():
                raise InvalidInstrumentParameterError(
                    f"dark_current_gain times the dark electrons ({dark_mean:g}) exceeds "
                    f"{MAX_POISSON_MEAN:g}, which cannot be sampled; check "
                    "dark_current_electrons_per_s and integration_time_s"
                )
            dark = dark_gen.poisson(dark_lam)
        charge[i] = np.minimum(shot.astype(np.float64) + dark, params.full_well_electrons)
    result: FloatArray = charge if signal.ndim >= 2 else charge[0]
    return result


def collect_charge(
    mean_signal_electrons: ArrayLike,
    params: DetectorParameters,
    noise_seed: SeedLike,
    *,
    row_start: int = 0,
    frame: int = 0,
    prnu_gain: ArrayLike | FixedPatternMap | None = None,
    dark_current_gain: ArrayLike | FixedPatternMap | None = None,
) -> FloatArray:
    """Charge in the well after one exposure: fixed pattern, shot noise, dark current, saturation.

    Equations, per pixel and band::

        N_sig  ~ Poisson(g * S)                  S = mean signal electrons, g = PRNU gain
        N_dark ~ Poisson(k * D)                  D = dark rate * t, k = DRNU factor (>= 0)
        Q      = min(N_sig + N_dark, full_well)  [electrons]

    Row ``r`` (absolute: ``row_start`` plus its index in the array) draws ``N_sig`` and
    ``N_dark`` from two independent streams of ``(noise_seed, frame, r)``
    (:mod:`orss.instrument.streams`), so the result for a row does not depend on the other rows
    in the array: blocks of rows computed separately, in any order, equal the whole.

    Poisson draws use ``numpy.random.Generator.poisson``: for a mean below 10 it multiplies
    uniforms (exact), and for a mean of 10 or more it uses the PTRS transformed-rejection
    algorithm, whose cost does not depend on the mean, so a mean of 1e9 electrons is as fast
    as a mean of 10 and cannot overflow (counts are int64; means above 9e18 are refused).

    Args:
        mean_signal_electrons: ``S``, electrons, finite and >= 0, shape ``(rows, ...)`` (normally
            ``(rows, columns, n_bands)``); a 1-D array is one row.
        params: detector values.
        noise_seed: seed of the frame noise (int, sequence of ints or ``SeedSequence``).
        row_start: absolute index of the first row of the array within the image.
        frame: exposure number (independent noise per frame); default 0.
        prnu_gain: optional ``g`` from :func:`make_prnu_map` (array broadcasting to the
            signal's shape) or a :func:`prnu_pattern`; default none (g = 1). Finite,
            non-negative.
        dark_current_gain: optional ``k``, as above; default none (k = 1).

    Returns:
        Electrons, float64 holding integers, same shape as the signal, at most the full well.

    Raises:
        InvalidSignalError: the signal is NaN, infinite, negative, not real (complex, strings,
            masked) or above 9e18 electrons.
        InstrumentShapeError: a 0-d or empty signal; a map that does not broadcast to it.
        InvalidInstrumentParameterError: a map is negative or not finite; ``params`` or the
            seed is of the wrong type; ``dark_current_gain`` times ``D`` above 9e18.

    Validity: the Poisson model assumes independent photon arrivals and photo-conversions
    (no photon-number squeezing, no charge-transfer or blooming effects).

    Thread safety: pure; safe to call concurrently.

    Reference: J. R. Janesick, *Photon Transfer* (SPIE Press, 2007), chapters 3 and 4.
    """
    require_instance("params", params, DetectorParameters, "see detector_parameters_from_spec")
    root, row0, frame_no = _stream_args(noise_seed, row_start, frame)
    signal = _signal("mean_signal_electrons", mean_signal_electrons)
    if not np.isfinite(signal).all() or (signal < 0).any():
        raise InvalidSignalError(
            "mean_signal_electrons must be finite and non-negative; NaN marks a missing value "
            "(use detect_block, which masks it) and negative radiance has no Poisson "
            "distribution: mask or fix those pixels first"
        )
    gain = _resolve_map("prnu_gain", prnu_gain, "prnu", signal.shape, row0)
    dark_factor = _resolve_map(
        "dark_current_gain", dark_current_gain, "dark_current", signal.shape, row0
    )
    return _collect(signal, params, root, row0, frame_no, gain, dark_factor)


def _add_read_noise(
    values: FloatArray, sigma: float, root: SeedSequence, row_start: int, frame: int
) -> None:
    """In place: ``values += sigma z``, one stream per row."""
    if sigma == 0.0:
        return
    rows = _rows(values)
    for i in range(rows.shape[0]):
        gen = row_generator(root, STREAM_FRAME, frame, row_start + i, COMPONENT_READ)
        rows[i] += sigma * gen.standard_normal(rows.shape[1:])


def add_read_noise(
    charge_electrons: ArrayLike,
    params: DetectorParameters,
    noise_seed: SeedLike,
    *,
    row_start: int = 0,
    frame: int = 0,
) -> FloatArray:
    """Add Gaussian read noise: ``E = Q + sigma_read z`` with ``z`` standard normal.

    ``z`` of row ``r`` comes from its own stream of ``(noise_seed, frame, r)``
    (:mod:`orss.instrument.streams`), independent of the shot and dark streams and of other rows.

    Args:
        charge_electrons: ``Q``, electrons, finite, shape ``(rows, ...)``; a 1-D array is one
            row.
        params: detector values (``read_noise_electrons`` is ``sigma_read``, electrons).
        noise_seed, row_start, frame: as for :func:`collect_charge`.

    Returns:
        Electrons, float64, a new array of the input's shape; may be below 0 or above the full
        well by the read noise.

    Raises:
        InvalidSignalError: the charge is not finite or not real.
        InstrumentShapeError: a 0-d or empty array.
        InvalidInstrumentParameterError: ``params`` or the seed is of the wrong type.

    Validity: Gaussian, signal-independent and uncorrelated between pixels (no 1/f or row noise).

    Thread safety: pure; safe to call concurrently.

    Reference: J. R. Janesick, *Photon Transfer* (SPIE Press, 2007), chapter 3.
    """
    require_instance("params", params, DetectorParameters, "see detector_parameters_from_spec")
    root, row0, frame_no = _stream_args(noise_seed, row_start, frame)
    charge = _signal("charge_electrons", charge_electrons)
    if not np.isfinite(charge).all():
        raise InvalidSignalError("charge_electrons must be finite; it contains NaN or infinity")
    result = charge.copy()
    _add_read_noise(result, params.read_noise_electrons, root, row0, frame_no)
    return result


def add_offset_pattern(
    electrons: ArrayLike,
    offset_electrons: ArrayLike | FixedPatternMap | None,
    *,
    row_start: int = 0,
) -> FloatArray:
    """Add the fixed per-pixel offset (offset non-uniformity).

    Equation: ``E' = E + o``, with ``E`` the reading and ``o`` the offset, both in electrons.

    The offset is electronic, so it is applied after read noise, is not Poisson-sampled and may
    be negative about the bias level; there is no floor.

    Args:
        electrons: ``E``, shape ``(rows, ...)``.
        offset_electrons: ``o`` from :func:`make_offset_map` (broadcasting to ``electrons``) or
            an :func:`offset_pattern`; ``None`` means no offset pattern. Finite.
        row_start: absolute index of the first row (used by a ``FixedPatternMap``).

    Returns:
        Electrons, float64, a new array.

    Raises:
        InstrumentShapeError: the map does not broadcast to the shape of ``electrons``.
        InvalidInstrumentParameterError: the map is not finite or not real.
        InvalidSignalError: ``electrons`` is not real.

    Validity: an additive electronic offset, independent of the signal and of the frame.

    Thread safety: pure; safe to call concurrently.

    Reference: EMVA Standard 1288, Release 4.0 Linear (2021), section 3.1.
    """
    values = _signal("electrons", electrons)
    offset = _resolve_map(
        "offset_electrons",
        offset_electrons,
        "offset",
        values.shape,
        integer("row_start", row_start, minimum=0),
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


def electrons_to_dn(
    electrons: ArrayLike, params: DetectorParameters
) -> NDArray[np.unsignedinteger[Any]]:
    """Electrons to digital numbers: gain, rounding, clipping, unsigned integer type.

    Equation::

        DN = clip(rint(E / gain + bias_dn), 0, 2**bits - 1)     gain in electrons per DN

    ``E`` is the reading in electrons (charge plus read noise plus offset, electrons), ``gain``
    ``params.gain_electrons_per_dn`` in electrons per DN, ``bias_dn`` the electronics offset in
    DN, ``bits`` the bit depth. ``bias_dn`` is added before rounding and clipping so that read
    noise on a dark pixel is not clipped at DN 0 (EMVA 1288 Release 4.0, 2.7 and 6.5).
    ``rint`` rounds half to even (``numpy.rint``). Reason: round-to-nearest has zero mean
    error, so the quantiser adds no bias and its noise is the Δ²/12 of a uniform error, where
    ``floor`` would bias every reading by -0.5 DN; half-to-even (not half-up) keeps the
    remaining bias on exact halves at zero as well. Values below 0 clip to 0 and values above
    the largest code clip to it; these are the only clips, and the analytic SNR flags the
    regimes where they bite.

    Args:
        electrons: ``E``, electrons, finite, any non-empty array.
        params: detector values (``gain_electrons_per_dn``, ``bias_dn`` and ``bit_depth``).

    Returns:
        Unsigned integer array, ``uint8`` for up to 8 bits, ``uint16`` up to 16, else
        ``uint32``.

    Raises:
        InvalidSignalError: non-finite or non-real electrons.
        InvalidInstrumentParameterError: ``params`` is not a :class:`DetectorParameters`.

    Validity: the uniform-error quantisation model needs noise of at least 0.5 DN (see
    :class:`~orss.instrument.SnrResult`); the conversion itself is exact for any input.

    Thread safety: pure; safe to call concurrently.

    Reference: EMVA Standard 1288, Release 4.0 Linear (2021), sections 2.7 and 6.5;
    W. F. Sheppard (1898), Proc. London Math. Soc. 29, 353 (quantisation error).
    """
    require_instance("params", params, DetectorParameters, "see detector_parameters_from_spec")
    values: FloatArray = np.asarray(as_real_array("electrons", electrons), dtype=np.float64)
    if not np.isfinite(values).all():
        raise InvalidSignalError("electrons must be finite to be converted to digital numbers")
    return _to_dn(values, params)


def _to_dn(values: FloatArray, params: DetectorParameters) -> NDArray[np.unsignedinteger[Any]]:
    codes = values / params.gain_electrons_per_dn
    codes += params.bias_dn
    np.rint(codes, out=codes)
    np.clip(codes, 0.0, float(params.max_dn), out=codes)
    result: NDArray[np.unsignedinteger[Any]] = codes.astype(_dn_dtype(params.bit_depth))
    return result


def _as_mask(name: str, value: object, shape: tuple[int, ...]) -> NDArray[np.bool_]:
    if isinstance(value, np.ma.MaskedArray):
        raise InstrumentShapeError(f"{name} must be an ordinary boolean array, not a masked array")
    array = np.asanyarray(value)
    if array.dtype != np.bool_:
        raise InvalidInstrumentParameterError(
            f"{name} must be a boolean array (True marks a usable pixel), got dtype {array.dtype}"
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
    frame: int = 0,
    prnu_gain: ArrayLike | FixedPatternMap | None = None,
    dark_current_gain: ArrayLike | FixedPatternMap | None = None,
    offset_electrons: ArrayLike | FixedPatternMap | None = None,
    valid: ArrayLike | None = None,
    invalid: Literal["mask", "raise"] = "mask",
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    out_dn: NDArray[np.unsignedinteger[Any]] | None = None,
    out_valid: NDArray[np.bool_] | None = None,
) -> DnResult:
    """Mean signal electrons of a block of rows to digital numbers, with a validity mask.

    Equations: those of the stages, ``Q = min(N_sig + N_dark, full_well)``, ``E = Q + sigma_read z
    + o`` (electrons) and ``DN = clip(rint(E / gain + bias_dn), 0, 2**bits - 1)``. The chain is
    (:func:`collect_charge`, :func:`add_read_noise`,
    :func:`add_offset_pattern`, :func:`electrons_to_dn`; the module docstring gives the order and
    reasons) on rows ``row_start`` onward of an image. **The result for a row depends only on
    the row's inputs, the seeds, ``frame`` and the absolute row index**, so any split of the
    image into blocks, processed in any order or in parallel, gives bit-identical DN.

    **No-data pixels.** A pixel is invalid where the signal is NaN (missing radiance) or where
    the caller's ``valid`` is False. It is simulated as a signal of 0 (so the random streams of
    the other pixels do not move), its DN is then replaced by :data:`NO_DATA_DN`, and the
    returned ``valid`` is False there. With ``invalid="raise"`` any invalid pixel raises instead
    (strict mode).

    Args:
        mean_signal_electrons: ``S``, electrons, ``(rows, ...)`` (normally ``(rows, columns,
            n_bands)``), non-negative; NaN marks missing values. A 1-D array is one row.
        params: detector values.
        noise_seed: seed of the frame noise (int, sequence of ints or ``SeedSequence``).
        row_start: absolute index of the first row of the block within the image.
        frame: exposure number; default 0.
        prnu_gain, dark_current_gain, offset_electrons: optional fixed-pattern maps for these
            rows (arrays broadcasting to the block's shape) or :class:`FixedPatternMap` objects
            (their rows ``row_start`` onward are generated).
        valid: optional boolean array broadcasting to the block's shape; False marks an
            invalid element. Add a trailing axis to give one flag per pixel.
        invalid: ``"mask"`` (default) or ``"raise"``.
        max_output_bytes: refuse a block whose DN plus mask exceed this many bytes.
        out_dn, out_valid: optional preallocated outputs of the block's shape and of the DN
            dtype / bool; written in place and returned.

    Returns:
        :class:`DnResult` with ``dn`` (unsigned integer) and ``valid`` (bool).

    Raises:
        InvalidSignalError: infinite or negative signal; strict mode and an invalid pixel (the
            message gives the count).
        InstrumentShapeError, InvalidInstrumentParameterError: as for :func:`collect_charge`.
        InstrumentOutputTooLargeError: the block would exceed ``max_output_bytes``.

    Validity: see :func:`collect_charge`, :func:`add_read_noise` and :func:`electrons_to_dn`.

    Thread safety: pure; safe to call concurrently on different or the same inputs. Output
    arrays passed as ``out_dn`` / ``out_valid`` must not be shared between concurrent calls.

    Reference: see the functions named above.
    """
    require_instance("params", params, DetectorParameters, "see detector_parameters_from_spec")
    root, row0, frame_no = _stream_args(noise_seed, row_start, frame)
    if invalid not in ("mask", "raise"):
        raise InvalidInstrumentParameterError(f"invalid must be 'mask' or 'raise', got {invalid!r}")
    dn_dtype = _dn_dtype(params.bit_depth)
    signal = _signal(
        "mean_signal_electrons",
        mean_signal_electrons,
        bytes_per_element=int(np.dtype(dn_dtype).itemsize) + 1,
        max_output_bytes=max_output_bytes,
    )
    missing = np.isnan(signal)
    if np.isinf(signal).any() or (signal < 0).any():
        raise InvalidSignalError(
            "mean_signal_electrons must be non-negative and finite (NaN marks a missing pixel); "
            "negative radiance has no Poisson distribution and infinity cannot be sampled"
        )
    ok = ~missing
    if valid is not None:
        ok &= _as_mask("valid", valid, signal.shape)
    n_invalid = int(ok.size - np.count_nonzero(ok))
    if n_invalid:
        if invalid == "raise":
            raise InvalidSignalError(
                f"{n_invalid} of {ok.size} elements are invalid (NaN signal or masked out by "
                "valid); pass invalid='mask' to simulate the rest and get a validity mask"
            )
        signal = np.where(ok, signal, 0.0)
    gain = _resolve_map("prnu_gain", prnu_gain, "prnu", signal.shape, row0)
    dark_factor = _resolve_map(
        "dark_current_gain", dark_current_gain, "dark_current", signal.shape, row0
    )
    offset = _resolve_map("offset_electrons", offset_electrons, "offset", signal.shape, row0)
    electrons = _collect(signal, params, root, row0, frame_no, gain, dark_factor)
    _add_read_noise(electrons, params.read_noise_electrons, root, row0, frame_no)
    if offset is not None:
        electrons += offset
    dn = _to_dn(electrons, params)
    if n_invalid:
        dn[~ok] = NO_DATA_DN
    if out_dn is not None:
        _check_out("out_dn", out_dn, signal.shape, dn_dtype)
        out_dn[...] = dn
        dn = out_dn
    if out_valid is not None:
        _check_out("out_valid", out_valid, signal.shape, np.bool_)
        out_valid[...] = ok
        ok = out_valid
    return DnResult(dn=dn, valid=ok)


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
    frame: int = 0,
    prnu_gain: ArrayLike | FixedPatternMap | None = None,
    dark_current_gain: ArrayLike | FixedPatternMap | None = None,
    offset_electrons: ArrayLike | FixedPatternMap | None = None,
) -> NDArray[np.unsignedinteger[Any]]:
    """Mean signal electrons to digital numbers for one exposure: the whole detector chain.

    Equations: the chain of :func:`detect_block` (shot and dark Poisson draws, full-well clip,
    Gaussian read noise, additive offset, ``DN = clip(rint(E / gain + bias_dn), 0, 2**bits-1)``),
    with electrons for ``S``, ``E`` and the offset, gain in electrons per DN and bias in DN.
    Strict: a NaN signal raises (use :func:`detect_block` to mask missing pixels).

    Args:
        mean_signal_electrons: ``S``, electrons, finite and >= 0, shape ``(rows, ...)``.
        params, noise_seed, row_start, frame, prnu_gain, dark_current_gain, offset_electrons:
            as for :func:`detect_block`.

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
        frame=frame,
        prnu_gain=prnu_gain,
        dark_current_gain=dark_current_gain,
        offset_electrons=offset_electrons,
        invalid="raise",
    ).dn
