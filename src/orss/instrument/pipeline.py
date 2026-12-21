"""The whole chain: radiance cube to digital numbers, in row blocks.

**Streaming.** :func:`simulate_dn_block` simulates one block of rows (a tile) and is what a render
backend calls; :func:`simulate_dn` walks a cube in row blocks, integrating the bands and drawing
the noise of one block at a time and writing each block's digital numbers into a preallocated
output. Because every random quantity comes from a stream derived from the seed, the frame and
the absolute row (:mod:`orss.instrument.streams`), the result is **bit-identical for every block
size and every block order**, and blocks may be computed in parallel.

**Memory.** Besides the output (digital numbers and a boolean validity mask, ``itemsize + 1``
bytes per element) and the maps the caller passes in, peak memory is a small multiple of one
block of radiance: the float64 copy of the block, one temporary for its checks, the band
integral and the noise stages' arrays (about 3 * block bytes plus ``~6 * 8`` bytes per output
element of the block). The block holds at most ``max_chunk_bytes`` of radiance (default 32 MiB,
never less than one row), so the peak does not grow with the size of the cube; it is measured in
``tests/instrument/test_streaming.py``.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.core import BandSet, SpectralGrid
from orss.errors import InstrumentShapeError, InvalidInstrumentParameterError, InvalidSignalError
from orss.instrument._validate import (
    as_real_array,
    check_output_bytes,
    integer,
    require_instance,
)
from orss.instrument.limits import DEFAULT_MAX_OUTPUT_BYTES
from orss.instrument.noise import DnResult, FixedPatternMap, _dn_dtype, detect_block
from orss.instrument.params import DetectorParameters
from orss.instrument.radiance import (
    DEFAULT_MAX_CHUNK_BYTES,
    _blocks,
    _check_inputs,
    _integrate_block,
    _real_block,
    band_responsivity_electrons,
    photon_band_weights,
)
from orss.instrument.streams import SeedLike, as_seed_sequence

__all__ = ["simulate_dn", "simulate_dn_block"]

_MapArg = ArrayLike | FixedPatternMap | None


def _electrons(
    block: NDArray[Any],
    weights_t: NDArray[np.float64],
    pattern_t: NDArray[np.float32],
    responsivity: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Mean electrons of a block of radiance: photon band integral times responsivity."""
    photon = _integrate_block(_real_block(block), weights_t, pattern_t)
    photon *= responsivity
    return photon


def _band_valid(valid: object, radiance_shape: tuple[int, ...], n_bands: int) -> Any:
    """``valid`` as a bool array broadcast to the electrons' shape ``(..., n_bands)``.

    A pixel mask (one dimension fewer than the radiance) gets a trailing band axis; otherwise
    it must be per pixel and band.
    """
    if isinstance(valid, np.ma.MaskedArray):
        raise InstrumentShapeError("valid must be an ordinary boolean array, not a masked array")
    array = np.asanyarray(valid)
    if array.dtype != np.bool_:
        raise InvalidInstrumentParameterError(
            f"valid must be a boolean array (True marks a usable pixel), got dtype {array.dtype}"
        )
    pixel_shape = radiance_shape[:-1]
    band_shape = (*pixel_shape, n_bands)
    if array.ndim == len(band_shape):
        target = band_shape
    elif array.ndim == len(pixel_shape):
        array = array[..., np.newaxis]
        target = band_shape
    else:
        target = band_shape
    try:
        return np.broadcast_to(array, target)
    except ValueError as exc:
        raise InstrumentShapeError(
            f"valid has shape {np.asanyarray(valid).shape}; it must broadcast to the pixel shape "
            f"{pixel_shape} (one flag per pixel) or to {band_shape} (one per pixel and band)"
        ) from exc


def simulate_dn_block(
    radiance_w_m2_sr_nm: ArrayLike,
    grid: SpectralGrid,
    band_set: BandSet,
    params: DetectorParameters,
    noise_seed: SeedLike,
    *,
    row_start: int = 0,
    frame: int = 0,
    prnu_gain: _MapArg = None,
    dark_current_gain: _MapArg = None,
    offset_electrons: _MapArg = None,
    valid: ArrayLike | None = None,
    invalid: Literal["mask", "raise"] = "mask",
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> DnResult:
    """One block of rows (a tile) of at-aperture radiance to digital numbers.

    Equation: ``N_e = K_b P_b`` (electrons; ``K_b`` the responsivity, ``P_b`` the band-mean
    photon radiance, see :func:`~orss.instrument.signal_electrons`), then the detector chain
    ``DN = clip(rint(E / gain + bias_dn), 0, 2**bits - 1)`` of
    :func:`~orss.instrument.detect_block`.
    Band integration (:func:`~orss.instrument.band_photon_radiance` times
    :func:`~orss.instrument.band_responsivity_electrons`) and the detector chain
    (:func:`~orss.instrument.detect_block`) for rows ``row_start`` onward of an image. The
    result for each row depends only on that row's radiance, the seeds, ``frame`` and the
    absolute row index, so the tiles of an image may be simulated in any order, on any threads,
    with any tiling, and the DN are bit-identical to the whole-image call.

    Args:
        radiance_w_m2_sr_nm: ``(rows, ..., n)`` at-aperture radiance, W m^-2 sr^-1 nm^-1,
            non-negative; NaN marks a missing value (see ``valid``). Axis 0 is the detector
            row axis.
        grid, band_set, params: as for :func:`~orss.instrument.signal_electrons`.
        noise_seed: seed of the frame noise (int, sequence of ints or
            ``numpy.random.SeedSequence``); a ``Generator`` is refused.
        row_start: absolute index of the block's first row within the image.
        frame: exposure number; default 0.
        prnu_gain, dark_current_gain, offset_electrons: maps for these rows with shape
            ``(rows, columns, n_bands)`` (or broadcasting to it), or a
            :class:`~orss.instrument.FixedPatternMap`.
        valid: optional boolean mask, per pixel (shape of the radiance without its last axis)
            or per pixel and band; False marks missing data.
        invalid: ``"mask"`` (default) simulates the other pixels and returns the mask;
            ``"raise"`` raises on any invalid pixel.
        max_output_bytes: refuse a block whose DN and mask exceed this many bytes.

    Returns:
        :class:`~orss.instrument.DnResult`: ``dn`` of shape ``(rows, ..., n_bands)`` and
        ``valid``. Invalid elements read :data:`~orss.instrument.NO_DATA_DN`.

    Raises:
        See :func:`~orss.instrument.signal_electrons` and :func:`~orss.instrument.detect_block`.

    Validity: see :func:`~orss.instrument.signal_electrons` and
    :func:`~orss.instrument.detect_block`.

    Thread safety: pure; safe to call from several threads at once (the determinism is tested).

    Reference: see :func:`~orss.instrument.signal_electrons` and
    :func:`~orss.instrument.detect_block`.
    """
    require_instance("params", params, DetectorParameters, "see detector_parameters_from_spec")
    array = _check_inputs(radiance_w_m2_sr_nm, grid, band_set, DEFAULT_MAX_CHUNK_BYTES)
    weights_t = np.ascontiguousarray(photon_band_weights(grid, band_set).T)
    pattern_t = (weights_t > 0).astype(np.float32)
    responsivity = band_responsivity_electrons(band_set, params)
    n_bands = band_set.n_bands
    check_output_bytes(
        "the digital-number block",
        (array.size // array.shape[-1]) * n_bands,
        int(np.dtype(_dn_dtype(params.bit_depth)).itemsize) + 1,
        max_output_bytes,
    )
    electrons = _electrons(array, weights_t, pattern_t, responsivity)
    band_valid = None if valid is None else _band_valid(valid, array.shape, n_bands)
    return detect_block(
        electrons,
        params,
        noise_seed,
        row_start=row_start,
        frame=frame,
        prnu_gain=prnu_gain,
        dark_current_gain=dark_current_gain,
        offset_electrons=offset_electrons,
        valid=band_valid,
        invalid=invalid,
        max_output_bytes=max_output_bytes,
    )


def _prepare_map(name: str, value: _MapArg, full_shape: tuple[int, ...]) -> Any:
    """A map argument ready to be sliced by rows: arrays become broadcast views."""
    if value is None or isinstance(value, FixedPatternMap):
        return value
    array = as_real_array(name, value, error=InvalidInstrumentParameterError)
    try:
        return np.broadcast_to(array, full_shape)
    except ValueError as exc:
        raise InstrumentShapeError(
            f"{name} has shape {array.shape}, which does not broadcast to the output's shape "
            f"{full_shape}; generate it with make_*_map using (rows, columns, n_bands)"
        ) from exc


def simulate_dn(
    radiance_w_m2_sr_nm: ArrayLike,
    grid: SpectralGrid,
    band_set: BandSet,
    params: DetectorParameters,
    noise_seed: SeedLike,
    *,
    frame: int = 0,
    prnu_gain: _MapArg = None,
    dark_current_gain: _MapArg = None,
    offset_electrons: _MapArg = None,
    valid: ArrayLike | None = None,
    invalid: Literal["mask", "raise"] = "mask",
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> DnResult:
    """At-aperture radiance cube to one exposure's digital numbers, streamed in row blocks.

    Equation, per pixel and band: ``N_e = K_b P_b`` (electrons, from radiance in
    W m^-2 sr^-1 nm^-1; see :func:`~orss.instrument.signal_electrons`) and then the detector chain
    ``DN = clip(rint(E / gain + bias_dn), 0, 2**bits - 1)`` of
    :func:`~orss.instrument.detect_block`.

    For each block of rows (at most ``max_chunk_bytes`` of radiance, at least one row): the band
    integral and responsivity (:func:`~orss.instrument.signal_electrons`' two pieces), then the
    detector chain (:func:`~orss.instrument.detect_block`: fixed pattern, shot noise, dark
    current, saturation, read noise, offset pattern, bias, gain, quantisation), written into a
    preallocated output. Identical inputs and seed give identical output **for every
    ``max_chunk_bytes``** (see :mod:`orss.instrument.streams`).

    **Memory.** See the module docstring: the output plus a small multiple of one block; the
    constant is measured by the tests.

    **No-data.** Missing radiance (NaN in a wavelength with positive weight in a band) or a
    ``valid`` mask marks the pixel and band invalid; its DN is
    :data:`~orss.instrument.NO_DATA_DN` (0) and ``valid`` is False there; all other pixels are
    simulated as if the invalid ones were absent (their noise does not move). With
    ``invalid="raise"`` any invalid pixel raises ``InvalidSignalError`` naming the count.

    Args:
        radiance_w_m2_sr_nm: ``(rows, columns, n)`` at-aperture radiance, W m^-2 sr^-1 nm^-1,
            non-negative, any real dtype (a memory-mapped array is read block by block).
        grid, band_set, params, max_chunk_bytes: as for
            :func:`~orss.instrument.signal_electrons`.
        noise_seed: seed of the frame noise (int, sequence of ints or ``SeedSequence``).
        frame: exposure number; default 0.
        prnu_gain, dark_current_gain, offset_electrons: optional fixed-pattern maps with the
            output's shape ``(rows, columns, n_bands)`` (arrays; shapes that broadcast to it,
            such as ``(n_bands,)``, are accepted) or :class:`~orss.instrument.FixedPatternMap`
            objects, which are generated block by block and never stored whole.
        valid: optional boolean mask, per pixel ``(rows, columns)`` or per pixel and band.
        invalid: ``"mask"`` (default) or ``"raise"`` (strict).
        max_output_bytes: refuse an output (DN plus mask) larger than this many bytes, before
            allocating anything (default 8 GiB).

    Returns:
        :class:`~orss.instrument.DnResult` with ``dn`` (unsigned integer, shape ``(rows,
        columns, n_bands)``) and ``valid`` (bool).

    Raises:
        InstrumentOutputTooLargeError: the output would exceed ``max_output_bytes``.
        InvalidSignalError: strict mode and an invalid pixel; not a real array; infinite or
            negative radiance.
        InstrumentShapeError, InvalidInstrumentParameterError, GridMismatchError,
        BandCoverageError: see :func:`~orss.instrument.signal_electrons` and
        :func:`~orss.instrument.detect_block`.

    Validity: see :func:`~orss.instrument.signal_electrons` and
    :func:`~orss.instrument.detect_block`.

    Thread safety: pure; every call allocates its own output. Concurrent calls are safe.

    Reference: see :func:`~orss.instrument.signal_electrons` and
    :func:`~orss.instrument.detect_block`.
    """
    require_instance("params", params, DetectorParameters, "see detector_parameters_from_spec")
    root = as_seed_sequence("noise_seed", noise_seed)
    if invalid not in ("mask", "raise"):
        raise InvalidInstrumentParameterError(f"invalid must be 'mask' or 'raise', got {invalid!r}")
    array = _check_inputs(radiance_w_m2_sr_nm, grid, band_set, max_chunk_bytes)
    chunk_bytes = integer("max_chunk_bytes", max_chunk_bytes, minimum=1)
    n_bands = band_set.n_bands
    out_shape = (*array.shape[:-1], n_bands)
    dn_dtype = _dn_dtype(params.bit_depth)
    check_output_bytes(
        "the digital-number cube and its validity mask",
        int(np.prod(out_shape, dtype=object)),
        int(np.dtype(dn_dtype).itemsize) + 1,
        max_output_bytes,
    )
    maps = {
        "prnu_gain": _prepare_map("prnu_gain", prnu_gain, out_shape),
        "dark_current_gain": _prepare_map("dark_current_gain", dark_current_gain, out_shape),
        "offset_electrons": _prepare_map("offset_electrons", offset_electrons, out_shape),
    }
    band_valid = None if valid is None else _band_valid(valid, array.shape, n_bands)
    weights_t = np.ascontiguousarray(photon_band_weights(grid, band_set).T)
    pattern_t = (weights_t > 0).astype(np.float32)
    responsivity = band_responsivity_electrons(band_set, params)
    dn = np.empty(out_shape, dtype=dn_dtype)
    ok = np.empty(out_shape, dtype=np.bool_)
    work = array[np.newaxis] if array.ndim == 1 else array
    for rows in _blocks(work, chunk_bytes):
        sel: Any = slice(None) if array.ndim == 1 else rows
        electrons = _electrons(work[rows], weights_t, pattern_t, responsivity)
        if array.ndim == 1:
            electrons = electrons[0]
        sliced = {
            name: (m if m is None or isinstance(m, FixedPatternMap) else m[sel])
            for name, m in maps.items()
        }
        detect_block(
            electrons,
            params,
            root,
            row_start=0 if array.ndim == 1 else rows.start,
            frame=frame,
            valid=None if band_valid is None else band_valid[sel],
            invalid="mask",
            max_output_bytes=max_output_bytes,
            out_dn=dn[sel],
            out_valid=ok[sel],
            **sliced,
        )
    n_invalid = int(ok.size - np.count_nonzero(ok))
    if n_invalid and invalid == "raise":
        raise InvalidSignalError(
            f"{n_invalid} of {ok.size} output elements are invalid (missing radiance or masked "
            "out by valid); pass invalid='mask' to get the DN of the rest and a validity mask"
        )
    return DnResult(dn=dn, valid=ok)
