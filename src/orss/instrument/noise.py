"""Detector noise, saturation, gain and quantisation: mean electrons to digital numbers.

Order of operations, one exposure (each step's reason is in ``docs/physics/instrument.md``):

1. **Photo-response non-uniformity** multiplies the mean signal electrons of each pixel and
   band by its gain (the pixel collects a different fraction of the light).
2. **Photon shot noise**: Poisson draw on that mean signal.
3. **Dark current**: Poisson draw on ``dark rate * t`` plus the pixel's **dark-signal
   non-uniformity** offset (a deviation of the mean dark signal, floored at 0).
4. **Saturation**: the collected charge (signal + dark) is clipped at the full well.
5. **Read noise**: Gaussian electrons added by the readout electronics, after charge collection.
6. **Gain and quantisation**: divide by the gain (electrons per DN), round half to even, clip to
   ``[0, 2**bits - 1]``, cast to the smallest unsigned integer type.

All randomness comes from the ``numpy.random.Generator`` passed in, drawn in the order above
(signal, dark, read), each over the whole array in C order. Same inputs and generator state
give the same output.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike, NDArray

from orss.errors import InstrumentShapeError, InvalidInstrumentParameterError, InvalidSignalError
from orss.instrument.params import DetectorParameters

__all__ = [
    "MAX_PRNU_RELATIVE_STD",
    "add_read_noise",
    "collect_charge",
    "detect",
    "electrons_to_dn",
    "make_dsnu_map",
    "make_prnu_map",
]

FloatArray = NDArray[np.float64]

#: Largest accepted PRNU relative standard deviation. A Gaussian gain ``1 + s z`` becomes
#: negative at ``z < -1/s``; at s = 0.1 that is a 10-sigma event (probability 7.6e-24), so no
#: truncation is needed and the mean and standard deviation stay exactly as requested.
MAX_PRNU_RELATIVE_STD = 0.1

# ``Generator.poisson`` raises above this mean (numpy: lam must be < 9.223372036854775e18,
# the int64 range); we refuse with a message that names the cause.
_MAX_POISSON_MEAN = 9.0e18


def _generator(rng: object) -> Generator:
    if not isinstance(rng, Generator):
        raise InvalidInstrumentParameterError(
            "rng must be a numpy.random.Generator (for example numpy.random.default_rng(seed)); "
            f"got {type(rng).__name__}. The global numpy state is never used."
        )
    return rng


def _shape(shape: Sequence[int]) -> tuple[int, ...]:
    try:
        dims = tuple(int(d) for d in shape)
    except (TypeError, ValueError) as exc:
        raise InstrumentShapeError(f"shape must be a sequence of integers, got {shape!r}") from exc
    if not dims or any(d < 1 for d in dims):
        raise InstrumentShapeError(f"shape must be non-empty with positive sizes, got {dims!r}")
    return dims


def _non_negative_finite(name: str, value: float, *, maximum: float | None = None) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0 or (maximum is not None and number > maximum):
        limit = "" if maximum is None else f" and at most {maximum:g}"
        raise InvalidInstrumentParameterError(
            f"{name} must be finite, at least 0{limit}; got {value!r}"
        )
    return number


def make_prnu_map(shape: Sequence[int], *, relative_std: float, rng: Generator) -> FloatArray:
    """A photo-response non-uniformity gain map, generated once and reused for every frame.

    Equation: ``g = 1 + s z`` with ``z`` standard normal, so the gain has mean 1 and relative
    standard deviation ``s``; the pixel's mean signal is ``g`` times the nominal mean
    (multiplicative, not additive).

    Args:
        shape: map shape, normally ``(rows, columns, n_bands)``; a ``(n_bands,)`` or any shape
            that broadcasts to the signal is also accepted by :func:`collect_charge`.
        relative_std: ``s``, dimensionless, 0 to :data:`MAX_PRNU_RELATIVE_STD` (0.1). Typical
            silicon area arrays: 0.005 to 0.02.
        rng: the generator for this map. Use a different generator from the one used for
            frames so that the pattern is fixed whatever the number of frames drawn.

    Returns:
        float64 gains, mean 1 (up to sampling error), all positive.

    Raises:
        InvalidInstrumentParameterError: ``relative_std`` outside range, or ``rng`` is not a
            Generator.
        InstrumentShapeError: an invalid shape.

    Reference: J. R. Janesick, *Photon Transfer* (SPIE Press, 2007), chapter 4 (PRNU).
    """
    s = _non_negative_finite("relative_std", relative_std, maximum=MAX_PRNU_RELATIVE_STD)
    gen = _generator(rng)
    dims = _shape(shape)
    gains: FloatArray = 1.0 + s * gen.standard_normal(dims)
    return gains


def make_dsnu_map(shape: Sequence[int], *, std_electrons: float, rng: Generator) -> FloatArray:
    """A dark-signal non-uniformity map, generated once and reused for every frame.

    Equation: ``d = s z`` with ``z`` standard normal: an additive offset in electrons per pixel
    and band, mean 0 and standard deviation ``s``, added to the pixel's mean dark electrons.

    Args:
        shape: map shape, as for :func:`make_prnu_map`.
        std_electrons: ``s``, electrons per exposure, >= 0.
        rng: the generator for this map.

    Returns:
        float64 offsets, electrons.

    Raises:
        InvalidInstrumentParameterError, InstrumentShapeError: as for :func:`make_prnu_map`.

    Reference: J. R. Janesick, *Photon Transfer* (SPIE Press, 2007), chapter 4 (DSNU).
    """
    s = _non_negative_finite("std_electrons", std_electrons)
    gen = _generator(rng)
    dims = _shape(shape)
    offsets: FloatArray = s * gen.standard_normal(dims)
    return offsets


def _checked_map(name: str, map_: ArrayLike | None, shape: tuple[int, ...]) -> FloatArray | None:
    if map_ is None:
        return None
    array: FloatArray = np.asarray(map_, dtype=np.float64)
    try:
        ok = np.broadcast_shapes(array.shape, shape) == shape
    except ValueError:
        ok = False
    if not ok:
        raise InstrumentShapeError(
            f"{name} has shape {array.shape}, which does not broadcast to the signal's shape "
            f"{shape}; generate it with the signal's (rows, columns, n_bands) shape"
        )
    return array


def collect_charge(
    mean_signal_electrons: ArrayLike,
    params: DetectorParameters,
    rng: Generator,
    *,
    prnu_gain: ArrayLike | None = None,
    dsnu_electrons: ArrayLike | None = None,
) -> FloatArray:
    """Charge in the well after one exposure: fixed pattern, shot noise, dark current, saturation.

    Equations, per pixel and band::

        N_sig  ~ Poisson(g * S)                  S = mean signal electrons, g = PRNU gain
        N_dark ~ Poisson(max(D + d, 0))          D = dark rate * t, d = DSNU offset (electrons)
        Q      = min(N_sig + N_dark, full_well)  [electrons]

    Poisson draws use ``numpy.random.Generator.poisson``: for a mean below 10 it multiplies
    uniforms (exact), and for a mean of 10 or more it uses the PTRS transformed-rejection
    algorithm, whose cost does not depend on the mean, so a mean of 1e9 electrons is as fast
    as a mean of 10 and cannot overflow (counts are int64; means above 9e18 are refused).

    Args:
        mean_signal_electrons: ``S``, electrons, finite and >= 0, any shape (normally
            ``(rows, columns, n_bands)``).
        params: detector values.
        rng: generator for all draws (signal first, then dark).
        prnu_gain: optional ``g`` from :func:`make_prnu_map`, broadcasting to the signal's
            shape; default none (g = 1).
        dsnu_electrons: optional ``d`` from :func:`make_dsnu_map`; default none (d = 0).

    Returns:
        Electrons, float64 holding integers, same shape as the signal, at most the full well.

    Raises:
        InvalidSignalError: the signal is NaN, infinite, negative or above 9e18 electrons.
        InstrumentShapeError: a fixed-pattern map does not broadcast to the signal's shape.
        InvalidInstrumentParameterError: ``rng`` is not a Generator.

    Validity: the Poisson model assumes independent photon arrivals and photo-conversions
    (no photon-number squeezing, no charge-transfer or blooming effects).

    Reference: J. R. Janesick, *Photon Transfer* (SPIE Press, 2007), chapters 3 and 4.
    """
    gen = _generator(rng)
    signal: FloatArray = np.asarray(mean_signal_electrons, dtype=np.float64)
    if not np.isfinite(signal).all() or (signal < 0).any():
        raise InvalidSignalError(
            "mean_signal_electrons must be finite and non-negative; NaN marks a missing value "
            "and negative radiance has no Poisson distribution: mask or fix those pixels first"
        )
    gain = _checked_map("prnu_gain", prnu_gain, signal.shape)
    offset = _checked_map("dsnu_electrons", dsnu_electrons, signal.shape)
    mean = signal if gain is None else signal * gain
    if (mean > _MAX_POISSON_MEAN).any():
        raise InvalidSignalError(
            f"mean signal above {_MAX_POISSON_MEAN:g} electrons cannot be sampled; check the "
            "radiance units (W m^-2 sr^-1 nm^-1) and the aperture"
        )
    dark = np.full(signal.shape, params.dark_electrons, dtype=np.float64)
    if offset is not None:
        dark = np.maximum(dark + offset, 0.0)
    shot = gen.poisson(mean).astype(np.float64)
    dark_counts = gen.poisson(dark).astype(np.float64)
    charge: FloatArray = np.minimum(shot + dark_counts, params.full_well_electrons)
    return charge


def add_read_noise(
    charge_electrons: ArrayLike, params: DetectorParameters, rng: Generator
) -> FloatArray:
    """Add Gaussian read noise: ``E = Q + sigma_read z`` with ``z`` standard normal.

    Args:
        charge_electrons: ``Q``, electrons, any shape.
        params: detector values (``read_noise_electrons`` is ``sigma_read``).
        rng: the generator.

    Returns:
        Electrons, float64, may be below 0 or above the full well by the read noise.

    Raises:
        InvalidInstrumentParameterError: ``rng`` is not a Generator.

    Reference: J. R. Janesick, *Photon Transfer* (SPIE Press, 2007), chapter 3.
    """
    gen = _generator(rng)
    charge: FloatArray = np.asarray(charge_electrons, dtype=np.float64)
    noise: FloatArray = gen.standard_normal(charge.shape)
    result: FloatArray = charge + params.read_noise_electrons * noise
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

        DN = clip(rint(E / gain), 0, 2**bits - 1)         gain in electrons per DN

    ``rint`` rounds half to even (``numpy.rint``). Reason: round-to-nearest has zero mean
    error, so the quantiser adds no bias and its noise is the Δ²/12 of a uniform error, where
    ``floor`` would bias every reading by -0.5 DN; half-to-even (not half-up) keeps the
    remaining bias on exact halves at zero as well. Values below 0 (read noise on a dark
    pixel; the sensor document has no offset or bias level) clip to 0, which biases very dark
    pixels upward; values above the largest code clip to it.

    Args:
        electrons: ``E``, any shape, finite.
        params: detector values (``gain_e_per_dn`` and ``bit_depth``).

    Returns:
        Unsigned integer array, ``uint8`` for up to 8 bits, ``uint16`` up to 16, else
        ``uint32``.

    Raises:
        InvalidSignalError: non-finite electrons.
    """
    values: FloatArray = np.asarray(electrons, dtype=np.float64)
    if not np.isfinite(values).all():
        raise InvalidSignalError("electrons must be finite to be converted to digital numbers")
    codes = np.clip(np.rint(values / params.gain_e_per_dn), 0.0, float(params.max_dn))
    return codes.astype(_dn_dtype(params.bit_depth))


def detect(
    mean_signal_electrons: ArrayLike,
    params: DetectorParameters,
    rng: Generator,
    *,
    prnu_gain: ArrayLike | None = None,
    dsnu_electrons: ArrayLike | None = None,
) -> NDArray[np.unsignedinteger[Any]]:
    """Mean signal electrons to digital numbers for one exposure: the whole detector chain.

    Runs :func:`collect_charge`, :func:`add_read_noise` and :func:`electrons_to_dn` in that
    order; see the module docstring for the order and reasons.

    Returns:
        Unsigned integer DN array, same shape as ``mean_signal_electrons``.
    """
    charge = collect_charge(
        mean_signal_electrons, params, rng, prnu_gain=prnu_gain, dsnu_electrons=dsnu_electrons
    )
    return electrons_to_dn(add_read_noise(charge, params, rng), params)
