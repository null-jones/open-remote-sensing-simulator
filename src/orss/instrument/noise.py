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

All randomness comes from the ``numpy.random.Generator`` passed in, drawn in the order above
(signal, dark, read), each over the whole array in C order. The fixed-pattern maps are inputs
built beforehand with their own generators. Same inputs and generator state give the same
output.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike, NDArray

from orss.errors import InstrumentShapeError, InvalidInstrumentParameterError, InvalidSignalError
from orss.instrument.limits import MAX_DRNU_RELATIVE_STD, MAX_PRNU_RELATIVE_STD
from orss.instrument.params import DetectorParameters

__all__ = [
    "MAX_DRNU_RELATIVE_STD",
    "MAX_PRNU_RELATIVE_STD",
    "add_offset_pattern",
    "add_read_noise",
    "collect_charge",
    "detect",
    "electrons_to_dn",
    "make_dark_current_map",
    "make_offset_map",
    "make_prnu_map",
]

FloatArray = NDArray[np.float64]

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


def make_dark_current_map(
    shape: Sequence[int], *, relative_std: float, rng: Generator
) -> FloatArray:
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
        shape: map shape, as for :func:`make_prnu_map`.
        relative_std: ``s``, dimensionless, 0 to :data:`MAX_DRNU_RELATIVE_STD` (2).
        rng: the generator for this map.

    Returns:
        float64 factors, mean 1 (up to sampling error), all positive; exactly 1 when ``s = 0``.

    Raises:
        InvalidInstrumentParameterError, InstrumentShapeError: as for :func:`make_prnu_map`.

    Reference: EMVA Standard 1288, Release 4.0 Linear (2021), section 3.1 (dark current);
    a heavy-tailed right-skewed dark-current distribution is described in J. R. Janesick,
    *Photon Transfer* (SPIE Press, 2007), chapter 4.
    """
    s = _non_negative_finite("relative_std", relative_std, maximum=MAX_DRNU_RELATIVE_STD)
    gen = _generator(rng)
    dims = _shape(shape)
    sigma2 = math.log1p(s * s)
    factors: FloatArray = np.exp(-0.5 * sigma2 + math.sqrt(sigma2) * gen.standard_normal(dims))
    return factors


def make_offset_map(shape: Sequence[int], *, std_electrons: float, rng: Generator) -> FloatArray:
    """An offset non-uniformity map (EMVA 1288 DSNU), generated once and reused for every frame.

    Equation: ``o = s z`` with ``z`` standard normal: an additive per-pixel offset in electrons,
    mean 0 and standard deviation ``s``. It is added after read noise and is neither
    Poisson-sampled nor floored: the offset is electronic, not collected charge.

    Args:
        shape: map shape, as for :func:`make_prnu_map`.
        std_electrons: ``s``, electrons, >= 0 and finite.
        rng: the generator for this map.

    Returns:
        float64 offsets, electrons.

    Raises:
        InvalidInstrumentParameterError, InstrumentShapeError: as for :func:`make_prnu_map`.

    Reference: EMVA Standard 1288, Release 4.0 Linear (2021), sections 3.1 and 6.5 (DSNU1288).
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
    if not np.isfinite(array).all():
        raise InvalidInstrumentParameterError(f"{name} must be finite; it contains NaN or inf")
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
    dark_current_gain: ArrayLike | None = None,
) -> FloatArray:
    """Charge in the well after one exposure: fixed pattern, shot noise, dark current, saturation.

    Equations, per pixel and band::

        N_sig  ~ Poisson(g * S)                  S = mean signal electrons, g = PRNU gain
        N_dark ~ Poisson(k * D)                  D = dark rate * t, k = DRNU factor (>= 0)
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
        dark_current_gain: optional ``k`` from :func:`make_dark_current_map`; default none
            (k = 1). Must be finite and non-negative.

    Returns:
        Electrons, float64 holding integers, same shape as the signal, at most the full well.

    Raises:
        InvalidSignalError: the signal is NaN, infinite, negative or above 9e18 electrons.
        InstrumentShapeError: a fixed-pattern map does not broadcast to the signal's shape.
        InvalidInstrumentParameterError: a map is negative or not finite.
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
    dark_factor = _checked_map("dark_current_gain", dark_current_gain, signal.shape)
    mean = signal if gain is None else signal * gain
    if (mean > _MAX_POISSON_MEAN).any():
        raise InvalidSignalError(
            f"mean signal above {_MAX_POISSON_MEAN:g} electrons cannot be sampled; check the "
            "radiance units (W m^-2 sr^-1 nm^-1) and the aperture"
        )
    dark = np.full(signal.shape, params.dark_electrons, dtype=np.float64)
    if dark_factor is not None:
        if (dark_factor < 0).any():
            raise InvalidInstrumentParameterError(
                "dark_current_gain must be non-negative (a multiplicative factor on a rate); "
                "build it with make_dark_current_map"
            )
        dark = dark * dark_factor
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


def add_offset_pattern(electrons: ArrayLike, offset_electrons: ArrayLike | None) -> FloatArray:
    """Add the fixed per-pixel offset (offset non-uniformity): ``E' = E + o``, electrons.

    The offset is electronic, so it is applied after read noise, is not Poisson-sampled and may
    be negative about the bias level; there is no floor.

    Args:
        electrons: ``E``, any shape.
        offset_electrons: ``o`` from :func:`make_offset_map`, broadcasting to ``electrons``;
            ``None`` means no offset pattern.

    Raises:
        InstrumentShapeError: the map does not broadcast to the shape of ``electrons``.
        InvalidInstrumentParameterError: the map is not finite.

    Reference: EMVA Standard 1288, Release 4.0 Linear (2021), section 3.1.
    """
    values: FloatArray = np.asarray(electrons, dtype=np.float64)
    offset = _checked_map("offset_electrons", offset_electrons, values.shape)
    if offset is None:
        return values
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

    ``bias_dn`` is the offset level of the electronics, added before rounding and clipping so
    that read noise on a dark pixel is not clipped at DN 0 (EMVA 1288 Release 4.0, 2.7 and
    6.5). ``rint`` rounds half to even (``numpy.rint``). Reason: round-to-nearest has zero mean
    error, so the quantiser adds no bias and its noise is the Δ²/12 of a uniform error, where
    ``floor`` would bias every reading by -0.5 DN; half-to-even (not half-up) keeps the
    remaining bias on exact halves at zero as well. Values below 0 clip to 0 and values above
    the largest code clip to it; these are the only clips, and the analytic SNR flags the
    regimes where they bite.

    Args:
        electrons: ``E``, any shape, finite.
        params: detector values (``gain_e_per_dn``, ``bias_dn`` and ``bit_depth``).

    Returns:
        Unsigned integer array, ``uint8`` for up to 8 bits, ``uint16`` up to 16, else
        ``uint32``.

    Raises:
        InvalidSignalError: non-finite electrons.
    """
    values: FloatArray = np.asarray(electrons, dtype=np.float64)
    if not np.isfinite(values).all():
        raise InvalidSignalError("electrons must be finite to be converted to digital numbers")
    codes = np.clip(
        np.rint(values / params.gain_e_per_dn + params.bias_dn), 0.0, float(params.max_dn)
    )
    return codes.astype(_dn_dtype(params.bit_depth))


def detect(
    mean_signal_electrons: ArrayLike,
    params: DetectorParameters,
    rng: Generator,
    *,
    prnu_gain: ArrayLike | None = None,
    dark_current_gain: ArrayLike | None = None,
    offset_electrons: ArrayLike | None = None,
) -> NDArray[np.unsignedinteger[Any]]:
    """Mean signal electrons to digital numbers for one exposure: the whole detector chain.

    Runs :func:`collect_charge`, :func:`add_read_noise`, :func:`add_offset_pattern` and
    :func:`electrons_to_dn` in that order; see the module docstring for the order and reasons.

    Returns:
        Unsigned integer DN array, same shape as ``mean_signal_electrons``.
    """
    charge = collect_charge(
        mean_signal_electrons,
        params,
        rng,
        prnu_gain=prnu_gain,
        dark_current_gain=dark_current_gain,
    )
    noisy = add_offset_pattern(add_read_noise(charge, params, rng), offset_electrons)
    return electrons_to_dn(noisy, params)
