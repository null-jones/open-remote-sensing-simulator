"""Noise and digital numbers from a published signal-to-noise ratio, with no optics.

A sensor document may state, per band, the ratio measured at a reference radiance instead of an
aperture (``noise``, :class:`~orss.instrument.spec.SignalToNoise`). The variance of the noise at
radiance ``L`` is then::

    v(L) = v_ref (s + (1 - s) L / L_ref),   v_ref = (L_ref / SNR_ref)^2

with ``s`` the share of ``v_ref`` that does not depend on the signal. The signal part is shot
noise, drawn as ``k Poisson(L / k)`` with ``k = (1 - s) v_ref / L_ref`` (mean ``L``, variance
``k L``); the rest is Gaussian with variance ``s v_ref``. The digital number is the product's
scaled top-of-atmosphere reflectance. Derivation and published values:
``docs/science/physics/instrument.md``, section 3d.

**Thread safety.** The functions are pure.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.errors import InstrumentShapeError, InvalidInstrumentParameterError, InvalidSignalError
from orss.instrument import _validate
from orss.instrument.limits import DEFAULT_MAX_OUTPUT_BYTES
from orss.instrument.spec import SensorSpec
from orss.instrument.streams import (
    COMPONENT_READ,
    COMPONENT_SHOT,
    STREAM_RATIO,
    SeedLike,
    as_seed_sequence,
    check_column_start,
    column_groups,
    row_generator,
)

__all__ = ["RatioNoise", "ratio_noise_from_spec", "simulate_ratio_dn"]

_LEAST_SHOT_SHARE = 1e-6
"""Below this shot share the noise is drawn as the fixed part alone: the Poisson mean would be
too large to sample."""


_MOST_COUNTS = 1e18
"""Largest Poisson mean drawn; NumPy's generator fails just above."""


@dataclass(frozen=True)
class RatioNoise:
    """The noise of each band, in the order of :meth:`SensorSpec.band_table`.

    Args:
        reference_radiance_w_m2_sr_nm: ``L_ref``, W m^-2 sr^-1 nm^-1, > 0, per band.
        snr: ratio at ``L_ref``, dimensionless, > 0, per band.
        fixed_share: ``s``, 0 to 1, per band.
        bit_depth: bits of the product's digital numbers.
        dn_per_unit_reflectance: DN per unit of reflectance.
        offset_dn: DN of a reflectance of 0.
        sun_zenith_in_reflectance: whether the reflectance is divided by cos(sun zenith).
        pixel_size_m: side of the ground pixel each band's ratio is stated for, m, NaN where
            none is stated; None: none for any band.
    """

    reference_radiance_w_m2_sr_nm: NDArray[np.float64]
    snr: NDArray[np.float64]
    fixed_share: NDArray[np.float64]
    bit_depth: int
    dn_per_unit_reflectance: float
    offset_dn: float
    sun_zenith_in_reflectance: bool
    pixel_size_m: NDArray[np.float64] | None = None

    @property
    def max_dn(self) -> int:
        """Largest digital number, ``2**bit_depth - 1``; a saturated pixel reads it."""
        return int(2**self.bit_depth - 1)

    def select(self, bands: Sequence[int]) -> RatioNoise:
        """The noise of some bands, by index."""
        pick = list(bands)
        return RatioNoise(
            self.reference_radiance_w_m2_sr_nm[pick],
            self.snr[pick],
            self.fixed_share[pick],
            self.bit_depth,
            self.dn_per_unit_reflectance,
            self.offset_dn,
            self.sun_zenith_in_reflectance,
            None if self.pixel_size_m is None else self.pixel_size_m[pick],
        )

    def at_pixel_size(self, drawn_m: Sequence[float]) -> RatioNoise:
        """The noise of pixels ``drawn_m`` wide (one side per band, m, on the ground).

        ``SNR = SNR_stated * drawn_m / pixel_size_m``: independent noise averaged over an area
        of ``n`` stated pixels has ``1/n`` of the variance, shot and fixed alike, so the share
        does not change. A band that states no pixel size keeps its ratio.

        Validity: independent noise from pixel to pixel. A smaller pixel than the stated one
        follows the same law, as an extrapolation.
        """
        if self.pixel_size_m is None:
            return self
        factor = np.asarray(drawn_m, np.float64) / self.pixel_size_m
        snr = self.snr * np.where(np.isnan(factor), 1.0, factor)
        return replace(self, snr=snr, pixel_size_m=np.asarray(drawn_m, np.float64))

    def noise_std_w_m2_sr_nm(self, radiance_w_m2_sr_nm: ArrayLike) -> NDArray[np.float64]:
        """Standard deviation of the noise at a radiance, ``sqrt(v(L))``.

        Args:
            radiance_w_m2_sr_nm: W m^-2 sr^-1 nm^-1, >= 0, bands on the last axis.

        Returns:
            W m^-2 sr^-1 nm^-1. The product's rounding is not included.

        Validity: the two-term model, fitted at or around ``L_ref``; far from it the split
        between the terms is an assumption unless the publication gives it.

        Reference: Morfitt et al. 2015, Remote Sensing 7(2), 2208, equation 1.
        """
        ratio = np.asarray(radiance_w_m2_sr_nm, np.float64) / self.reference_radiance_w_m2_sr_nm
        reference = (self.reference_radiance_w_m2_sr_nm / self.snr) ** 2
        return np.sqrt(reference * (self.fixed_share + (1.0 - self.fixed_share) * ratio))


def ratio_noise_from_spec(spec: SensorSpec) -> RatioNoise:
    """:class:`RatioNoise` of a sensor document with ``noise``.

    Raises:
        InvalidInstrumentParameterError: the document states no noise.
    """
    noise = spec.noise
    if noise is None:
        raise InvalidInstrumentParameterError(
            "the sensor document states no noise by ratio (noise.type: signal_to_noise)"
        )
    bands = [noise.bands[band.id] for band in spec.band_table()]
    dn = noise.digital_numbers
    return RatioNoise(
        np.array([b.reference_radiance_w_m2_sr_nm for b in bands]),
        np.array([b.snr for b in bands]),
        np.array([noise.fixed_share if b.fixed_share is None else b.fixed_share for b in bands]),
        dn.bit_depth,
        dn.dn_per_unit_reflectance,
        dn.offset_dn,
        dn.sun_zenith_in_reflectance,
        np.array([np.nan if b.pixel_size_m is None else b.pixel_size_m for b in bands]),
    )


def simulate_ratio_dn(
    radiance_w_m2_sr_nm: ArrayLike,
    noise: RatioNoise,
    reflectance_per_radiance: ArrayLike,
    noise_seed: SeedLike,
    *,
    row_start: int = 0,
    column_start: int = 0,
    frame: int = 0,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> tuple[NDArray[np.unsignedinteger[Any]], NDArray[np.bool_]]:
    """One tile of band-mean radiance to noisy digital numbers and saturation flags.

    Equation: ``DN = clip(rint(q r L' + o), 1, 2^bits - 1)`` with ``L'`` the radiance with
    noise (module docstring), ``q`` DN per unit reflectance, ``r`` the reflectance per unit
    radiance and ``o`` the offset. DN 0 is left for no-data (a NaN radiance).

    Args:
        radiance_w_m2_sr_nm: ``(rows, columns, bands)`` band-mean radiance, W m^-2 sr^-1 nm^-1,
            >= 0; NaN is a missing value.
        noise: the bands' noise, in the order of the last axis.
        reflectance_per_radiance: per band, (W m^-2 sr^-1 nm^-1)^-1: ``pi / (E cos(sun
            zenith))``, or ``pi / E`` without the sun angle.
        noise_seed: seed of the frame noise, as for :func:`~orss.instrument.simulate_dn_block`.
        row_start, column_start: the tile's place in the image; the latter a multiple of 256.
            One stream per row and column group, so any tiling gives the same numbers.
        frame: exposure number.
        max_output_bytes: refuse a larger output.

    Returns:
        ``(dn, saturated)``, ``(rows, columns, bands)``; ``dn`` is unsigned, ``saturated`` is
        True where the value was above the largest DN.

    Validity: as :meth:`RatioNoise.noise_std_w_m2_sr_nm`; the noise of pixels and bands is
    independent, without fixed pattern.

    Reference: USGS, Using the USGS Landsat Level-1 Data Product; ESA, Sentinel-2 L1C.
    """
    radiance = _validate.as_real_array("radiance_w_m2_sr_nm", radiance_w_m2_sr_nm)
    per_radiance = np.asarray(reflectance_per_radiance, np.float64)
    bands = noise.snr.size
    if radiance.ndim != 3 or radiance.shape[-1] != bands or per_radiance.shape != (bands,):
        raise InstrumentShapeError(
            f"radiance must be (rows, columns, {bands}) and reflectance_per_radiance ({bands},); "
            f"got {radiance.shape} and {per_radiance.shape}"
        )
    if np.any(radiance < 0) or np.any(np.isinf(radiance)):
        raise InvalidSignalError("radiance must be 0 or more and finite, or NaN for no data")
    row_start = _validate.integer("row_start", row_start, minimum=0)
    column_start = check_column_start(column_start)
    frame = _validate.integer("frame", frame, minimum=0)
    dtype: type[np.unsignedinteger[Any]] = (
        np.uint8 if noise.bit_depth <= 8 else np.uint16 if noise.bit_depth <= 16 else np.uint32
    )
    _validate.check_output_bytes(
        "the digital numbers", radiance.size, np.dtype(dtype).itemsize + 1, max_output_bytes
    )
    root = as_seed_sequence("noise_seed", noise_seed)
    reference = (noise.reference_radiance_w_m2_sr_nm / noise.snr) ** 2
    fixed = np.sqrt(noise.fixed_share * reference)
    shot_share = 1.0 - noise.fixed_share
    shot = np.where(
        shot_share < _LEAST_SHOT_SHARE,
        0.0,
        shot_share * reference / noise.reference_radiance_w_m2_sr_nm,
    )
    per_dn = noise.dn_per_unit_reflectance * per_radiance
    dn = np.empty(radiance.shape, dtype)
    saturated = np.empty(radiance.shape, np.bool_)
    for row in range(radiance.shape[0]):
        for group, columns in column_groups(radiance.shape[1], column_start):
            key = (STREAM_RATIO, frame, row_start + row, group)
            values = np.asarray(radiance[row, columns], np.float64)
            missing = np.isnan(values)
            signal = np.where(missing, 0.0, values)
            mean = np.divide(signal, shot, out=np.zeros_like(signal), where=shot > 0)
            if np.any(mean > _MOST_COUNTS):
                raise InvalidSignalError(
                    "the radiance is too large for the stated noise: check noise.bands."
                    "<band>.reference_radiance_w_m2_sr_nm and .snr against the radiance"
                )
            counted = row_generator(root, *key, COMPONENT_SHOT).poisson(mean)
            noisy = np.where(shot > 0, counted * shot, signal)
            noisy += fixed * row_generator(root, *key, COMPONENT_READ).standard_normal(signal.shape)
            level = np.rint(noisy * per_dn + noise.offset_dn)
            saturated[row, columns] = ~missing & (level > noise.max_dn)
            found = np.clip(level, 1, noise.max_dn).astype(dtype)
            found[missing] = 0
            dn[row, columns] = found
    return dn, saturated
