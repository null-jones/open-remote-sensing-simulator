"""Detector and optics parameters in the units the instrument model computes with.

:class:`DetectorParameters` is the flat, validated record every other function of
:mod:`orss.instrument` takes. :func:`detector_parameters_from_spec` fills it from a sensor
document (:class:`~orss.instrument.spec.SensorSpec`) and :func:`band_set_from_spec` builds
the matching :class:`~orss.core.BandSet`, so the core's resolution guard applies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from orss.core import (
    DEFAULT_MIN_COVERAGE,
    BandSet,
    GaussianResponse,
    Quadrature,
    SpectralGrid,
    SpectralResponse,
    SuperGaussianResponse,
)
from orss.errors import InvalidInstrumentParameterError, MissingApertureError
from orss.instrument.limits import MAX_DRNU_RELATIVE_STD, MAX_PRNU_RELATIVE_STD
from orss.instrument.spec import FramingCamera, SensorSpec

__all__ = ["DetectorParameters", "band_set_from_spec", "detector_parameters_from_spec"]

_M_PER_MM = 1e-3
_M_PER_UM = 1e-6


def _finite(name: str, value: float, *, minimum: float, strict: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.floating | np.integer):
        raise InvalidInstrumentParameterError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    bad = number <= minimum if strict else number < minimum
    if not math.isfinite(number) or bad:
        relation = "greater than" if strict else "at least"
        raise InvalidInstrumentParameterError(
            f"{name} must be finite and {relation} {minimum:g}, got {value!r}"
        )
    return number


@dataclass(frozen=True)
class DetectorParameters:
    """Everything the radiance-to-DN chain needs, in SI-based units named in the fields.

    Args:
        quantum_efficiency: electrons per incident photon, in (0, 1]; flat over each band.
        integration_time_s: exposure time ``t``, s, > 0.
        optics_transmission: ``tau_optics``, fraction in (0, 1], flat over each band.
        aperture_area_m2: entrance-pupil area ``A``, m^2, > 0.
        pixel_solid_angle_sr: instantaneous field of view of one pixel ``Omega``, sr, > 0.
        full_well_electrons: charge at which the pixel saturates, electrons, > 0.
        read_noise_electrons: RMS Gaussian read noise, electrons, >= 0.
        dark_current_electrons_per_s: mean dark generation rate, electrons s^-1, >= 0.
        bit_depth: bits per digital number, 1 to 32.
        gain_electrons_per_dn: conversion gain, electrons per DN, > 0. ``None`` means
            ``full_well_electrons / (2**bit_depth - 1)``, so that a full well is the largest DN
            (the sensor document's default).
        bias_dn: offset level in DN added before rounding and clipping, ``0 <= bias_dn <
            2**bit_depth - 1``. Default 0 here; the sensor document's default is 2 (see
            ``docs/physics/instrument.md``).
        prnu_relative_std: relative standard deviation of the per-pixel gain, 0 to 0.1. Describes
            the maps the caller builds with :func:`~orss.instrument.make_prnu_map`; the
            analytic SNR reads it.
        drnu_relative_std: relative standard deviation of the per-pixel factor on the dark rate
            (log-normal), 0 to 2; see :func:`~orss.instrument.make_dark_current_map`.
        offset_nonuniformity_electrons: standard deviation of the additive per-pixel offset,
            electrons, >= 0; see :func:`~orss.instrument.make_offset_map`.

    Raises:
        InvalidInstrumentParameterError: any value outside its range, non-finite, or not a
            real number (the message names the field).
    """

    quantum_efficiency: float
    integration_time_s: float
    optics_transmission: float
    aperture_area_m2: float
    pixel_solid_angle_sr: float
    full_well_electrons: float
    read_noise_electrons: float
    dark_current_electrons_per_s: float
    bit_depth: int
    gain_electrons_per_dn: float | None = None
    bias_dn: float = 0.0
    prnu_relative_std: float = 0.0
    drnu_relative_std: float = 0.0
    offset_nonuniformity_electrons: float = 0.0

    def __post_init__(self) -> None:
        for name, low in (
            ("quantum_efficiency", 0.0),
            ("optics_transmission", 0.0),
        ):
            value = _finite(name, getattr(self, name), minimum=low, strict=True)
            if value > 1.0:
                raise InvalidInstrumentParameterError(
                    f"{name} must be a fraction in (0, 1], got {value!r}"
                )
        for name in (
            "integration_time_s",
            "aperture_area_m2",
            "pixel_solid_angle_sr",
            "full_well_electrons",
        ):
            _finite(name, getattr(self, name), minimum=0.0, strict=True)
        for name in (
            "read_noise_electrons",
            "dark_current_electrons_per_s",
            "bias_dn",
            "offset_nonuniformity_electrons",
        ):
            _finite(name, getattr(self, name), minimum=0.0, strict=False)
        for name, limit in (
            ("prnu_relative_std", MAX_PRNU_RELATIVE_STD),
            ("drnu_relative_std", MAX_DRNU_RELATIVE_STD),
        ):
            value = _finite(name, getattr(self, name), minimum=0.0, strict=False)
            if value > limit:
                raise InvalidInstrumentParameterError(
                    f"{name} must be within 0 to {limit:g}, got {value!r}"
                )
        if (
            isinstance(self.bit_depth, bool)
            or not isinstance(self.bit_depth, int)
            or not 1 <= self.bit_depth <= 32
        ):
            raise InvalidInstrumentParameterError(
                f"bit_depth must be an integer from 1 to 32, got {self.bit_depth!r}"
            )
        if self.bias_dn >= 2**self.bit_depth - 1:
            raise InvalidInstrumentParameterError(
                f"bias_dn must be below the largest {self.bit_depth}-bit DN "
                f"({2**self.bit_depth - 1}), got {self.bias_dn!r}"
            )
        if self.gain_electrons_per_dn is not None:
            _finite("gain_electrons_per_dn", self.gain_electrons_per_dn, minimum=0.0, strict=True)

    @property
    def max_dn(self) -> int:
        """Largest representable digital number, ``2**bit_depth - 1``."""
        return int(2**self.bit_depth - 1)

    @property
    def gain_e_per_dn(self) -> float:
        """The gain actually used, electrons per DN (the default if none was given)."""
        if self.gain_electrons_per_dn is None:
            return self.full_well_electrons / self.max_dn
        return float(self.gain_electrons_per_dn)

    @property
    def dark_electrons(self) -> float:
        """Mean dark electrons per pixel per exposure, ``dark rate * t``."""
        return self.dark_current_electrons_per_s * self.integration_time_s

    @property
    def etendue_time_m2_sr_s(self) -> float:
        """Exposure ``t * A * Omega`` in m^2 sr s: the factor that turns photon radiance
        (photons s^-1 m^-2 sr^-1 nm^-1) times a spectral width (nm) into photons."""
        return self.integration_time_s * self.aperture_area_m2 * self.pixel_solid_angle_sr


def detector_parameters_from_spec(spec: SensorSpec) -> DetectorParameters:
    """Build :class:`DetectorParameters` from a sensor document.

    Equations: aperture area ``A = pi (D / 2)^2`` (``D`` = ``optics.aperture_diameter_mm``,
    converted to m). Pixel solid angle for a framing camera ``Omega = (p / f)^2`` with pixel
    pitch ``p`` and focal length ``f`` (small-angle, on-axis); for a GSD camera
    ``Omega = (GSD / H)^2`` with the ground sample distance at nadir and platform altitude
    ``H`` (flat-Earth, nadir; the instantaneous field of view is a property of the optics, so
    it does not change with ``platform.view_zenith_deg``).

    Raises:
        MissingApertureError: ``optics.aperture_diameter_mm`` is not set.

    Reference: J. R. Schott, *Remote Sensing: The Image Chain Approach*, 2nd ed. (2007),
    chapter on radiometry of imaging systems; derivation in ``docs/physics/instrument.md``.
    """
    diameter_mm = spec.optics.aperture_diameter_mm
    if diameter_mm is None:
        raise MissingApertureError(
            "cannot convert radiance to electrons: set optics.aperture_diameter_mm in the sensor "
            "document (entrance pupil diameter in mm, for example 150 for a 15 cm telescope)"
        )
    radius_m = 0.5 * diameter_mm * _M_PER_MM
    camera = spec.camera
    if isinstance(camera, FramingCamera):
        ratio = (camera.pixel_pitch_um * _M_PER_UM) / (camera.focal_length_mm * _M_PER_MM)
    else:
        ratio = camera.gsd_m / spec.platform.altitude_m
    det = spec.detector
    return DetectorParameters(
        quantum_efficiency=det.quantum_efficiency,
        integration_time_s=det.integration_time_s,
        optics_transmission=spec.optics.transmission,
        aperture_area_m2=math.pi * radius_m**2,
        pixel_solid_angle_sr=ratio**2,
        full_well_electrons=det.full_well_electrons,
        read_noise_electrons=det.read_noise_electrons,
        dark_current_electrons_per_s=det.dark_current_electrons_per_s,
        bit_depth=det.bit_depth,
        gain_electrons_per_dn=det.gain_electrons_per_dn,
        bias_dn=det.effective_bias_dn,
        prnu_relative_std=det.prnu_relative_std,
        drnu_relative_std=det.drnu_relative_std,
        offset_nonuniformity_electrons=det.offset_nonuniformity_electrons,
    )


def band_set_from_spec(
    spec: SensorSpec,
    grid: SpectralGrid,
    *,
    quadrature: Quadrature = "auto",
    min_coverage: float = DEFAULT_MIN_COVERAGE,
) -> BandSet:
    """The sensor document's bands as a :class:`~orss.core.BandSet` on ``grid``, in the
    document's sorted order (:meth:`SensorSpec.band_table`: by centre wavelength, then id).

    Each band is a Gaussian (shape order 2) or super-Gaussian response of the given centre and
    FWHM, peak-normalised to 1. The core's guard applies: a grid that does not resolve a band,
    or that cuts it, is refused.

    Raises:
        ResponseUndersampledError, ResponseTruncatedError, ResponseOutsideGridError: from
            :class:`~orss.core.BandSet`, naming the band.
    """
    responses: list[SpectralResponse] = []
    for band in spec.band_table():
        if band.order == 2.0:
            responses.append(GaussianResponse(band.center_nm, band.fwhm_nm))
        else:
            responses.append(SuperGaussianResponse(band.center_nm, band.fwhm_nm, band.order))
    return BandSet(responses, grid, quadrature=quadrature, min_coverage=min_coverage)
