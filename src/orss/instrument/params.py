"""Detector and optics parameters in the units the instrument model computes with.

:class:`DetectorParameters` is the flat, validated record every other function of
:mod:`orss.instrument` takes. :func:`detector_parameters_from_spec` fills it from a sensor
document (:class:`~orss.instrument.spec.SensorSpec`) and :func:`band_set_from_spec` builds
the matching :class:`~orss.core.BandSet`, so the core's resolution guard applies.

**Thread safety.** :class:`DetectorParameters` is a frozen dataclass and the functions are pure,
so all may be used from several threads at once.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from orss.core import (
    DEFAULT_MIN_COVERAGE,
    BandSet,
    GaussianResponse,
    Quadrature,
    SpectralGrid,
    SpectralResponse,
    SuperGaussianResponse,
    TabulatedResponse,
)
from orss.errors import InvalidInstrumentParameterError, MissingApertureError
from orss.instrument import _validate
from orss.instrument._defaults import (
    MAX_GAIN_ELECTRONS_PER_DN,
    MIN_GAIN_ELECTRONS_PER_DN,
    default_bias_dn,
)
from orss.instrument.limits import MAX_DRNU_RELATIVE_STD, MAX_POISSON_MEAN, MAX_PRNU_RELATIVE_STD
from orss.instrument.spec import FramingCamera, SensorSpec

__all__ = [
    "DetectorParameters",
    "band_set_from_spec",
    "default_bias_dn",
    "default_gain_electrons_per_dn",
    "detector_parameters_from_spec",
    "max_dn_for_bit_depth",
]

_M_PER_MM = 1e-3
_M_PER_UM = 1e-6


def max_dn_for_bit_depth(bit_depth: int) -> int:
    """Largest digital number of a ``bit_depth``-bit converter, ``2**bit_depth - 1``.

    The one place in the instrument package where this is computed (the sensor document's
    validators, which must not import this package, evaluate the same expression inline).
    """
    return int(2**bit_depth - 1)


def default_gain_electrons_per_dn(full_well_electrons: float, bit_depth: int) -> float:
    """The conversion gain used when none is given: ``full_well / (2**bit_depth - 1)``
    electrons per DN, so that a full well is the largest DN (the sensor document's rule,
    ``detector.gain_electrons_per_dn``; the one place the package computes it)."""
    return float(full_well_electrons) / max_dn_for_bit_depth(bit_depth)


def _finite(name: str, value: object, *, minimum: float, strict: bool) -> float:
    number = _validate.real(name, value)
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
        gain_electrons_per_dn: conversion gain, electrons per DN, 1e-6 to 1e9. ``None`` (the
            default) means :func:`default_gain_electrons_per_dn`, ``full_well_electrons /
            (2**bit_depth - 1)``, so that a full well is the largest DN (the sensor document's
            default). NaN is refused. **The attribute always holds the resolved value** (a
            float), so ``params.gain_electrons_per_dn`` is what the model uses.
        bias_dn: offset level in DN added before rounding and clipping, ``0 <= bias_dn <
            2**bit_depth - 1``. ``None`` (the default) means :func:`default_bias_dn`, the
            smallest whole DN, at least 2, that keeps the dark pixels three noise standard
            deviations above the zero clip (the sensor document uses the same rule). **The
            attribute always holds the resolved value.** NaN is refused.
        prnu_relative_std: relative standard deviation of the per-pixel gain, 0 to 0.1. Describes
            the maps the caller builds with :func:`~orss.instrument.make_prnu_map`; the
            analytic SNR reads it.
        drnu_relative_std: relative standard deviation of the per-pixel factor on the dark rate
            (log-normal), 0 to 2; see :func:`~orss.instrument.make_dark_current_map`.
        offset_nonuniformity_electrons: standard deviation of the additive per-pixel offset,
            electrons, >= 0; see :func:`~orss.instrument.make_offset_map`.
        pattern_seed: which specimen of the sensor the maps of the three figures above are
            (:func:`~orss.instrument.detector_pattern`), an integer >= 0.
        pattern_by_column: True for a detector that is one row read for every image line (a
            pushbroom), so the maps vary with the column and band only.

    Every numeric field also accepts a NumPy scalar and is stored as a Python ``float`` (or
    ``int`` for ``bit_depth``), so equal parameters compare and hash equal.

    Raises:
        InvalidInstrumentParameterError: any value outside its range, non-finite, or not a
            real number (the message names the field); ``dark_current_electrons_per_s *
            integration_time_s`` above 9e18 electrons, the largest mean the Poisson sampler
            accepts.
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
    # ``None`` (the default) means "resolve by the documented rule"; the attributes always hold
    # the resolved float after ``__post_init__``, so they are annotated as floats.
    gain_electrons_per_dn: float = None  # type: ignore[assignment]
    bias_dn: float = None  # type: ignore[assignment]
    prnu_relative_std: float = 0.0
    drnu_relative_std: float = 0.0
    offset_nonuniformity_electrons: float = 0.0
    pattern_seed: int = 0
    pattern_by_column: bool = False

    def __post_init__(self) -> None:
        set_ = object.__setattr__  # frozen: normalise NumPy scalars to Python numbers
        for name, low in (
            ("quantum_efficiency", 0.0),
            ("optics_transmission", 0.0),
        ):
            value = _finite(name, getattr(self, name), minimum=low, strict=True)
            if value > 1.0:
                raise InvalidInstrumentParameterError(
                    f"{name} must be a fraction in (0, 1], got {value!r}"
                )
            set_(self, name, value)
        for name in (
            "integration_time_s",
            "aperture_area_m2",
            "pixel_solid_angle_sr",
            "full_well_electrons",
        ):
            set_(self, name, _finite(name, getattr(self, name), minimum=0.0, strict=True))
        for name in (
            "read_noise_electrons",
            "dark_current_electrons_per_s",
            "offset_nonuniformity_electrons",
        ):
            set_(self, name, _finite(name, getattr(self, name), minimum=0.0, strict=False))
        for name, limit in (
            ("prnu_relative_std", MAX_PRNU_RELATIVE_STD),
            ("drnu_relative_std", MAX_DRNU_RELATIVE_STD),
        ):
            value = _finite(name, getattr(self, name), minimum=0.0, strict=False)
            if value > limit:
                raise InvalidInstrumentParameterError(
                    f"{name} must be within 0 to {limit:g}, got {value!r}"
                )
            set_(self, name, value)
        bit_depth = _validate.integer("bit_depth", self.bit_depth)
        if not 1 <= bit_depth <= 32:
            raise InvalidInstrumentParameterError(
                f"bit_depth must be an integer from 1 to 32, got {self.bit_depth!r}"
            )
        set_(self, "bit_depth", bit_depth)
        seed = _validate.integer("pattern_seed", self.pattern_seed, minimum=0)
        set_(self, "pattern_seed", seed)
        if not isinstance(self.pattern_by_column, bool):
            raise InvalidInstrumentParameterError(
                f"pattern_by_column must be True or False, got {self.pattern_by_column!r}"
            )
        if self.dark_current_electrons_per_s * self.integration_time_s > MAX_POISSON_MEAN:
            raise InvalidInstrumentParameterError(
                f"dark_current_electrons_per_s * integration_time_s = "
                f"{self.dark_current_electrons_per_s * self.integration_time_s:g} electrons "
                f"exceeds {MAX_POISSON_MEAN:g}, the largest mean the Poisson sampler accepts; "
                "check dark_current_electrons_per_s and integration_time_s"
            )
        raw_gain: object = self.gain_electrons_per_dn
        raw_bias: object = self.bias_dn
        if raw_gain is None:
            gain = default_gain_electrons_per_dn(self.full_well_electrons, bit_depth)
        else:
            gain = _finite("gain_electrons_per_dn", raw_gain, minimum=0.0, strict=True)
            if not MIN_GAIN_ELECTRONS_PER_DN <= gain <= MAX_GAIN_ELECTRONS_PER_DN:
                raise InvalidInstrumentParameterError(
                    f"gain_electrons_per_dn must be from {MIN_GAIN_ELECTRONS_PER_DN:g} to "
                    f"{MAX_GAIN_ELECTRONS_PER_DN:g} electrons per DN (None means "
                    f"full_well_electrons / (2**bit_depth - 1)), got {self.gain_electrons_per_dn!r}"
                )
        set_(self, "gain_electrons_per_dn", gain)
        if raw_bias is None:
            bias = default_bias_dn(
                bit_depth=bit_depth,
                gain_electrons_per_dn=gain,
                read_noise_electrons=self.read_noise_electrons,
                dark_electrons=self.dark_electrons,
                offset_nonuniformity_electrons=self.offset_nonuniformity_electrons,
                drnu_relative_std=self.drnu_relative_std,
            )
        else:
            bias = _finite("bias_dn", raw_bias, minimum=0.0, strict=False)
            if bias >= max_dn_for_bit_depth(bit_depth):
                raise InvalidInstrumentParameterError(
                    f"bias_dn must be below the largest {bit_depth}-bit DN "
                    f"({max_dn_for_bit_depth(bit_depth)}), got {self.bias_dn!r}"
                )
        set_(self, "bias_dn", bias)

    @property
    def max_dn(self) -> int:
        """Largest representable digital number, ``2**bit_depth - 1``."""
        return max_dn_for_bit_depth(self.bit_depth)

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

    Units of the result: ``aperture_area_m2`` in m^2, ``pixel_solid_angle_sr`` in sr,
    ``integration_time_s`` in s, electrons for charges, DN for ``bias_dn``.

    The fixed pattern of a camera given by GSD and swath is that of a pushbroom (one value
    per column and band); a framing camera has one per pixel.

    Validity: on-axis, small-angle, flat-Earth nadir geometry (see
    ``docs/science/physics/instrument.md``).

    Raises:
        MissingApertureError: ``optics.aperture_diameter_mm`` is not set.

    Reference: J. R. Schott, *Remote Sensing: The Image Chain Approach*, 2nd ed. (2007),
    chapter on radiometry of imaging systems; derivation in ``docs/science/physics/instrument.md``.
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
        gain_electrons_per_dn=det.gain_electrons_per_dn,  # type: ignore[arg-type]
        bias_dn=det.bias_dn,  # type: ignore[arg-type]
        prnu_relative_std=det.prnu_relative_std,
        drnu_relative_std=det.drnu_relative_std,
        offset_nonuniformity_electrons=det.offset_nonuniformity_electrons,
        pattern_seed=det.pattern_seed,
        # a camera given by GSD and swath is a pushbroom; a framing camera has a 2-D array
        pattern_by_column=not isinstance(camera, FramingCamera),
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
    FWHM, peak-normalised to 1, or its own tabulated response. The core's guard applies: a grid that
    does not resolve a band, or that cuts it, is refused.

    Raises:
        ResponseUndersampledError, ResponseTruncatedError, ResponseOutsideGridError: from
            :class:`~orss.core.BandSet`, naming the band.
    """
    responses: list[SpectralResponse] = []
    for band in spec.band_table():
        if band.response is not None:
            responses.append(
                TabulatedResponse.from_arrays(
                    band.response.wavelength_nm, band.response.relative_response
                )
            )
        elif band.order == 2.0:
            responses.append(GaussianResponse(band.center_nm, band.fwhm_nm))
        else:
            responses.append(SuperGaussianResponse(band.center_nm, band.fwhm_nm, band.order))
    return BandSet(responses, grid, quadrature=quadrature, min_coverage=min_coverage)
