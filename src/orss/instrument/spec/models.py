"""Sensor spec v0: bands, camera geometry, platform, detector and optics.

Each band has a centre, a full width at half maximum (FWHM) and a shape:

- ``gaussian``: R(λ) = exp(-ln 2 · (2 (λ - c) / FWHM)²), the default;
- ``super_gaussian`` of order n: R(λ) = exp(-ln 2 · |2 (λ - c) / FWHM|ⁿ), flatter
  topped and steeper sided, closer to the filter bands of multispectral imagers.

Both are 1/2 at λ = c ± FWHM/2. A band may instead give a tabulated ``response`` (a table of
wavelength and relative response, linear between entries and zero outside), for a published or
measured curve; its ``center_nm`` and ``fwhm_nm`` then only label it and must agree with the table.
A band's *support* at level 2^-L is
c ± (FWHM/2) · L^(1/n): ±1.5 FWHM for a Gaussian at 2^-9, ±0.66 FWHM for order 8.

A band's full support must lie within 100 to 100 000 nm, the range of a run's spectral grid, so
a centre must be at least 1.5 FWHM (a Gaussian) from either end; each band's FWHM is at least
0.003 nm, so that the grid derived from the sensor (step FWHM / 3, at least 0.001 nm) is valid.

Angles follow the scene conventions: zenith from the local vertical (geometric),
azimuth clockwise from north, both in degrees. ``altitude_m`` with
``view_zenith_deg`` places the camera (spherical Earth for its distance, flat ground).
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from typing import Annotated, Any, Literal, Self

from pydantic import AllowInfNan, BeforeValidator, Field, Strict, model_validator

from orss.instrument._defaults import default_bias_dn
from orss.specs.base import (
    MIN_FWHM_NM,
    MIN_GRID_STEP_NM,
    FiniteFloat,
    Id,
    Metadata,
    Name,
    Problem,
    SchemaVersion,
    SpecModel,
    StrictInt,
    duplicate_problems,
    raise_problems,
    range_problems,
    safe_count,
)
from orss.specs.codes import IssueCode, Severity
from orss.specs.hashing import NEW_FIELD, Added

__all__ = [
    "CORE_SUPPORT_LOG2",
    "FULL_SUPPORT_LOG2",
    "HIGH_ZENITH_DEG",
    "MAX_BANDS",
    "MAX_BLUR_PX",
    "MAX_MTF_AT_NYQUIST",
    "MAX_PIXELS_PER_SIDE",
    "BandBlurParts",
    "BandList",
    "BandMtf",
    "BandResponse",
    "BandShape",
    "Bands",
    "Blur",
    "Camera",
    "Detector",
    "FramingCamera",
    "GaussianShape",
    "GsdCamera",
    "ListedBand",
    "MtfBlur",
    "Optics",
    "PartsBlur",
    "Platform",
    "ReflectanceDn",
    "RegularBands",
    "ResolvedBand",
    "SensorSpec",
    "SignalToNoise",
    "SnrBand",
    "SuperGaussianShape",
    "support_half_width_nm",
]

MAX_BANDS = 4096
"""Most bands a sensor may have."""
MAX_PIXELS_PER_SIDE = 65_536
"""Most detector columns or rows."""
MIN_F_NUMBER = 0.5
"""The smallest f-number an imaging system in air can have (numerical aperture 1)."""
HIGH_ZENITH_DEG = 80.0
"""Above this view zenith angle plane-parallel geometry degrades; a warning is given."""
FULL_SUPPORT_LOG2 = 9.0
"""A band's full support reaches down to a response of 2^-9."""
CORE_SUPPORT_LOG2 = 4.0
"""A band's core support reaches down to a response of 2^-4 (±1 FWHM for a Gaussian)."""

MAX_RESPONSE_SAMPLES = 20_000
"""Most entries of one tabulated response."""
MAX_RELATIVE_RESPONSE = 1.0e6
"""Largest value of a tabulated response; its scale does not matter and 1 at the peak is usual."""
RESPONSE_LABEL_TOLERANCE = 0.1
"""How far, as a share of the FWHM, a tabulated band's stated centre and width may be from
those of its table (half-maximum midpoint and full width at half maximum)."""

MIN_WAVELENGTH_NM = 100.0
"""Shortest wavelength of a run's spectral grid, and so of any band's support."""
MAX_WAVELENGTH_NM = 100_000.0
"""Longest wavelength of a run's spectral grid, and so of any band's support."""

CenterNm = Annotated[
    float, Strict(), AllowInfNan(False), Field(ge=MIN_WAVELENGTH_NM, le=MAX_WAVELENGTH_NM)
]
FwhmNm = Annotated[float, Strict(), AllowInfNan(False), Field(ge=MIN_FWHM_NM, le=10_000)]
BandStepNm = Annotated[float, Strict(), AllowInfNan(False), Field(ge=MIN_GRID_STEP_NM, le=10_000)]
PixelCount = Annotated[int, Strict(), Field(ge=1, le=MAX_PIXELS_PER_SIDE)]


def support_half_width_nm(fwhm_nm: float, order: float, log2_level: float) -> float:
    """Half-width (nm) of the interval where a band's response is at least 2^-log2_level.

    For R = exp(-ln 2 · |2x/FWHM|ⁿ): R = 2^-L at |x| = (FWHM/2) · L^(1/n).
    """
    # sqrt is correctly rounded everywhere; pow need not be, so the Gaussian case avoids it.
    root = math.sqrt(log2_level) if order == 2 else log2_level ** (1.0 / order)
    return float(fwhm_nm / 2.0 * root)


@dataclass(frozen=True, slots=True)
class ResolvedBand:
    """One band as returned by :meth:`SensorSpec.band_table`.

    ``order`` is 2 for a Gaussian. ``path`` locates the band's definition in the
    sensor document (the generator for regular bands).
    """

    id: str
    center_nm: float
    fwhm_nm: float
    order: float = 2.0
    name: str | None = None
    path: tuple[str | int, ...] = ()
    native_gsd_m: float | None = None
    response: "BandResponse | None" = None

    def support_nm(self, log2_level: float = FULL_SUPPORT_LOG2) -> tuple[float, float]:
        """The interval where the response is at least 2^-log2_level, in nm.

        For a tabulated response: from the first to the last wavelength at or above 2^-log2_level
        of the peak, widened so that each side leaves out at most 2^-(log2_level + 2) of the
        response's integral (a measured curve has a low floor of leakage that counts).
        """
        if self.response is not None:
            return self.response.support_nm(log2_level)
        half = support_half_width_nm(self.fwhm_nm, self.order, log2_level)
        return self.center_nm - half, self.center_nm + half


# --------------------------------------------------------------------------- tabulated response


class BandResponse(SpecModel):
    """A relative spectral response tabulated at wavelengths.

    ``R(λ)`` is linear between the entries and zero outside them; its scale does not matter
    (band averages are normalised) but 1 at the peak is the usual convention.
    """

    wavelength_nm: tuple[FiniteFloat, ...] = Field(
        min_length=2,
        max_length=MAX_RESPONSE_SAMPLES,
        description="Wavelengths in nm (vacuum), strictly increasing, 100 to 100 000.",
    )
    relative_response: tuple[FiniteFloat, ...] = Field(
        min_length=2,
        max_length=MAX_RESPONSE_SAMPLES,
        description="Response at each wavelength, dimensionless, 0 to 1e6, not all 0.",
    )

    @model_validator(mode="after")
    def _check_table(self) -> Self:
        wl, value = self.wavelength_nm, self.relative_response
        problem: tuple[str, str] | None = None
        if len(wl) != len(value):
            problem = (
                "relative_response",
                f"must have one value per wavelength ({len(wl)}); got {len(value)}",
            )
        elif any(b <= a for a, b in pairwise(wl)):
            problem = ("wavelength_nm", "must be strictly increasing")
        elif wl[0] < MIN_WAVELENGTH_NM or wl[-1] > MAX_WAVELENGTH_NM:
            problem = (
                "wavelength_nm",
                f"must lie between {MIN_WAVELENGTH_NM:g} and {MAX_WAVELENGTH_NM:g} nm; "
                f"got {wl[0]!r} to {wl[-1]!r}",
            )
        elif min(value) < 0 or max(value) <= 0:
            problem = ("relative_response", "must be 0 or more everywhere and somewhere above 0")
        elif max(value) > MAX_RELATIVE_RESPONSE:
            problem = (
                "relative_response",
                f"must be at most {MAX_RELATIVE_RESPONSE:g} (the scale does not matter: divide "
                f"by the peak so that it is 1); got {max(value)!r}",
            )
        elif value[0] >= max(value) / 2 or value[-1] >= max(value) / 2:
            problem = (
                "relative_response",
                "must be below half its maximum at both ends, so that the band has a width",
            )
        if problem is not None:
            raise_problems([Problem((problem[0],), IssueCode.INVALID_RANGE, problem[1], None)])
        return self

    def half_maximum_nm(self) -> tuple[float, float]:
        """The outermost wavelengths (nm) where the response crosses half its maximum."""
        return self._crossings(max(self.relative_response) / 2)

    def _crossings(self, level: float) -> tuple[float, float]:
        wl, value = self.wavelength_nm, self.relative_response
        above = [i for i, v in enumerate(value) if v >= level]
        first, last = above[0], above[-1]
        low, high = wl[first], wl[last]
        if first > 0:
            share = (level - value[first - 1]) / (value[first] - value[first - 1])
            low = wl[first - 1] + share * (wl[first] - wl[first - 1])
        if last < len(wl) - 1:
            share = (value[last] - level) / (value[last] - value[last + 1])
            high = wl[last] + share * (wl[last + 1] - wl[last])
        return low, high

    def support_nm(self, log2_level: float) -> tuple[float, float]:
        """See :meth:`ResolvedBand.support_nm`."""
        wl = self.wavelength_nm
        low, high = self._crossings(max(self.relative_response) * 2.0**-log2_level)
        value = self._normalised()
        areas = [(value[i] + value[i + 1]) / 2 * (wl[i + 1] - wl[i]) for i in range(len(wl) - 1)]
        allowed = math.fsum(areas) * 2.0 ** -(log2_level + 2)
        for start, step, end in ((0, 1, 0), (len(areas) - 1, -1, 1)):
            index, outside = start, 0.0
            while outside + areas[index] <= allowed:
                outside += areas[index]
                index += step
            if end == 0:
                low = min(low, wl[index])
            else:
                high = max(high, wl[index + 1])
        return low, high

    def _normalised(self) -> list[float]:
        """The values divided by the largest, so that sums cannot overflow or underflow."""
        peak = max(self.relative_response)
        return [v / peak for v in self.relative_response]

    def coverage(self, lo_nm: float, hi_nm: float) -> float:
        """The share of the response's integral that lies between ``lo_nm`` and ``hi_nm``."""
        wl, value = self.wavelength_nm, self._normalised()
        total = inside = 0.0
        for i in range(len(wl) - 1):
            a, b, va, vb = wl[i], wl[i + 1], value[i], value[i + 1]
            total += (va + vb) / 2 * (b - a)
            left, right = max(a, lo_nm), min(b, hi_nm)
            if right > left:
                slope = (vb - va) / (b - a)
                inside += (va + slope * ((left + right) / 2 - a)) * (right - left)
        return inside / total


# --------------------------------------------------------------------------- band shapes


class GaussianShape(SpecModel):
    """R(λ) = exp(-ln 2 · (2 (λ - centre) / FWHM)²)."""

    type: Literal["gaussian"] = Field(description="Selects a Gaussian response.")


class SuperGaussianShape(SpecModel):
    """R(λ) = exp(-ln 2 · |2 (λ - centre) / FWHM|^order): flat-topped for large orders."""

    type: Literal["super_gaussian"] = Field(description="Selects a super-Gaussian response.")
    order: FiniteFloat = Field(
        ge=2,
        le=32,
        description="Exponent n; 2 is a Gaussian, 8 approximates a filter band's flat top.",
    )


BandShape = Annotated[GaussianShape | SuperGaussianShape, Field(discriminator="type")]
"""A band's response shape: ``gaussian`` or ``super_gaussian``."""


def _order(shape: GaussianShape | SuperGaussianShape) -> float:
    return shape.order if isinstance(shape, SuperGaussianShape) else 2.0


# --------------------------------------------------------------------------- bands


def _centre_problem(
    path: tuple[str | int, ...], center_nm: float, fwhm_nm: float, order: float
) -> Problem | None:
    """A problem if the band's full support (response down to 2^-9) leaves 100 to 100 000 nm.

    The run's spectral grid, derived or explicit, lies within that range, so a band whose
    support does not could never be part of a valid run.
    """
    half = support_half_width_nm(fwhm_nm, order, FULL_SUPPORT_LOG2)
    if center_nm - half >= MIN_WAVELENGTH_NM and center_nm + half <= MAX_WAVELENGTH_NM:
        return None
    return Problem(
        path,
        IssueCode.OUT_OF_RANGE,
        f"must be between {MIN_WAVELENGTH_NM + half:.10g} and "
        f"{MAX_WAVELENGTH_NM - half:.10g} nm so "
        f"that the band's full support (response down to 2^-9, the centre plus or minus "
        f"{half:.6g} nm at FWHM {fwhm_nm!r} nm) lies within {MIN_WAVELENGTH_NM:g} to "
        f"{MAX_WAVELENGTH_NM:g} nm, the range of a spectral grid; got {center_nm!r} nm",
        center_nm,
    )


class ListedBand(SpecModel):
    """One band given by its centre, FWHM and (optionally) its own shape."""

    id: Id = Field(description="Unique band id (id rule), for example 'b04'.")
    name: Name | None = Field(default=None, description="Optional label, for example 'Red'.")
    center_nm: CenterNm = Field(description="Centre wavelength in nm.")
    fwhm_nm: FwhmNm = Field(description="Full width at half maximum in nm, at least 0.003.")
    shape: BandShape | None = Field(
        default=None, description="Response shape of this band; defaults to the list's shape."
    )
    native_gsd_m: Annotated[FiniteFloat | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        ge=0.001,
        le=100_000,
        description="Ground sampling distance at which the sensor records this band, if coarser "
        "than the camera's: a whole multiple of it. The band is blurred, averaged over blocks of "
        "that size aligned to the image's top left corner, and repeated on the image grid.",
    )
    response: Annotated[BandResponse | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        description="Tabulated spectral response of this band, used instead of a shape. "
        "center_nm and fwhm_nm must then agree with the table (within a tenth of its width).",
    )

    @model_validator(mode="after")
    def _check_response(self) -> Self:
        if self.response is None:
            return self
        if self.shape is not None:
            raise_problems(
                [
                    Problem(
                        ("shape",),
                        IssueCode.CONFLICTING_FIELDS,
                        "must be left out when response is given",
                        None,
                    )
                ]
            )
        low, high = self.response.half_maximum_nm()
        allowed = RESPONSE_LABEL_TOLERANCE * (high - low)
        problems = [
            Problem(
                (name,),
                IssueCode.INVALID_RANGE,
                f"must be within {allowed:.3g} nm of the response table's {what}, "
                f"{table:.6g} nm; got {stated!r}",
                stated,
            )
            for name, what, table, stated in (
                ("center_nm", "half-maximum midpoint", (low + high) / 2, self.center_nm),
                ("fwhm_nm", "full width at half maximum", high - low, self.fwhm_nm),
            )
            if abs(stated - table) > allowed
        ]
        raise_problems(problems)
        return self


class BandList(SpecModel):
    """Bands listed one by one. Order is free; bands may overlap and differ in width."""

    type: Literal["list"] = Field(description="Selects an explicit list of bands.")
    shape: BandShape = Field(
        default=GaussianShape(type="gaussian"),
        description="Response shape of every band that does not give its own.",
    )
    items: tuple[ListedBand, ...] = Field(
        min_length=1, max_length=MAX_BANDS, description="The bands, each with a unique id."
    )

    @model_validator(mode="after")
    def _check_centres(self) -> Self:
        problems = [
            problem
            for index, band in enumerate(self.items)
            if band.response is None
            and (
                problem := _centre_problem(
                    ("items", index, "center_nm"),
                    band.center_nm,
                    band.fwhm_nm,
                    _order(band.shape or self.shape),
                )
            )
            is not None
        ]
        raise_problems(problems)
        return self


class RegularBands(SpecModel):
    """Evenly spaced bands of equal width, as in an imaging spectrometer.

    Centres are ``start_nm + k * step_nm`` for k = 0 ... (stop_nm - start_nm) /
    step_nm, which must be a whole number (within 1e-6 of a step): ``stop_nm`` is
    the last centre, with the same meaning as in the run's spectral grid. Band ids
    are ``b001``, ``b002``, ...
    """

    type: Literal["regular"] = Field(description="Selects evenly spaced bands.")
    start_nm: CenterNm = Field(description="Centre of the first band in nm.")
    stop_nm: CenterNm = Field(
        description="Centre of the last band in nm; start_nm plus a whole number of steps."
    )
    step_nm: BandStepNm = Field(description="Spacing between band centres in nm, at least 0.001.")
    fwhm_nm: FwhmNm = Field(description="FWHM of every band in nm, at least 0.003.")
    shape: BandShape = Field(
        default=GaussianShape(type="gaussian"), description="Response shape of every band."
    )

    def count(self) -> int:
        """Number of bands generated."""
        return safe_count((self.stop_nm - self.start_nm) / self.step_nm + 0.5, MAX_BANDS) + 1

    @model_validator(mode="after")
    def _check_range(self) -> Self:
        problems = range_problems(self.start_nm, self.stop_nm, self.step_nm, MAX_BANDS, "bands")
        order = _order(self.shape)
        for name, centre in (("start_nm", self.start_nm), ("stop_nm", self.stop_nm)):
            problem = _centre_problem((name,), centre, self.fwhm_nm, order)
            if problem is not None:
                problems.append(problem)
        raise_problems(problems)
        return self


Bands = Annotated[BandList | RegularBands, Field(discriminator="type")]
"""How the bands are given: ``list`` or ``regular``."""


# --------------------------------------------------------------------------- camera


class FramingCamera(SpecModel):
    """A frame camera: a 2D detector array behind a lens, imaging in one exposure."""

    type: Literal["framing"] = Field(description="Selects a framing camera from its optics.")
    focal_length_mm: FiniteFloat = Field(
        ge=0.01, le=100_000, description="Effective focal length in mm."
    )
    pixel_pitch_um: FiniteFloat = Field(
        ge=0.1, le=1000, description="Detector pixel pitch (centre-to-centre spacing) in µm."
    )
    columns: PixelCount = Field(description="Detector columns (across track).")
    rows: PixelCount = Field(description="Detector rows (along track).")


class GsdCamera(SpecModel):
    """An ideal camera given directly by its ground sampling distance and swath.

    The image has ``round(swath_m / gsd_m)`` columns and
    ``round(along_track_m / gsd_m)`` rows (halves round up).
    """

    type: Literal["gsd"] = Field(description="Selects a camera given by GSD and swath.")
    gsd_m: FiniteFloat = Field(
        ge=0.001, le=100_000, description="Ground sampling distance at nadir in metres."
    )
    swath_m: FiniteFloat = Field(gt=0, le=1.0e7, description="Image width across track in metres.")
    along_track_m: FiniteFloat | None = Field(
        default=None,
        gt=0,
        le=1.0e7,
        description="Image length along track in metres. Defaults to swath_m (a square image).",
    )

    def columns(self) -> int:
        """Image columns: ``swath_m / gsd_m`` rounded half up."""
        return safe_count(self.swath_m / self.gsd_m + 0.5, MAX_PIXELS_PER_SIDE)

    def rows(self) -> int:
        """Image rows: ``along_track_m / gsd_m`` rounded half up."""
        length = self.swath_m if self.along_track_m is None else self.along_track_m
        return safe_count(length / self.gsd_m + 0.5, MAX_PIXELS_PER_SIDE)

    @model_validator(mode="after")
    def _check_size(self) -> Self:
        problems: list[Problem] = []
        checks: list[tuple[str, int, float]] = [("swath_m", self.columns(), self.swath_m)]
        if self.along_track_m is not None:
            checks.append(("along_track_m", self.rows(), self.along_track_m))
        for name, count, value in checks:
            if not 1 <= count <= MAX_PIXELS_PER_SIDE:
                problems.append(
                    Problem(
                        (name,),
                        IssueCode.TOO_MANY if count > 1 else IssueCode.INVALID_RANGE,
                        f"gives {'more than ' + str(MAX_PIXELS_PER_SIDE) if count > 1 else '0'} "
                        f"pixels at gsd_m = {self.gsd_m!r}; it must give between 1 and "
                        f"{MAX_PIXELS_PER_SIDE} pixels (between {0.5 * self.gsd_m:.6g} and "
                        f"{(MAX_PIXELS_PER_SIDE + 0.5) * self.gsd_m:.6g} m)",
                        value,
                    )
                )
        raise_problems(problems)
        return self


Camera = Annotated[FramingCamera | GsdCamera, Field(discriminator="type")]
"""The camera geometry: ``framing`` (optics) or ``gsd`` (ground sampling)."""


# ------------------------------------------------------------------ platform and radiometry


class Platform(SpecModel):
    """Where the sensor is and where it looks (flat ground in v0)."""

    type: Literal["fixed"] = Field(
        default="fixed",
        description="Platform model. Only 'fixed' (one position for the whole image) exists in "
        "v0; orbits and trajectories will be added.",
    )
    altitude_m: FiniteFloat = Field(
        ge=0.1,
        le=4.0e7,
        description="Height of the sensor above the scene's ground plane (z = 0) in metres. With "
        "view_zenith_deg the distance to the target is that on a spherical Earth.",
    )
    view_zenith_deg: FiniteFloat = Field(
        default=0.0,
        ge=0,
        lt=90,
        description="Geometric angle between the local vertical at the scene centre and the line "
        "of sight to the sensor, in degrees, below 90; 0 is nadir viewing. Above 80 degrees a "
        "warning is given.",
    )
    view_azimuth_deg: FiniteFloat = Field(
        default=0.0,
        ge=0,
        lt=360,
        description="Direction from the scene centre to the sensor, in degrees clockwise from "
        "north. Ignored when view_zenith_deg is 0.",
    )


class Detector(SpecModel):
    """Detector radiometry.

    The defaults describe a generic silicon VNIR area-array detector class; they are
    not appropriate beyond about 1000 nm, where silicon stops responding, and are
    not the values of any real instrument.
    """

    quantum_efficiency: FiniteFloat = Field(
        default=0.7, gt=0, le=1, description="Electrons per incident photon, 0 to 1 (flat in v0)."
    )
    integration_time_s: FiniteFloat = Field(
        default=0.001, ge=1e-7, le=3600, description="Exposure (integration) time in seconds."
    )
    full_well_electrons: FiniteFloat = Field(
        default=100_000.0, ge=1, le=1.0e9, description="Full-well capacity in electrons."
    )
    read_noise_electrons: FiniteFloat = Field(
        default=10.0, ge=0, le=1.0e6, description="Read noise in electrons RMS."
    )
    dark_current_electrons_per_s: FiniteFloat = Field(
        default=10.0, ge=0, le=1.0e9, description="Dark current in electrons per second."
    )
    bit_depth: StrictInt = Field(
        default=12, ge=1, le=32, description="Bits per digital number (DN)."
    )
    gain_electrons_per_dn: FiniteFloat | None = Field(
        default=None,
        ge=1e-6,
        le=1.0e9,
        description="Electrons per DN. Defaults to full_well_electrons / (2**bit_depth - 1), so "
        "a full well maps to the largest DN.",
    )
    bias_dn: FiniteFloat | None = Field(
        default=None,
        ge=0,
        description="Offset (bias) level in DN added to every reading before rounding and "
        "clipping, so that read noise on a dark pixel is not clipped at DN 0. Must be below the "
        "largest DN. Default (null): ceil(0.5 + 3 sigma / gain) DN, at least 2 and below the "
        "largest DN (0 for a 1-bit detector), with sigma the dark noise in electrons "
        "sqrt(read_noise^2 + dark_current * integration_time + offset_nonuniformity^2 + "
        "(drnu * dark_current * integration_time)^2) and gain the conversion gain; this keeps "
        "fewer than 0.5% of dark pixels at DN 0 (EMVA 1288 Release 4.0, 2.7 and 6.5).",
    )
    prnu_relative_std: FiniteFloat = Field(
        default=0.0,
        ge=0,
        le=0.1,
        description="Photo-response non-uniformity: relative standard deviation of the "
        "per-pixel gain (mean 1), 0 to 0.1. 0 means a uniform array. Typical silicon: "
        "0.005 to 0.02.",
    )
    drnu_relative_std: FiniteFloat = Field(
        default=0.0,
        ge=0,
        le=2.0,
        description="Dark-current non-uniformity: relative standard deviation of the per-pixel "
        "multiplicative factor on the dark rate (log-normal, mean 1), 0 to 2. 0 means a "
        "uniform array.",
    )
    offset_nonuniformity_electrons: FiniteFloat = Field(
        default=0.0,
        ge=0,
        le=1.0e6,
        description="Offset non-uniformity (EMVA 1288 DSNU): standard deviation in electrons "
        "of the additive per-pixel offset applied after read noise. 0 means a uniform array.",
    )
    pattern_seed: Annotated[StrictInt, Added(NEW_FIELD, neutral=0)] = Field(
        default=0,
        ge=0,
        le=2**63 - 1,
        description="Which specimen of this sensor: another integer gives another fixed "
        "pattern of the three non-uniformities above. The pattern does not depend on the "
        "run's seed. It has no effect while all three are 0.",
    )

    @property
    def effective_gain_electrons_per_dn(self) -> float:
        """The gain used: ``gain_electrons_per_dn``, or ``full_well / (2**bit_depth - 1)``."""
        if self.gain_electrons_per_dn is not None:
            return float(self.gain_electrons_per_dn)
        return float(self.full_well_electrons / (2**self.bit_depth - 1))

    @property
    def effective_bias_dn(self) -> float:
        """The bias level used: ``bias_dn``, or the default rule of
        :func:`orss.instrument._defaults.default_bias_dn` (the same one
        :class:`~orss.instrument.DetectorParameters` applies)."""
        if self.bias_dn is not None:
            return self.bias_dn
        return default_bias_dn(
            bit_depth=self.bit_depth,
            gain_electrons_per_dn=self.effective_gain_electrons_per_dn,
            read_noise_electrons=self.read_noise_electrons,
            dark_electrons=self.dark_current_electrons_per_s * self.integration_time_s,
            offset_nonuniformity_electrons=self.offset_nonuniformity_electrons,
            drnu_relative_std=self.drnu_relative_std,
        )

    @model_validator(mode="after")
    def _check_bias(self) -> Self:
        max_dn = 2**self.bit_depth - 1
        if self.bias_dn is not None and self.bias_dn >= max_dn:
            raise_problems(
                [
                    Problem(
                        ("bias_dn",),
                        IssueCode.PHYSICALLY_IMPOSSIBLE,
                        f"must be below the largest {self.bit_depth}-bit DN ({max_dn}); got "
                        f"{self.bias_dn!r}",
                        self.bias_dn,
                    )
                ]
            )
        return self

    @model_validator(mode="after")
    def _check_noise(self) -> Self:
        if self.read_noise_electrons >= self.full_well_electrons:
            raise_problems(
                [
                    Problem(
                        ("read_noise_electrons",),
                        IssueCode.PHYSICALLY_IMPOSSIBLE,
                        "must be less than full_well_electrons "
                        f"({self.full_well_electrons!r}); got {self.read_noise_electrons!r}",
                        self.read_noise_electrons,
                    )
                ]
            )
        return self

    def detector_warnings(self) -> list[Problem]:
        """Saturation by dark current alone, and a full well beyond the DN range."""
        problems = []
        dark = self.dark_current_electrons_per_s * self.integration_time_s
        if dark >= self.full_well_electrons:
            problems.append(
                Problem(
                    ("dark_current_electrons_per_s",),
                    IssueCode.DETECTOR_SATURATION,
                    f"times integration_time_s gives {dark:.6g} electrons, at or above the full "
                    f"well of {self.full_well_electrons:.6g}: every pixel saturates from dark "
                    "current alone",
                    self.dark_current_electrons_per_s,
                    severity=Severity.WARNING,
                )
            )
        max_dn = 2**self.bit_depth - 1
        if self.gain_electrons_per_dn is not None and (
            self.full_well_electrons / self.gain_electrons_per_dn > max_dn * (1 + 1e-9)
        ):
            problems.append(
                Problem(
                    ("gain_electrons_per_dn",),
                    IssueCode.DN_RANGE_EXCEEDED,
                    "maps the full well to "
                    f"{self.full_well_electrons / self.gain_electrons_per_dn:.6g} "
                    f"DN, above the largest {self.bit_depth}-bit DN ({max_dn}); bright pixels clip "
                    "before the detector saturates",
                    self.gain_electrons_per_dn,
                    severity=Severity.WARNING,
                )
            )
        return problems


MAX_MTF_AT_NYQUIST = 2.0 / math.pi
"""The system MTF at Nyquist of a square pixel alone: nothing with that pixel is sharper."""
MAX_BLUR_PX = 16.0
"""Widest blur term accepted, in native pixels."""

MtfAtNyquist = Annotated[float, Strict(), AllowInfNan(False), Field(gt=0, le=MAX_MTF_AT_NYQUIST)]
BlurWidthPx = Annotated[float, Strict(), AllowInfNan(False), Field(ge=0, le=MAX_BLUR_PX)]


class BandMtf(SpecModel):
    """The system MTF at Nyquist of one band."""

    across_track: MtfAtNyquist = Field(description="Across track (along a row), 0 to 0.6366.")
    along_track: MtfAtNyquist = Field(description="Along track (down a column), 0 to 0.6366.")


class BandBlurParts(SpecModel):
    """The parts of one band's blur; widths in the band's native pixels."""

    diffraction: bool = Field(
        default=False,
        description="Include the diffraction of the circular aperture at the band's centre "
        "wavelength (needs aperture_diameter_mm).",
    )
    gaussian_px: BlurWidthPx = Field(
        default=0.0, description="Standard deviation of a Gaussian blur (aberrations), pixels."
    )
    jitter_px: BlurWidthPx = Field(
        default=0.0, description="Standard deviation of line-of-sight jitter, pixels."
    )
    smear_px: BlurWidthPx = Field(
        default=0.0, description="Motion along track during the exposure, pixels."
    )


class MtfBlur(SpecModel):
    """Blur stated as an agency publishes it: the system MTF at the band's native Nyquist
    frequency, pixel footprint included. What the square pixel does not explain is taken to be
    Gaussian."""

    type: Literal["mtf_at_nyquist"] = Field(description="Selects a stated system MTF.")
    mtf_tolerance: FiniteFloat | None = Field(
        default=None,
        ge=0,
        le=0.2,
        description="Warn when the image's MTF differs from the stated blur by more than this; "
        "null: 0.06. Kernels have no negative weights, so a narrow blur is only approached.",
    )
    across_track: MtfAtNyquist = Field(
        description="System MTF at Nyquist across track, at most 0.6366 (the pixel alone)."
    )
    along_track: MtfAtNyquist = Field(description="System MTF at Nyquist along track.")
    bands: dict[Id, BandMtf | None] = Field(
        default_factory=dict,
        description="Values of single bands, by band id; null: no optical blur is known.",
    )


class PartsBlur(BandBlurParts):
    """Blur given by its physical parts, the pixel footprint excluded (the image has it)."""

    type: Literal["parts"] = Field(description="Selects blur by its parts.")
    mtf_tolerance: FiniteFloat | None = Field(
        default=None,
        ge=0,
        le=0.2,
        description="Warn when the image's MTF differs from the stated blur by more than this; "
        "null: 0.06. Kernels have no negative weights, so a narrow blur is only approached.",
    )
    bands: dict[Id, BandBlurParts | None] = Field(
        default_factory=dict,
        description="Parts of single bands, by band id, replacing the others; null: no blur.",
    )


Blur = Annotated[MtfBlur | PartsBlur, Field(discriminator="type")]
"""How the sensor's spatial blur is stated: ``mtf_at_nyquist`` or ``parts``."""


class Optics(SpecModel):
    """Fore-optics radiometry and spatial response."""

    aperture_diameter_mm: FiniteFloat | None = Field(
        default=None,
        gt=0,
        le=100_000,
        description="Entrance pupil diameter in mm. Needed to convert radiance to electrons and "
        "DN: a run asking for 'dn' without it is an error.",
    )
    transmission: FiniteFloat = Field(
        default=0.9, gt=0, le=1, description="Optical transmission, 0 to 1 (flat in v0)."
    )
    blur: Annotated[Blur | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        description="Spatial blur of optics and motion. Without it the image has the pixel's "
        "footprint only, so it is sharper than any real camera's.",
    )


# ----------------------------------------------------------- noise as a signal-to-noise ratio


class SnrBand(SpecModel):
    """The noise of one band, as its signal-to-noise ratio at a reference radiance."""

    reference_radiance_w_m2_sr_nm: FiniteFloat = Field(
        gt=0,
        le=1.0e3,
        description="Radiance at which the ratio is stated, W m-2 sr-1 nm-1 (published tables "
        "usually give W m-2 sr-1 um-1: divide by 1000).",
    )
    snr: FiniteFloat = Field(
        ge=1.0e-3,
        le=1.0e5,
        description="Signal (radiance) over the standard deviation of the noise, at the "
        "reference radiance.",
    )
    fixed_share: FiniteFloat | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Share of the noise variance at the reference radiance that does not depend "
        "on the signal (read and dark noise); the rest is shot noise, whose variance grows in "
        "proportion to the radiance. Default: the value of noise.fixed_share.",
    )
    pixel_size_m: FiniteFloat | None = Field(
        default=None,
        ge=0.001,
        le=100_000,
        description="Side of the ground pixel the ratio is stated for. Where the band is drawn "
        "with pixels of another size, the ratio is multiplied by drawn side / this side (the "
        "noise of the small pixels taken as independent). Default: the ratio holds for the "
        "pixel drawn.",
    )


class ReflectanceDn(SpecModel):
    """Digital numbers as a data product gives them: scaled top-of-atmosphere reflectance.

    ``DN = round(dn_per_unit_reflectance * rho + offset_dn)``, clipped to 1 to
    2^bit_depth - 1 (0 is no-data). ``rho = pi L / (E cos(sun zenith))``, or
    ``pi L / E`` when ``sun_zenith_in_reflectance`` is false (E the band's solar irradiance on
    the day). This is the product's scale, not the detector's converter.
    """

    type: Literal["toa_reflectance"] = Field(
        default="toa_reflectance", description="Selects a reflectance scale."
    )
    bit_depth: StrictInt = Field(ge=2, le=32, description="Bits per digital number of the product.")
    dn_per_unit_reflectance: FiniteFloat = Field(
        gt=0, le=1.0e9, description="DN per unit of reflectance."
    )
    offset_dn: FiniteFloat = Field(default=0, ge=0, description="DN of a reflectance of 0.")
    sun_zenith_in_reflectance: bool = Field(
        default=True, description="Divide by the cosine of the sun zenith angle."
    )


class SignalToNoise(SpecModel):
    """Noise stated as published: a ratio per band at a reference radiance, with no optics.

    The variance of the noise at radiance L is ``v_ref * (s + (1 - s) * L / L_ref)``, with
    ``v_ref = (L_ref / snr)^2`` and ``s`` the fixed share: shot noise (Poisson) plus a
    Gaussian noise that does not depend on the signal.
    """

    type: Literal["signal_to_noise"] = Field(
        default="signal_to_noise", description="Selects noise by its ratio."
    )
    fixed_share: FiniteFloat = Field(
        ge=0,
        le=1,
        description="Share of the noise variance at the reference radiance that does not depend "
        "on the signal, for every band without its own.",
    )
    bands: dict[Id, SnrBand] = Field(
        min_length=1,
        max_length=MAX_BANDS,
        description="The noise of each band, by band id; every band of the sensor needs one.",
    )
    digital_numbers: ReflectanceDn = Field(description="The scale of the digital numbers.")


def _none_is_null(value: object) -> object:
    """``noise: none`` is the same as leaving noise out."""
    return None if value == "none" else value


# --------------------------------------------------------------------------- the document


_MOST_COUNTS_PER_RADIANCE = 1.0e14


def _noise_problems(sensor: "SensorSpec") -> list[Problem]:
    """Noise bands that do not match the sensor's, and what noise by ratio cannot go with."""
    noise = sensor.noise
    if noise is None:
        return []
    problems: list[Problem] = []
    known = [band.id for band in sensor.band_table()]
    for band_id in noise.bands:
        if band_id not in known:
            problems.append(
                Problem(
                    ("noise", "bands", band_id),
                    IssueCode.UNKNOWN_REFERENCE,
                    f"is not a band of this sensor; the bands are {', '.join(sorted(known))}",
                    band_id,
                )
            )
    for band_id, entry in noise.bands.items():
        share = noise.fixed_share if entry.fixed_share is None else entry.fixed_share
        shot = max(1.0 - share, 1e-6)
        # quanta counted per unit of radiance; beyond this they cannot be drawn
        if entry.snr**2 > _MOST_COUNTS_PER_RADIANCE * entry.reference_radiance_w_m2_sr_nm * shot:
            problems.append(
                Problem(
                    ("noise", "bands", band_id, "snr"),
                    IssueCode.PHYSICALLY_IMPOSSIBLE,
                    f"is too high for so small a reference_radiance_w_m2_sr_nm "
                    f"({entry.reference_radiance_w_m2_sr_nm!r}): snr^2 / (reference radiance x "
                    f"shot share) must be at most {_MOST_COUNTS_PER_RADIANCE:g}; check that the "
                    "radiance is per nm (per um divided by 1000)",
                    entry.snr,
                )
            )
    missing = [band_id for band_id in known if band_id not in noise.bands]
    if missing:
        problems.append(
            Problem(
                ("noise", "bands"),
                IssueCode.MISSING_DEPENDENCY,
                f"needs an entry for every band of the sensor; missing: {', '.join(missing)}",
                None,
            )
        )
    if sensor.optics.aperture_diameter_mm is not None:
        problems.append(
            Problem(
                ("optics", "aperture_diameter_mm"),
                IssueCode.CONFLICTING_FIELDS,
                "must be left out when noise is a signal-to-noise ratio: the ratio is used "
                "instead of the optics; give one of the two",
                sensor.optics.aperture_diameter_mm,
            )
        )
    for name in ("prnu_relative_std", "drnu_relative_std", "offset_nonuniformity_electrons"):
        if getattr(sensor.detector, name) != 0:
            problems.append(
                Problem(
                    ("detector", name),
                    IssueCode.CONFLICTING_FIELDS,
                    "must be 0 when noise is a signal-to-noise ratio, which has no detector "
                    "pattern",
                    getattr(sensor.detector, name),
                )
            )
    dn = noise.digital_numbers
    if dn.offset_dn >= 2**dn.bit_depth - 1:
        problems.append(
            Problem(
                ("noise", "digital_numbers", "offset_dn"),
                IssueCode.PHYSICALLY_IMPOSSIBLE,
                f"must be below the largest {dn.bit_depth}-bit DN ({2**dn.bit_depth - 1})",
                dn.offset_dn,
            )
        )
    return problems


def _blur_problems(sensor: "SensorSpec") -> list[Problem]:
    """Blur entries for bands that do not exist, diffraction without an aperture, and native
    pixels that are not whole multiples of a GSD camera's."""
    problems: list[Problem] = []
    blur = sensor.optics.blur
    if blur is not None:
        known = {band.id for band in sensor.band_table()}
        for band_id in blur.bands:
            if band_id not in known:
                problems.append(
                    Problem(
                        ("optics", "blur", "bands", band_id),
                        IssueCode.UNKNOWN_REFERENCE,
                        f"is not a band of this sensor; the bands are {', '.join(sorted(known))}",
                        band_id,
                    )
                )
    if isinstance(blur, PartsBlur) and sensor.optics.aperture_diameter_mm is None:
        entries: list[tuple[tuple[str | int, ...], BandBlurParts | None]] = [((), blur)]
        entries += [(("bands", key), value) for key, value in blur.bands.items()]
        for path, value in entries:
            if value is not None and value.diffraction:
                problems.append(
                    Problem(
                        ("optics", "blur", *path, "diffraction"),
                        IssueCode.MISSING_DEPENDENCY,
                        "needs optics.aperture_diameter_mm; give it, or set diffraction to false",
                        True,
                    )
                )
    camera, bands = sensor.camera, sensor.bands
    if isinstance(camera, GsdCamera) and isinstance(bands, BandList):
        for index, band in enumerate(bands.items):
            if band.native_gsd_m is None:
                continue
            ratio = band.native_gsd_m / camera.gsd_m
            if ratio < 1 - 1e-6 or abs(ratio - round(ratio)) > 1e-6:
                problems.append(
                    Problem(
                        ("bands", "items", index, "native_gsd_m"),
                        IssueCode.INVALID_RANGE,
                        f"must be a whole multiple of camera.gsd_m ({camera.gsd_m!r} m): "
                        f"{camera.gsd_m!r}, {2 * camera.gsd_m!r}, {3 * camera.gsd_m!r}, ...; "
                        f"got {band.native_gsd_m!r}",
                        band.native_gsd_m,
                    )
                )
    return problems


def sensor_problems(data: Mapping[str, Any], limit: int = 1000) -> list[Problem]:
    """Duplicate band ids in raw sensor data, found tolerantly (at most ``limit`` + 1)."""
    bands = data.get("bands")
    if not isinstance(bands, Mapping) or bands.get("type") != "list":
        return []
    items = bands.get("items")
    if not isinstance(items, list | tuple):
        return []
    ids = [
        (("bands", "items", i, "id"), item.get("id"))
        for i, item in enumerate(items)
        if isinstance(item, Mapping) and isinstance(item.get("id"), str)
    ]
    return duplicate_problems(ids, what="band id", limit=limit)


class SensorSpec(SpecModel):
    """Sensor spec v0: what the instrument measures and how."""

    kind: Literal["sensor"] = Field(description="Document kind; always 'sensor'.")
    schema_version: SchemaVersion = Field(description="Version of the sensor spec; 0.")
    metadata: Metadata = Field(default=Metadata(), description="Name, description and references.")
    bands: Bands = Field(description="The spectral bands.")
    camera: Camera = Field(description="Image geometry.")
    platform: Platform = Field(description="Sensor height and viewing direction.")
    detector: Detector = Field(default=Detector(), description="Detector radiometry.")
    optics: Optics = Field(default=Optics(), description="Optics radiometry.")
    noise: Annotated[
        SignalToNoise | None, BeforeValidator(_none_is_null), Added(NEW_FIELD, neutral=None)
    ] = Field(
        default=None,
        description="Noise and digital numbers from published signal-to-noise ratios, instead "
        "of an aperture. 'none' or left out: no such statement (digital numbers then need "
        "optics.aperture_diameter_mm).",
    )

    @model_validator(mode="after")
    def _check(self) -> Self:
        problems = sensor_problems(self.model_dump())
        aperture = self.optics.aperture_diameter_mm
        if isinstance(self.camera, FramingCamera) and aperture is not None:
            limit = self.camera.focal_length_mm / MIN_F_NUMBER
            if aperture > limit:
                problems.append(
                    Problem(
                        ("optics", "aperture_diameter_mm"),
                        IssueCode.PHYSICALLY_IMPOSSIBLE,
                        f"gives f-number {self.camera.focal_length_mm / aperture:.4g}; "
                        "the f-number "
                        f"(focal length / aperture) must be at least {MIN_F_NUMBER}, so with "
                        f"focal_length_mm = {self.camera.focal_length_mm!r} "
                        "the aperture must be at "
                        f"most {limit!r} mm",
                        aperture,
                    )
                )
        problems += _blur_problems(self)
        problems += _noise_problems(self)
        raise_problems(problems)
        return self

    @classmethod
    def raw_problems(cls, data: Mapping[str, Any], limit: int = 1000) -> list[Problem]:
        """Duplicate band ids in raw data."""
        return sensor_problems(data, limit)

    def spec_warnings(self) -> list[Problem]:
        """High view zenith and detector warnings."""
        problems: list[Problem] = []
        if self.platform.view_zenith_deg > HIGH_ZENITH_DEG:
            problems.append(
                Problem(
                    ("platform", "view_zenith_deg"),
                    IssueCode.HIGH_ZENITH,
                    f"is above {HIGH_ZENITH_DEG:g} degrees; plane-parallel geometry is inaccurate "
                    f"here; got {self.platform.view_zenith_deg!r}",
                    self.platform.view_zenith_deg,
                    severity=Severity.WARNING,
                )
            )
        for problem in self.detector.detector_warnings():
            problems.append(
                Problem(
                    ("detector", *problem.path),
                    problem.code,
                    problem.message,
                    problem.value,
                    severity=problem.severity,
                )
            )
        return problems

    @property
    def has_digital_numbers(self) -> bool:
        """Whether a run can write 'dn': an aperture, or noise by ratio."""
        return self.noise is not None or self.optics.aperture_diameter_mm is not None

    @property
    def dn_bit_depth(self) -> int:
        """Bits per digital number of the run's 'dn': the product's scale with noise by ratio,
        the detector's converter otherwise."""
        return (
            self.detector.bit_depth if self.noise is None else self.noise.digital_numbers.bit_depth
        )

    def band_table(self) -> tuple[ResolvedBand, ...]:
        """The bands sorted by centre (then id), each with its shape order and location.

        The document keeps bands in the order written; this is the resolved,
        sorted view. Regular centres are rounded to 1e-9 nm.
        """
        bands = self.bands
        if isinstance(bands, BandList):
            table = [
                ResolvedBand(
                    b.id,
                    b.center_nm,
                    b.fwhm_nm,
                    _order(b.shape or bands.shape),
                    b.name,
                    ("bands", "items", i),
                    b.native_gsd_m,
                    b.response,
                )
                for i, b in enumerate(bands.items)
            ]
        else:
            count = bands.count()
            width = max(3, len(str(count)))
            order = _order(bands.shape)
            table = [
                ResolvedBand(
                    f"b{k + 1:0{width}d}",
                    round(bands.start_nm + k * bands.step_nm, 9),
                    bands.fwhm_nm,
                    order,
                    None,
                    ("bands",),
                )
                for k in range(count)
            ]
        return tuple(sorted(table, key=lambda band: (band.center_nm, band.id)))
