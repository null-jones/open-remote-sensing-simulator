"""Sensor spec v0: bands, camera geometry, platform, detector and optics.

Bands are described by their centre and full width at half maximum (FWHM) and
are modelled as Gaussian spectral response functions unless a tabulated
response file is given. Angles follow the scene conventions: zenith from the
local vertical, azimuth clockwise from north, both in degrees.
"""

import math
from dataclasses import dataclass
from typing import Annotated, Literal, Self

from pydantic import AllowInfNan, Field, Strict, model_validator

from orss.services.specs.base import (
    FiniteFloat,
    Id,
    Metadata,
    Name,
    Problem,
    RelativePath,
    SchemaVersion0,
    SpecModel,
    StrictInt,
    duplicate_problems,
    raise_problems,
)
from orss.services.specs.codes import IssueCode

__all__ = [
    "MAX_BANDS",
    "MAX_PIXELS_PER_SIDE",
    "Band",
    "BandList",
    "Bands",
    "Camera",
    "Detector",
    "FramingCamera",
    "GaussianBand",
    "GsdCamera",
    "Optics",
    "Platform",
    "RegularBands",
    "ResponseFileBands",
    "SensorSpec",
]

MAX_BANDS = 4096
"""Most bands a sensor may have."""
MAX_PIXELS_PER_SIDE = 65_536
"""Most detector columns or rows."""
MIN_F_NUMBER = 0.5
"""The smallest f-number an imaging system in air can have (numerical aperture 1)."""

CenterNm = Annotated[float, Strict(), AllowInfNan(False), Field(ge=100, le=100_000)]
FwhmNm = Annotated[float, Strict(), AllowInfNan(False), Field(gt=0, le=10_000)]
PixelCount = Annotated[int, Strict(), Field(ge=1, le=MAX_PIXELS_PER_SIDE)]


@dataclass(frozen=True, slots=True)
class Band:
    """One resolved band, as returned by :meth:`SensorSpec.band_table`."""

    id: str
    center_nm: float
    fwhm_nm: float
    name: str | None = None


# --------------------------------------------------------------------------- bands


class GaussianBand(SpecModel):
    """A band with a Gaussian response given by its centre and FWHM."""

    id: Id = Field(description="Unique band id (id rule), for example 'b04'.")
    name: Name | None = Field(default=None, description="Optional label, for example 'Red'.")
    center_nm: CenterNm = Field(description="Centre wavelength in nm.")
    fwhm_nm: FwhmNm = Field(description="Full width at half maximum in nm, > 0.")


class BandList(SpecModel):
    """Bands listed one by one. Order is free; bands may overlap and differ in width."""

    type: Literal["list"] = Field(description="Selects an explicit list of bands.")
    items: tuple[GaussianBand, ...] = Field(
        min_length=1, max_length=MAX_BANDS, description="The bands, each with a unique id."
    )

    @model_validator(mode="after")
    def _check_ids(self) -> Self:
        raise_problems(
            duplicate_problems(
                (band.id for band in self.items),
                path=lambda i: ("items", i, "id"),
                what="band id",
            )
        )
        return self


class RegularBands(SpecModel):
    """Evenly spaced bands of equal width, as in an imaging spectrometer.

    Centres are ``start_nm + k * step_nm`` for k = 0, 1, ... up to and including
    ``stop_nm`` (to within 1e-9 of a step). Band ids are ``b001``, ``b002``, ...
    """

    type: Literal["regular"] = Field(description="Selects evenly spaced bands.")
    start_nm: CenterNm = Field(description="Centre of the first band in nm.")
    stop_nm: CenterNm = Field(description="Largest allowed band centre in nm; > start_nm.")
    step_nm: FwhmNm = Field(description="Spacing between band centres in nm, > 0.")
    fwhm_nm: FwhmNm = Field(description="FWHM of every band in nm, > 0.")

    def count(self) -> int:
        """Number of bands generated."""
        return math.floor((self.stop_nm - self.start_nm) / self.step_nm + 1e-9) + 1

    @model_validator(mode="after")
    def _check_range(self) -> Self:
        if not self.start_nm < self.stop_nm:
            raise_problems(
                [
                    Problem(
                        ("stop_nm",),
                        IssueCode.INVALID_RANGE,
                        f"must be greater than start_nm ({self.start_nm!r} nm); "
                        f"got {self.stop_nm!r} nm",
                        self.stop_nm,
                    )
                ]
            )
        count = self.count()
        if count > MAX_BANDS:
            raise_problems(
                [
                    Problem(
                        ("step_nm",),
                        IssueCode.TOO_MANY,
                        f"generates {count} bands from {self.start_nm!r} to {self.stop_nm!r} nm; "
                        "at "
                        f"most {MAX_BANDS} are allowed, so step_nm must be at least "
                        f"{(self.stop_nm - self.start_nm) / (MAX_BANDS - 1):.6g} nm",
                        self.step_nm,
                    )
                ]
            )
        return self


class ResponseFileBands(SpecModel):
    """Bands given by tabulated response functions in a file (read by a later stage)."""

    type: Literal["response_file"] = Field(description="Selects a tabulated response file.")
    path: RelativePath = Field(
        description="Relative POSIX path to the response file, resolved against the sensor "
        "document's directory. Not read during validation."
    )


Bands = Annotated[BandList | RegularBands | ResponseFileBands, Field(discriminator="type")]
"""How the bands are given: ``list``, ``regular`` or ``response_file``."""


# --------------------------------------------------------------------------- camera


class FramingCamera(SpecModel):
    """A frame camera: a 2D detector array behind a lens, imaging in one exposure."""

    type: Literal["framing"] = Field(description="Selects a framing camera from its optics.")
    focal_length_mm: FiniteFloat = Field(
        gt=0, le=100_000, description="Effective focal length in mm."
    )
    pixel_pitch_um: FiniteFloat = Field(
        gt=0, le=1000, description="Detector pixel pitch (centre-to-centre spacing) in µm."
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
        gt=0, le=100_000, description="Ground sampling distance at nadir in metres."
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
        return math.floor(self.swath_m / self.gsd_m + 0.5)

    def rows(self) -> int:
        """Image rows: ``along_track_m / gsd_m`` rounded half up."""
        length = self.swath_m if self.along_track_m is None else self.along_track_m
        return math.floor(length / self.gsd_m + 0.5)

    @model_validator(mode="after")
    def _check_size(self) -> Self:
        problems: list[Problem] = []
        checks = [("swath_m", self.columns())]
        if self.along_track_m is not None:
            checks.append(("along_track_m", self.rows()))
        for field, count in checks:
            if not 1 <= count <= MAX_PIXELS_PER_SIDE:
                value = self.swath_m if field == "swath_m" else self.along_track_m
                problems.append(
                    Problem(
                        (field,),
                        IssueCode.TOO_MANY if count > 1 else IssueCode.INVALID_RANGE,
                        f"gives {count} pixels at gsd_m = {self.gsd_m!r}; "
                        "it must give between 1 and "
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
    """Where the sensor is and where it looks."""

    altitude_m: FiniteFloat = Field(
        gt=0,
        le=4.0e7,
        description="Height of the sensor above the scene's ground plane (z = 0) in metres.",
    )
    view_zenith_deg: FiniteFloat = Field(
        default=0.0,
        ge=0,
        le=89,
        description="Angle between the local vertical at the scene centre and the line of sight "
        "to the sensor, in degrees; 0 is nadir viewing.",
    )
    view_azimuth_deg: FiniteFloat = Field(
        default=0.0,
        ge=0,
        lt=360,
        description="Direction from the scene centre to the sensor, in degrees clockwise from "
        "north. Ignored when view_zenith_deg is 0.",
    )


class Detector(SpecModel):
    """Detector radiometry. Defaults are generic values, not those of any real instrument."""

    quantum_efficiency: FiniteFloat = Field(
        default=0.7, gt=0, le=1, description="Electrons per incident photon, 0 to 1 (flat in v0)."
    )
    integration_time_s: FiniteFloat = Field(
        default=0.001, gt=0, le=3600, description="Exposure (integration) time in seconds."
    )
    full_well_electrons: FiniteFloat = Field(
        default=100_000.0, gt=0, le=1.0e9, description="Full-well capacity in electrons."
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
        gt=0,
        le=1.0e9,
        description="Electrons per DN. Defaults to full_well_electrons / (2**bit_depth - 1), so "
        "a full well maps to the largest DN.",
    )

    @model_validator(mode="after")
    def _check_noise(self) -> Self:
        if self.read_noise_electrons >= self.full_well_electrons:
            raise_problems(
                [
                    Problem(
                        ("read_noise_electrons",),
                        IssueCode.PHYSICALLY_IMPOSSIBLE,
                        "must be less than full_well_electrons "
                        f"({self.full_well_electrons!r}); got "
                        f"{self.read_noise_electrons!r}",
                        self.read_noise_electrons,
                    )
                ]
            )
        return self


class Optics(SpecModel):
    """Fore-optics radiometry."""

    aperture_diameter_mm: FiniteFloat | None = Field(
        default=None,
        gt=0,
        le=100_000,
        description="Entrance pupil diameter in mm. Needed to convert radiance to electrons; "
        "when omitted, only radiance products can be produced.",
    )
    transmission: FiniteFloat = Field(
        default=0.9, gt=0, le=1, description="Optical transmission, 0 to 1 (flat in v0)."
    )


# --------------------------------------------------------------------------- the document


class SensorSpec(SpecModel):
    """Sensor spec v0: what the instrument measures and how."""

    kind: Literal["sensor"] = Field(description="Document kind; always 'sensor'.")
    schema_version: SchemaVersion0 = Field(description="Version of the sensor spec; 0.")
    metadata: Metadata = Field(default=Metadata(), description="Name, description and references.")
    bands: Bands = Field(description="The spectral bands.")
    camera: Camera = Field(description="Image geometry.")
    platform: Platform = Field(description="Sensor height and viewing direction.")
    detector: Detector = Field(default=Detector(), description="Detector radiometry.")
    optics: Optics = Field(default=Optics(), description="Optics radiometry.")

    @model_validator(mode="after")
    def _check_aperture(self) -> Self:
        aperture = self.optics.aperture_diameter_mm
        if isinstance(self.camera, FramingCamera) and aperture is not None:
            limit = self.camera.focal_length_mm / MIN_F_NUMBER
            if aperture > limit:
                raise_problems(
                    [
                        Problem(
                            ("optics", "aperture_diameter_mm"),
                            IssueCode.PHYSICALLY_IMPOSSIBLE,
                            f"gives f-number {self.camera.focal_length_mm / aperture:.4g}; the "
                            f"f-number (focal length / aperture) must be at least {MIN_F_NUMBER}, "
                            f"so with focal_length_mm = {self.camera.focal_length_mm!r} "
                            "the aperture "
                            f"must be at most {limit!r} mm",
                            aperture,
                        )
                    ]
                )
        return self

    def band_table(self) -> tuple[Band, ...] | None:
        """The bands sorted by centre (then id), or ``None`` for a response file.

        The document keeps bands in the order written; this is the resolved,
        sorted view. Regular centres are rounded to 1e-9 nm.
        """
        bands = self.bands
        if isinstance(bands, ResponseFileBands):
            return None
        if isinstance(bands, BandList):
            table = [Band(b.id, b.center_nm, b.fwhm_nm, b.name) for b in bands.items]
        else:
            count = bands.count()
            width = max(3, len(str(count)))
            table = [
                Band(
                    f"b{k + 1:0{width}d}",
                    round(bands.start_nm + k * bands.step_nm, 9),
                    bands.fwhm_nm,
                )
                for k in range(count)
            ]
        return tuple(sorted(table, key=lambda band: (band.center_nm, band.id)))
