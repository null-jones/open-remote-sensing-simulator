"""The results of the run summary and the geometry checks, as plain serialisable models."""

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "GeometryProblem",
    "GeometryReport",
    "ObjectCounts",
    "Qualities",
    "QualityCheck",
    "RunSummary",
    "SceneExtent",
]

Point = tuple[float, float]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class QualityCheck(_Model):
    """Whether a run can be simulated at one quality."""

    can_run: bool
    reason: str | None = None
    """Why it cannot, for a person; null if it can."""


class Qualities(_Model):
    """A run at each quality it can be asked for."""

    preview: QualityCheck
    """``--preview``: at most 320 pixels a side, fewer samples."""
    full: QualityCheck


class Framing(_Model):
    """A scene that is small in the image, or an image cut to fit it."""

    scene_px: tuple[int, int]
    """Columns and rows the box round the scene's objects covers, about."""
    image_px: tuple[int, int]
    """Columns and rows of the image."""
    cropped: bool
    """The run reads only part of the sensor's image (``acquisition.image_size_px``)."""
    crop_image_size_px: tuple[int, int] | None = None
    """The ``acquisition.image_size_px`` ``[rows, columns]`` that would fit the image to the
    scene and its surroundings, pixel size unchanged; null if there is none to offer."""


class SunLimit(_Model):
    """A sun too low for the atmosphere: the run is refused."""

    solar_zenith_deg: float
    max_zenith_deg: float
    """The largest zenith angle the atmosphere simulates."""
    nearest_time_utc: str | None
    """The time of the same UTC day nearest the run's at which the sun is high enough; null for
    a sun given by angles, or when it is never high enough that day."""


class GeometryProblem(_Model):
    """One kind of layout mistake, with every object it was found on counted and a few named.
    Always a warning: it never stops a save or a run."""

    code: str
    message: str
    """What is wrong, where, and what would fix it, naming objects and numbers."""
    count: int
    """Objects (for ``objects_overlap``, pairs) with this problem."""
    objects: tuple[str, ...] = ()
    """The first few of them."""
    lines: tuple[tuple[str, tuple[str, ...]], ...] = Field(default=(), exclude=True)
    """A short line for each of the first few instances, with the objects it is about (a group
    by its name), for the 3D view; not serialised."""


class ObjectCounts(_Model):
    """Objects of the expanded scene, the ground not counted. The view counts are ``None``
    without a camera; they ignore one object hiding another."""

    total: int
    in_view: int | None = None
    partly_in_view: int | None = None
    out_of_view: int | None = None
    partly_in_view_names: tuple[str, ...] = ()
    """The first few of the objects (a group by its name) partly in view."""


class SceneExtent(_Model):
    """The box round every object, ``[east, north, up]`` in metres."""

    min_m: tuple[float, float, float]
    max_m: tuple[float, float, float]


class GeometryReport(_Model):
    """What :func:`~orss.services.geometry.check_geometry` found."""

    counts: ObjectCounts
    extent: SceneExtent | None
    """``None`` for a scene without objects."""
    problems: tuple[GeometryProblem, ...] = ()
    notes: tuple[str, ...] = ()
    """What was approximated or could not be checked."""
    flagged: tuple[str, ...] = Field(default=(), exclude=True)
    """Every object (a group by its name) named by a problem, at most 2000, for drawing; not
    serialised."""
    flagged_codes: dict[str, tuple[str, ...]] = Field(default_factory=dict, exclude=True)
    """The problem codes of each flagged object, for drawing; not serialised."""


class CameraSummary(_Model):
    position_m: tuple[float, float, float]
    """``[east, north, up]``."""
    image_centre_ground_m: Point
    """``[east, north]`` of the ground point at the image centre."""
    view_zenith_deg: float
    view_azimuth_deg: float
    """Direction from the scene to the camera, clockwise from north."""
    slant_range_m: float


class ImageSummary(_Model):
    columns: int
    rows: int
    top_points_to_azimuth_deg: float | None
    """Ground direction of "up" at the image centre, clockwise from north."""
    right_points_to_azimuth_deg: float | None


class PixelSize(_Model):
    """Ground length of one pixel: ``horizontal`` left to right in the image, ``vertical`` top
    to bottom."""

    horizontal_m: float
    vertical_m: float


class PixelSummary(_Model):
    nadir_gsd_m: float
    at_centre: PixelSize | None
    smallest: PixelSize | None
    """Over the centre, corners and edge midpoints of the image."""
    largest: PixelSize | None


class Footprint(_Model):
    """Ground points ``[east, north]`` of the image corners."""

    top_left_m: Point
    top_right_m: Point
    bottom_right_m: Point
    bottom_left_m: Point
    east_range_m: Point
    north_range_m: Point


class Band(_Model):
    id: str
    center_nm: float
    fwhm_nm: float


class BandSummary(_Model):
    count: int
    first_center_nm: float
    last_center_nm: float
    narrowest_fwhm_nm: float
    widest_fwhm_nm: float
    bands: tuple[Band, ...]
    """Every band when there are at most 32, else the first and last three."""


class Grid(_Model):
    start_nm: float
    stop_nm: float
    step_nm: float
    count: int


class SunSummary(_Model):
    solar_zenith_deg: float
    solar_azimuth_deg: float
    shadow_azimuth_deg: float | None
    """Direction shadows fall, clockwise from north; ``None`` with the sun below the horizon."""
    shadow_length_m_per_m_height: float | None


class RunSummary(_Model):
    """What a run will produce, before anything is rendered."""

    camera: CameraSummary
    image: ImageSummary
    pixel: PixelSummary
    footprint: Footprint | None
    """``None`` when the horizon is in view."""
    bands: BandSummary
    spectral_grid: Grid
    transfer_grid: Grid
    sun: SunSummary | None
    """``None`` when the sun is given by a time without any place."""
    outputs: tuple[str, ...]
    samples_per_pixel: int
    camera_rays: int
    """Image pixels x samples per pixel, the size of the render."""
    cost_estimate: None = None
    """No time or memory estimate exists yet."""
