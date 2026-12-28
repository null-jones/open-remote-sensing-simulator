"""The kinds of dataset a person can start from, with what a page needs to draw each one:
scenes, sensors, controls over the ranges of variation, label layers and classes
(docs/development/design/studio-datasets.md, sections 2 and 4).

A kind is data: a new scene is a new entry with its document patch, not a new screen.
"""

import math
from collections.abc import Mapping
from functools import lru_cache
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from orss.errors import UnknownDatasetKindError
from orss.factory.labels import INSTANCE_CLASSES
from orss.factory.spec import DatasetSpec

__all__ = [
    "FEW_TEST_OBJECTS",
    "FEW_TRAIN_IMAGES",
    "ClassForecast",
    "Control",
    "DatasetKind",
    "KindClass",
    "Layer",
    "SensorChoice",
    "TimeEstimate",
    "dataset_document",
    "dataset_kinds",
    "few_of",
    "kind_of",
    "main_class",
    "require_kind",
]

FIRST_COUNT = 20
"""Images of a new set: one block of splits (14 : 2 : 2 : 2), so train, val, test and
unseen-vehicle images all exist, and ready in minutes on an ordinary laptop."""
FIRST_QUALITY: "Quality" = "quick"
"""Samples of a new set: enough to see what it holds; full is for a release."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class NumberRange(_Model):
    min: float
    max: float


class SensorChoice(_Model):
    """A sensor a set can use; ``patch`` is a JSON Merge Patch of the dataset document."""

    id: str
    title: str
    gsd_m: NumberRange = Field(description="Ground pixel at nadir, metres.")
    bands: int
    patch: dict[str, Any]


class Control(_Model):
    """One control over what varies, at ``path`` (a JSON Pointer) of the dataset document.

    ``range`` and ``int_range`` set ``{"min": a, "max": b}`` there; ``share`` (a fraction) and
    ``number`` set one value; ``switch`` sets true or false. Any value or pair from ``min`` to
    ``max`` gives a valid document.
    """

    id: str
    title: str
    group: Literal["scene", "light", "air", "view"]
    type: Literal["range", "int_range", "share", "number", "switch"]
    path: str
    min: float
    max: float
    step: float
    unit: str | None = None
    ends: tuple[str, str] | None = Field(
        default=None, description="Words for the two ends of the scale."
    )
    about: str


class Layer(_Model):
    """A label layer a picture can show."""

    id: str
    title: str
    type: Literal["boxes", "classes", "amount"]
    unit: str | None = None


FEW_TEST_OBJECTS = 100
"""The kind's main class is marked when the test split has fewer objects: the standard error of
a rate from n independent objects is at most 0.5/sqrt(n)."""
FEW_TRAIN_IMAGES = 20
"""A class is marked when fewer training images have it. Chosen, no source."""


def few_of(
    *,
    main: bool,
    boxes: bool,
    objects: Mapping[str, float],
    images: Mapping[str, float],
    test: bool,
) -> Literal["test", "train"] | None:
    """Whether a class is too rare, for the plan and the report alike.

    Only the kind's ``main`` class with boxes is judged by objects; other classes with boxes are
    not judged; classes without boxes by images. ``test`` says the set has a test split.
    """
    if boxes and not main:
        return None
    if test and boxes and objects.get("test", 0) < FEW_TEST_OBJECTS:
        return "test"
    if images.get("train", 0) < FEW_TRAIN_IMAGES:
        return "train"
    if test and not boxes and images.get("test", 0) < FEW_TRAIN_IMAGES:
        return "test"
    return None


class KindClass(_Model):
    id: str
    title: str
    boxes: bool = Field(description="Whether objects of the class have boxes to count.")


class TimeEstimate(_Model):
    low_s: float
    high_s: float
    measured_here: bool = Field(description="Whether this computer's own images were timed.")
    basis: Literal["guess", "preview", "images"] = Field(
        default="guess",
        description="What the figures rest on: no timing, preview images, or images of builds.",
    )


class ClassForecast(_Model):
    """How many objects and images of one class a set is expected to have, by split."""

    id: str
    boxes: bool
    objects: dict[str, int] | None = None
    images: dict[str, int]
    few: Literal["test", "train"] | None = None
    images_needed: int | None = None


class Need(_Model):
    """Something to be got before a set can be built as it should."""

    what: Literal["data", "models"]
    title: str
    bytes: int = Field(description="About what is downloaded.")
    licence: str
    required: bool = Field(description="Whether the build refuses without it.")


class FirstSet(_Model):
    """What a set of this kind, as first chosen, would be: shown before one exists."""

    count: int
    time: TimeEstimate
    bytes: int
    classes: tuple[ClassForecast, ...] = ()
    values: dict[str, bool | float | NumberRange] = Field(
        default_factory=dict, description="Where each control of the kind stands, by its id."
    )


class Samples(_Model):
    """``samples_per_pixel`` of a dataset document."""

    car_park: int
    lawn: int
    terminal: int


class Qualities(_Model):
    """The samples of the two choices of quality. ``full`` meets the noise rule of a release in
    most images; ``quick`` takes about a quarter of the time and is for trying."""

    quick: Samples
    full: Samples


QUALITIES = Qualities(
    quick=Samples(car_park=32, lawn=8, terminal=8),
    full=Samples(car_park=192, lawn=32, terminal=32),
)

Quality = Literal["quick", "full"]


def quality_of(spec: DatasetSpec) -> Quality | None:
    """The quality whose samples ``spec`` has; None for other numbers."""
    have = spec.samples_per_pixel.model_dump()
    for name in ("quick", "full"):
        if have == getattr(QUALITIES, name).model_dump():
            return name
    return None


class DatasetKind(_Model):
    id: str
    title: str
    about: str
    sensors: tuple[SensorChoice, ...]
    controls: tuple[Control, ...]
    layers: tuple[Layer, ...]
    classes: tuple[KindClass, ...]
    main_class: str | None = Field(
        default=None, description="The class whose objects the set is mainly for."
    )
    unavailable: str | None = None
    first: FirstSet
    quality: Qualities = QUALITIES


_LAYERS = {
    "objects": Layer(id="objects", title="Objects", type="boxes"),
    "classes": Layer(id="classes", title="Classes", type="classes"),
    "materials": Layer(id="materials", title="Materials", type="classes"),
    "shadow": Layer(id="shadow", title="Shadow", type="amount", unit="fraction"),
}
_GROUND_CLASSES = (
    ("ground", "Ground"),
    ("vegetation", "Vegetation"),
    ("tree", "Tree"),
    ("shrub", "Shrub"),
)
_CAR_PARK_CLASSES = (
    ("vehicle", "Vehicle"),
    ("truck", "Truck"),
    ("building", "Building"),
    *_GROUND_CLASSES,
    ("kerb", "Kerb"),
    ("island", "Island"),
    ("pole", "Pole"),
    ("bench", "Bench"),
)


def _control(
    identifier: str,
    title: str,
    group: str,
    kind: str,
    path: str,
    low: float,
    high: float,
    step: float,
    about: str,
    unit: str | None = None,
    ends: tuple[str, str] | None = None,
) -> Control:
    return Control(
        id=identifier,
        title=title,
        group=group,  # type: ignore[arg-type]
        type=kind,  # type: ignore[arg-type]
        path=path,
        min=low,
        max=high,
        step=step,
        unit=unit,
        ends=ends,
        about=about,
    )


_SHARED = (
    _control(
        "light",
        "Light",
        "light",
        "range",
        "/sun/hour_utc",
        7,
        17,
        0.5,
        "Hours of the day the sun is drawn from (mean solar time). Not a measurement.",
        unit="h",
    ),
    _control(
        "air",
        "Air",
        "air",
        "number",
        "/air/aod_550nm_median",
        0.03,
        0.6,
        0.01,
        "Median aerosol optical depth at 550 nm; each image draws around it. Not a measurement.",
        ends=("clear", "hazy"),
    ),
    _control(
        "view",
        "View",
        "view",
        "range",
        "/view/off_nadir_deg",
        0,
        45,
        1,
        "View angle from straight down, drawn for each image.",
        unit="deg",
    ),
)

_CAR_PARK_CONTROLS = (
    _control(
        "fill",
        "Fill image",
        "scene",
        "switch",
        "/car_park/fill_image",
        0,
        1,
        1,
        "Each car park is made to the size of its image, with a store, drive-throughs and "
        "sections that differ. Off: 16 to 48 bays, whatever the image's size.",
    ),
    _control(
        "lawns",
        "Lawns",
        "scene",
        "share",
        "/lawn/share",
        0,
        0.9,
        0.05,
        "Share of the scenes that are lawns, with no vehicles; the rest are car parks. "
        "The unseen-vehicle test images are always car parks. 0 gives car parks only.",
        unit="fraction",
    ),
    _control(
        "cars",
        "Cars",
        "scene",
        "range",
        "/car_park/occupancy",
        0,
        1,
        0.05,
        "Share of the bays with a car, drawn for each car park. Not measured from real ones.",
        unit="fraction",
    ),
    _control(
        "wear",
        "Wear",
        "scene",
        "range",
        "/car_park/condition",
        0,
        1,
        0.05,
        "Wear and dirt of the pavement, drawn for each car park. Not a measurement.",
        unit="fraction",
        ends=("new", "worn"),
    ),
    *_SHARED,
)

_LAWN_CONTROLS = (
    _control(
        "wear",
        "Wear",
        "scene",
        "range",
        "/lawn/condition",
        0,
        1,
        0.05,
        "How neglected the lawn is, drawn for each image. Not a measurement.",
        unit="fraction",
        ends=("tended", "neglected"),
    ),
    _control(
        "trees",
        "Trees",
        "scene",
        "int_range",
        "/lawn/trees",
        0,
        30,
        1,
        "Number of trees in a lawn scene.",
    ),
    *_SHARED,
)

_LAWNS_PATCH: dict[str, Any] = {
    "lawn": {"share": 1.0},
    "splits": {"test_assets": 0},
    "held_out_assets": [],
}
_TERMINALS_PATCH: dict[str, Any] = {
    # the guide's document of terminals seen at 0.3 to 0.5 m
    "splits": {"train": 14, "val": 2, "test": 2, "test_assets": 0},
    "held_out_assets": [],
    "lawn": {"share": 0.0},
    "terminal": {"share": 1.0, "surroundings_m": 200},
    "view": {"gsd_m": {"min": 0.3, "max": 0.5}, "offset_share": 0.45},
    "sensor": {"altitude_m": 2000},
}
_KIND_PATCH: dict[str, dict[str, Any]] = {
    "car-parks": {"car_park": {"fill_image": True}},
    "lawns": _LAWNS_PATCH,
    "terminals": _TERMINALS_PATCH,
}
_MAIN_CLASS = {"car-parks": "vehicle", "terminals": "container", "lawns": None, "site": None}

_TERMINAL_CONTROLS = (
    _control(
        "containers",
        "Containers",
        "scene",
        "range",
        "/terminal/fill",
        0,
        1,
        0.05,
        "Share of the yard's bays with containers, drawn for each terminal. Not measured.",
        unit="fraction",
    ),
    _control(
        "traffic",
        "Traffic",
        "scene",
        "range",
        "/terminal/traffic",
        0,
        2,
        0.05,
        "Trucks, cars and fork-lifts relative to usual. Not a measurement.",
    ),
    _control(
        "wear",
        "Wear",
        "scene",
        "range",
        "/terminal/condition",
        0,
        1,
        0.05,
        "Wear and dirt, drawn for each terminal. Not a measurement.",
        unit="fraction",
        ends=("new", "worn"),
    ),
    *_SHARED,
)
_TERMINAL_CLASSES = (
    ("container", "Container"),
    ("truck", "Truck"),
    ("vehicle", "Vehicle"),
    ("ship", "Ship"),
    ("crane", "Crane"),
    ("building", "Building"),
    ("ground", "Ground"),
    ("road", "Road"),
    ("water", "Water"),
    ("vegetation", "Vegetation"),
    ("soil", "Soil"),
    ("tree", "Tree"),
    ("pole", "Pole"),
    ("tank", "Tank"),
    ("other_object", "Other object"),
)


def _sensor(kind: str) -> SensorChoice:
    document = dataset_document(kind, 1)
    gsd = document.view.gsd_m
    camera = document.sensor
    return SensorChoice(
        id="drone-camera",
        title="Drone camera",
        gsd_m=NumberRange(min=gsd.min, max=gsd.max),
        bands=document.band_count(),
        patch={
            "view": {"gsd_m": {"min": gsd.min, "max": gsd.max}},
            "sensor": camera.model_dump(mode="json"),
        },
    )


def kind_of(spec: DatasetSpec) -> str:
    """The kind a dataset document belongs to."""
    if spec.recipe == "site":
        return "site"  # not one a person starts from here: it needs a saved scene
    if spec.lawn.share >= 1 and spec.splits.test_assets == 0:
        return "lawns"
    return "terminals" if spec.terminal.share >= 0.5 else "car-parks"


def main_class(kind: str) -> str | None:
    """The class whose objects a set of ``kind`` is mainly for."""
    return _MAIN_CLASS[kind]


def require_kind(kind: str) -> str:
    if kind not in _KIND_PATCH:
        raise UnknownDatasetKindError(
            f"there is no dataset kind {kind[:40]!r}; the kinds are {', '.join(_KIND_PATCH)}"
        )
    return kind


def dataset_document(
    kind: str, seed: int, count: int = FIRST_COUNT, quality: Quality | None = None
) -> DatasetSpec:
    """The document of a new set of ``kind``, every field written out; without ``quality`` it
    has the samples a document has by default."""
    patch = _KIND_PATCH[require_kind(kind)]
    base: dict[str, Any] = {"kind": "dataset", "schema_version": 0, "seed": seed, "count": count}
    if quality is not None:
        base["samples_per_pixel"] = getattr(QUALITIES, quality).model_dump()
    return DatasetSpec.model_validate({**base, **patch})


def _first(kind: str, controls: tuple[Control, ...]) -> FirstSet:
    from orss.services.dataset_jobs import estimate_of_spec
    from orss.services.dataset_timing import estimate_time

    spec = dataset_document(kind, 1, quality=FIRST_QUALITY)
    disk = estimate_of_spec(spec)[1]
    guess = estimate_time(spec, range(spec.count), [])
    time = TimeEstimate(
        low_s=math.floor(guess.low_s), high_s=math.ceil(guess.high_s), measured_here=False
    )
    document = spec.model_dump(mode="json")
    values = {}
    for control in controls:
        value: Any = document
        for part in control.path[1:].split("/"):
            value = value[part]
        values[control.id] = value
    return FirstSet(count=FIRST_COUNT, time=time, bytes=disk, values=values)


@lru_cache(maxsize=1)
def dataset_kinds() -> tuple[DatasetKind, ...]:
    """The kinds, the default first."""
    classes = tuple(
        KindClass(id=i, title=t, boxes=i in ("vehicle", "truck")) for i, t in _CAR_PARK_CLASSES
    )
    ground = tuple(KindClass(id=i, title=t, boxes=False) for i, t in _GROUND_CLASSES)
    sensors = (_sensor("car-parks"),)
    terminal = tuple(
        KindClass(id=i, title=t, boxes=i in INSTANCE_CLASSES) for i, t in _TERMINAL_CLASSES
    )
    return (
        DatasetKind(
            id="car-parks",
            title="Car parks",
            about="Car parks with vehicles, and by default some lawns without any.",
            sensors=sensors,
            controls=_CAR_PARK_CONTROLS,
            layers=tuple(_LAYERS.values()),
            classes=classes,
            main_class=main_class("car-parks"),
            first=_first("car-parks", _CAR_PARK_CONTROLS),
        ),
        DatasetKind(
            id="lawns",
            title="Lawns",
            about="Lawns with trees and no vehicles: images without objects.",
            sensors=sensors,
            controls=_LAWN_CONTROLS,
            layers=tuple(_LAYERS[i] for i in ("classes", "materials", "shadow")),
            classes=ground,
            first=_first("lawns", _LAWN_CONTROLS),
        ),
        DatasetKind(
            id="terminals",
            title="Container terminals",
            about="Container terminals with stacks, trucks, cranes and often a ship.",
            sensors=(_sensor("terminals"),),
            controls=_TERMINAL_CONTROLS,
            layers=tuple(_LAYERS.values()),
            classes=terminal,
            main_class=main_class("terminals"),
            first=_first("terminals", _TERMINAL_CONTROLS),
        ),
    )
