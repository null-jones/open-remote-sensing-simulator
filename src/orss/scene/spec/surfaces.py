"""Layered surfaces (ADR-0002): a base material and ordered layers, each covering a fraction.

Every position is in metres in the scene's frame (x east, y north) and every direction,
``rotation_deg``, ``start_deg`` and ``sweep_deg``, is in degrees counter-clockwise from east,
as for object and region rotations (and unlike the sun's azimuth).

The models describe; :mod:`orss.scene.layered` turns them into functions of position.
"""

from collections.abc import Mapping
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    AllowInfNan,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    Strict,
    Tag,
    model_validator,
)

from orss.scene.spec.common import (
    MAX_POLYGON_VERTICES,
    MAX_SEED,
    Angle,
    ClassId,
    Fraction,
    Point2,
    Region,
    Size2,
)
from orss.specs.base import (
    Id,
    Problem,
    SpecModel,
    StrictInt,
    duplicate_problems,
    fixed_length,
    raise_problems,
)
from orss.specs.codes import IssueCode
from orss.specs.hashing import NEW_FIELD, Added

MAX_LAYERS = 64
"""Most layers in one surface (a ground with a layer per material and label class, ADR-0002)."""
MAX_AREAS = 5000
"""Most areas in one ``inside_areas`` mask."""
MAX_WIDTH_LINES = 5000
"""Most lines in one ``inside_areas`` mask."""
MAX_HOLES = 1000
"""Most holes in one area."""
MAX_MASK_CORNERS = 20_000
"""Most corners and line points in one ``inside_areas`` mask. A document is read, checked and
saved as text on every edit: at 20 000 corners that takes about a second (and a patch about four,
measured on a loaded 8-core Mac), at 200 000 five to eight. Utrecht's inner streets have about
4000. Larger places should, later, keep outlines in a file beside the scene, checked by hash
like meshes."""
MAX_BLEND = 8
"""Most materials in one blend."""
MAX_STOPS = 8
"""Most materials in one ramp."""
MAX_STROKES = 1000
"""Most drawing elements written in one markings layer."""
MAX_BAYS = 500
MAX_LINE_POINTS = 1000
MAX_LINES = 1000
MAX_CENTERS = 5000
MAX_FOOTPRINTS = 5000
MAX_BRIGHTNESS_CV = 0.35
MIN_SCALE_M = 0.005
"""Smallest noise feature size in metres."""


Size = Annotated[float, Strict(), AllowInfNan(False), Field(gt=0, le=10_000)]
"""A width, spacing or diameter in metres."""
Distance = Annotated[float, Strict(), AllowInfNan(False), Field(ge=0, le=10_000)]
NoiseScale = Annotated[float, Strict(), AllowInfNan(False), Field(ge=MIN_SCALE_M, le=10_000)]


MAX_SCALE_RATIO = 1.0e6
"""The most the largest noise scale may exceed the smallest: the distribution table is keyed by
the ratios rounded to six decimals, where a smaller ratio would be 0. It lives here, not beside the
noise, because reading a scene must not import NumPy."""


def _within_ratio(scales_m: tuple[float, ...]) -> tuple[float, ...]:
    if max(scales_m) > MAX_SCALE_RATIO * min(scales_m):
        raise ValueError(
            f"the largest may be at most {MAX_SCALE_RATIO:g} times the smallest, got "
            f"{min(scales_m)!r} to {max(scales_m)!r} m"
        )
    return scales_m


Scales = Annotated[
    tuple[NoiseScale, ...], Field(min_length=1, max_length=8), AfterValidator(_within_ratio)
]
Range = Annotated[tuple[Size, Size], BeforeValidator(fixed_length(2, "[minimum, maximum]"))]
FractionRange = Annotated[
    tuple[Fraction, Fraction], BeforeValidator(fixed_length(2, "[minimum, maximum]"))
]
Line = Annotated[tuple[Point2, ...], Field(min_length=2, max_length=MAX_LINE_POINTS)]
Lines = Annotated[tuple[Line, ...], Field(min_length=1, max_length=MAX_LINES)]
Polygon = Annotated[tuple[Point2, ...], Field(min_length=3, max_length=MAX_POLYGON_VERTICES)]
Seed = Annotated[int, Strict(), Field(ge=0, le=MAX_SEED)]


def _problem(field: str, message: str, code: IssueCode = IssueCode.INVALID_VALUE) -> Problem:
    return Problem((field,), code, message)


def _ordered(field: str, value: tuple[float, float]) -> list[Problem]:
    if value[0] <= value[1]:
        return []
    return [
        _problem(
            field,
            f"must be [minimum, maximum] with minimum <= maximum; got [{value[0]!r}, {value[1]!r}]",
            IssueCode.INVALID_RANGE,
        )
    ]


def _one_of(model: SpecModel, first: str, second: str, what: str) -> list[Problem]:
    given = [getattr(model, first) is not None, getattr(model, second) is not None]
    if given == [False, False]:
        return [
            _problem(
                first, f"is required: give '{first}' or '{second}' ({what})", IssueCode.REQUIRED
            )
        ]
    if given == [True, True]:
        return [
            _problem(
                second, f"give '{first}' or '{second}', not both", IssueCode.CONFLICTING_FIELDS
            )
        ]
    return []


# --------------------------------------------------------------------------- materials of layers


class Brightness(SpecModel):
    """A slow change of brightness at the same spectral shape.

    The material is split by area into a darker and a lighter copy, its reflectance times
    ``1 - d`` and ``1 + d`` with ``d = sqrt(3) cv``. The lighter share is uniform noise, so the
    mean factor is 1 and the coefficient of variation is ``cv``. A spectrum times ``1 + d``
    must not exceed 1.
    """

    cv: Annotated[float, Strict(), AllowInfNan(False), Field(gt=0, le=MAX_BRIGHTNESS_CV)] = Field(
        description="Coefficient of variation of the brightness over the ground; airborne "
        "asphalt shows 0.08 to 0.32."
    )
    scales_m: Scales = Field(
        default=(15.0, 2.0), description="Feature sizes of the variation in metres."
    )


class _Painted(SpecModel):
    """Something that is made of one material."""

    material: Id | None = Field(
        default=None,
        description="Id of a material of the materials table (not itself layered). Give this "
        "or 'class'.",
    )
    class_id: ClassId | None = Field(
        default=None,
        alias="class",
        title="Material class",
        description="A material class, instead of 'material': one spectrum is drawn from it "
        "for the scene.",
    )
    brightness: Brightness | None = Field(
        default=None, description="Vary the brightness of this material over the ground."
    )

    model_config = ConfigDict(
        serialize_by_alias=True,
        json_schema_extra={"oneOf": [{"required": ["material"]}, {"required": ["class"]}]},
    )

    def _paint_problems(self) -> list[Problem]:
        return _one_of(self, "material", "class_id", "what this is made of")

    @model_validator(mode="after")
    def _check_paint(self) -> Self:
        problems = self._paint_problems()
        # Report under the name the document uses.
        raise_problems(
            [
                Problem(
                    tuple("class" if part == "class_id" else part for part in p.path),
                    p.code,
                    p.message.replace("class_id", "class"),
                )
                for p in problems
            ]
        )
        return self


class BlendPart(_Painted):
    """One material of a blend and its mean share of the area."""

    share: Annotated[float, Strict(), AllowInfNan(False), Field(gt=0, le=1)] = Field(
        description="Mean fraction of the blended area; the shares of a blend add to 1."
    )


Parts = Annotated[tuple[BlendPart, ...], Field(min_length=2, max_length=MAX_BLEND)]
_SHARE_HELP = "Materials that alternate smoothly over the ground, each with its mean share."
_BLEND_SCALES_HELP = "Sizes in metres of the areas where one material prevails."
_SHARPNESS_HELP = "0 mixes everywhere in the given shares; larger values give distinct areas."


def _share_problems(parts: tuple[BlendPart, ...] | None) -> list[Problem]:
    if parts is None:
        return []
    total = sum(part.share for part in parts)
    if abs(total - 1.0) <= 1e-6:
        return []
    return [_problem("blend", f"the shares must add to 1; they add to {total:.6g}")]


class Base(_Painted):
    """What lies under all layers: one material, or a blend of several."""

    blend: Parts | None = Field(default=None, description=_SHARE_HELP)
    scales_m: Scales = Field(default=(12.0, 4.0, 1.2), description=_BLEND_SCALES_HELP)
    sharpness: Annotated[float, Strict(), AllowInfNan(False), Field(ge=0, le=50)] = Field(
        default=2.0, description=_SHARPNESS_HELP
    )

    model_config = ConfigDict(
        serialize_by_alias=True,
        json_schema_extra={
            "oneOf": [{"required": ["material"]}, {"required": ["class"]}, {"required": ["blend"]}]
        },
    )

    def _paint_problems(self) -> list[Problem]:
        if self.blend is None:
            return _one_of(self, "material", "class_id", "or 'blend'")
        extra = [
            name
            for name, value in (
                ("material", self.material),
                ("class_id", self.class_id),
                ("brightness", self.brightness),
            )
            if value is not None
        ]
        return [
            _problem(
                name,
                "not with 'blend': give it on the blend's materials",
                IssueCode.CONFLICTING_FIELDS,
            )
            for name in extra
        ] + _share_problems(self.blend)


class RampStop(_Painted):
    """One material of a ramp, at its place in the order."""

    share: Annotated[float, Strict(), AllowInfNan(False), Field(gt=0, le=1)] = Field(
        description="Mean fraction of the ramp's area; the shares of the stops add to 1. They "
        "hold over ground several times the largest of 'scales_m': on a smaller surface one "
        "seed can differ much from the share (a 20 m lawn asked for 0.55 with 48 m as the "
        "largest scale can get 0.23)."
    )
    semantic_class: Id | None = Field(
        default=None,
        description="Label class where this stop is what shows, for example 'soil'. By default "
        "that of the layer, else of the ground or object.",
    )


# --------------------------------------------------------------------------- masks


TerrainQuantityName = Literal["wetness", "slope", "height"]
_QUANTITY_HELP = (
    "'wetness': the topographic wetness index, where water collects. 'slope': the angle from "
    "level. 'height': the elevation."
)
_RANGE_FIELDS = {
    "wetness": ("from_rank", "to_rank"),
    "slope": ("from_deg", "to_deg"),
    "height": ("from_m", "to_m"),
}
_SlopeDeg = Annotated[float, Strict(), AllowInfNan(False), Field(ge=0, le=90)]
_Metres = Annotated[float, Strict(), AllowInfNan(False), Field(ge=-12_000, le=10_000)]


class TerrainFollow(SpecModel):
    """Draws a ramp's pattern towards the shape of the ground: wet hollows greener, steep or
    high ground barer. The shares of the stops stay as asked over the whole elevation file
    (or elevation.extent_m); terrain says where, not how much."""

    type: Literal["terrain"] = Field(default="terrain", description="Selects the scene's terrain.")
    quantity: TerrainQuantityName = Field(
        description=f"{_QUANTITY_HELP} Wet ground goes to the first stops, steep and high "
        "ground to the last."
    )
    strength: Annotated[float, Strict(), AllowInfNan(False), Field(ge=0, le=0.8)] = Field(
        default=0.45,
        description="Correlation between where a point lies on the ramp and where it stands in "
        "the quantity: 0 none; 0.45 about what soil moisture shows in dry periods; 0.8, the "
        "most, the wet periods.",
    )


class _Mask(SpecModel):
    invert: bool = Field(default=False, description="Use everywhere except where the mask is.")


class TerrainMask(_Mask):
    """Where the scene's terrain is steep, high or wet: scree on steep faces, rushes in wet
    hollows. The coverage is 0 at the 'from' value and 1 at the 'to' value, linear between;
    'from' above 'to' gives the falling one, equal values a hard edge. Give the pair of the
    quantity and no other. Needs ground.type 'terrain'; the elevation file's posts are used,
    without graded areas."""

    type: Literal["terrain"] = Field(description="Selects this mask.")
    quantity: TerrainQuantityName = Field(description=_QUANTITY_HELP)
    from_deg: _SlopeDeg | None = Field(
        default=None, description="Slope only: where the coverage is 0, degrees from level."
    )
    to_deg: _SlopeDeg | None = Field(
        default=None, description="Slope only: where the coverage is 1, degrees from level."
    )
    from_m: _Metres | None = Field(
        default=None,
        description="Height only: where the coverage is 0, metres above the elevation file's "
        "vertical datum.",
    )
    to_m: _Metres | None = Field(default=None, description="Height only: where it is 1.")
    from_rank: Fraction | None = Field(
        default=None,
        description="Wetness only: where the coverage is 0, as a fraction of the ground that "
        "is drier (0.9 is the wettest tenth).",
    )
    to_rank: Fraction | None = Field(default=None, description="Wetness only: where it is 1.")

    @property
    def range(self) -> tuple[float, float]:
        """``(from, to)`` in the quantity's own unit."""
        low, high = _RANGE_FIELDS[self.quantity]
        return getattr(self, low), getattr(self, high)

    @model_validator(mode="after")
    def _check_pair(self) -> Self:
        wanted = _RANGE_FIELDS[self.quantity]
        problems = []
        for quantity, names in _RANGE_FIELDS.items():
            for name in names:
                given = getattr(self, name) is not None
                if name in wanted and not given:
                    problems.append(
                        _problem(
                            name, f"is required for quantity {self.quantity!r}", IssueCode.REQUIRED
                        )
                    )
                elif name not in wanted and given:
                    problems.append(
                        _problem(
                            name,
                            f"applies to quantity {quantity!r} only: with {self.quantity!r} "
                            f"give {wanted[0]!r} and {wanted[1]!r}",
                            IssueCode.CONFLICTING_FIELDS,
                        )
                    )
        raise_problems(problems)
        return self


class InsidePolygonMask(_Mask):
    """Inside a polygon."""

    type: Literal["inside_polygon"] = Field(description="Selects this mask.")
    polygon_m: Polygon = Field(description="Corners [east, north] in metres, in order.")


class _Banded(_Mask):
    distance_m: Size = Field(description="How far the mask reaches, metres.")
    fade_m: Distance | None = Field(
        default=None,
        description="Width of the soft outer part, at most distance_m; 0 is a hard edge. "
        "Default: the whole distance.",
    )

    @model_validator(mode="after")
    def _check_fade(self) -> Self:
        if self.fade_m is not None and self.fade_m > self.distance_m:
            raise_problems([_problem("fade_m", "must be at most distance_m")])
        return self


class NearEdgeMask(_Banded):
    """Near the edge of a polygon (dirt along a kerb)."""

    type: Literal["near_edge"] = Field(description="Selects this mask.")
    polygon_m: Polygon = Field(description="Corners [east, north] in metres, in order.")
    inside_only: bool = Field(default=True, description="Nothing outside the polygon.")


class NearPolylineMask(_Banded):
    """Near lines (a kerb, a drain, a fence)."""

    type: Literal["near_polyline"] = Field(description="Selects this mask.")
    polylines_m: Lines = Field(description="Lines, each a list of [east, north] points.")


class FootprintSpec(SpecModel):
    """An oriented rectangle on the ground."""

    center_m: Point2 = Field(description="Centre [east, north] in metres.")
    size_m: Size2 = Field(description="Length (along rotation_deg) and width in metres.")
    rotation_deg: Angle = Field(default=0.0, description="Degrees counter-clockwise from east.")


class _Around(_Mask):
    distance_m: Distance = Field(
        default=0.0, description="How far beyond the outlines the mask reaches, metres."
    )
    fade_m: Distance | None = Field(
        default=None, description="Width of the soft outer part; 0 is a hard edge."
    )

    @model_validator(mode="after")
    def _check_fade(self) -> Self:
        if self.fade_m is not None and self.fade_m > self.distance_m:
            raise_problems([_problem("fade_m", "must be at most distance_m")])
        return self


class NearFootprintsMask(_Around):
    """Under and around rectangles given here."""

    type: Literal["near_footprints"] = Field(description="Selects this mask.")
    footprints: Annotated[
        tuple[FootprintSpec, ...], Field(min_length=1, max_length=MAX_FOOTPRINTS)
    ] = Field(description="The outlines.")


class NearObjectsMask(_Around):
    """Under and around the scene's objects of some label classes (stains under parked cars).

    Outlines are the footprints of the (scattered) boxes, planes, spheres and cylinders, turned
    by their rotation about the vertical; spheres and cylinders count as squares.
    """

    type: Literal["near_objects"] = Field(description="Selects this mask.")
    semantic_classes: Annotated[tuple[Id, ...], Field(min_length=1, max_length=32)] = Field(
        description="Label classes of the objects, for example [vehicle]."
    )


Ring = Annotated[tuple[Point2, ...], Field(min_length=3, max_length=MAX_MASK_CORNERS)]
LineWidth = Annotated[float, Strict(), AllowInfNan(False), Field(ge=0.05, le=200)]


class AreaShape(SpecModel):
    """An outline with holes."""

    outer_m: Ring = Field(
        description="Corners [east, north] in order, either way round; the last joins the first "
        "(repeating the first at the end is allowed)."
    )
    holes_m: tuple[Ring, ...] = Field(
        default=(),
        max_length=MAX_HOLES,
        description="Outlines of the parts left out: a point is in the area when it is inside "
        "outer_m and inside none of these. A hole reaching outside adds nothing.",
    )


_Place = Annotated[float, Strict(), AllowInfNan(False), Field(ge=0, le=1)]


class RampArea(AreaShape):
    """An outline that uses a part of a ramp."""

    from_place: _Place = Field(
        alias="from",
        description="Where the part begins on the ramp: 0 the start of the first stop, 1 the end "
        "of the last. A stop takes the stretch of this scale that its share gives it.",
    )
    to_place: _Place = Field(alias="to", description="Where the part ends; at least 'from'.")

    model_config = ConfigDict(serialize_by_alias=True)

    @model_validator(mode="after")
    def _order(self) -> Self:
        if self.from_place > self.to_place:
            raise_problems([_problem("to", "must be at least 'from'", IssueCode.INVALID_RANGE)])
        return self


class WarpSpec(SpecModel):
    """Domain warping, which turns round blobs into ragged ones."""

    amplitude_m: Distance = Field(description="How far positions are moved, metres.")
    scale_m: NoiseScale = Field(description="Size of the distortion, metres.")


class _Ramp(SpecModel):
    """Materials in an order, one noise value per point saying where between the first and the
    last the point lies. A base and a layer share these fields."""

    stops: Annotated[tuple[RampStop, ...], Field(min_length=2, max_length=MAX_STOPS)] = Field(
        description="The materials in order, for example from the greenest to the barest. "
        "Neighbours in the list lie side by side on the ground."
    )
    scales_m: Scales = Field(
        default=(48.0, 16.0, 5.0, 1.6, 0.5),
        description="Lattice spacings of the noise that makes the pattern, metres, not "
        "patch sizes: patches are about as large. The default levels off at about 20 m, while "
        "real grass still varies at 40 m: on large ground give a largest scale of 100 m or "
        "more. Shares hold over ground several times the largest.",
    )
    mix: Annotated[float, Strict(), AllowInfNan(False), Field(ge=0.02, le=1)] = Field(
        default=0.35,
        description="0.02: patches of one material with sharp edges; 1: the same mixture "
        "everywhere. The mean share of each stop does not depend on it.",
    )
    stretch: Annotated[float, Strict(), AllowInfNan(False), Field(ge=1, le=20)] = Field(
        default=1.0,
        description="Patches are this many times longer along direction_deg than across it "
        "(mowing, slope, wind).",
    )
    direction_deg: Angle = Field(
        default=0.0, description="Direction of the long side of the patches, from east."
    )
    warp: Annotated[WarpSpec | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        description="Bend the patches: positions are moved before they are turned and "
        "stretched, so that the direction of the patches drifts over the ground.",
    )
    brightness: Annotated[Brightness | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        description="Light and shade over all the stops alike, so that the hue stays: one "
        "variation, stretched and drifting with the patches. Instead of the stops' own "
        "'brightness'.",
    )
    areas: Annotated[tuple[RampArea, ...], Field(max_length=MAX_AREAS)] = Field(
        default=(),
        description="Outlines (fields), each with its own part of the ramp. Where several "
        "overlap the last one counts; outside all of them the whole ramp is used.",
    )

    follow: Annotated[TerrainFollow | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        description="Draw the pattern towards the terrain (wetness, slope or height). Needs "
        "ground.type 'terrain', and the surface must be the ground's.",
    )

    @model_validator(mode="after")
    def _check_ramp(self) -> Self:
        problems = []
        if self.brightness is not None and any(s.brightness is not None for s in self.stops):
            problems.append(
                _problem(
                    "brightness",
                    "give 'brightness' on the ramp or on its stops, not both",
                    IssueCode.CONFLICTING_FIELDS,
                )
            )
        total = sum(stop.share for stop in self.stops)
        if abs(total - 1.0) > 1e-6:
            problems.append(_problem("stops", f"the shares must add to 1; they add to {total:.6g}"))
        corners = sum(
            len(area.outer_m) + sum(len(hole) for hole in area.holes_m) for area in self.areas
        )
        if corners > MAX_MASK_CORNERS:
            problems.append(
                _problem(
                    "areas",
                    f"the areas have {corners} corners; at most {MAX_MASK_CORNERS}: simplify "
                    "the outlines or cover a smaller place",
                    IssueCode.TOO_MANY,
                )
            )
        raise_problems(problems)
        return self


class RampBase(_Ramp):
    """A ramp of materials as what lies under all layers."""

    type: Literal["ramp"] = Field(description="Selects a ramp.")


class WidthLine(SpecModel):
    """Connected straight lines of one width, with round ends and joins."""

    points_m: Annotated[tuple[Point2, ...], Field(min_length=2, max_length=MAX_MASK_CORNERS)] = (
        Field(description="Points [east, north] in order.")
    )
    width_m: LineWidth = Field(description="Full width in metres, 0.05 to 200.")


class InsideAreasMask(_Mask):
    """Inside any of many areas, or within half its width of any of many lines (hard edges).

    An area is decided by the even-odd rule over its outline and holes, with points on edges
    going to one side, so that each point on an edge shared by two areas lies in exactly one.
    """

    model_config = ConfigDict(
        json_schema_extra={"anyOf": [{"required": ["areas"]}, {"required": ["lines"]}]}
    )

    type: Literal["inside_areas"] = Field(description="Selects this mask.")
    areas: tuple[AreaShape, ...] = Field(
        default=(), max_length=MAX_AREAS, description="Outlines, which may overlap."
    )
    lines: tuple[WidthLine, ...] = Field(
        default=(), max_length=MAX_WIDTH_LINES, description="Lines with a width, such as roads."
    )

    @model_validator(mode="after")
    def _check_size(self) -> Self:
        if not self.areas and not self.lines:
            raise_problems(
                [_problem("areas", "is required: give 'areas' or 'lines'", IssueCode.REQUIRED)]
            )
        corners = sum(
            len(area.outer_m) + sum(len(hole) for hole in area.holes_m) for area in self.areas
        ) + sum(len(line.points_m) for line in self.lines)
        if corners > MAX_MASK_CORNERS:
            raise_problems(
                [
                    _problem(
                        "areas" if self.areas else "lines",
                        f"the mask has {corners} corners and line points; at most "
                        f"{MAX_MASK_CORNERS}: simplify the outlines or cover a smaller place",
                        IssueCode.TOO_MANY,
                    )
                ]
            )
        return self


class OfLayerMask(_Mask):
    """Where an earlier layer of the same surface may be: the region of its masks.

    Only the masks of that layer count, with their inversion: not its noise, strength or
    cover. Write a large region once and use it in several layers. The named layer must come
    earlier, have masks and use no ``of_layer`` itself.
    """

    type: Literal["of_layer"] = Field(description="Selects this mask.")
    layer: Id = Field(description="Name of an earlier layer of this surface.")


Mask = Annotated[
    InsidePolygonMask
    | InsideAreasMask
    | OfLayerMask
    | NearEdgeMask
    | NearPolylineMask
    | NearFootprintsMask
    | NearObjectsMask
    | TerrainMask,
    Field(discriminator="type"),
]


# --------------------------------------------------------------------------- drawing elements


_WIDTH_HELP = "Width of the painted line in metres."


class SegmentStroke(SpecModel):
    """A straight painted line with flat ends."""

    type: Literal["segment"] = Field(description="Selects a straight line.")
    start_m: Point2 = Field(description="One end [east, north].")
    end_m: Point2 = Field(description="The other end.")
    width_m: Size = Field(default=0.1, description=_WIDTH_HELP)

    @model_validator(mode="after")
    def _ends(self) -> Self:
        if self.start_m == self.end_m:
            raise_problems([_problem("end_m", "must differ from start_m")])
        return self


class PolylineStroke(SpecModel):
    """Straight lines through points, with rounded corners."""

    type: Literal["polyline"] = Field(description="Selects connected lines.")
    points_m: Line = Field(description="Points [east, north] in order.")
    width_m: Size = Field(default=0.1, description=_WIDTH_HELP)


class ArcStroke(SpecModel):
    """Part of a circle."""

    type: Literal["arc"] = Field(description="Selects an arc.")
    center_m: Point2 = Field(description="Centre of the circle.")
    radius_m: Size = Field(description="Radius of the middle of the line.")
    start_deg: Angle = Field(default=0.0, description="Where it starts, from east.")
    sweep_deg: Annotated[float, Strict(), AllowInfNan(False), Field(gt=0, le=360)] = Field(
        default=360.0, description="How far it turns, counter-clockwise."
    )
    width_m: Size = Field(default=0.1, description=_WIDTH_HELP)

    @model_validator(mode="after")
    def _radius(self) -> Self:
        if self.radius_m < self.width_m / 2:
            raise_problems([_problem("radius_m", "must be at least width_m / 2")])
        return self


class RectangleStroke(SpecModel):
    """The outline of a rectangle."""

    type: Literal["rectangle"] = Field(description="Selects a rectangle outline.")
    center_m: Point2 = Field(description="Centre [east, north].")
    size_m: Size2 = Field(description="Side lengths, to the middle of the line.")
    rotation_deg: Angle = Field(default=0.0, description="Turn of the first side from east.")
    width_m: Size = Field(default=0.1, description=_WIDTH_HELP)

    @model_validator(mode="after")
    def _size(self) -> Self:
        if min(self.size_m) <= self.width_m:
            raise_problems([_problem("size_m", "both sides must be above width_m")])
        return self


class ArrowStroke(SpecModel):
    """A filled arrow."""

    type: Literal["arrow"] = Field(description="Selects a direction arrow.")
    tail_m: Point2 = Field(description="Where the arrow starts.")
    rotation_deg: Angle = Field(default=0.0, description="Direction it points, from east.")
    length_m: Size = Field(default=2.0, description="Tail to tip.")
    shaft_width_m: Size = Field(default=0.18, description="Width of the shaft.")
    head_length_m: Size = Field(default=0.7, description="Length of the head.")
    head_width_m: Size = Field(default=0.6, description="Width of the head.")

    @model_validator(mode="after")
    def _shape(self) -> Self:
        problems = []
        if self.length_m <= self.head_length_m:
            problems.append(_problem("length_m", "must be above head_length_m"))
        if self.head_width_m < self.shaft_width_m:
            problems.append(_problem("head_width_m", "must be at least shaft_width_m"))
        raise_problems(problems)
        return self


class CrossingStroke(SpecModel):
    """A zebra crossing."""

    type: Literal["crossing"] = Field(description="Selects a zebra crossing.")
    center_m: Point2 = Field(description="Middle of the crossing.")
    rotation_deg: Angle = Field(default=0.0, description="Walking direction, from east.")
    span_m: Size = Field(default=6.0, description="Length walked (the road's width).")
    length_m: Size = Field(default=3.0, description="Length of a stripe (along the road).")
    stripe_m: Size = Field(default=0.5, description="Width of a stripe.")
    gap_m: Size = Field(default=0.5, description="Gap between stripes.")

    @model_validator(mode="after")
    def _fits(self) -> Self:
        if self.span_m < self.stripe_m:
            raise_problems([_problem("span_m", "must hold at least one stripe (>= stripe_m)")])
        if self.span_m / (self.stripe_m + self.gap_m) > 500:
            raise_problems([_problem("span_m", "gives more than 500 stripes")])
        return self


class BaysStroke(SpecModel):
    """A row of parking bays: the dividing lines, and optionally the line at their back.

    The row runs from ``start_m`` towards ``rotation_deg``; the bays extend to the left of
    that direction (counter-clockwise), so a row along east opens to the north, and
    ``rotation_deg: 180`` from the east end opens to the south.
    """

    type: Literal["bays"] = Field(description="Selects a row of parking bays.")
    start_m: Point2 = Field(description="Corner where the row starts.")
    count: Annotated[int, Strict(), Field(ge=1, le=MAX_BAYS)] = Field(
        description="Number of bays (count + 1 lines)."
    )
    bay_width_m: Size = Field(default=2.4, description="Along the row.")
    depth_m: Size = Field(default=4.8, description="Length of a bay.")
    rotation_deg: Angle = Field(default=0.0, description="Direction of the row, from east.")
    width_m: Size = Field(default=0.1, description=_WIDTH_HELP)
    back_line: bool = Field(default=False, description="Also paint the line along the far side.")


Stroke = Annotated[
    SegmentStroke
    | PolylineStroke
    | ArcStroke
    | RectangleStroke
    | ArrowStroke
    | CrossingStroke
    | BaysStroke,
    Field(discriminator="type"),
]


# --------------------------------------------------------------------------- layers


class _LayerCommon(SpecModel):
    name: Id | None = Field(
        default=None,
        description="A name, unique in the surface. It fixes the layer's random seed, so a "
        "named layer keeps its pattern when others are added. Random patches, spots and cracks "
        "are placed anew when their density or size changes.",
    )
    seed: Seed | None = Field(
        default=None,
        description="Set the random pattern directly instead of deriving it from the scene "
        "seed, the surface and the layer's name (or content).",
    )
    masks: Annotated[tuple[Mask, ...], Field(max_length=8)] = Field(
        default=(), description="Where the layer may be: the product of these masks."
    )
    semantic_class: Id | None = Field(
        default=None,
        description="Label class where this layer is what shows, for example 'road_marking', "
        "instead of the class of the ground or object. By default the layer changes no class.",
    )


class Cluster(SpecModel):
    """Gathers a layer into some places: the local density varies slowly; its mean is unchanged."""

    scale_m: NoiseScale = Field(
        description="Size of the gathered and the empty places, metres; make it several times "
        "the size of what is gathered."
    )
    contrast: Fraction = Field(
        default=0.7,
        description="0 even; 1 almost nothing in places and 4 times the mean in others.",
    )


_CLUSTER_HELP = "Gather into some places instead of spreading evenly."
_EDGE_HELP = "Above 0: the edge thins out through finer and finer grain over this width in metres."


_Darker = Annotated[float, Strict(), AllowInfNan(False), Field(gt=0, lt=1)]
_DARKER_HELP = (
    "The material's reflectance times this, at every wavelength: the same material, darker "
    "(a seam or a patch on its own roof)."
)


class NoiseLayer(_LayerCommon, _Painted):
    """Irregular blotches: dirt, moss, dry or thin grass, bare soil, litter."""

    type: Literal["noise"] = Field(description="Selects noise blotches.")
    coverage: Fraction = Field(
        description="Mean fraction of the ground covered (within the masks, where they are 1)."
    )
    scales_m: Scales = Field(
        default=(6.0, 2.0, 0.6, 0.2), description="Sizes of the blotches, large to small."
    )
    softness: Fraction = Field(default=0.2, description="0 hard edges, 1 a gradual haze.")
    warp: WarpSpec | None = Field(default=None, description="Make the shapes ragged.")
    cluster: Annotated[Cluster | None, Added(1, neutral=None)] = Field(
        default=None,
        description=f"{_CLUSTER_HELP} The contrast is limited to (1/coverage - 1)/3.",
    )
    strength: Annotated[Fraction, Added(1, neutral=1.0)] = Field(
        default=1.0,
        description="Cover where the blotches are: below 1 the ground shows through, and the "
        "mean fraction covered is coverage times strength.",
    )
    spread: Annotated[
        Annotated[float, Strict(), AllowInfNan(False), Field(ge=0, le=10)], Added(1, neutral=0.0)
    ] = Field(
        default=0.0,
        description="Above 0: continuous cover instead of blotches. The local cover rises "
        "smoothly from none to full over this range of the underlying noise value (which runs "
        "from 0 to 1): 1 gives all degrees of cover, 3 mostly partial cover near the mean. "
        "softness is then not used.",
    )
    modulation: Annotated[Cluster | None, Added(1, neutral=None)] = Field(
        default=None,
        description="A broad even rise and fall of the cover about its mean (use a scale_m of "
        "5 to 20 m over fine scales_m), so that no two places look alike. contrast 1 goes from "
        "none to twice the mean (limited to 1/coverage - 1).",
    )
    grain_m: Annotated[Distance, Added(1, neutral=0.0)] = Field(
        default=0.0,
        description="Above 0: the soft edge (see softness) breaks into grains of this size, "
        "metres.",
    )
    stretch: Annotated[
        Annotated[float, Strict(), AllowInfNan(False), Field(ge=1, le=20)],
        Added(NEW_FIELD, neutral=1.0),
    ] = Field(
        default=1.0,
        description="Blotches are this many times longer along direction_deg than across it "
        "(streaks, swathes, stems).",
    )
    direction_deg: Annotated[Angle, Added(NEW_FIELD, neutral=0.0)] = Field(
        default=0.0, description="Direction of the long side of the blotches, from east."
    )
    offset_m: Annotated[Point2, Added(NEW_FIELD, neutral=(0.0, 0.0))] = Field(
        default=(0.0, 0.0),
        description="The pattern is moved this far east and north, masks stay. Two layers with "
        "the same seed, one moved, give a lit and a shaded side.",
    )
    factor: Annotated[_Darker | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None, description=_DARKER_HELP
    )


class BlendLayer(_LayerCommon):
    """Several materials of one kind alternating slowly (age, mix, wear)."""

    type: Literal["blend"] = Field(description="Selects a blend.")
    blend: Parts = Field(description=_SHARE_HELP)
    coverage: Fraction = Field(default=1.0, description="Fraction of what lies below replaced.")
    scales_m: Scales = Field(default=(12.0, 4.0, 1.2), description=_BLEND_SCALES_HELP)
    sharpness: Annotated[float, Strict(), AllowInfNan(False), Field(ge=0, le=50)] = Field(
        default=2.0, description=_SHARPNESS_HELP
    )

    @model_validator(mode="after")
    def _shares(self) -> Self:
        raise_problems(_share_problems(self.blend))
        return self


class Seam(_Painted):
    """The sealed joint around a patch."""

    width_m: Size = Field(default=0.04, description="Width of the seam, metres.")


class PatchesLayer(_LayerCommon, _Painted):
    """Repairs, resurfaced areas, replaced slabs, placed at random."""

    type: Literal["patches"] = Field(description="Selects patches.")
    coverage: Annotated[float, Strict(), AllowInfNan(False), Field(ge=0, lt=1)] | None = Field(
        default=None, description="Mean fraction of the ground covered. Or density_per_m2."
    )
    density_per_m2: Annotated[float, Strict(), AllowInfNan(False), Field(ge=0, le=100)] | None = (
        Field(default=None, description="Patches per square metre. Or coverage.")
    )
    size_m: Range = Field(default=(0.5, 3.0), description="Range of the long side, metres.")
    shape: Literal["rectangle", "irregular"] = Field(
        default="rectangle", description="Cut repairs are rectangles; wear and spills are not."
    )
    aspect_min: Annotated[float, Strict(), AllowInfNan(False), Field(gt=0, le=1)] = Field(
        default=0.3, description="Least ratio of the short side to the long one."
    )
    rotation_deg: Angle = Field(default=0.0, description="Direction of the long side, from east.")
    rotation_jitter_deg: Annotated[float, Strict(), AllowInfNan(False), Field(ge=0, le=180)] = (
        Field(default=2.0, description="Spread of the direction.")
    )
    ragged_m: Distance = Field(default=0.03, description="How far edges wander, metres.")
    seam: Seam | None = Field(default=None, description="A sealed seam round each patch.")
    cluster: Annotated[Cluster | None, Added(1, neutral=None)] = Field(
        default=None, description=_CLUSTER_HELP
    )
    strength: Annotated[FractionRange, Added(1, neutral=(1.0, 1.0))] = Field(
        default=(1.0, 1.0),
        description="Range of each patch's own strength: below 1 it is a faint patch that the "
        "ground shows through.",
    )
    edge_m: Annotated[Distance, Added(1, neutral=0.0)] = Field(
        default=0.0, description=f"{_EDGE_HELP} At most the smallest size."
    )

    @model_validator(mode="after")
    def _check_patches(self) -> Self:
        problems = _one_of(self, "coverage", "density_per_m2", "how much")
        problems += _ordered("size_m", self.size_m) + _ordered("strength", self.strength)
        if self.strength[1] <= 0:
            problems.append(_problem("strength", "must be above 0"))
        if self.edge_m > self.size_m[0]:
            problems.append(
                _problem("edge_m", f"must be at most the smallest size, {self.size_m[0]!r} m")
            )
        raise_problems(problems)
        return self


class CracksLayer(_LayerCommon, _Painted):
    """Cracks and sealed joints: lines (``linear``) or fatigue polygons (``block``)."""

    type: Literal["cracks"] = Field(description="Selects cracks.")
    pattern: Literal["linear", "block"] = Field(
        default="linear", description="'linear': wandering lines. 'block': small polygons."
    )
    spacing_m: Annotated[float, Strict(), AllowInfNan(False), Field(ge=0.05, le=1000)] = Field(
        description="Linear: typical distance between cracks (at least 0.5). Block: size of "
        "the polygons."
    )
    width_m: Size = Field(default=0.01, description="Typical crack width, metres.")
    area_fraction: Fraction | None = Field(
        default=None, description="Block only: the fraction of the ground that is cracked."
    )
    broken: Annotated[float, Strict(), AllowInfNan(False), Field(ge=0, lt=1)] = Field(
        default=0.25, description="Linear only: fraction of the length that is missing."
    )
    rotation_deg: Angle = Field(
        default=0.0, description="Linear only: main direction, from east; also across it."
    )
    rotation_jitter_deg: Annotated[float, Strict(), AllowInfNan(False), Field(ge=0, le=180)] = (
        Field(default=12.0, description="Linear only: spread of the direction.")
    )
    random_fraction: Fraction = Field(
        default=0.2, description="Linear only: share of cracks in any direction."
    )
    branching: Fraction = Field(default=0.5, description="Linear only: chance of a side branch.")
    jagged_m: Distance = Field(default=0.035, description="Linear only: small wandering.")
    cluster: Annotated[Cluster | None, Added(1, neutral=None)] = Field(
        default=None, description=f"Linear only. {_CLUSTER_HELP}"
    )

    @model_validator(mode="after")
    def _check_cracks(self) -> Self:
        problems = []
        if self.pattern == "linear":
            if self.spacing_m < 0.5:
                problems.append(_problem("spacing_m", "must be at least 0.5 m for linear cracks"))
            elif self.width_m >= self.spacing_m / 4:
                problems.append(_problem("width_m", "must be below spacing_m / 4"))
            if self.area_fraction is not None:
                problems.append(
                    _problem(
                        "area_fraction",
                        "applies to pattern 'block' only",
                        IssueCode.CONFLICTING_FIELDS,
                    )
                )
        else:
            if self.cluster is not None:
                problems.append(
                    _problem(
                        "cluster",
                        "applies to pattern 'linear' only (block cracks come in areas already)",
                        IssueCode.CONFLICTING_FIELDS,
                    )
                )
            if self.area_fraction is None:
                problems.append(
                    _problem("area_fraction", "is required for pattern 'block'", IssueCode.REQUIRED)
                )
            if self.width_m >= self.spacing_m:
                problems.append(_problem("width_m", "must be below spacing_m"))
        raise_problems(problems)
        return self


class MarkingsLayer(_LayerCommon, _Painted):
    """Painted lines and symbols."""

    type: Literal["markings"] = Field(description="Selects markings.")
    strokes: Annotated[tuple[Stroke, ...], Field(min_length=1, max_length=MAX_STROKES)] = Field(
        description="What is painted."
    )
    wear: Fraction | None = Field(
        default=None, description="0 new, 1 nearly gone. Or paint_left. Default 0."
    )
    paint_left: Annotated[float, Strict(), AllowInfNan(False), Field(ge=0.17, le=1)] | None = Field(
        default=None,
        description="Instead of wear: the mean fraction of the painted area still covered.",
    )
    factor: Annotated[_Darker | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None, description=_DARKER_HELP
    )

    @model_validator(mode="after")
    def _check_wear(self) -> Self:
        if self.wear is not None and self.paint_left is not None:
            raise_problems(
                [
                    _problem(
                        "paint_left",
                        "give 'wear' or 'paint_left', not both",
                        IssueCode.CONFLICTING_FIELDS,
                    )
                ]
            )
        return self


class PathsLayer(_LayerCommon, _Painted):
    """Worn tracks, tyre wear, desire lines."""

    type: Literal["paths"] = Field(description="Selects paths.")
    polylines_m: Lines = Field(description="Middle lines, each a list of [east, north] points.")
    width_m: Size = Field(default=0.8, description="Width of a track.")
    softness_m: Distance = Field(default=0.3, description="Width of the soft edge.")
    strength: Fraction = Field(default=0.9, description="Coverage in the middle of a track.")
    gauge_m: Distance = Field(
        default=0.0, description="Above 0: two tracks this far apart, as wheels leave."
    )
    ragged_m: Distance = Field(default=0.15, description="Irregularity of the edges.")
    patchiness: Fraction = Field(
        default=0.3, description="0 even wear; 1 the track disappears in places."
    )
    fade_m: Annotated[Distance, Added(1, neutral=0.0)] = Field(
        default=0.0, description="The track fades away over this length at both ends."
    )
    vary: Annotated[Fraction, Added(1, neutral=0.0)] = Field(
        default=0.0, description="How much width and strength vary along the track."
    )
    wander_m: Annotated[Distance, Added(1, neutral=0.0)] = Field(
        default=0.0, description="Sideways wander of a few metres' wavelength: a curved track."
    )


class SpotsLayer(_LayerCommon, _Painted):
    """Oil and rust stains, drips, litter, weeds."""

    type: Literal["spots"] = Field(description="Selects spots.")
    cluster: Annotated[Cluster | None, Added(1, neutral=None)] = Field(
        default=None, description=f"{_CLUSTER_HELP} Only with density_per_m2."
    )
    edge_m: Annotated[Distance, Added(1, neutral=0.0)] = Field(default=0.0, description=_EDGE_HELP)
    centers_m: Annotated[tuple[Point2, ...], Field(min_length=1, max_length=MAX_CENTERS)] | None = (
        Field(default=None, description="Where spots may be. Or density_per_m2.")
    )
    density_per_m2: Annotated[float, Strict(), AllowInfNan(False), Field(ge=0, le=100)] | None = (
        Field(default=None, description="Random spots per square metre. Or centers_m.")
    )
    diameter_m: Range = Field(default=(0.15, 0.8), description="Range of diameters.")
    strength: FractionRange = Field(
        default=(0.4, 0.95), description="Range of peak coverage, above 0."
    )
    share: Fraction = Field(
        default=1.0, description="Chance that each place has its spot (share of bays stained)."
    )
    softness: Fraction = Field(default=0.5, description="0 sharp edge, 1 very soft.")
    irregularity: Annotated[float, Strict(), AllowInfNan(False), Field(ge=0, le=1.5)] = Field(
        default=1.0, description="0 round discs."
    )
    core: Fraction = Field(default=0.3, description="How much darker the middle is than the rim.")
    factor: Annotated[_Darker | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None, description=_DARKER_HELP
    )
    droplets: Annotated[StrictInt, Field(ge=0, le=40)] = Field(
        default=0, description="Small satellite drops per spot."
    )
    scatter_m: Distance = Field(default=0.0, description="Random shift of listed places.")

    @model_validator(mode="after")
    def _check_spots(self) -> Self:
        problems = _one_of(self, "centers_m", "density_per_m2", "where")
        problems += _ordered("diameter_m", self.diameter_m)
        problems += _ordered("strength", self.strength)
        if self.cluster is not None and self.centers_m is not None:
            problems.append(
                _problem(
                    "cluster",
                    "only random spots (density_per_m2) can be gathered, not centers_m",
                    IssueCode.CONFLICTING_FIELDS,
                )
            )
        if self.strength[0] <= 0:
            problems.append(_problem("strength", "must be above 0"))
        raise_problems(problems)
        return self


class RampLayer(_LayerCommon, _Ramp):
    """Materials in an order, as grass runs from lush through thin and dry to bare soil."""

    type: Literal["ramp"] = Field(description="Selects a ramp.")
    coverage: Fraction = Field(default=1.0, description="Fraction of what lies below replaced.")


Layer = Annotated[
    NoiseLayer
    | BlendLayer
    | RampLayer
    | PatchesLayer
    | CracksLayer
    | MarkingsLayer
    | PathsLayer
    | SpotsLayer,
    Field(discriminator="type"),
]


def _base_tag(value: object) -> str:
    """A base of type 'ramp' (or with stops) is a ramp; anything else is one material or a
    blend."""
    if isinstance(value, RampBase):
        return "ramp"
    if isinstance(value, Mapping) and (value.get("type") == "ramp" or "stops" in value):
        return "ramp"
    return "paint"


AnyBase = Annotated[
    Annotated[Base, Tag("paint")] | Annotated[RampBase, Tag("ramp")], Discriminator(_base_tag)
]


class LayeredMaterial(SpecModel):
    """A surface made of a base and layers that cover it, bottom first (ADR-0002).

    Each layer covers a fraction ``c`` of every point, hiding that fraction of what is below:
    ``w_top = c_n``, ``w_k = c_k prod_{j>k} (1 - c_j)``, and the rest is the base. The
    weights are area fractions and add to 1.
    """

    type: Literal["layered"] = Field(description="Selects a layered surface.")
    base: AnyBase = Field(
        description="What lies under all layers: one material, a blend or a ramp."
    )
    layers: Annotated[tuple[Layer, ...], Field(max_length=MAX_LAYERS)] = Field(
        default=(), description="Layers from the bottom up."
    )
    area: Region | None = Field(
        default=None,
        description="Where the surface is meant to be, for checking markings and cost. The "
        "ground itself is unbounded.",
    )

    @model_validator(mode="after")
    def _unique_names(self) -> Self:
        raise_problems(
            duplicate_problems(
                (
                    (("layers", i, "name"), layer.name)
                    for i, layer in enumerate(self.layers)
                    if layer.name is not None
                ),
                what="layer name",
                code=IssueCode.DUPLICATE_ID,
            )
        )
        raise_problems(_of_layer_problems(self.layers))
        return self

    def layer_masks(self, layer: str) -> tuple["Mask", ...]:
        """The masks of the layer named ``layer``, for an ``of_layer`` mask."""
        return next(found.masks for found in self.layers if found.name == layer)


def terrain_uses(surface: LayeredMaterial) -> list[tuple[str | int, ...]]:
    """The paths, in the surface, of everything that needs the scene's terrain: each ``follow``
    and ``terrain`` mask."""
    found: list[tuple[str | int, ...]] = []
    if isinstance(surface.base, RampBase) and surface.base.follow is not None:
        found.append(("base", "follow"))
    for i, layer in enumerate(surface.layers):
        if isinstance(layer, RampLayer) and layer.follow is not None:
            found.append(("layers", i, "follow"))
        found += [
            ("layers", i, "masks", j)
            for j, mask in enumerate(layer.masks)
            if isinstance(mask, TerrainMask)
        ]
    return found


def _of_layer_problems(layers: tuple["Layer", ...]) -> list[Problem]:
    problems: list[Problem] = []
    earlier: dict[str, tuple[Mask, ...]] = {}
    for i, layer in enumerate(layers):
        for j, mask in enumerate(layer.masks):
            if not isinstance(mask, OfLayerMask):
                continue
            usable = [
                name
                for name, masks in earlier.items()
                if masks and not any(isinstance(m, OfLayerMask) for m in masks)
            ]
            if mask.layer in usable:
                continue
            hint = f"name one of {sorted(usable)}" if usable else "there is none to name here"
            problems.append(
                Problem(
                    ("layers", i, "masks", j, "layer"),
                    IssueCode.UNKNOWN_REFERENCE,
                    f"'{mask.layer}' is not an earlier layer with masks of its own: {hint}",
                )
            )
        if layer.name is not None:
            earlier[layer.name] = layer.masks
    return problems


# --------------------------------------------------------------------------- per object


class WeightedMaterial(SpecModel):
    """One of the materials a scattered object may have."""

    material: Id = Field(description="Id of a material.")
    weight: Annotated[float, Strict(), AllowInfNan(False), Field(gt=0, le=1e6)] = Field(
        default=1.0, description="Relative frequency."
    )


class Dirt(_Painted):
    """Dirt on an object: this fraction of its surface, evenly mixed."""

    amount: Fraction = Field(description="Fraction of the surface that is dirt.")


class DirtRange(_Painted):
    """Dirt on scattered objects, a different amount on each."""

    amount: FractionRange = Field(description="Range [minimum, maximum] of the dirt fraction.")

    @model_validator(mode="after")
    def _range(self) -> Self:
        raise_problems(_ordered("amount", self.amount))
        return self
