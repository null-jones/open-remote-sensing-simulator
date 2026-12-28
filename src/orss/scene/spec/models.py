"""Scene spec v0: what is on the ground, what it is made of, and where the sun is.

Frame: a local east-north-up (ENU) Cartesian frame in metres, x east, y north,
z up, with its origin on the ground plane (z = 0). When ``origin`` is given, the
frame's origin is that geodetic point. Azimuths are degrees clockwise from north
(north 0, east 90). Zenith angles are geometric (unrefracted) degrees from the
local vertical.

Primitives are centred on their object's local origin; a cylinder's axis and a
plane's normal are along local +z. The transform scales, then rotates, then
translates.

Authoring conveniences (all additive to schema version 0): a reflectance may be
written as a plain number, a material may bind to a material *class* instead of one
spectrum, a mesh object may map its named material slots to materials, and a
``scatter`` entry places many copies of a few objects (expanded by
:func:`orss.scene.scatter.expand_scatter`).
"""

import difflib
import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    SerializerFunctionWrapHandler,
    StrictBool,
    Tag,
    field_validator,
    model_serializer,
    model_validator,
)

from orss.scene.spec.common import (
    CLASS_PATTERN,
    MAX_CORNERS,
    MAX_EXTENT_M,
    MAX_HOLES,
    MAX_SCENE_CORNERS,
    MAX_SEED,
    MIN_HEIGHT_M,
    ROW_ID_PATTERN,
    Angle,
    ClassId,
    Coordinate,
    Fraction,
    Length,
    Point2,
    PolygonRegion,
    RectangleRegion,
    Region,
    ScaleFactor,
    Size2,
    Size3,
    WavelengthNm,
)
from orss.scene.spec.surface_checks import surface_errors, surface_warnings
from orss.scene.spec.surfaces import (
    MAX_BLEND,
    MAX_LAYERS,
    MAX_STOPS,
    Dirt,
    DirtRange,
    LayeredMaterial,
    WeightedMaterial,
)
from orss.scene.spec.terrain import (
    ElevationFile,
    GradedArea,
    RigidSeat,
    Seat,
    TerrainGround,
)
from orss.scene.spec.water import WaterBody
from orss.scene.spec.water_checks import water_errors, water_warnings
from orss.specs.base import (
    FiniteFloat,
    Id,
    Metadata,
    Name,
    Problem,
    RelativePath,
    SchemaVersion,
    SpecModel,
    SpectrumId,
    StrictInt,
    UtcTimestamp,
    custom_error,
    duplicate_problems,
    fixed_length,
    name_listing,
    raise_problems,
    shorten_name,
    suffix_extension,
)
from orss.specs.codes import IssueCode, Severity
from orss.specs.hashing import NEW_FIELD, NOT_IN_IMAGE, Added

__all__ = [
    "CLASS_PATTERN",
    "HIGH_ZENITH_DEG",
    "MAX_EXTENT_M",
    "MAX_MATERIALS",
    "MAX_OBJECTS",
    "MAX_SCATTERS",
    "MAX_SCENE_OBJECTS",
    "MAX_SLOTS",
    "MAX_SPECTRUM_POINTS",
    "MESH_EXTENSIONS",
    "Box",
    "ClassSpectrum",
    "Coat",
    "ConstantSpectrum",
    "Cylinder",
    "ElevationFile",
    "ExtrudedPolygon",
    "FlatGround",
    "GeodeticOrigin",
    "Geometry",
    "GradedArea",
    "LambertianBrdf",
    "LibrarySpectrum",
    "Material",
    "Mesh",
    "ObjectGeometry",
    "Plane",
    "PolygonRegion",
    "RandomLayout",
    "RectangleRegion",
    "Region",
    "RowsLayout",
    "Scatter",
    "ScatterChoice",
    "SceneObject",
    "SceneSpec",
    "Seat",
    "SpectrumSource",
    "Sphere",
    "Sun",
    "SunAngles",
    "SunFromTime",
    "TableLayout",
    "TabulatedSpectrum",
    "TerrainGround",
    "Transform",
]

MAX_OBJECTS = 5_000
"""Most objects listed in ``objects`` of one scene document."""
MAX_SCENE_OBJECTS = 250_000
"""Most objects in one scene in all: those listed and the copies of its scatter entries."""
MAX_SCENE_OPENINGS = 200_000
"""Most windows and doors the facades of a scene may ask for: 5 000 houses of 40 each."""
MAX_SCENE_BUILDING_TRIANGLES = 5_000_000
"""Most triangles (by their upper bound) of the objects that have a roof or facade: about
2.8 GB of render memory."""
MAX_MATERIALS = 1_000
MAX_SPECTRUM_POINTS = 10_000
MAX_LIBRARY_IDS = 1_000
MAX_INSTANCE_ID = 2**31 - 1
MESH_EXTENSIONS = (".obj", ".ply", ".gltf", ".glb")
"""Mesh file types a scene may reference."""
MAX_SCATTERS = 100
"""Most scatter entries in one scene."""
MAX_SCATTER_CHOICES = 50
MAX_HEADINGS = 16
MAX_SLOTS = 256
"""Most material slots one object may map."""
MAX_SCATTER_ID_CHARS = 58
"""Longest scatter id: its copies are named ``<id>-NNNN``, which must still be an id."""
MAX_TERRAIN_LATITUDE_DEG = 85.0
"""Farthest from the equator a terrain scene may be (``orss.geo`` local frames)."""
HIGH_ZENITH_DEG = 80.0
"""Above this zenith angle plane-parallel geometry degrades: sec(theta) differs from a
spherical shell by about 2% at 80 degrees and 7.6% at 85 degrees, so a warning is given."""

# --------------------------------------------------------------------------- location and sun


class GeodeticOrigin(SpecModel):
    """WGS 84 position of the scene frame's origin (the point x = y = z = 0)."""

    latitude_deg: FiniteFloat = Field(
        ge=-90, le=90, description="Geodetic latitude in degrees, north positive."
    )
    longitude_deg: FiniteFloat = Field(
        ge=-180, le=180, description="Geodetic longitude in degrees, east positive."
    )
    height_m: FiniteFloat = Field(
        default=0.0,
        ge=-1000,
        le=10000,
        description="Height of the ground plane above the WGS 84 ellipsoid in metres.",
    )


_Text = Annotated[str, Field(max_length=500)]


class ProvenanceEntry(SpecModel):
    """Which source elements one object or ground layer was made from, and what was assumed."""

    elements: tuple[Annotated[str, Field(max_length=30)], ...] = Field(
        default=(), max_length=10_000, description="Element ids of the source, such as 'w123'."
    )
    assumed: tuple[Annotated[str, Field(max_length=40)], ...] = Field(
        default=(), max_length=16, description="Properties the source does not give."
    )


class BuildRecord(SpecModel):
    """What a scene was built from, so that it can be built again. With the same map file, box,
    seed, options, builder and models the scene is the same."""

    map_file: Annotated[str, Field(min_length=1, max_length=200)] = Field(
        description="The map file that is kept beside the scene, relative to the scene."
    )
    map_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] = Field(
        description="SHA-256 of that file."
    )
    bbox_deg: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat] = Field(
        description="South, west, north and east edge of the box, degrees."
    )
    seed: StrictInt = Field(ge=0, le=MAX_SEED, description="Seed of the build.")
    options: dict[
        Annotated[str, Field(max_length=60)],
        StrictBool
        | FiniteFloat
        | Annotated[str, Field(max_length=60)]
        | Annotated[dict[Annotated[str, Field(max_length=60)], FiniteFloat], Field(max_length=60)],
    ] = Field(
        default_factory=dict,
        max_length=40,
        description="The importer's options that are not at their default.",
    )
    builder: Annotated[str, Field(max_length=100)] = Field(
        description="The program and version that built it; another may build another scene."
    )
    models: Annotated[str, Field(max_length=100)] = Field(
        description="Where its 3D models were chosen from."
    )


class SceneProvenance(SpecModel):
    """Where the scene's content comes from. It changes nothing in the image or in the hash
    that caches use; it is credited in the products made from the scene."""

    source: Annotated[str, Field(min_length=1, max_length=200)] = Field(
        description="The data set, such as 'OpenStreetMap'."
    )
    attribution: _Text = Field(description="The credit the source asks for.")
    licence: Annotated[str, Field(max_length=100)] = Field(description="Name of its licence.")
    licence_url: _Text = Field(default="", description="Where the licence is.")
    extract_time: Annotated[str, Field(max_length=40)] | None = Field(
        default=None, description="Time of the data, ISO 8601."
    )
    origin: GeodeticOrigin | None = Field(
        default=None, description="Origin the source's coordinates were projected about."
    )
    objects: dict[Id, ProvenanceEntry] = Field(
        default_factory=dict, description="By object or scatter id."
    )
    layers: dict[Id, ProvenanceEntry] = Field(
        default_factory=dict, description="By the name of a ground layer."
    )
    build: Annotated[BuildRecord | None, NOT_IN_IMAGE] = Field(
        default=None, description="What it was built from, for a scene made from a map file."
    )


class SunAngles(SpecModel):
    """The sun given directly by its angles as seen from the scene origin."""

    type: Literal["angles"] = Field(description="Selects this way of giving the sun.")
    solar_zenith_deg: FiniteFloat = Field(
        ge=0,
        lt=90,
        description="Geometric (unrefracted) angle between the local vertical (+z) and the "
        "direction to the sun, in degrees, below 90. 0 is overhead. Above 80 degrees a warning "
        "is given because plane-parallel atmospheres become inaccurate.",
    )
    solar_azimuth_deg: FiniteFloat = Field(
        ge=0,
        lt=360,
        description="Direction to the sun in degrees clockwise from north in the local "
        "east-north-up frame: 0 north, 90 east, 180 south, 270 west.",
    )
    earth_sun_distance_au: FiniteFloat = Field(
        default=1.0,
        ge=0.97,
        le=1.03,
        description="Earth-sun distance in astronomical units; solar irradiance scales as "
        "1/d^2 (about plus or minus 3.4% over a year). The 'time' sun derives it from the date.",
    )


class SunFromTime(SpecModel):
    """The sun computed from the scene's geodetic ``origin`` and a UTC time.

    Solar zenith, azimuth and Earth-sun distance are computed by a later stage;
    the scene must also have ``origin``.
    """

    type: Literal["time"] = Field(description="Selects this way of giving the sun.")
    time_utc: UtcTimestamp = Field(
        description="Acquisition instant in UTC, ISO 8601, for example '2024-06-21T10:30:00Z'. "
        "Treated as UT1 for solar position (the difference is under a second). Solar zenith "
        "(geometric), azimuth (clockwise from north) and Earth-sun distance are computed from "
        "it and the scene origin."
    )


Sun = Annotated[SunAngles | SunFromTime, Field(discriminator="type")]
"""Either explicit sun angles (``type: angles``) or a UTC time (``type: time``)."""


# --------------------------------------------------------------------------- spectra and materials


class LibrarySpectrum(SpecModel):
    """Spectra taken from a spectral library by id (resolved by a later stage).

    Several ids give a set of spectra for within-class variability; one id is a
    list of one.
    """

    type: Literal["library"] = Field(description="Selects spectral-library spectra.")
    spectrum_ids: tuple[SpectrumId, ...] = Field(
        min_length=1,
        max_length=MAX_LIBRARY_IDS,
        description="Spectral-library ids 'collection:local_id', at least one, each once. "
        "Opaque here; whether they exist is checked when material packs are built.",
    )

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        raise_problems(
            duplicate_problems(
                ((("spectrum_ids", i), s) for i, s in enumerate(self.spectrum_ids)),
                what="spectrum id",
                code=IssueCode.DUPLICATE_VALUE,
            )
        )
        return self


class ConstantSpectrum(SpecModel):
    """The same value at every wavelength (for reflectance, a grey surface)."""

    type: Literal["constant"] = Field(description="Selects a spectrally flat value.")
    value: Fraction = Field(
        description="The value at every wavelength, a fraction from 0 to 1. A Lambertian "
        "reflectance is an albedo, so it lies in [0, 1]."
    )


class TabulatedSpectrum(SpecModel):
    """A spectrum given inline as a table; linearly interpolated, never extrapolated."""

    type: Literal["tabulated"] = Field(description="Selects an inline table.")
    wavelength_nm: tuple[WavelengthNm, ...] = Field(
        min_length=2,
        max_length=MAX_SPECTRUM_POINTS,
        description="Wavelengths in nm, strictly increasing.",
    )
    values: tuple[Fraction, ...] = Field(
        min_length=2,
        max_length=MAX_SPECTRUM_POINTS,
        description="The value at each wavelength, a fraction from 0 to 1 (slightly negative "
        "noisy measurements are rejected in v0); same length as wavelength_nm.",
    )

    @model_validator(mode="after")
    def _check_table(self) -> Self:
        problems: list[Problem] = []
        if len(self.wavelength_nm) != len(self.values):
            problems.append(
                Problem(
                    ("values",),
                    IssueCode.LENGTH_MISMATCH,
                    f"must have one value per wavelength: wavelength_nm has "
                    f"{len(self.wavelength_nm)} entries, values has {len(self.values)}",
                    len(self.values),
                )
            )
        for index in range(1, len(self.wavelength_nm)):
            previous, current = self.wavelength_nm[index - 1], self.wavelength_nm[index]
            if not current > previous:
                problems.append(
                    Problem(
                        ("wavelength_nm", index),
                        IssueCode.NOT_INCREASING,
                        f"wavelengths must be strictly increasing; {current!r} nm at index {index} "
                        f"is not greater than {previous!r} nm at index {index - 1}",
                        current,
                    )
                )
                break
        raise_problems(problems)
        return self


class ClassSpectrum(SpecModel):
    """Spectra drawn from a material class of a material pack, instead of one spectrum."""

    model_config = ConfigDict(serialize_by_alias=True)

    type: Literal["class"] = Field(description="Selects a material class.")
    class_id: ClassId = Field(
        alias="class",
        title="Material class",
        description="A material class such as 'roof.clay_tile', or a pool such as "
        "'paint.automotive.*' (every class below it). Checked against the taxonomy or material "
        "pack when one is supplied.",
    )
    draw: Literal["per_instance", "per_scene"] = Field(
        default="per_instance",
        description="'per_instance': each object instance using this material gets its own "
        "spectrum drawn from the class (the ground is instance 0). 'per_scene': one spectrum for "
        "every use of the material in the scene. Draws are made from the run's seed.",
    )


SpectrumSource = Annotated[
    LibrarySpectrum | ConstantSpectrum | TabulatedSpectrum | ClassSpectrum,
    Field(discriminator="type"),
]
"""Where a spectrum comes from: ``library``, ``constant``, ``tabulated`` or ``class``."""

_REFLECTANCE_HELP = (
    "a number from 0 to 1 (a constant reflectance, for example 0.05) or a mapping with a 'type' "
    "of 'constant', 'tabulated', 'library' or 'class'"
)
_INTERIOR_HELP = (
    "a number from 0 to 1 (a constant reflectance, for example 0.05) or a mapping with a 'type' "
    "of 'constant' or 'tabulated'"
)


def _number_means_constant(value: object) -> object:
    """``reflectance: 0.05`` is ``{type: constant, value: 0.05}``."""
    return _constant_shorthand(value, _REFLECTANCE_HELP)


def _interior_shorthand(value: object) -> object:
    """``interior: 0.05``, as for a reflectance; no library or class spectrum stands here."""
    return _constant_shorthand(value, _INTERIOR_HELP)


def _constant_shorthand(value: object, help_text: str) -> object:
    if isinstance(value, int | float) and not isinstance(value, bool):
        if not 0 <= value <= 1:
            shown = repr(value)[:40]
            raise custom_error(
                IssueCode.OUT_OF_RANGE,
                f"must be {help_text}; reflectance is a fraction, not a percentage "
                f"(5% is 0.05); got {shown}",
            )
        return {"type": "constant", "value": value}
    if not isinstance(value, Mapping | SpecModel):
        raise custom_error(
            IssueCode.WRONG_TYPE,
            f"must be {help_text}; got {type(value).__name__} {str(value)[:60]!r}",
        )
    return value


def _reflectance_schema(schema: dict[str, Any]) -> None:
    """Publish the number shorthand beside the tagged union."""
    union = {k: schema.pop(k) for k in ("oneOf", "discriminator") if k in schema}
    schema["anyOf"] = [{"type": "number", "minimum": 0, "maximum": 1}, union]


class LambertianBrdf(SpecModel):
    """Ideal diffuse reflection: radiance is the same in every direction."""

    type: Literal["lambertian"] = Field(
        default="lambertian",
        description="BRDF model. Only 'lambertian' exists in v0; others will be added.",
    )


class Coat(SpecModel):
    """A clear, glossy coat over a paint, as on a car body. By default ``reflectance`` is the
    whole reflectance of the coated paint: the coat's own reflection is taken out of it, not
    added."""

    normal_reflectance: float = Field(
        default=0.04,
        ge=0.0,
        le=0.2,
        allow_inf_nan=False,
        description="The coat's reflectance at normal incidence, a fraction: 0.04 for a clear "
        "coat of refractive index 1.5.",
    )
    roughness: float = Field(
        default=0.03,
        ge=0.02,
        le=1.0,
        allow_inf_nan=False,
        description="GGX roughness alpha of the coat, from 0.02 (nearly a mirror) to 1.",
    )
    in_spectrum: bool = Field(
        default=True,
        description="Whether the material's reflectance includes the coat's own reflection, as "
        "a sphere reading with the specular part does. False: it was excluded, and is added.",
    )


class Material(SpecModel):
    """A surface material: a reflectance spectrum and an angular (BRDF) model."""

    reflectance: Annotated[SpectrumSource, BeforeValidator(_number_means_constant)] = Field(
        description="Directional-hemispherical reflectance (albedo) spectrum, fractions 0 to 1. "
        "A plain number means a constant: 0.05.",
        json_schema_extra=_reflectance_schema,
    )
    brdf: LambertianBrdf = Field(
        default=LambertianBrdf(), title="BRDF", description="Angular reflectance model; Lambertian."
    )
    coat: Annotated[Coat | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        description="A clear coat that shines, over the reflectance: {} for a car's. Without it "
        "the surface is matt.",
    )

    @model_serializer(mode="wrap")
    def _without_no_coat(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        out: dict[str, Any] = handler(self)
        if out.get("coat") is None:  # documents without one keep their bytes
            out.pop("coat", None)
        return out


Roughness = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]


def _roughness(value: float) -> float:
    if 0.0 < value < 0.01:
        raise custom_error(
            IssueCode.OUT_OF_RANGE,
            "must be 0 (perfectly smooth) or from 0.01 to 1: between the two the reflection "
            f"and the sun's disc are of like width, "
            f"which the renderer cannot sample; got {value:g}",
        )
    return value


_ROUGHNESS_HELP = (
    "GGX roughness alpha of the surface: 0 (perfectly smooth) or from 0.01 (nearly smooth) to "
    "1 (matt)."
)


class GlassMaterial(SpecModel):
    """A pane of soda-lime glass over a dark interior: Fresnel reflection, absorption in the
    glass, and what comes back from behind it. Rays do not pass through."""

    type: Literal["glass"] = Field(description="Selects glass.")
    glass: Literal["clear", "low_iron", "green", "grey"] = Field(
        default="clear", description="Which glass (measured by Rubin, 1985)."
    )
    thickness_mm: float = Field(
        default=4.0, gt=0.0, le=100.0, allow_inf_nan=False, description="Thickness of the pane."
    )
    interior: Annotated[
        ConstantSpectrum | TabulatedSpectrum,
        Field(discriminator="type"),
        BeforeValidator(_interior_shorthand),
    ] = Field(
        default=ConstantSpectrum(type="constant", value=0.05),
        description="Diffuse reflectance behind the pane: a number (0.05) or a table.",
    )
    roughness: Roughness = Field(default=0.01, description=_ROUGHNESS_HELP)

    _checked = field_validator("roughness")(_roughness)


class MetalMaterial(SpecModel):
    """A clean bare metal: Fresnel reflection from its optical constants. Not for painted,
    weathered or rusted metal, which are spectra."""

    type: Literal["metal"] = Field(description="Selects bare metal.")
    metal: Literal["aluminium", "stainless_steel", "chromium", "iron"] = Field(
        description="Which metal. Iron stands in for bare steel."
    )
    roughness: Roughness = Field(default=0.2, description=_ROUGHNESS_HELP)

    _checked = field_validator("roughness")(_roughness)


def _material_tag(value: object) -> str:
    """Which kind of material a document entry is: a mapping with 'base' or 'layers', or of
    type 'layered', is a layered surface."""
    if isinstance(value, LayeredMaterial):
        return "layered"
    if isinstance(value, GlassMaterial | MetalMaterial):
        return value.type
    if isinstance(value, Mapping) and value.get("type") in ("glass", "metal"):
        return str(value["type"])
    if isinstance(value, Mapping) and (
        "base" in value or "layers" in value or value.get("type") == "layered"
    ):
        return "layered"
    if isinstance(value, Mapping) and "type" in value and "reflectance" not in value:
        return "unknown"  # a misspelt type: no tag of the union, so the message names them
    return "spectrum"


AnyMaterial = Annotated[
    Annotated[Material, Tag("spectrum")]
    | Annotated[LayeredMaterial, Tag("layered")]
    | Annotated[GlassMaterial, Tag("glass")]
    | Annotated[MetalMaterial, Tag("metal")],
    Discriminator(
        _material_tag,
        custom_error_type="invalid_material_type",
        custom_error_message="unknown material type; the types are 'glass', 'metal' and "
        "'layered', and a material given by its 'reflectance' has no 'type'",
    ),
]
"""A material of the table: one spectrum (:class:`Material`), a layered surface, glass or
bare metal."""


# --------------------------------------------------------------------------- geometry

Translation = Annotated[
    tuple[Coordinate, Coordinate, Coordinate], BeforeValidator(fixed_length(3, "[x, y, z]"))
]
Rotation = Annotated[tuple[Angle, Angle, Angle], BeforeValidator(fixed_length(3, "[x, y, z]"))]
Scale3 = Annotated[
    tuple[ScaleFactor, ScaleFactor, ScaleFactor], BeforeValidator(fixed_length(3, "[x, y, z]"))
]


class Box(SpecModel):
    """A rectangular box centred on the object origin, edges along the local axes."""

    type: Literal["box"] = Field(description="Selects a box.")
    size_m: Size3 = Field(description="Edge lengths [x, y, z] in metres, each > 0.")


class Plane(SpecModel):
    """A rectangle in the local xy plane, centred on the object origin, facing +z."""

    type: Literal["plane"] = Field(description="Selects a flat rectangle.")
    size_m: Size2 = Field(description="Side lengths [x, y] in metres, each > 0.")


class Sphere(SpecModel):
    """A sphere centred on the object origin."""

    type: Literal["sphere"] = Field(description="Selects a sphere.")
    radius_m: Length = Field(description="Radius in metres, > 0.")


class Cylinder(SpecModel):
    """A closed cylinder centred on the object origin with its axis along local +z."""

    type: Literal["cylinder"] = Field(description="Selects a cylinder.")
    radius_m: Length = Field(description="Radius in metres, > 0.")
    height_m: Length = Field(description="Length along the axis in metres, > 0.")


class Mesh(SpecModel):
    """A triangle mesh read from a file next to the scene document (coordinates in metres)."""

    type: Literal["mesh"] = Field(description="Selects a mesh file.")
    path: RelativePath = Field(
        description="Relative POSIX path to an .obj, .ply, .gltf or .glb file, resolved against "
        "the scene document's directory. Not read during validation."
    )

    @field_validator("path")
    @classmethod
    def _check_extension(cls, value: str) -> str:
        if suffix_extension(value) not in MESH_EXTENSIONS:
            raise custom_error(
                IssueCode.UNSUPPORTED_FILE_TYPE,
                f"must end in one of {', '.join(MESH_EXTENSIONS)}; got {value[:120]!r}",
            )
        return value


Geometry = Annotated[Box | Plane | Sphere | Cylinder | Mesh, Field(discriminator="type")]
"""A shape that can be placed anywhere: ``box``, ``plane``, ``sphere``, ``cylinder`` or
``mesh``."""


Ring = Annotated[tuple[Point2, ...], Field(min_length=3, max_length=MAX_CORNERS + 1)]
"""Corners [x, y] of one ring in metres, in either winding order."""
POLYGON_SLOTS = ("walls", "roof")
"""Material slots of an extruded polygon."""


class Chimney(SpecModel):
    """A chimney: an upright block on a roof."""

    type: Literal["chimney"] = Field(description="Selects a chimney.")
    at_m: Point2 = Field(description="Its centre [x, y] in the object's frame, metres.")
    size_m: Size2 = Field(
        default=(0.6, 0.45), description="Plan size [along the ridge, across it], metres."
    )
    height_m: float = Field(
        default=0.7,
        gt=0,
        le=20,
        allow_inf_nan=False,
        description="Height above the highest point of the roof under it, metres.",
    )


class RoofWindow(SpecModel):
    """A pane of the ``windows`` material standing 4 cm proud of one slope."""

    type: Literal["roof_window"] = Field(description="Selects a roof window.")
    at_m: Point2 = Field(description="Its centre [x, y] in the object's frame, metres.")
    size_m: Size2 = Field(
        default=(0.8, 0.9), description="Plan size [along the ridge, across it], metres."
    )


RoofPart = Annotated[Chimney | RoofWindow, Field(discriminator="type")]


class Roof(SpecModel):
    """The roof of an extruded polygon, over the smallest rectangle along ``ridge_deg`` that
    holds its outline. ``top_m`` of the polygon is the eaves, the ridge ``rise_m`` above."""

    form: Literal["flat", "gabled", "hipped"] = Field(description="The shape of the roof.")
    ridge_deg: Angle = Field(
        default=0.0, description="Direction of the ridge, degrees counter-clockwise from east."
    )
    rise_m: float = Field(
        default=0.0,
        ge=0,
        le=50,
        allow_inf_nan=False,
        description="Height of the ridge above the eaves, metres: above 0 for gabled and "
        "hipped, left out for flat.",
    )
    eave_m: float = Field(
        default=0.0,
        ge=0,
        le=3,
        allow_inf_nan=False,
        description="Overhang of the roof past the walls at the eaves (and hipped ends), "
        "metres. Walls named in facade.blank get none.",
    )
    verge_m: float = Field(
        default=0.0,
        ge=0,
        le=3,
        allow_inf_nan=False,
        description="Overhang past the walls at gable ends, metres.",
    )
    parts: tuple[RoofPart, ...] = Field(
        default=(), max_length=32, description="Chimneys and roof windows, each at its place."
    )


class Facade(SpecModel):
    """Windows and doors, flush in the walls. Edges are numbered as in ``outer_m``."""

    storeys: int = Field(
        default=1, ge=1, le=100, description="Rows of windows, equal shares of the wall's height."
    )
    window_m: Size2 | None = Field(
        default=None, description="Size [width, height] of a window, metres; left out, none."
    )
    sill_m: float = Field(
        default=0.9,
        ge=0.05,
        le=10,
        allow_inf_nan=False,
        description="Height of a window's sill above its storey's floor, metres.",
    )
    spacing_m: float = Field(
        default=2.8,
        ge=0.5,
        le=50,
        allow_inf_nan=False,
        description="A wall gets one window a storey for every whole spacing_m of its length "
        "less 0.8 m.",
    )
    doors: tuple[tuple[int, float], ...] = Field(
        default=(),
        max_length=16,
        description="Each door as [edge of outer_m, distance of its centre along that edge "
        "from its start, metres].",
    )
    door_m: Size2 = Field(default=(1.0, 2.1), description="Size [width, height] of the doors.")
    blank: tuple[int, ...] = Field(
        default=(),
        max_length=MAX_CORNERS,
        description="Edges of outer_m without openings or overhang, such as party walls.",
    )
    glass: bool = Field(
        default=False,
        description="Render the panes (the 'windows' slot, roof windows too) as clear glass "
        "that mirrors sun and sky, not with the slot's material: it needs more samples (rare "
        "bright specks at the default 64) and traces the whole run in Python, which is slower.",
    )


class ExtrudedPolygon(SpecModel):
    """A solid with vertical walls over an outline, such as a building: a flat top, or a
    ``roof`` and a ``facade``."""

    type: Literal["extruded_polygon"] = Field(description="Selects an extruded polygon.")
    outer_m: Ring = Field(
        description="Corners [x, y] of the outline in the object's own frame, metres, in order "
        "round the boundary (either way; repeating the first at the end is allowed). Edges may "
        f"not cross or touch. Outline and holes together have at most {MAX_CORNERS} corners.",
    )
    holes_m: tuple[Ring, ...] = Field(
        default=(),
        max_length=MAX_HOLES,
        description="Rings inside the outline that are left open, such as courtyards. They may "
        "not touch the outline or each other.",
    )
    base_m: Coordinate = Field(
        default=0.0, description="Height of the underside above the object's origin, metres."
    )
    top_m: Coordinate = Field(
        description=f"Height of the flat roof, or of the eaves of 'roof', above the object's "
        f"origin, metres; at least {MIN_HEIGHT_M} above base_m."
    )
    roof: Annotated[Roof | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None, description="The roof; left out, a flat top."
    )
    facade: Annotated[Facade | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None, description="Windows and doors; left out, plain walls."
    )

    @model_validator(mode="after")
    def _solid(self) -> Self:
        # numpy is imported only when a document has a polygon: other checks stay light
        from orss.scene.polygon import PolygonError, make_polygon

        problems: list[Problem] = []
        if not self.top_m - self.base_m >= MIN_HEIGHT_M - 1e-9:
            problems.append(
                Problem(
                    ("top_m",),
                    IssueCode.INVALID_RANGE,
                    f"must be at least {MIN_HEIGHT_M} m above base_m ({self.base_m!r}); got "
                    f"{self.top_m!r}",
                    self.top_m,
                )
            )
        try:
            make_polygon(self.outer_m, self.holes_m)
        except PolygonError as error:
            where: tuple[str | int, ...] = (
                ("outer_m",) if error.ring == 0 else ("holes_m", error.ring - 1)
            )
            if error.point is not None:
                where = (*where, error.point)
            problems.append(Problem(where, IssueCode.INVALID_VALUE, str(error)))
        if not problems and (self.roof is not None or self.facade is not None):
            from orss.scene.building import building_problems

            problems += [
                Problem(where, IssueCode.INVALID_VALUE, message)
                for where, message in building_problems(self)
            ]
        raise_problems(problems)
        return self

    @property
    def slot_names(self) -> tuple[str, ...]:
        """The material slots of the solid: ``walls`` and ``roof``, and those its roof and
        facade add."""
        if self.roof is None and self.facade is None:
            return POLYGON_SLOTS
        from orss.scene.building import slot_names

        return slot_names(self)

    @property
    def extent_m(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """``(lowest, highest)`` corner of the box along the axes that just holds the solid,
        metres in the object's frame: overhangs, ridge and chimneys included."""
        if self.roof is None:
            xs, ys = [p[0] for p in self.outer_m], [p[1] for p in self.outer_m]
            return (min(xs), min(ys), self.base_m), (max(xs), max(ys), self.top_m)
        from orss.scene.building import extent_of

        return extent_of(self)

    @property
    def highest_m(self) -> float:
        """The top of the solid above the object's origin, metres."""
        if self.roof is None:
            return self.top_m
        from orss.scene.building import highest_m

        return highest_m(self)


ObjectGeometry = Annotated[
    Box | Plane | Sphere | Cylinder | Mesh | ExtrudedPolygon, Field(discriminator="type")
]
"""The shape of one object: those of :data:`Geometry` or an ``extruded_polygon``."""


class Transform(SpecModel):
    """Places an object: scale, then rotate, then translate."""

    translation_m: Translation = Field(
        default=(0.0, 0.0, 0.0),
        description="Position [east, north, up] of the object origin in metres.",
    )
    rotation_deg: Rotation = Field(
        default=(0.0, 0.0, 0.0),
        description="Rotations [x, y, z] in degrees about the fixed scene axes, applied in the "
        "order x, then y, then z (R = Rz Ry Rx). Positive is counter-clockwise looking down the "
        "axis towards the origin, so +z turns east towards north (the opposite sense to azimuth).",
    )
    scale: Scale3 = Field(
        default=(1.0, 1.0, 1.0),
        description="Scale factors [x, y, z] along the object's own axes, each > 0.",
    )


SlotName = Name
"""A material slot of a mesh: the name of an OBJ ``usemtl`` or glTF material."""


MAX_DETAIL_SETS = 2000
MAX_BRIGHTNESS_LIMIT = 0.3
"""Largest relative change a brightness map may make (the asset library's limit)."""


class DetailMap(SpecModel):
    """A greyscale image over a mesh's texture coordinates, next to the scene document."""

    path: RelativePath = Field(
        description="Relative POSIX path to an 8-bit single-channel PNG of at most 4096 pixels "
        "on a side, resolved against the scene document's directory. Not read during validation."
    )
    sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the file, 64 lower-case hex digits; another file is refused.",
    )

    @field_validator("path")
    @classmethod
    def _check_extension(cls, value: str) -> str:
        if suffix_extension(value) != ".png":
            raise custom_error(
                IssueCode.UNSUPPORTED_FILE_TYPE, f"must end in .png; got {value[:120]!r}"
            )
        return value


class MixDetail(SpecModel):
    """A second material over part of a slot."""

    material: Id = Field(
        description="The second material (with a 'reflectance'): for windows, doors and trim."
    )
    map: DetailMap = Field(
        description="For the level v of a point, v/255 of its area is the second material, the "
        "rest the slot's own."
    )


class BrightnessDetail(SpecModel):
    """A slot's own material, lighter and darker from place to place."""

    max_change: FiniteFloat = Field(
        gt=0,
        le=MAX_BRIGHTNESS_LIMIT,
        description="Largest relative change b: the reflectance is multiplied at every "
        "wavelength by 1 + b (v - 128) / 127 for the map's level v, and by no more than keeps "
        "it at or below 1.",
    )
    map: DetailMap = Field(description="The greyscale image of the levels v.")


class SlotDetail(SpecModel):
    """What maps say about the surface of one material slot. They are sampled with the mesh's
    texture coordinates, repeating outside 0 to 1. Give ``mix``, ``brightness``, or both; the
    brightness applies to the slot's own material and not to the ``mix`` one."""

    model_config = ConfigDict(
        json_schema_extra={"anyOf": [{"required": ["mix"]}, {"required": ["brightness"]}]}
    )

    mix: MixDetail | None = Field(default=None, description="A second material by area.")
    brightness: BrightnessDetail | None = Field(
        default=None, description="Changes of brightness of the slot's own material."
    )

    @model_validator(mode="after")
    def _check_kind(self) -> Self:
        if self.mix is None and self.brightness is None:
            raise_problems(
                [
                    Problem(
                        ("mix",),
                        IssueCode.REQUIRED,
                        "give 'mix: {material, map}' (a second material by area), 'brightness: "
                        "{max_change, map}' (lighter and darker by at most max_change), or both",
                    )
                ]
            )
        return self

    def maps(self) -> tuple[tuple[str, DetailMap], ...]:
        """``(field, map)`` for each map named."""
        named = (("mix", self.mix), ("brightness", self.brightness))
        return tuple((field, held.map) for field, held in named if held is not None)


NO_MAPS = "none"
"""``detail: none`` (an object) and ``details: none`` (the scene): drawn without maps."""

SlotMaps = Annotated[dict[SlotName, SlotDetail], Field(min_length=1, max_length=MAX_SLOTS)]
"""``{slot name: its maps}``."""


def _table_or_name(value: object) -> str:
    return "name" if isinstance(value, str) else "table"


ObjectDetail = Annotated[
    Annotated[SlotMaps, Tag("table")] | Annotated[Id, Tag("name")],
    Discriminator(_table_or_name),
]

_DETAIL_HELP = (
    "For a mesh with texture coordinates only: maps over the surface of named material slots, "
    "as {brick: {mix: {material: glass, map: {path: maps/brick.png, sha256: ...}}}}, or the "
    "name of a set in the scene's 'details', or 'none' for no maps."
)


def slot_maps(scene: "SceneSpec", detail: object) -> Mapping[str, SlotDetail]:
    """The maps an object (or scatter choice) with this ``detail`` is drawn with."""
    if scene.details == NO_MAPS or detail is None or detail == NO_MAPS:
        return {}
    if isinstance(detail, str):
        assert isinstance(scene.details, dict)  # noqa: S101 - checked with the references
        found = scene.details[detail]
        assert isinstance(found, dict)  # noqa: S101
        return found
    assert isinstance(detail, dict)  # noqa: S101
    return detail


def _surface_problems(
    geometry: object,
    material: str | None,
    slots: Mapping[str, str] | None,
    drawn: bool = False,
    detail: object = None,
) -> list[Problem]:
    if detail not in (None, NO_MAPS) and not isinstance(geometry, Mesh):
        return [
            Problem(
                ("detail",),
                IssueCode.CONFLICTING_FIELDS,
                "detail applies only to geometry of type 'mesh' (it is looked up by the "
                "mesh's texture coordinates); remove detail",
            )
        ]
    if slots is not None and isinstance(geometry, ExtrudedPolygon):
        own = geometry.slot_names
        listed = " and ".join(repr(s) for s in own)
        if len(own) > 2:
            listed = f"{', '.join(repr(s) for s in own[:-1])} and {own[-1]!r}"
        unknown = [
            Problem(
                ("slots", name),
                IssueCode.INVALID_VALUE,
                f"is not a slot of an extruded polygon; its slots are {listed}",
                name,
            )
            for name in slots
            if name not in own
        ]
        if unknown or material is not None or all(name in slots for name in own):
            return unknown
        both = "both " if len(own) == 2 else "all of "
        return [
            Problem(
                ("material",),
                IssueCode.REQUIRED,
                f"is required unless slots names {both}{listed}",
            )
        ]
    if slots is not None and not isinstance(geometry, Mesh):
        return [
            Problem(
                ("slots",),
                IssueCode.CONFLICTING_FIELDS,
                "slots apply only to geometry of type 'mesh' or 'extruded_polygon'; remove "
                "slots and give 'material: <id>' instead",
            )
        ]
    if material is None and slots is None and not drawn:
        return [
            Problem(
                ("material",),
                IssueCode.REQUIRED,
                "is required: give 'material: <id from materials>' (or, for a mesh, "
                "'slots: {<slot name>: <material id>}')",
            )
        ]
    return []


_MATERIAL_OR_SLOTS: dict[str, Any] = {
    "anyOf": [{"required": ["material"]}, {"required": ["slots"]}]
}
_SLOTS_HELP = (
    "For a mesh or an extruded polygon: material id for each named material slot, for "
    "example {paint: car_paint, glazing: glass} for a mesh file's slots, or {roof: tiles} "
    "('walls' and 'roof' of an extruded polygon). Slots not listed use 'material'."
)
_MATERIAL_OR_DRAWN: dict[str, Any] = {
    "anyOf": [{"required": ["material"]}, {"required": ["slots"]}, {"required": ["materials"]}]
}
_MATERIAL_HELP = "Id of an entry in the scene's materials table. Optional only with 'slots'."


_FLOATING_HELP = (
    "It floats: where its hull closes round a space at the water level, the water stays out "
    "of it, as out of an open boat. Set the height so that its waterline is at the water's "
    "level. Parts of one group float as one. Without water it changes nothing."
)


class SceneObject(SpecModel):
    """One placed object with its material and its labels. Its id is its key in ``objects``."""

    model_config = ConfigDict(json_schema_extra=_MATERIAL_OR_SLOTS)

    geometry: ObjectGeometry = Field(description="The object's shape.")
    transform: Transform = Field(default=Transform(), description="Placement; default identity.")
    material: Id | None = Field(default=None, description=_MATERIAL_HELP)
    slots: dict[SlotName, Id] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_SLOTS,
        description=_SLOTS_HELP,
    )
    detail: Annotated[ObjectDetail | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None, description=_DETAIL_HELP
    )
    semantic_class: Id = Field(
        description="Label class written to the class mask, for example 'vehicle' (id rule)."
    )
    instance_id: StrictInt = Field(
        ge=1,
        le=MAX_INSTANCE_ID,
        description="Value written to the instance mask. Unique per scene, except that the "
        "objects of one group share it. 0 is the ground.",
    )
    group: Id | None = Field(
        default=None,
        description="Makes several objects one thing (a boat of hull, bow and cabin): give each "
        "the same group, instance_id and semantic_class. They may overlap, are counted and "
        "labelled once, and are named by the group. Default: the object is a thing on its own.",
    )

    seat: Annotated[Seat | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        description="How the object is put on terrain; flat ground ignores it. 'lowest': "
        "upright, on the lowest ground under its footprint, so that no corner stands clear "
        "(default for box, cylinder and extruded_polygon). 'centre': upright, on the ground "
        "under its position (default for mesh and sphere). 'tilt': turned to the slope under "
        "it, as a parked vehicle (default for plane). 'drape': the base and top follow the "
        "ground, as a kerb, wall or hedge does (upright box or extruded_polygon only; flat "
        "paint belongs in the layers of the ground's material instead). 'plinth': a building "
        "on a slope, upright at the median ground height under it, with a plinth down to the "
        "lowest ground (upright box or extruded_polygon only).",
    )
    plinth_material: Annotated[Id | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        description="Material of the plinth of seat 'plinth' (a plain material, not a layered "
        "surface); default: the object's material, or that of its walls.",
    )
    level_with: Annotated[Id | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        description="On terrain, stand on the same level as this extruded polygon (another part "
        "of one building): the lowest ground under all of them. It may not itself have "
        "level_with.",
    )

    dirt: Dirt | None = Field(
        default=None, description="Dirt over this fraction of the object, evenly mixed in."
    )
    floating: Annotated[StrictBool, Added(NEW_FIELD, neutral=False)] = Field(
        default=False, description=_FLOATING_HELP
    )

    @model_validator(mode="after")
    def _check_surface(self) -> Self:
        raise_problems(
            _surface_problems(self.geometry, self.material, self.slots, detail=self.detail)
        )
        return self


# --------------------------------------------------------------------------- scatter


class ScatterChoice(SpecModel):
    """One kind of object a scatter can place."""

    model_config = ConfigDict(json_schema_extra=_MATERIAL_OR_DRAWN)

    name: Annotated[Id | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        description="What a table calls this choice in its 'choice' column: required in a "
        "table layout, where no two choices of an entry have the same one.",
    )
    geometry: Geometry = Field(description="The object's shape.")
    material: Id | None = Field(default=None, description=_MATERIAL_HELP)
    slots: dict[SlotName, Id] | None = Field(
        default=None, min_length=1, max_length=MAX_SLOTS, description=_SLOTS_HELP
    )
    materials: tuple[WeightedMaterial, ...] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_SCATTER_CHOICES,
        description="Instead of 'material': each copy draws one of these by weight (from the "
        "scene seed, the scatter seed and the copy's id).",
    )
    detail: Annotated[ObjectDetail | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None, description=_DETAIL_HELP
    )
    dirt: DirtRange | None = Field(
        default=None, description="Dirt on each copy, an amount drawn from the range."
    )
    semantic_class: Id = Field(description="Label class of each copy, for example 'vehicle'.")
    weight: FiniteFloat = Field(
        default=1.0, gt=0, le=1e6, description="Relative frequency among the choices."
    )
    floating: Annotated[StrictBool, Added(NEW_FIELD, neutral=False)] = Field(
        default=False, description=_FLOATING_HELP
    )
    z_m: Coordinate | None = Field(
        default=None,
        description="Height of the object's origin above the ground in metres. Default: resting "
        "on the ground (half the height for a box or cylinder, the radius for a sphere, 0 for a "
        "plane or mesh).",
    )
    seat: Annotated[RigidSeat | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None, description="How each copy is put on terrain, as for an object."
    )

    @model_validator(mode="after")
    def _check_surface(self) -> Self:
        problems = _surface_problems(
            self.geometry,
            self.material,
            self.slots,
            self.materials is not None,
            self.detail,
        )
        if self.material is not None and self.materials is not None:
            problems.append(
                Problem(
                    ("materials",),
                    IssueCode.CONFLICTING_FIELDS,
                    "give 'material' (the same for every copy) or 'materials' (drawn per "
                    "copy), not both",
                )
            )
        raise_problems(problems)
        return self


HeadingRange = Annotated[
    tuple[Angle, Angle], BeforeValidator(fixed_length(2, "[minimum, maximum]"))
]
ScaleRange = Annotated[
    tuple[ScaleFactor, ScaleFactor], BeforeValidator(fixed_length(2, "[minimum, maximum]"))
]


class RandomLayout(SpecModel):
    """Copies at random points of the region, no closer than ``min_spacing_m``."""

    type: Literal["random"] = Field(description="Selects random placement.")


class RowsLayout(SpecModel):
    """Copies in straight rows: parked cars, orchards, crops, container yards, solar arrays."""

    type: Literal["rows"] = Field(description="Selects placement in rows.")
    spacing_along_m: Length = Field(description="Distance between places within a row, metres.")
    spacing_between_m: Length = Field(
        description="Distance between the centre lines of neighbouring rows, metres."
    )
    direction_deg: Angle = Field(
        default=0.0,
        description="Direction the rows run, degrees counter-clockwise from east (0: east-west "
        "rows, 90: north-south rows).",
    )
    headings_deg: tuple[Angle, ...] = Field(
        default=(0.0,),
        min_length=1,
        max_length=MAX_HEADINGS,
        description="Headings of a copy's x axis relative to the row direction, one drawn per "
        "copy. [0] points along the row; [90] across it; [90, -90] mixes nose-in and nose-out.",
    )
    aisle_every_rows: StrictInt | None = Field(
        default=None,
        ge=1,
        le=10_000,
        description="Leave an aisle after every this many rows; give with aisle_width_m.",
    )
    aisle_width_m: Length | None = Field(
        default=None,
        description="Extra gap of an aisle, added to spacing_between_m.",
    )
    jitter_m: FiniteFloat = Field(
        default=0.0,
        ge=0,
        le=1000,
        description="Each copy is moved up to this far east-west and north-south.",
    )
    jitter_deg: FiniteFloat = Field(
        default=0.0, ge=0, le=180, description="Each copy is turned up to this many degrees."
    )
    empty_fraction: FiniteFloat = Field(
        default=0.0,
        ge=0,
        lt=1,
        description="Chance that each place is left empty.",
    )

    @model_validator(mode="after")
    def _aisles(self) -> Self:
        if (self.aisle_every_rows is None) != (self.aisle_width_m is None):
            given, missing = "aisle_every_rows", "aisle_width_m"
            if self.aisle_every_rows is None:
                given, missing = missing, given
            raise_problems(
                [
                    Problem(
                        (missing,),
                        IssueCode.MISSING_DEPENDENCY,
                        f"is required with {given}: give both to have aisles, or neither",
                    )
                ]
            )
        return self


class TableLayout(SpecModel):
    """Copies where a table (CSV file) beside the scene document lists them, one a row.

    The header is ``id,choice,x_m,y_m,heading_deg``. Copies are named ``<entry>-<id>``, in the
    order of the rows. The file is never edited in place: ``orss scene import-table`` writes it
    under a name that holds its hash, and a new table is a new file.
    """

    type: Literal["table"] = Field(description="Selects a table of places.")
    path: RelativePath = Field(
        description="Relative POSIX path to a .csv file, resolved against the scene "
        "document's directory. Not read during validation."
    )
    sha256: str = Field(
        max_length=64,  # the pattern's "$" would take a newline after them
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the file, 64 lowercase hex digits. The file is checked "
        "against it before it is read.",
    )

    @field_validator("path")
    @classmethod
    def _check_extension(cls, value: str) -> str:
        if suffix_extension(value) != ".csv":
            raise custom_error(
                IssueCode.UNSUPPORTED_FILE_TYPE, f"must end in .csv; got {value[:120]!r}"
            )
        return value


Layout = Annotated[RandomLayout | RowsLayout | TableLayout, Field(discriminator="type")]
"""How a scatter arranges its copies: ``random``, ``rows`` or ``table``."""


GroundLayers = Annotated[tuple[Id, ...], Field(min_length=1, max_length=MAX_LAYERS)]


class Scatter(SpecModel):
    """Many copies of a few objects, placed in a region or by a table. Its id is its key."""

    model_config = ConfigDict(
        json_schema_extra={
            "not": {"required": ["count", "density_per_ha"]},
            "if": {
                "properties": {
                    "layout": {
                        "properties": {"type": {"const": "table"}},
                        "required": ["type"],
                    }
                },
                "required": ["layout"],
            },
            "else": {"required": ["region"]},
        }
    )

    choices: tuple[ScatterChoice, ...] = Field(
        min_length=1,
        max_length=MAX_SCATTER_CHOICES,
        description="The objects to choose from for each copy, by weight.",
    )
    region: Region | None = Field(
        default=None,
        description="Where the copies' origins may be. Required for the random and rows "
        "layouts; a table gives its own places.",
    )
    layout: Layout = Field(
        default=RandomLayout(type="random"),
        description="'random' (default), 'rows' for ordered places or 'table' for places "
        "listed in a file.",
    )
    count: StrictInt | None = Field(
        default=None,
        ge=1,
        le=MAX_SCENE_OBJECTS,
        description="Number of copies. Random layout: give this or density_per_ha. Rows: "
        "optional, fills places in order; omitted, every place is filled.",
    )
    density_per_ha: FiniteFloat | None = Field(
        default=None,
        gt=0,
        le=1e6,
        description="Copies per hectare (10 000 m^2), random layout only.",
    )
    min_spacing_m: Length | None = Field(
        default=None,
        description="Least distance between the origins of two copies, in metres. Default: the "
        "largest footprint diameter of the choices, so copies never overlap. Required when a "
        "choice is a mesh. Random layout only.",
    )
    rotation_deg: HeadingRange | None = Field(
        default=None,
        description="Range [minimum, maximum] of the random rotation about the vertical, in "
        "degrees counter-clockwise; default [0, 360]. [90, 90] aligns every copy. Random "
        "layout only (rows use layout.headings_deg and jitter_deg).",
    )
    scale: ScaleRange = Field(
        default=(1.0, 1.0),
        description="Range [minimum, maximum] of a random uniform scale factor.",
    )
    seed: StrictInt = Field(
        default=0,
        ge=0,
        le=MAX_SEED,
        description="Seed of this entry's placement; the same scene gives the same copies.",
    )
    on: Annotated[GroundLayers | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        description="Copies stand only where one of these named layers of the ground's "
        "material shows (covers at least half a point). Judged by what of a copy stands on "
        "the ground, below 0.5 m above its lowest point: a tree's trunk, not its crown. With "
        "density_per_ha the density holds on that ground.",
    )
    not_on: Annotated[GroundLayers | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        description="No part of what of a copy stands on the ground (below 0.5 m above its "
        "lowest point) is where one of these named layers of the ground's material shows "
        "(covers at least half a point).",
    )

    @model_validator(mode="after")
    def _check(self) -> Self:
        problems: list[Problem] = []
        problems += [
            Problem(
                ("not_on", index),
                IssueCode.CONFLICTING_FIELDS,
                f"{layer!r} is also in 'on'; remove it from one of the two",
                layer,
            )
            for index, layer in enumerate(self.not_on or ())
            if layer in (self.on or ())
        ]
        if isinstance(self.layout, TableLayout):
            problems += self._table_problems()
        elif self.region is None:
            problems.append(
                Problem(
                    ("region",),
                    IssueCode.REQUIRED,
                    "is required: where the copies may be, a rectangle or a polygon (only a "
                    "table layout needs none)",
                )
            )
        if isinstance(self.layout, TableLayout):
            pass
        elif isinstance(self.layout, RowsLayout):
            instead = {
                "density_per_ha": "the rows fix how many fit; give 'count' or leave both out",
                "min_spacing_m": "use layout.spacing_along_m and layout.spacing_between_m",
                "rotation_deg": "use layout.headings_deg and layout.jitter_deg",
            }
            problems += [
                Problem(
                    (name,),
                    IssueCode.CONFLICTING_FIELDS,
                    f"applies to the random layout only; remove it: {help_text}",
                )
                for name, help_text in instead.items()
                if getattr(self, name) is not None
            ]
        elif self.count is None and self.density_per_ha is None:
            problems.append(
                Problem(
                    ("count",),
                    IssueCode.REQUIRED,
                    "is required: give either 'count' (number of copies) or 'density_per_ha'",
                )
            )
        elif self.count is not None and self.density_per_ha is not None:
            problems.append(
                Problem(
                    ("density_per_ha",),
                    IssueCode.CONFLICTING_FIELDS,
                    "give either 'count' or 'density_per_ha', not both; remove one of them",
                    self.density_per_ha,
                )
            )
        ranges = (("rotation_deg", self.rotation_deg), ("scale", self.scale))
        for name, limits in ranges:
            if limits is not None and limits[0] > limits[1]:
                low, high = limits
                problems.append(
                    Problem(
                        (name,),
                        IssueCode.INVALID_RANGE,
                        f"must be [minimum, maximum] with minimum <= maximum; got [{low!r}, "
                        f"{high!r}]",
                    )
                )
        raise_problems(problems)
        return self

    def _table_problems(self) -> list[Problem]:
        """What a table layout does not use, and the names its ``choice`` column needs."""
        unused: dict[str, tuple[object, str]] = {
            "region": (self.region, "the table gives each copy's place"),
            "count": (self.count, "each row is one copy"),
            "density_per_ha": (self.density_per_ha, "each row is one copy"),
            "min_spacing_m": (self.min_spacing_m, "the rows are placed as written"),
            "rotation_deg": (self.rotation_deg, "give heading_deg in the table"),
            "scale": (
                None if self.scale == (1.0, 1.0) else self.scale,
                "a copy from a table has the size of its choice; add a choice for another size",
            ),
            "on": (self.on, "a table's copies stand where its rows say"),
            "not_on": (self.not_on, "a table's copies stand where its rows say"),
        }
        problems = [
            Problem(
                (name,),
                IssueCode.CONFLICTING_FIELDS,
                f"does not apply to a table layout; remove it: {why}",
            )
            for name, (value, why) in unused.items()
            if value is not None
        ]
        seen: set[str] = set()
        for index, choice in enumerate(self.choices):
            where = ("choices", index)
            if choice.name is None:
                problems.append(
                    Problem(
                        (*where, "name"),
                        IssueCode.REQUIRED,
                        "is required in a table layout: the table's 'choice' column holds it",
                    )
                )
            elif choice.name in seen:
                problems.append(
                    Problem(
                        (*where, "name"),
                        IssueCode.DUPLICATE_VALUE,
                        f"{choice.name!r} is the name of an earlier choice; names must differ",
                        choice.name,
                    )
                )
            seen.add(choice.name or "")
            if choice.weight != 1.0:
                problems.append(
                    Problem(
                        (*where, "weight"),
                        IssueCode.CONFLICTING_FIELDS,
                        "does not apply to a table layout; remove it: the table's 'choice' "
                        "column picks the choice",
                    )
                )
        return problems


class FlatGround(SpecModel):
    """A flat ground plane at z = 0 under the whole scene. Its instance id is 0."""

    type: Literal["flat"] = Field(default="flat", description="Ground model: the plane z = 0.")
    material: Id = Field(description="Id of an entry in the scene's materials table.")
    semantic_class: Id = Field(
        default="ground", description="Label class written to the class mask for the ground."
    )


def _ground_tag(value: object) -> str:
    """'flat' unless the entry says otherwise, so that ``type`` stays optional."""
    if isinstance(value, Mapping):
        return str(value.get("type", "flat"))[:32]
    return str(getattr(value, "type", "flat"))


Ground = Annotated[
    Annotated[FlatGround, Tag("flat")] | Annotated[TerrainGround, Tag("terrain")],
    Discriminator(_ground_tag),
]
"""The ground under a scene: the plane z = 0, or terrain from an elevation file."""


# --------------------------------------------------------------------------- the document


def _table_schema(schema: dict[str, Any]) -> None:
    """Publish an id-keyed table as additionalProperties plus a key pattern (form friendly)."""
    patterns = schema.pop("patternProperties", None)
    if patterns:
        ((pattern, value),) = patterns.items()
        schema["additionalProperties"] = value
        schema["propertyNames"] = {**schema.get("propertyNames", {}), "pattern": pattern}


def _items(value: object) -> Iterator[tuple[str, Mapping[str, Any]]]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if isinstance(key, str) and isinstance(item, Mapping):
                yield key, item


MAX_SUGGESTIONS = 50
"""Most distinct unknown names for which a "did you mean" suggestion is computed."""


def _raw_scatter_problems(
    data: Mapping[str, Any],
    check_surface: Callable[[tuple[str | int, ...], Mapping[str, Any]], None],
) -> list[Problem]:
    """Material references in scatter choices, name clashes and the total instance bound."""
    problems: list[Problem] = []
    objects = data.get("objects")
    names = [k for k in objects if isinstance(k, str)] if isinstance(objects, Mapping) else []
    total = len(names)
    prefixes: set[str] = set()
    tables: set[str] = set()
    for key, entry in _items(data.get("scatter")):
        choices = entry.get("choices")
        if isinstance(choices, list | tuple):
            for index, choice in enumerate(choices[:MAX_SCATTER_CHOICES]):
                if isinstance(choice, Mapping):
                    check_surface(("scatter", key, "choices", index), choice)
        count = entry.get("count")
        if type(count) is int and 0 < count <= MAX_SCENE_OBJECTS:
            total += count
        layout = entry.get("layout")
        if isinstance(layout, Mapping) and layout.get("type") == "table":
            tables.add(key)
        if len(key) > MAX_SCATTER_ID_CHARS:
            problems.append(
                Problem(
                    ("scatter", key),
                    IssueCode.INVALID_ID,
                    f"a scatter id must be at most {MAX_SCATTER_ID_CHARS} characters, because "
                    "its copies are named '<id>-0001'",
                )
            )
        prefixes.add(key)
    for name in names:
        head, _, tail = name.rpartition("-")
        if head in tables and re.fullmatch(ROW_ID_PATTERN, tail):
            problems.append(
                Problem(
                    ("objects", name),
                    IssueCode.DUPLICATE_ID,
                    f"is a name that the table of scatter entry {head[:64]!r} may give a copy "
                    f"('{head[:64]}-<row id>'); rename this object",
                    name,
                )
            )
        elif head in prefixes and tail.isdigit():
            problems.append(
                Problem(
                    ("objects", name),
                    IssueCode.DUPLICATE_ID,
                    f"is a name that scatter entry {head[:64]!r} gives its copies "
                    f"('{head[:64]}-0001', ...); rename this object",
                    name,
                )
            )
    if total > MAX_SCENE_OBJECTS:
        problems.append(
            Problem(
                ("scatter",),
                IssueCode.TOO_MANY,
                f"objects and scatter counts together give {total} instances; a scene may have "
                f"at most {MAX_SCENE_OBJECTS}",
                total,
            )
        )
    return problems


def surface_parts(
    entry: Mapping[str, Any],
) -> Iterator[tuple[tuple[str | int, ...], Mapping[str, Any]]]:
    """The parts of a raw layered surface that name a material or class, with their paths."""
    parts: list[tuple[tuple[str | int, ...], object]] = [(("base",), entry.get("base"))]
    layers = entry.get("layers")
    if isinstance(layers, list | tuple):
        for index, layer in enumerate(layers[:MAX_LAYERS]):
            parts.append((("layers", index), layer))
            if isinstance(layer, Mapping):
                parts.append((("layers", index, "seam"), layer.get("seam")))
    for path, part in parts:
        if not isinstance(part, Mapping):
            continue
        yield path, part
        for key, most in (("blend", MAX_BLEND), ("stops", MAX_STOPS)):
            inner = part.get(key)
            if isinstance(inner, list | tuple):
                for number, component in enumerate(inner[:most]):
                    if isinstance(component, Mapping):
                        yield (*path, key, number), component


def _level_problems(entries: Mapping[str, Mapping[str, Any]], limit: int) -> list[Problem]:
    """``level_with`` must name another object with an outline that stands on its own level."""
    problems: list[Problem] = []
    polygons: list[str] | None = None
    unknown: list[str] = []
    for key, obj in entries.items():
        name = obj.get("level_with")
        if not isinstance(name, str) or len(problems) > limit:
            continue

        def refuse(
            message: str,
            code: IssueCode,
            field: str = "level_with",
            path: tuple[str, str] = ("objects", key),
            value: str = name,
        ) -> None:
            problems.append(Problem((*path, field), code, message, value))

        if polygons is None:
            polygons = sorted(
                k
                for k, o in entries.items()
                if isinstance(g := o.get("geometry"), Mapping)
                # or a building box on its plinth, for the plant on its roof
                and (
                    g.get("type") == "extruded_polygon"
                    or (g.get("type") == "box" and o.get("seat") == "plinth")
                )
                and o.get("level_with") is None
            )
        target = entries.get(name)
        if target is None:
            unknown.append(name)
            refuse(
                f"object {name[:80]!r} is not in objects; name one of the extruded polygons: "
                f"{name_listing(polygons)}",
                IssueCode.UNKNOWN_REFERENCE,
            )
        elif name == key or target.get("level_with") is not None:
            refuse(
                f"{name[:80]!r} has level_with itself or is this object; name the one that the "
                "others stand level with (no chains)",
                IssueCode.INVALID_VALUE,
            )
        elif name not in polygons:
            refuse(
                f"{name[:80]!r} is not an extruded polygon; only an object with an outline can "
                "give its level",
                IssueCode.INVALID_VALUE,
            )
        if obj.get("seat") not in (None, "lowest"):
            refuse(
                "level_with puts the object on a level, so seat must be 'lowest' or omitted",
                IssueCode.CONFLICTING_FIELDS,
                "seat",
            )
    return problems


def _drape_problems(entries: Mapping[str, Mapping[str, Any]], limit: int) -> list[Problem]:
    """``seat: drape`` is for an upright solid with walls, on its own."""
    problems: list[Problem] = []
    levels = {o.get("level_with") for o in entries.values() if isinstance(o.get("level_with"), str)}
    for key, obj in entries.items():
        if obj.get("seat") != "drape" or len(problems) > limit:
            continue

        def refuse(
            message: str, *path: str, code: IssueCode = IssueCode.CONFLICTING_FIELDS
        ) -> None:
            problems.append(Problem(("objects", key, *path), code, message))  # noqa: B023

        geometry = obj.get("geometry")
        kind = geometry.get("type") if isinstance(geometry, Mapping) else None
        if kind not in (None, "box", "extruded_polygon"):
            refuse(
                "'drape' follows the ground with a solid's base and top: use it on a box or an "
                "extruded_polygon. Flat paint belongs in the layers of the ground's material, "
                "which lie on any ground",
                "seat",
                code=IssueCode.INVALID_VALUE,
            )
        transform = obj.get("transform")
        turn = transform.get("rotation_deg") if isinstance(transform, Mapping) else None
        if isinstance(turn, list | tuple) and any(turn[:2]):
            refuse(
                "a draped object stands upright: only the rotation about z may be non-zero",
                "transform",
                "rotation_deg",
            )
        if isinstance(geometry, Mapping) and (
            geometry.get("roof") is not None or geometry.get("facade") is not None
        ):
            refuse("a draped solid has no roof or facade: omit them, or use another seat", "seat")
        if obj.get("group") is not None:
            refuse("a draped object follows the ground by itself: omit group or seat", "group")
        if obj.get("level_with") is not None or key in levels:
            refuse("a draped object has no one level: omit level_with or seat", "seat")
    return problems


def _plinth_problems(entries: Mapping[str, Mapping[str, Any]], limit: int) -> list[Problem]:
    """``seat: plinth`` is for an upright solid with walls; ``plinth_material`` goes with it."""
    problems: list[Problem] = []
    # a plinth also serves the parts joined to it by level_with or group
    plinths = {key for key, o in entries.items() if o.get("seat") == "plinth"}
    groups = {entries[k].get("group") for k in plinths} - {None}
    for key, obj in entries.items():
        if len(problems) > limit:
            break

        def refuse(message: str, code: IssueCode, *path: str) -> None:
            problems.append(Problem(("objects", key, *path), code, message))  # noqa: B023

        joined = obj.get("level_with") in plinths or obj.get("group") in groups
        if obj.get("plinth_material") is not None and key not in plinths and not joined:
            refuse(
                "applies only with seat: plinth (this object's, or that of the one it stands "
                "level with); add it or remove plinth_material",
                IssueCode.CONFLICTING_FIELDS,
                "plinth_material",
            )
        if key not in plinths:
            continue
        geometry = obj.get("geometry")
        kind = geometry.get("type") if isinstance(geometry, Mapping) else None
        if kind not in (None, "box", "extruded_polygon"):
            refuse(
                "'plinth' is for buildings: use it on a box or an extruded_polygon",
                IssueCode.INVALID_VALUE,
                "seat",
            )
        transform = obj.get("transform")
        turn = transform.get("rotation_deg") if isinstance(transform, Mapping) else None
        if isinstance(turn, list | tuple) and any(turn[:2]):
            refuse(
                "an object on a plinth stands upright: only the rotation about z may be non-zero",
                IssueCode.CONFLICTING_FIELDS,
                "transform",
                "rotation_deg",
            )
    return problems


def _terrain_problems(data: Mapping[str, Any]) -> list[Problem]:
    ground = data.get("ground")
    if not isinstance(ground, Mapping) or ground.get("type") != "terrain":
        return []
    origin = data.get("origin")
    if not isinstance(origin, Mapping):
        return [
            Problem(
                ("origin",),
                IssueCode.MISSING_DEPENDENCY,
                "is required with ground.type 'terrain': it places the scene in the elevation "
                "file; add origin {latitude_deg, longitude_deg}",
            )
        ]
    problems = []
    if origin.get("height_m") not in (None, 0, 0.0):
        problems.append(
            Problem(
                ("origin", "height_m"),
                IssueCode.CONFLICTING_FIELDS,
                "must be omitted with ground.type 'terrain': heights come from the elevation file",
                origin.get("height_m"),
            )
        )
    latitude = origin.get("latitude_deg")
    if isinstance(latitude, int | float) and abs(latitude) > MAX_TERRAIN_LATITUDE_DEG:
        problems.append(
            Problem(
                ("origin", "latitude_deg"),
                IssueCode.OUT_OF_RANGE,
                f"must be within {MAX_TERRAIN_LATITUDE_DEG:g} degrees of the equator with "
                f"terrain; got {latitude!r}",
                latitude,
            )
        )
    return problems


def scene_problems(data: Mapping[str, Any], limit: int = 1000) -> list[Problem]:
    """Reference, uniqueness and dependency problems in raw scene data, found tolerantly.

    Runs on the validated model and, when other fields are invalid, on the raw
    input, so these problems are reported in the same pass as field errors. Stops
    after ``limit`` + 1 problems.
    """
    problems: list[Problem] = []
    table = data.get("details")
    if isinstance(table, Mapping) and NO_MAPS in table:
        problems.append(
            Problem(
                ("details", NO_MAPS),
                IssueCode.INVALID_VALUE,
                "'none' is reserved (it switches maps off): give the set another name",
            )
        )
    materials = data.get("materials")
    known = (
        sorted(k for k in materials if isinstance(k, str)) if isinstance(materials, Mapping) else []
    )
    known_set = set(known)
    short_known = [shorten_name(k) for k in known]  # difflib cost grows with name length
    listing = name_listing(known)
    suggestions: dict[str, str] = {}

    def check_material(path: tuple[str | int, ...], name: object) -> None:
        if not isinstance(name, str) or name in known_set or not isinstance(materials, Mapping):
            return
        if len(problems) > limit:
            return
        if name not in suggestions:
            hint = ""
            if len(suggestions) < MAX_SUGGESTIONS:
                match = difflib.get_close_matches(name[:64], short_known, n=1)
                hint = f"; did you mean {match[0]!r}?" if match else ""
            suggestions[name] = hint
        problems.append(
            Problem(
                path,
                IssueCode.UNKNOWN_REFERENCE,
                f"material {name[:80]!r} is not in the materials table; defined materials are "
                f"{listing}{suggestions[name]}",
                name,
            )
        )

    def check_plain(path: tuple[str | int, ...], name: object) -> None:
        """A material used inside a layered surface or as dirt: known, and one spectrum."""
        check_material(path, name)
        entry = materials.get(name) if isinstance(materials, Mapping) else None
        if (
            isinstance(name, str)
            and isinstance(entry, Mapping)
            and _material_tag(entry) == "layered"
        ):
            problems.append(
                Problem(
                    path,
                    IssueCode.INVALID_VALUE,
                    f"material {name[:80]!r} is a layered surface; name a material with a "
                    "'reflectance' here (surfaces cannot be nested)",
                    name,
                )
            )

    def check_surface(path: tuple[str | int, ...], obj: Mapping[str, Any]) -> None:
        check_material((*path, "material"), obj.get("material"))
        drawn = obj.get("materials")
        if isinstance(drawn, list | tuple):
            for index, entry in enumerate(drawn[:MAX_SCATTER_CHOICES]):
                if isinstance(entry, Mapping):
                    check_material((*path, "materials", index, "material"), entry.get("material"))
        dirt = obj.get("dirt")
        if isinstance(dirt, Mapping):
            check_plain((*path, "dirt", "material"), dirt.get("material"))
        if obj.get("plinth_material") is not None:
            check_plain((*path, "plinth_material"), obj.get("plinth_material"))
        slots = obj.get("slots")
        if isinstance(slots, Mapping):
            for slot, name in slots.items():
                if len(problems) > limit:
                    return
                if isinstance(slot, str):
                    check_material((*path, "slots", slot), name)
        detail = obj.get("detail")
        if isinstance(detail, str):  # a set of the scene's, unless maps are off
            sets = data.get("details")
            if detail == NO_MAPS or sets == NO_MAPS:
                detail = None
            elif isinstance(sets, Mapping) and isinstance(sets.get(detail), Mapping):
                detail = sets[detail]
            else:
                named_sets = sorted(k for k in sets or () if isinstance(k, str))
                there = name_listing(named_sets) if named_sets else "none: 'details' has none"
                problems.append(
                    Problem(
                        (*path, "detail"),
                        IssueCode.UNKNOWN_REFERENCE,
                        f"no set {detail[:80]!r} in 'details'; the sets there are {there}",
                        detail,
                    )
                )
                detail = None
        if isinstance(detail, Mapping):
            for slot, entry in detail.items():
                if len(problems) > limit:
                    return
                if not isinstance(slot, str) or not isinstance(entry, Mapping):
                    continue
                mix = entry.get("mix")
                if isinstance(mix, Mapping):
                    check_plain((*path, "detail", slot, "mix", "material"), mix.get("material"))
                # the slot's own material, however it is given
                named = slots.get(slot) if isinstance(slots, Mapping) else None
                named = named if named is not None else obj.get("material")
                candidates = [named] if named is not None else []
                if isinstance(drawn, list | tuple):
                    candidates += [
                        d.get("material")
                        for d in drawn[:MAX_SCATTER_CHOICES]
                        if isinstance(d, Mapping)
                    ]
                for name in candidates:
                    held = materials.get(name) if isinstance(materials, Mapping) else None
                    if isinstance(held, Mapping) and _material_tag(held) != "spectrum":
                        problems.append(
                            Problem(
                                (*path, "detail", slot),
                                IssueCode.INVALID_VALUE,
                                f"slot {slot[:80]!r} has the material {name[:80]!r} (layered, "
                                "glass or metal); a map needs one with a 'reflectance'",
                                name,
                            )
                        )
                        break

    def check_walls(key: str, obj: Mapping[str, Any]) -> None:
        geometry, slots = obj.get("geometry"), obj.get("slots")
        if not isinstance(geometry, Mapping) or geometry.get("type") != "extruded_polygon":
            return
        given = slots if isinstance(slots, Mapping) else {}
        upright = ["walls"]
        if geometry.get("roof") is not None or geometry.get("facade") is not None:
            upright += [s for s in ("windows", "doors", "trim", "chimneys") if s in given]
        for slot in upright:
            own = slot in given
            name = given[slot] if own else obj.get("material")
            entry = materials.get(name) if isinstance(materials, Mapping) else None
            if (
                isinstance(name, str)
                and isinstance(entry, Mapping)
                and _material_tag(entry) == "layered"
            ):
                problems.append(
                    Problem(
                        ("objects", key, "slots", slot) if own else ("objects", key, "material"),
                        IssueCode.INVALID_VALUE,
                        f"material {name[:80]!r} is a layered surface, which {slot} cannot have "
                        "yet; give them a material with a 'reflectance' "
                        f"(slots: {{{slot}: <id>}}); the roof may be layered",
                        name,
                    )
                )

    for key, entry in _items(materials):
        if len(problems) > limit:
            return problems
        for path, part in surface_parts(entry):
            check_plain(("materials", key, *path, "material"), part.get("material"))
    ground = data.get("ground")
    if isinstance(ground, Mapping):
        check_material(("ground", "material"), ground.get("material"))
    water = data.get("water")
    bottom = water.get("bottom") if isinstance(water, Mapping) else None
    if isinstance(bottom, Mapping):
        if bottom.get("material") is not None:
            check_material(("water", "bottom", "material"), bottom.get("material"))
        if bottom.get("wall_material") is not None:
            check_material(("water", "bottom", "wall_material"), bottom.get("wall_material"))
        zones = bottom.get("zones")
        for number, zone in enumerate(zones if isinstance(zones, list | tuple) else ()):
            if len(problems) <= limit and isinstance(zone, Mapping) and zone.get("material"):
                check_material(
                    ("water", "bottom", "zones", number, "material"), zone.get("material")
                )
    instances: list[tuple[tuple[str | int, ...], object]] = []
    groups: dict[str, Mapping[str, Any]] = {}
    entries = dict(_items(data.get("objects")))
    for key, obj in entries.items():
        if len(problems) > limit:
            return problems
        check_surface(("objects", key), obj)
        check_walls(key, obj)
        group = obj.get("group")
        if isinstance(group, str):
            if group in entries and entries[group].get("group") != group:
                problems.append(
                    Problem(
                        ("objects", key, "group"),
                        IssueCode.DUPLICATE_ID,
                        f"is the id of an object outside the group; a group is named by its own "
                        f"id, so choose another name or add {group[:64]!r} to the group",
                        group,
                    )
                )
            first = groups.setdefault(group, obj)
            if first is not obj:
                # One thing has one instance label and one class.
                problems += [
                    Problem(
                        ("objects", key, field),
                        IssueCode.CONFLICTING_FIELDS,
                        f"must be {str(first.get(field))[:64]!r} like the other objects of group "
                        f"{group[:64]!r}: a group is one thing with one {what}",
                        obj.get(field),
                    )
                    for field, what in (
                        ("instance_id", "instance label"),
                        ("semantic_class", "class"),
                    )
                    if obj.get(field) != first.get(field)
                ]
                continue
        instance = obj.get("instance_id")
        if type(instance) is int:
            instances.append((("objects", key, "instance_id"), instance))
    problems += [
        replace(p, message=f"{p.message} (objects of one thing share it by having the same group)")
        for p in duplicate_problems(
            instances,
            what="instance id",
            code=IssueCode.DUPLICATE_VALUE,
            limit=max(0, limit - len(problems)),
        )
    ]
    problems += _raw_scatter_problems(data, check_surface)
    problems += _level_problems(entries, limit - len(problems))
    problems += _drape_problems(entries, limit - len(problems))
    problems += _plinth_problems(entries, limit - len(problems))
    problems += _terrain_problems(data)
    sun = data.get("sun")
    if isinstance(sun, Mapping) and sun.get("type") == "time" and data.get("origin") is None:
        problems.append(
            Problem(
                ("origin",),
                IssueCode.MISSING_DEPENDENCY,
                "is required when sun.type is 'time': the sun's angles are computed from the time "
                "and this location; add origin {latitude_deg, longitude_deg} or give the sun as "
                "type 'angles'",
            )
        )
    return problems


SceneDetails = Annotated[
    Annotated[
        dict[Id, SlotMaps],
        Field(max_length=MAX_DETAIL_SETS),
        Tag("table"),
    ]
    | Annotated[Literal["none"], Tag("name")],
    Discriminator(_table_or_name),
]


class SceneSpec(SpecModel):
    """Scene spec v0: a flat ground, primitive or mesh objects, materials and the sun."""

    model_config = ConfigDict(
        json_schema_extra={
            "if": {
                "properties": {
                    "sun": {"properties": {"type": {"const": "time"}}, "required": ["type"]}
                },
                "required": ["sun"],
            },
            "then": {"required": ["origin"]},
        }
    )

    kind: Literal["scene"] = Field(description="Document kind; always 'scene'.")
    schema_version: SchemaVersion = Field(description="Version of the scene spec; 0.")
    metadata: Metadata = Field(default=Metadata(), description="Name, description and references.")
    provenance: Annotated[SceneProvenance | None, NOT_IN_IMAGE] = Field(
        default=None, description="Where the content comes from, for credit."
    )
    origin: GeodeticOrigin | None = Field(
        default=None,
        description="Geodetic position of the local frame's origin. Required when the sun is "
        "given by time.",
    )
    sun: Sun = Field(description="Sun position: explicit angles, or a UTC time with the origin.")
    seed: StrictInt = Field(
        default=0,
        ge=0,
        le=MAX_SEED,
        description="Seed of the scene's random surfaces and per-object draws.",
    )
    ground: Ground = Field(description="The ground under the scene.")
    objects: dict[Id, SceneObject] = Field(
        default_factory=dict,
        max_length=MAX_OBJECTS,
        description="Objects keyed by object id (id rule). Kept sorted by id.",
        json_schema_extra=_table_schema,
    )
    scatter: dict[Id, Scatter] = Field(
        default_factory=dict,
        max_length=MAX_SCATTERS,
        description="Entries that place many copies of objects, keyed by id. Copies are named "
        "'<id>-0001', ... and get instance ids above the largest one in objects.",
        json_schema_extra=_table_schema,
    )
    details: Annotated[SceneDetails | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        description="Named sets of slot maps ('detail' of an object may name one), one for each "
        "model; or 'none' to draw the whole scene without maps.",
        json_schema_extra=_table_schema,
    )
    water: Annotated[WaterBody | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        description="A level body of water over a bottom, pure or with things in it (ADR-0009). "
        "Without it there is no water.",
    )
    materials: dict[Id, AnyMaterial] = Field(
        min_length=1,
        max_length=MAX_MATERIALS,
        description="Materials keyed by material id (id rule). Kept sorted by id.",
        json_schema_extra=_table_schema,
    )

    @field_validator("objects", mode="before")
    @classmethod
    def _corner_budget(cls, value: object) -> object:
        """Refused before any outline is checked, which is the costly part."""
        total = 0
        for _, obj in _items(value):
            geometry = obj.get("geometry")
            if isinstance(geometry, Mapping) and geometry.get("type") == "extruded_polygon":
                holes = geometry.get("holes_m")
                rings = [
                    geometry.get("outer_m"),
                    *(holes if isinstance(holes, list | tuple) else ()),
                ]
                total += sum(len(r) for r in rings if isinstance(r, list | tuple))
        if total > MAX_SCENE_CORNERS:
            raise custom_error(
                IssueCode.TOO_MANY,
                f"the extruded polygons have {total} corners together; a scene may have at "
                f"most {MAX_SCENE_CORNERS}: simplify the outlines or cut the area",
            )
        return value

    @field_validator("objects")
    @classmethod
    def _building_budget(cls, value: dict[str, Any]) -> dict[str, Any]:
        """Counted from the documents' numbers, before anything is built."""
        detailed = [
            (name, o.geometry)
            for name, o in value.items()
            if isinstance(o.geometry, ExtrudedPolygon)
            and (o.geometry.roof is not None or o.geometry.facade is not None)
        ]
        if not detailed:
            return value
        from orss.scene.building import asked_openings, triangle_bound

        openings = {name: asked_openings(g) for name, g in detailed}
        total = sum(openings.values())
        if total > MAX_SCENE_OPENINGS:
            worst = max(openings, key=openings.__getitem__)
            raise custom_error(
                IssueCode.TOO_MANY,
                f"the facades ask for {total} windows and doors together; a scene may have at "
                f"most {MAX_SCENE_OPENINGS}: give a larger facade.spacing_m or fewer "
                f"facade.storeys (the most, {openings[worst]}, in {worst[:60]!r})",
            )
        triangles = sum(triangle_bound(g) for _, g in detailed)
        if triangles > MAX_SCENE_BUILDING_TRIANGLES:
            raise custom_error(
                IssueCode.TOO_MANY,
                f"the roofs and facades may make {triangles} triangles; a scene may have at "
                f"most {MAX_SCENE_BUILDING_TRIANGLES}: fewer objects with a roof or facade, "
                "fewer facade.storeys or roof.parts, or simpler outlines",
            )
        return value

    @field_validator("materials", "objects", "scatter")
    @classmethod
    def _sorted(cls, value: dict[str, Any]) -> dict[str, Any]:
        return dict(sorted(value.items()))

    @field_validator("details")
    @classmethod
    def _sorted_sets(cls, value: object) -> object:
        return dict(sorted(value.items())) if isinstance(value, dict) else value

    @model_validator(mode="after")
    def _check_references(self) -> Self:
        problems = scene_problems(self.model_dump(by_alias=True))
        raise_problems(problems)
        raise_problems(surface_errors(self))
        raise_problems(water_errors(self))
        return self

    @classmethod
    def raw_problems(cls, data: Mapping[str, Any], limit: int = 1000) -> list[Problem]:
        """Reference and uniqueness problems in raw data (see :func:`scene_problems`)."""
        return scene_problems(data, limit)

    def spec_warnings(self) -> list[Problem]:
        """A sun more than 80 degrees from the zenith, doubtful layered surfaces, and terrain
        without a credit or with objects on a surface model."""
        return [*self._terrain_warnings(), *self._other_warnings(), *water_warnings(self)]

    def _terrain_warnings(self) -> list[Problem]:
        if not isinstance(self.ground, TerrainGround):
            return []
        credit = self.ground.elevation.credit
        where = ("ground", "elevation", "credit")
        if credit is None:
            return [
                Problem(
                    where,
                    IssueCode.MISSING_CREDIT,
                    "is missing: say who made the elevation data, 'copernicus-glo-30', "
                    "'usgs-3dep' or the text to show",
                    severity=Severity.WARNING,
                )
            ]
        if credit == "copernicus-glo-30" and (self.objects or self.scatter):
            return [
                Problem(
                    where,
                    IssueCode.SURFACE_MODEL,
                    "names a surface model: its heights already include buildings and trees, "
                    "which objects standing on it repeat; prefer bare-earth elevations",
                    credit,
                    severity=Severity.WARNING,
                )
            ]
        return []

    def _other_warnings(self) -> list[Problem]:
        if isinstance(self.sun, SunAngles) and self.sun.solar_zenith_deg > HIGH_ZENITH_DEG:
            return [
                Problem(
                    ("sun", "solar_zenith_deg"),
                    IssueCode.HIGH_ZENITH,
                    f"is above {HIGH_ZENITH_DEG:g} degrees; plane-parallel atmospheres are "
                    "inaccurate here (sec(zenith) is 2% from a spherical shell at 80 degrees, "
                    f"7.6% at 85); got {self.sun.solar_zenith_deg!r}",
                    self.sun.solar_zenith_deg,
                    severity=Severity.WARNING,
                ),
                *surface_warnings(self),
            ]
        return surface_warnings(self)
