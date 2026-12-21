"""Scene spec v0: what is on the ground, what it is made of, and where the sun is.

Frame: a local east-north-up (ENU) Cartesian frame in metres, x east, y north,
z up, with its origin on the ground plane (z = 0). When ``origin`` is given, the
frame's origin is that geodetic point. Azimuths are degrees clockwise from north
(north 0, east 90). Zenith angles are geometric (unrefracted) degrees from the
local vertical.

Primitives are centred on their object's local origin; a cylinder's axis and a
plane's normal are along local +z. The transform scales, then rotates, then
translates.
"""

import difflib
from collections.abc import Iterator, Mapping
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AllowInfNan,
    BeforeValidator,
    ConfigDict,
    Field,
    Strict,
    field_validator,
    model_validator,
)

from orss.specs.base import (
    FiniteFloat,
    Id,
    Metadata,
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

__all__ = [
    "HIGH_ZENITH_DEG",
    "MAX_MATERIALS",
    "MAX_OBJECTS",
    "MAX_SPECTRUM_POINTS",
    "MESH_EXTENSIONS",
    "Box",
    "ConstantSpectrum",
    "Cylinder",
    "FlatGround",
    "GeodeticOrigin",
    "Geometry",
    "LambertianBrdf",
    "LibrarySpectrum",
    "Material",
    "Mesh",
    "Plane",
    "SceneObject",
    "SceneSpec",
    "SpectrumSource",
    "Sphere",
    "Sun",
    "SunAngles",
    "SunFromTime",
    "TabulatedSpectrum",
    "Transform",
]

MAX_OBJECTS = 5_000
"""Most objects in one scene (larger scenes will use instancing in the scene contract)."""
MAX_MATERIALS = 1_000
MAX_SPECTRUM_POINTS = 10_000
MAX_LIBRARY_IDS = 1_000
MAX_EXTENT_M = 1.0e6
"""Largest size or coordinate magnitude in metres (1000 km) in a local scene frame."""
MAX_INSTANCE_ID = 2**31 - 1
MESH_EXTENSIONS = (".obj", ".ply", ".gltf", ".glb")
"""Mesh file types a scene may reference."""
HIGH_ZENITH_DEG = 80.0
"""Above this zenith angle plane-parallel geometry degrades: sec(theta) differs from a
spherical shell by about 2% at 80 degrees and 7.6% at 85 degrees, so a warning is given."""

Length = Annotated[float, Strict(), AllowInfNan(False), Field(gt=0, le=MAX_EXTENT_M)]
Coordinate = Annotated[
    float, Strict(), AllowInfNan(False), Field(ge=-MAX_EXTENT_M, le=MAX_EXTENT_M)
]
Angle = Annotated[float, Strict(), AllowInfNan(False), Field(ge=-360, le=360)]
ScaleFactor = Annotated[float, Strict(), AllowInfNan(False), Field(gt=0, le=1e6)]
Fraction = Annotated[float, Strict(), AllowInfNan(False), Field(ge=0, le=1)]
WavelengthNm = Annotated[float, Strict(), AllowInfNan(False), Field(gt=0, le=100_000)]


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


SpectrumSource = Annotated[
    LibrarySpectrum | ConstantSpectrum | TabulatedSpectrum, Field(discriminator="type")
]
"""Where a spectrum comes from: ``library``, ``constant`` or ``tabulated``."""


class LambertianBrdf(SpecModel):
    """Ideal diffuse reflection: radiance is the same in every direction."""

    type: Literal["lambertian"] = Field(
        default="lambertian",
        description="BRDF model. Only 'lambertian' exists in v0; others will be added.",
    )


class Material(SpecModel):
    """A surface material: a reflectance spectrum and an angular (BRDF) model."""

    reflectance: SpectrumSource = Field(
        description="Directional-hemispherical reflectance (albedo) spectrum, fractions 0 to 1."
    )
    brdf: LambertianBrdf = Field(
        default=LambertianBrdf(), title="BRDF", description="Angular reflectance model; Lambertian."
    )


# --------------------------------------------------------------------------- geometry

Size3 = Annotated[tuple[Length, Length, Length], BeforeValidator(fixed_length(3, "[x, y, z]"))]
Size2 = Annotated[tuple[Length, Length], BeforeValidator(fixed_length(2, "[x, y]"))]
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
"""An object's shape: ``box``, ``plane``, ``sphere``, ``cylinder`` or ``mesh``."""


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


class SceneObject(SpecModel):
    """One placed object with its material and its labels. Its id is its key in ``objects``."""

    geometry: Geometry = Field(description="The object's shape.")
    transform: Transform = Field(default=Transform(), description="Placement; default identity.")
    material: Id = Field(description="Id of an entry in the scene's materials table.")
    semantic_class: Id = Field(
        description="Label class written to the class mask, for example 'vehicle' (id rule)."
    )
    instance_id: StrictInt = Field(
        ge=1,
        le=MAX_INSTANCE_ID,
        description="Value written to the instance mask; unique per scene. 0 is the ground.",
    )


class FlatGround(SpecModel):
    """A flat ground plane at z = 0 under the whole scene. Its instance id is 0."""

    type: Literal["flat"] = Field(
        default="flat", description="Ground model. Only 'flat' exists in v0; terrain will be added."
    )
    material: Id = Field(description="Id of an entry in the scene's materials table.")
    semantic_class: Id = Field(
        default="ground", description="Label class written to the class mask for the ground."
    )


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


def scene_problems(data: Mapping[str, Any], limit: int = 1000) -> list[Problem]:
    """Reference, uniqueness and dependency problems in raw scene data, found tolerantly.

    Runs on the validated model and, when other fields are invalid, on the raw
    input, so these problems are reported in the same pass as field errors. Stops
    after ``limit`` + 1 problems.
    """
    problems: list[Problem] = []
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

    ground = data.get("ground")
    if isinstance(ground, Mapping):
        check_material(("ground", "material"), ground.get("material"))
    instances: list[tuple[tuple[str | int, ...], object]] = []
    for key, obj in _items(data.get("objects")):
        if len(problems) > limit:
            return problems
        check_material(("objects", key, "material"), obj.get("material"))
        instance = obj.get("instance_id")
        if type(instance) is int:
            instances.append((("objects", key, "instance_id"), instance))
    problems += duplicate_problems(
        instances,
        what="instance id",
        code=IssueCode.DUPLICATE_VALUE,
        limit=max(0, limit - len(problems)),
    )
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
    origin: GeodeticOrigin | None = Field(
        default=None,
        description="Geodetic position of the local frame's origin. Required when the sun is "
        "given by time.",
    )
    sun: Sun = Field(description="Sun position: explicit angles, or a UTC time with the origin.")
    ground: FlatGround = Field(description="The ground under the scene.")
    objects: dict[Id, SceneObject] = Field(
        default_factory=dict,
        max_length=MAX_OBJECTS,
        description="Objects keyed by object id (id rule). Kept sorted by id.",
        json_schema_extra=_table_schema,
    )
    materials: dict[Id, Material] = Field(
        min_length=1,
        max_length=MAX_MATERIALS,
        description="Materials keyed by material id (id rule). Kept sorted by id.",
        json_schema_extra=_table_schema,
    )

    @field_validator("materials", "objects")
    @classmethod
    def _sorted(cls, value: dict[str, Any]) -> dict[str, Any]:
        return dict(sorted(value.items()))

    @model_validator(mode="after")
    def _check_references(self) -> Self:
        raise_problems(scene_problems(self.model_dump()))
        return self

    @classmethod
    def raw_problems(cls, data: Mapping[str, Any], limit: int = 1000) -> list[Problem]:
        """Reference and uniqueness problems in raw data (see :func:`scene_problems`)."""
        return scene_problems(data, limit)

    def spec_warnings(self) -> list[Problem]:
        """A sun more than 80 degrees from the zenith."""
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
                )
            ]
        return []
