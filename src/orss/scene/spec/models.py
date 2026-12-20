"""Scene spec v0: what is on the ground, what it is made of, and where the sun is.

Frame: a local east-north-up (ENU) Cartesian frame in metres, x east, y north,
z up, with its origin on the ground plane (z = 0). When ``origin`` is given, the
frame's origin is that geodetic point. Azimuths are degrees clockwise from north
(north 0, east 90). Zenith angles are degrees from the local vertical.

Primitives are centred on their object's local origin; a cylinder's axis and a
plane's normal are along local +z. The transform scales, then rotates, then
translates.
"""

import difflib
from typing import Annotated, Any, Literal, Self

from pydantic import AllowInfNan, BeforeValidator, Field, Strict, field_validator, model_validator

from orss.services.specs.base import (
    FiniteFloat,
    Id,
    Metadata,
    Problem,
    RelativePath,
    SchemaVersion0,
    SpecModel,
    SpectrumId,
    StrictInt,
    UtcTimestamp,
    custom_error,
    duplicate_problems,
    fixed_length,
    raise_problems,
    suffix_extension,
)
from orss.services.specs.codes import IssueCode

__all__ = [
    "MAX_MATERIALS",
    "MAX_OBJECTS",
    "MAX_SPECTRUM_POINTS",
    "MESH_EXTENSIONS",
    "Box",
    "ConstantReflectance",
    "Cylinder",
    "GeodeticOrigin",
    "Geometry",
    "Ground",
    "LambertianBrdf",
    "LibraryReflectance",
    "Material",
    "Mesh",
    "Plane",
    "Reflectance",
    "SceneObject",
    "SceneSpec",
    "Sphere",
    "Sun",
    "SunAngles",
    "SunFromTime",
    "TabulatedReflectance",
    "Transform",
]

MAX_OBJECTS = 10_000
MAX_MATERIALS = 1_000
MAX_SPECTRUM_POINTS = 10_000
MAX_EXTENT_M = 1.0e6
"""Largest size or coordinate magnitude in metres (1000 km) in a local scene frame."""
MAX_INSTANCE_ID = 2**31 - 1
MESH_EXTENSIONS = (".obj", ".ply", ".gltf", ".glb")
"""Mesh file types a scene may reference."""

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
        le=90,
        description="Angle between the local vertical (+z) and the direction to the sun, "
        "in degrees. "
        "0 is overhead, 90 is on the horizon.",
    )
    solar_azimuth_deg: FiniteFloat = Field(
        ge=0,
        lt=360,
        description="Direction to the sun in degrees clockwise from north in the local "
        "east-north-up frame: 0 north, 90 east, 180 south, 270 west.",
    )


class SunFromTime(SpecModel):
    """The sun computed from the scene's geodetic ``origin`` and a UTC time.

    The angles are computed by a later stage; the scene must also have ``origin``.
    """

    type: Literal["time"] = Field(description="Selects this way of giving the sun.")
    time_utc: UtcTimestamp = Field(
        description="Acquisition instant in UTC, ISO 8601, for example '2024-06-21T10:30:00Z'. "
        "Solar zenith and azimuth (clockwise from north) are computed from it and the "
        "scene origin."
    )


Sun = Annotated[SunAngles | SunFromTime, Field(discriminator="type")]
"""Either explicit sun angles (``type: angles``) or a UTC time (``type: time``)."""


# --------------------------------------------------------------------------- materials


class LibraryReflectance(SpecModel):
    """Reflectance taken from a spectral library by id (resolved by a later stage)."""

    type: Literal["library"] = Field(description="Selects a spectral-library spectrum.")
    spectrum_id: SpectrumId = Field(
        description="Spectral-library id, for example 'usgs_splib07:...'. Opaque here; "
        "whether it exists is checked when material packs are built."
    )


class ConstantReflectance(SpecModel):
    """The same reflectance at every wavelength (a grey surface)."""

    type: Literal["constant"] = Field(description="Selects a spectrally flat reflectance.")
    reflectance: Fraction = Field(description="Reflectance as a fraction from 0 to 1.")


class TabulatedReflectance(SpecModel):
    """Reflectance given inline as a table; linearly interpolated between points."""

    type: Literal["tabulated"] = Field(description="Selects an inline table.")
    wavelength_nm: tuple[WavelengthNm, ...] = Field(
        min_length=2,
        max_length=MAX_SPECTRUM_POINTS,
        description="Wavelengths in nm, strictly increasing.",
    )
    reflectance: tuple[Fraction, ...] = Field(
        min_length=2,
        max_length=MAX_SPECTRUM_POINTS,
        description="Reflectance at each wavelength, as fractions from 0 to 1; same length as "
        "wavelength_nm.",
    )

    @model_validator(mode="after")
    def _check_table(self) -> Self:
        problems: list[Problem] = []
        if len(self.wavelength_nm) != len(self.reflectance):
            problems.append(
                Problem(
                    ("reflectance",),
                    IssueCode.LENGTH_MISMATCH,
                    f"must have one value per wavelength: wavelength_nm has "
                    f"{len(self.wavelength_nm)} values, reflectance has {len(self.reflectance)}",
                    len(self.reflectance),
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


Reflectance = Annotated[
    LibraryReflectance | ConstantReflectance | TabulatedReflectance, Field(discriminator="type")
]
"""A reflectance source: ``library``, ``constant`` or ``tabulated``."""


class LambertianBrdf(SpecModel):
    """Ideal diffuse reflection: radiance is the same in every direction."""

    type: Literal["lambertian"] = Field(
        description="BRDF model. Only 'lambertian' exists in v0; others will be added."
    )


class Material(SpecModel):
    """A surface material: a reflectance spectrum and an angular (BRDF) model."""

    reflectance: Reflectance = Field(description="Where the reflectance spectrum comes from.")
    brdf: LambertianBrdf = Field(
        default=LambertianBrdf(type="lambertian"),
        description="Angular reflectance model. Defaults to Lambertian.",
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
        extension = suffix_extension(value)
        if extension not in MESH_EXTENSIONS:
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
        description="Scale factors [x, y, z] along the object's own axes, each > 0 "
        "(dimensionless).",
    )


class SceneObject(SpecModel):
    """One placed object with its material and its labels."""

    id: Id = Field(description="Unique object id (id rule).")
    geometry: Geometry = Field(description="The object's shape.")
    transform: Transform = Field(
        default=Transform(), description="Placement; defaults to the identity."
    )
    material: Id = Field(description="Id of an entry in the scene's materials table.")
    semantic_class: Id = Field(
        description="Label class written to the class mask, for example 'vehicle' (id rule)."
    )
    instance_id: StrictInt = Field(
        ge=1,
        le=MAX_INSTANCE_ID,
        description="Value written to the instance mask; unique per scene. 0 is reserved for the "
        "ground.",
    )


class Ground(SpecModel):
    """The ground plane z = 0, extending under the whole scene. Its instance id is 0."""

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


def _suggest(name: str, choices: list[str]) -> str:
    match = difflib.get_close_matches(name, choices, n=1)
    return f"; did you mean {match[0]!r}?" if match else ""


class SceneSpec(SpecModel):
    """Scene spec v0: a flat ground, primitive or mesh objects, materials and the sun."""

    kind: Literal["scene"] = Field(description="Document kind; always 'scene'.")
    schema_version: SchemaVersion0 = Field(description="Version of the scene spec; 0.")
    metadata: Metadata = Field(default=Metadata(), description="Name, description and references.")
    origin: GeodeticOrigin | None = Field(
        default=None,
        description="Geodetic position of the local frame's origin. Required when the sun is "
        "given by time.",
    )
    sun: Sun = Field(description="Sun position: explicit angles, or a UTC time with the origin.")
    ground: Ground = Field(description="The ground plane z = 0.")
    objects: tuple[SceneObject, ...] = Field(
        default=(), max_length=MAX_OBJECTS, description="Objects placed in the scene."
    )
    materials: dict[Id, Material] = Field(
        min_length=1,
        max_length=MAX_MATERIALS,
        description="Named materials, keyed by material id (id rule). Kept sorted by id.",
        json_schema_extra=_table_schema,
    )

    @field_validator("materials")
    @classmethod
    def _sort_materials(cls, value: dict[str, Material]) -> dict[str, Material]:
        return dict(sorted(value.items()))

    @model_validator(mode="after")
    def _check_references(self) -> Self:
        problems: list[Problem] = []
        known = sorted(self.materials)
        listing = ", ".join(repr(k) for k in known[:20]) + (", ..." if len(known) > 20 else "")

        def check_material(path: tuple[str | int, ...], name: str) -> None:
            if name not in self.materials:
                problems.append(
                    Problem(
                        path,
                        IssueCode.UNKNOWN_REFERENCE,
                        f"material {name!r} is not in the materials table; defined materials are "
                        f"{listing}{_suggest(name, known)}",
                        name,
                    )
                )

        check_material(("ground", "material"), self.ground.material)
        for index, obj in enumerate(self.objects):
            check_material(("objects", index, "material"), obj.material)
        problems += duplicate_problems(
            (obj.id for obj in self.objects),
            path=lambda i: ("objects", i, "id"),
            what="object id",
        )
        problems += duplicate_problems(
            (obj.instance_id for obj in self.objects),
            path=lambda i: ("objects", i, "instance_id"),
            what="instance id",
            code=IssueCode.DUPLICATE_VALUE,
        )
        if isinstance(self.sun, SunFromTime) and self.origin is None:
            problems.append(
                Problem(
                    ("origin",),
                    IssueCode.MISSING_DEPENDENCY,
                    "is required when sun.type is 'time': the sun's angles are computed from the "
                    "time and this location; add origin {latitude_deg, longitude_deg} or give the "
                    "sun as type 'angles'",
                )
            )
        raise_problems(problems)
        return self
