"""The optional ``water`` block of a scene document (ADR-0009, section 5; WP-8.3).

Only what the renderer does today is in: level water, pure or with minerals, algae,
cyanobacteria and dissolved matter in it (WP-8.5a), the same at every depth, over a bottom of
level zones. Everything else that ADR-0009 names (waves, scum, tides, sloping or gridded depths,
datums, layers in depth) is refused by name, never ignored.

Water is level. Depths are metres below :attr:`WaterBody.level_m`; where there is an outline
that level is the ground, z = 0, and outside the outline there is ordinary ground.
"""

from collections.abc import Mapping
from typing import Annotated, Any, Literal, Self

from pydantic import Field, model_validator

from orss.scene.spec.surfaces import MAX_AREAS, MAX_MASK_CORNERS, AreaShape
from orss.specs.base import (
    FiniteFloat,
    Id,
    Problem,
    SpecModel,
    raise_problems,
)
from orss.specs.codes import IssueCode
from orss.specs.hashing import NEW_FIELD, Added

__all__ = [
    "LOWEST_WAVELENGTH_NM",
    "MAX_BOTTOM_ZONES",
    "MAX_DEPTH_M",
    "WATER_PRESETS",
    "BottomZoneSpec",
    "ConstantDepth",
    "Cyanobacteria",
    "WaterBody",
    "WaterBottom",
    "WaterContent",
    "WaterOutline",
    "WaterPreset",
]

WaterPreset = Literal[
    "pure_water",
    "clear_sea",
    "coastal",
    "river_mouth",
    "green_lake",
    "cyanobacteria_bloom",
    "bog_lake",
]

PRESET_CONTENT: dict[str, dict[str, Any]] = {
    "pure_water": {},
    "clear_sea": {
        "salinity": "sea",
        "content": {"chlorophyll_mg_m3": 0.1, "dissolved_440_per_m": 0.01},
    },
    "coastal": {
        "salinity": "sea",
        "content": {"chlorophyll_mg_m3": 1.0, "minerals_mg_l": 1.0, "dissolved_440_per_m": 0.1},
    },
    "river_mouth": {
        "salinity": "fresh",
        "content": {"minerals_mg_l": 50.0, "chlorophyll_mg_m3": 5.0, "dissolved_440_per_m": 1.0},
    },
    "green_lake": {
        "salinity": "fresh",
        "content": {"chlorophyll_mg_m3": 25.0, "minerals_mg_l": 8.0, "dissolved_440_per_m": 0.8},
    },
    "cyanobacteria_bloom": {
        "salinity": "fresh",
        "content": {
            "cyanobacteria": {"chlorophyll_mg_m3": 100.0},
            "minerals_mg_l": 5.0,
            "dissolved_440_per_m": 1.0,
        },
    },
    "bog_lake": {
        "salinity": "fresh",
        "content": {"dissolved_440_per_m": 8.0, "chlorophyll_mg_m3": 3.0, "minerals_mg_l": 1.0},
    },
}
"""What each preset stands for: the fields it fills where the document leaves them out. Chosen
by ORSS as typical of such waters, not measured on any one of them."""
WATER_PRESETS = tuple(PRESET_CONTENT)
"""The presets."""
MAX_BOTTOM_ZONES = 64
"""Most bottom zones of one water body."""
MAX_DEPTH_M = 10_000.0
LOWEST_WAVELENGTH_NM = 350.0
"""Shortest wavelength the water's optics are known at."""
_NOT_YET = "not there yet (water is level and the same at every depth, ADR-0009). Remove it"
_NOT_YET_FIELDS = {
    "waves": "waves and wind",
    "scum": "surface scum",
    "turbidity": "a turbidity in NTU (give what makes the water cloudy in content)",
    "secchi_m": "a Secchi depth as input (give content.minerals_mg_l; the run says the Secchi "
    "depth)",
    "layers": "layers in depth",
    "tide_m": "tides (give level_m)",
    "datum": "vertical datums",
    "datum_offset_m": "vertical datums",
    "optics": "custom absorption and scattering",
}


def _not_yet(data: object, names: Mapping[str, str], where: tuple[str, ...] = ()) -> None:
    if not isinstance(data, Mapping):
        return
    raise_problems(
        [
            Problem((*where, key), IssueCode.NOT_YET_SUPPORTED, f"{names[key]}: {_NOT_YET}")
            for key in data
            if key in names
        ]
    )


_OTHER_NAMES = {
    "turbid_river": "write preset: river_mouth",
    "clear_lake": "write preset: clear_sea with salinity: fresh",
}
_IN_CONTENT = (
    "minerals_mg_l",
    "chlorophyll_mg_m3",
    "cyanobacteria",
    "phycocyanin_mg_m3",
    "dissolved_440_per_m",
    "minerals_backscatter_fraction",
)


def _corners(areas: tuple[AreaShape, ...]) -> int:
    return sum(len(a.outer_m) + sum(len(h) for h in a.holes_m) for a in areas)


class ConstantDepth(SpecModel):
    """One depth over the whole water body (where no zone is shallower)."""

    type: Literal["constant"] = Field(default="constant", description="Selects this depth.")
    depth_m: Annotated[
        FiniteFloat,
        Field(
            gt=0,
            le=MAX_DEPTH_M,
            description="Depth of the bottom below the water level, m, above 0. A place with "
            "no water is ground: leave it out of the water's outline.",
        ),
    ]

    @model_validator(mode="before")
    @classmethod
    def _later_kinds(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and data.get("type") in ("slope", "grid"):
            raise_problems(
                [
                    Problem(
                        ("type",),
                        IssueCode.NOT_YET_SUPPORTED,
                        f"'{data['type']}' depths: not there yet. Use a number (or "
                        "{type: constant, depth_m: ...}) and bottom.zones for level steps",
                        data["type"],
                    )
                ]
            )
        return data


def _depth_schema(schema: dict[str, Any]) -> None:
    """Publish the number shorthand beside the depth object."""
    ref = {key: schema.pop(key) for key in ("$ref", "allOf") if key in schema}
    schema["anyOf"] = [{"type": "number", "exclusiveMinimum": 0, "maximum": MAX_DEPTH_M}, ref]


class BottomZoneSpec(SpecModel):
    """A level step of the bottom, shallower than the rest."""

    depth_m: Annotated[
        FiniteFloat,
        Field(
            gt=0,
            le=MAX_DEPTH_M,
            description="Depth of this part below the water level, m, above 0 and not more "
            "than bottom.depth. A place with no water is ground: leave it out of the outline.",
        ),
    ]
    material: Id | None = Field(
        default=None,
        description="Material of the bottom here (an id of materials, plain or layered); "
        "default: that of bottom.material.",
    )
    areas: tuple[AreaShape, ...] = Field(
        min_length=1,
        max_length=MAX_AREAS,
        description="Where this step is, seen from above (metres east and north). Zones may "
        "touch but not overlap. There are no upright faces between steps.",
    )


class WaterBottom(SpecModel):
    """The bottom: one depth for the whole body, and level zones that are shallower."""

    depth: ConstantDepth = Field(
        description="The deepest part, which is everywhere no zone is: metres, or "
        "{type: constant, depth_m: ...}.",
        json_schema_extra=_depth_schema,
    )
    material: Id | None = Field(
        default=None,
        description="Material of the bottom (an id of materials, plain or layered, matt); "
        "default: the ground's.",
    )
    zones: tuple[BottomZoneSpec, ...] = Field(
        default=(),
        max_length=MAX_BOTTOM_ZONES,
        description="Level steps, each shallower than depth.",
    )

    @model_validator(mode="before")
    @classmethod
    def _shorthand(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            depth = data.get("depth")
            if isinstance(depth, int | float) and not isinstance(depth, bool):
                data = {**data, "depth": {"type": "constant", "depth_m": depth}}
        return data

    @model_validator(mode="after")
    def _steps(self) -> Self:
        problems = [
            Problem(
                ("zones", i, "depth_m"),
                IssueCode.INVALID_RANGE,
                f"is deeper than the rest of the bottom ({self.depth.depth_m:g} m), which must "
                "be the deepest: make bottom.depth at least as deep, or this zone shallower",
                zone.depth_m,
            )
            for i, zone in enumerate(self.zones)
            if zone.depth_m > self.depth.depth_m
        ]
        if sum(_corners(z.areas) for z in self.zones) > MAX_MASK_CORNERS:
            problems.append(
                Problem(
                    ("zones",),
                    IssueCode.TOO_MANY,
                    f"the zones have too many corners; at most {MAX_MASK_CORNERS} together: "
                    "simplify the outlines",
                )
            )
        raise_problems(problems)
        return self


class WaterOutline(SpecModel):
    """Where the water is, seen from above; without it, everywhere."""

    areas: tuple[AreaShape, ...] = Field(
        min_length=1,
        max_length=MAX_AREAS,
        description="Outlines of the water (metres east and north), which may overlap. Holes "
        "are islands.",
    )

    @model_validator(mode="after")
    def _size(self) -> Self:
        if _corners(self.areas) > MAX_MASK_CORNERS:
            raise_problems(
                [
                    Problem(
                        ("areas",),
                        IssueCode.TOO_MANY,
                        f"the outline has too many corners; at most {MAX_MASK_CORNERS}: "
                        "simplify it",
                    )
                ]
            )
        return self


def _amount(high: float, description: str) -> Any:
    return Field(ge=0, le=high, description=description)


class Cyanobacteria(SpecModel):
    """Blue-green algae with gas vacuoles, which scatter strongly backwards."""

    chlorophyll_mg_m3: Annotated[
        FiniteFloat,
        Added(NEW_FIELD, neutral=0.0),
        _amount(
            2000,
            "Chlorophyll-a of the cyanobacteria, mg/m3, 0 to 2000 (above 500: a surface scum "
            "forms, which is not modelled). Lake blooms have 20 to 500.",
        ),
    ] = 0.0
    phycocyanin_mg_m3: Annotated[
        Annotated[FiniteFloat, Field(ge=0, le=5000)] | None, Added(NEW_FIELD, neutral=None)
    ] = Field(
        default=None,
        description="Their phycocyanin, the blue pigment, mg/m3, 0 to 5000; default: as the "
        "measured culture has for that chlorophyll (about 1.5 times it, an estimate).",
    )


class WaterContent(SpecModel):
    """What is in the water, the same at every depth. Everything adds up; all of it 0 is pure
    water."""

    minerals_mg_l: Annotated[
        FiniteFloat,
        Added(NEW_FIELD, neutral=0.0),
        _amount(
            1000,
            "Suspended minerals (sediment), mg/L, 0 to 1000 (fits end near 100). Clear sea "
            "under 0.5, coast 1 to 10, a river in flood above 50.",
        ),
    ] = 0.0
    minerals_backscatter_fraction: Annotated[
        FiniteFloat,
        Added(NEW_FIELD, neutral=0.018),
        Field(
            ge=0.002,
            le=0.05,
            description="Share of the minerals' scattering that goes backwards, 0.002 to 0.05.",
        ),
    ] = 0.018
    chlorophyll_mg_m3: Annotated[
        FiniteFloat,
        Added(NEW_FIELD, neutral=0.0),
        _amount(
            1000,
            "Chlorophyll-a of algae (not cyanobacteria), mg/m3, 0 to 1000 (fits end near 25). "
            "Open sea 0.05 to 0.5, coast 1 to 10, a green lake 10 to 100.",
        ),
    ] = 0.0
    cyanobacteria: Annotated[Cyanobacteria | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None, description="Cyanobacteria; default: none."
    )
    dissolved_440_per_m: Annotated[
        FiniteFloat,
        Added(NEW_FIELD, neutral=0.0),
        _amount(
            100,
            "Absorption of coloured dissolved organic matter at 440 nm, 1/m, 0 to 100. Sea "
            "0.01 to 0.3, lake 0.3 to 3, brown bog water 5 to 20.",
        ),
    ] = 0.0


def _filled(preset: Mapping[str, Any], data: Mapping[str, Any]) -> dict[str, Any]:
    """``data`` with every field of ``preset`` that it leaves out."""
    out = dict(data)
    for key, value in preset.items():
        if key not in out:
            out[key] = value
        elif isinstance(value, Mapping) and isinstance(out[key], Mapping):
            out[key] = _filled(value, out[key])
    return out


class WaterBody(SpecModel):
    """A level body of water (ADR-0009): pure, or with minerals, algae, cyanobacteria and
    dissolved matter in it, the same at every depth. No waves or walls."""

    preset: WaterPreset = Field(
        default="pure_water",
        description="Which water. A preset fills salinity and content where the document "
        "leaves them out; a value that is given stays. 'pure_water': real, pure water, which "
        "scatters a little and has no turbidity (its absorption below 700 nm is illustrative). "
        "'clear_sea': "
        "open blue sea. 'coastal': a little sediment and algae. 'river_mouth': yellow-brown with "
        "sediment. 'green_lake': rich in algae. 'cyanobacteria_bloom': a lake in bloom. "
        "'bog_lake': brown with dissolved matter.",
    )
    salinity: Annotated[Literal["fresh", "sea"], Added(NEW_FIELD, neutral="fresh")] = Field(
        default="fresh",
        description="'sea' or 'fresh' water: salt water scatters 30 % more. Its absorption is "
        "that of pure water.",
    )
    content: Annotated[WaterContent | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        description="What is in the water; default: nothing, or what the preset says. Its "
        "absorption below 700 nm rests on the illustrative absorption of pure water.",
    )
    outline: WaterOutline | None = Field(
        default=None,
        description="Where the water is; without it, everywhere (the ground plane is then all "
        "water surface).",
    )
    level_m: Annotated[
        FiniteFloat,
        Field(
            ge=-10_000,
            le=10_000,
            description="Height of the water surface, m. With an outline it must be 0, the "
            "ground beside the water.",
        ),
    ] = 0.0
    bottom: WaterBottom = Field(description="Depth and material of the bottom.")

    @model_validator(mode="before")
    @classmethod
    def _later_parts(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        # null beside a preset is the same as not written
        data = {k: v for k, v in data.items() if v is not None or k not in ("content", "salinity")}
        _not_yet(data, _NOT_YET_FIELDS)
        raise_problems(
            [
                Problem(
                    (key,),
                    IssueCode.CONFLICTING_FIELDS,
                    f"belongs in water.content: write content: {{{key}: ...}}",
                )
                for key in data
                if key in _IN_CONTENT
            ]
        )
        preset = data.get("preset")
        if isinstance(preset, str) and preset in _OTHER_NAMES:
            raise_problems(
                [
                    Problem(
                        ("preset",),
                        IssueCode.INVALID_VALUE,
                        f"there is no preset {preset!r}: {_OTHER_NAMES[preset]}. The presets "
                        f"are {', '.join(WATER_PRESETS)}",
                        preset,
                    )
                ]
            )
        if isinstance(preset, str) and preset in PRESET_CONTENT:
            data = _filled(PRESET_CONTENT[preset], data)
        return data

    @model_validator(mode="after")
    def _level(self) -> Self:
        if self.outline is not None and self.level_m != 0:
            raise_problems(
                [
                    Problem(
                        ("level_m",),
                        IssueCode.CONFLICTING_FIELDS,
                        "must be 0 with an outline, the level of the ground beside the water "
                        "(walls above the water are not modelled): remove level_m",
                        self.level_m,
                    )
                ]
            )
        return self
