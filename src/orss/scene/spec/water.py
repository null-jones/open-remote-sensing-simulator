"""The optional ``water`` block of a scene document (ADR-0009, section 5; WP-8.3).

Only what the renderer does today is in: level clear water that only absorbs, over a bottom of
level zones. Everything else that ADR-0009 names (scattering and turbidity, algae, waves, scum,
tides, sloping or gridded depths, datums) is refused by name, never ignored.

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

__all__ = [
    "LOWEST_WAVELENGTH_NM",
    "MAX_BOTTOM_ZONES",
    "MAX_DEPTH_M",
    "WATER_PRESETS",
    "BottomZoneSpec",
    "ConstantDepth",
    "WaterBody",
    "WaterBottom",
    "WaterOutline",
]

WATER_PRESETS = ("pure_water",)
"""The presets that work today."""
PLANNED_PRESETS = ("clear_coast", "clear_lake", "coastal", "turbid_river", "bloom_lake")
MAX_BOTTOM_ZONES = 64
"""Most bottom zones of one water body."""
MAX_DEPTH_M = 10_000.0
LOWEST_WAVELENGTH_NM = 350.0
"""Shortest wavelength the water's optics are known at."""
_NOT_YET = "not there yet (water is level and clear and only absorbs light, ADR-0009). Remove it"
_NOT_YET_FIELDS = {
    "waves": "waves and wind",
    "scum": "surface scum",
    "content": "turbidity, sediment, algae and dissolved matter",
    "turbidity": "turbidity",
    "secchi_m": "turbidity",
    "salinity": "salt water",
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


class WaterBody(SpecModel):
    """A level body of clear water (ADR-0009). Absorption is the only thing it does to light so
    far: no scattering, waves, or walls."""

    preset: Literal["pure_water"] = Field(
        default="pure_water",
        description="Which water. 'pure_water': the optics of real, pure fresh water at 25 degC. "
        "So far only its absorption is simulated, not its own scattering, so results with it "
        "will change when scattering comes (WP-8.4). Below 700 nm its absorption is still "
        "illustrative, not measured.",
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
        preset = data.get("preset")
        if preset in PLANNED_PRESETS:
            raise_problems(
                [
                    Problem(
                        ("preset",),
                        IssueCode.NOT_YET_SUPPORTED,
                        f"the preset '{preset}' is water with particles or algae, which is "
                        "not there yet (no scattering so far): use 'pure_water'",
                        preset,
                    )
                ]
            )
        _not_yet(data, _NOT_YET_FIELDS)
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
