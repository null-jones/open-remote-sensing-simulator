"""What a caller may change about how a scene is built."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from orss.services.osm_scene import assumptions

_NAMEABLE = (
    "asphalt", "concrete", "concrete_paver", "brick_paver", "cobble", "gravel", "soil", "loam",
)  # fmt: skip


def _positive(
    value: dict[str, float], known: dict[str, assumptions.Assumed], most: float = 500
) -> dict[str, float]:
    for key, number in value.items():
        if key not in known:
            raise ValueError(f"has no entry {key[:40]!r}; the entries are {', '.join(known)}")
        if not assumptions.MIN_LINE_M <= number <= most:
            raise ValueError(
                f"{key}: must be from {assumptions.MIN_LINE_M:g} to {most:g} m, got {number!r}"
            )
    return value


class BuilderOptions(BaseModel):
    """Options of :func:`~orss.services.osm_scene.build_scene`; all have defaults."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    road_width_m: dict[str, float] = Field(default={}, description="By highway value.")
    water_width_m: dict[str, float] = Field(default={}, description="By waterway value.")
    building_height_m: dict[str, float] = Field(default={}, description="By building value.")
    lane_width_m: float = Field(default=assumptions.LANE_WIDTH_M.value, ge=2, le=5)
    level_height_m: float = Field(default=assumptions.LEVEL_HEIGHT_M.value, ge=2, le=6)
    pavement_width_m: float = Field(default=assumptions.PAVEMENT_WIDTH_M.value, ge=0.5, le=10)
    height_spread: float = Field(default=assumptions.HEIGHT_SPREAD.value, ge=0, le=0.5)
    assumed_pavements: bool = Field(
        default=False, description="Also draw pavements along streets that have no sidewalk tag."
    )
    grass: Literal["auto", "green", "mixed", "dry"] = Field(
        default="auto",
        description="auto: each mapped area of grass draws its own state, from the month, the "
        "latitude, the climate and how it is kept. green, mixed or dry: all grass is so.",
    )
    unmapped_ground: str = Field(default="auto", pattern="^(auto|grass|soil|paving)$")
    allow_empty: bool = Field(
        default=False, description="Return a scene of bare ground where nothing is mapped."
    )
    wear: float = Field(
        default=0.5, ge=0, le=1, description="0 new, 0.5 worn, 1 neglected: the roads' wear."
    )
    materials: dict[str, str] = Field(
        default={},
        description="The material of a surface, by family (asphalt, concrete, concrete_paver, "
        "brick_paver, cobble, gravel, soil, loam): a material class of the pack "
        "('pavement.concrete') or a spectral-library id ('slum:A002_sw'). Left out, each road "
        "and area draws a measured spectrum by age.",
    )
    pitched_roofs: bool = Field(
        default=True,
        description="Give houses without a mapped roof shape a pitched roof; false builds "
        "every roof flat.",
    )
    buildings: Literal["detailed", "plain"] = Field(
        default="detailed",
        description="detailed: houses with gabled or hipped roofs, eaves, chimneys, windows, "
        "doors and several wall colours. plain: flat or gabled boxes.",
    )
    glass_windows: bool = Field(
        default=False,
        description="Make the panes of detailed houses clear glass that mirrors sun and sky: it "
        "needs more samples (rare bright specks at the default 64) and traces the whole run in "
        "Python, which is slower. Left false, panes are dark and matt.",
    )
    car_parks: bool = Field(default=True, description="Lay out bays and cars in parking areas.")
    occupancy: float = Field(default=0.5, ge=0, le=1, description="Share of bays with a car.")
    assume_planting: bool = Field(
        default=False,
        description="Plant a strip between two rows of bays that touch back to back.",
    )
    greenery: float | Literal["typical", "off"] = Field(
        default="typical",
        description="Gardens, hedges, shrubs and street trees where the map has none. typical: "
        "the published share of vegetation for the kind of built-up area; a number from 0 to "
        "0.8: that share instead; off: none are invented.",
    )
    climate: Literal["forest", "grassland", "desert"] = Field(
        default="forest",
        description="The natural cover of the region: in grassland or desert towns are less green "
        "and grass is more often dry.",
    )
    month: int | None = Field(
        default=None,
        ge=1,
        le=12,
        description="The month the scene is drawn for, at its latitude (south of the equator the "
        "seasons are six months on): the state of grass, and bare deciduous trees in winter. "
        "Unset: early summer, in leaf.",
    )
    pixel_m: float = Field(
        default=0.2, ge=0.01, le=10, description="The ground pixel: level of detail of cars."
    )

    @field_validator("greenery")
    @classmethod
    def _share(cls, value: float | str) -> float | str:
        if isinstance(value, float) and not 0 <= value <= 0.8:
            raise ValueError(f"must be from 0 to 0.8, or 'typical' or 'off', got {value!r}")
        return value

    @field_validator("road_width_m")
    @classmethod
    def _roads(cls, value: dict[str, float]) -> dict[str, float]:
        return _positive(value, assumptions.ROAD_WIDTHS_M, assumptions.MAX_LINE_M)

    @field_validator("water_width_m")
    @classmethod
    def _water(cls, value: dict[str, float]) -> dict[str, float]:
        return _positive(value, assumptions.WATER_WIDTHS_M, assumptions.MAX_LINE_M)

    @field_validator("building_height_m")
    @classmethod
    def _buildings(cls, value: dict[str, float]) -> dict[str, float]:
        return _positive(value, assumptions.BUILDING_HEIGHTS_M)

    @field_validator("materials")
    @classmethod
    def _materials(cls, value: dict[str, str]) -> dict[str, str]:
        for key, name in value.items():
            if key not in _NAMEABLE:
                raise ValueError(
                    f"has no surface {key[:40]!r}; the surfaces are {', '.join(_NAMEABLE)}"
                )
            if not name or not name.strip():
                raise ValueError(f"{key}: give a material class or a spectral-library id")
        return value

    def road_width(self, key: str) -> float:
        return self.road_width_m.get(key, assumptions.ROAD_WIDTHS_M[key].value)

    def water_width(self, key: str) -> float:
        return self.water_width_m.get(key, assumptions.WATER_WIDTHS_M[key].value)

    def building_height(self, key: str) -> float:
        return self.building_height_m.get(key, assumptions.BUILDING_HEIGHTS_M[key].value)
