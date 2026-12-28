"""Server information, JSON Schemas, presets and example documents."""

from datetime import date
from typing import Annotated, Any

from fastapi import APIRouter, Query

import orss
from orss.api.context import ContextDep
from orss.api.models import Info, RendererInfo, SchemaList, WaterChoice
from orss.services.catalog import (
    Example,
    ExampleSummary,
    PresetInfo,
    PresetText,
    SensorEntry,
    get_example,
    get_preset,
    get_schema,
    list_all_presets,
    list_examples,
    list_sensors,
    schema_kinds,
)
from orss.services.renderer_state import renderer_state
from orss.services.run.plan import materials_problem
from orss.services.sunpath import SunPath, sun_path
from orss.services.water import (
    WaterDescription,
    WaterKinds,
    describe_water,
    water_kinds,
)

__all__ = ["API_VERSION", "router"]

API_VERSION = "1"
router = APIRouter()


@router.get("/info", operation_id="getInfo")
def info(context: ContextDep) -> Info:
    state = renderer_state()
    return Info(
        orss_version=orss.__version__,
        api_version=API_VERSION,
        materials_problem=materials_problem(),
        renderer=RendererInfo(
            can_simulate=state.can_simulate,
            code=state.code,
            message=state.message,
            command=state.command,
        ),
        can_quit=context.studio is not None,
    )


@router.get("/schemas", operation_id="listSchemas")
def schemas() -> SchemaList:
    return SchemaList(kinds=schema_kinds())


@router.get("/schemas/{kind}", operation_id="getSchema")
def schema(kind: str) -> dict[str, Any]:
    return get_schema(kind)


@router.get("/sensors", operation_id="listSensors")
def sensors() -> tuple[SensorEntry, ...]:
    """Every shipped sensor by name, for choosing one."""
    return list_sensors()


@router.get("/presets", operation_id="listPresets")
def presets() -> tuple[PresetInfo, ...]:
    return list_all_presets()


@router.get("/presets/{kind}/{preset_id}", operation_id="getPreset")
def preset(kind: str, preset_id: str) -> PresetText:
    return get_preset(kind, preset_id)


@router.get("/examples", operation_id="listExamples")
def examples() -> tuple[ExampleSummary, ...]:
    return list_examples()


@router.get("/examples/{kind}/{name}", operation_id="getExample")
def example(kind: str, name: str) -> Example:
    return get_example(kind, name)


@router.get("/sun-path", operation_id="getSunPath")
def path(
    day: Annotated[date, Query(alias="date", ge=date(1900, 1, 1), le=date(2200, 1, 1))],
    latitude_deg: Annotated[float, Query(ge=-90, le=90)],
    longitude_deg: Annotated[float, Query(ge=-180, le=360)],
) -> SunPath:
    return sun_path(day, latitude_deg, longitude_deg)


@router.get("/water/kinds", operation_id="listWaterKinds")
def waters() -> WaterKinds:
    """The waters a scene can have, each with a name and the colour of it deep."""
    return water_kinds()


@router.post("/water/describe", operation_id="describeWater")
def water(choice: WaterChoice) -> WaterDescription:
    """How far down you can see in a water, its amounts, and what the document would refuse of
    them. Nothing is saved."""
    return describe_water(**choice.model_dump())
