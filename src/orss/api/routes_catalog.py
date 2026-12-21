"""Server information, JSON Schemas, presets and example documents."""

from typing import Any, Literal

from fastapi import APIRouter

import orss
from orss.api.errors import ApiError
from orss.api.models import Info, PresetInfo, PresetText, SchemaList
from orss.services.examples import Example, ExampleSummary, get_example, list_examples
from orss.services.specs.preset_catalog import list_presets, preset_file
from orss.services.specs.schema_export import SCHEMA_KINDS, json_schema

__all__ = ["API_VERSION", "router"]

API_VERSION = "1"
router = APIRouter()

PresetKind = Literal["sensor", "atmosphere"]


@router.get("/info", operation_id="getInfo")
def info() -> Info:
    return Info(orss_version=orss.__version__, api_version=API_VERSION)


@router.get("/schemas", operation_id="listSchemas")
def schemas() -> SchemaList:
    return SchemaList(kinds=SCHEMA_KINDS)


@router.get("/schemas/{kind}", operation_id="getSchema")
def schema(kind: str) -> dict[str, Any]:
    if kind not in SCHEMA_KINDS:
        raise ApiError(404, "unknown_schema", f"Schemas are: {', '.join(SCHEMA_KINDS)}.")
    return json_schema(kind)


@router.get("/presets", operation_id="listPresets")
def presets() -> tuple[PresetInfo, ...]:
    kinds: tuple[PresetKind, ...] = ("sensor", "atmosphere")
    return tuple(PresetInfo(kind=k, id=i) for k in kinds for i in list_presets(k))


@router.get("/presets/{kind}/{preset_id}", operation_id="getPreset")
def preset(kind: PresetKind, preset_id: str) -> PresetText:
    if preset_id not in list_presets(kind):
        raise ApiError(
            404, "unknown_preset", f"{kind} presets are: {', '.join(list_presets(kind))}."
        )
    text = preset_file(kind, preset_id).read_text(encoding="utf-8")
    return PresetText(kind=kind, id=preset_id, text=text)


@router.get("/examples", operation_id="listExamples")
def examples() -> tuple[ExampleSummary, ...]:
    return list_examples()


@router.get("/examples/{kind}/{name}", operation_id="getExample")
def example(kind: str, name: str) -> Example:
    found = get_example(kind, name)
    if found is None:
        raise ApiError(404, "unknown_example", "No such example; see /api/v1/examples.")
    return found
