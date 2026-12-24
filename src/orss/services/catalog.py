"""The static things an interface offers: JSON Schemas, presets and example documents.

Every interface (HTTP API, MCP server) looks them up here, so that a name that does not exist is
the same error everywhere (``unknown_schema``, ``unknown_preset``, ``unknown_example``). Names are
only ever compared with the known ones; nothing is resolved as a path from a caller's text.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict

import orss
from orss.errors import UnknownExampleError, UnknownPresetError, UnknownSchemaError
from orss.services._common import escape_text
from orss.services.specs.preset_catalog import PresetKind, list_presets, preset_file

__all__ = [
    "Example",
    "ExampleSummary",
    "PresetInfo",
    "PresetKind",
    "PresetText",
    "get_example",
    "get_preset",
    "get_schema",
    "list_all_presets",
    "list_examples",
    "schema_kinds",
]

_EXAMPLE_KINDS = {"scenes": "scene", "sensors": "sensor", "atmospheres": "atmosphere"}


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class PresetInfo(_Model):
    kind: Literal["sensor", "atmosphere"]
    id: str


class PresetText(PresetInfo):
    text: str
    nadir_gsd_m: float | None = None
    """For a sensor: the ground length of a pixel seen straight down from its own platform."""


class ExampleSummary(_Model):
    kind: str
    name: str
    path: str


class Example(ExampleSummary):
    text: str
    nadir_gsd_m: float | None = None
    """For a sensor: the ground length of a pixel seen straight down from its own platform."""


def _shown(value: object) -> str:
    return escape_text(repr(value), 100)


def _nadir_gsd_m(text: str, source: str) -> float:
    """A sensor's GSD at nadir: ``gsd_m`` itself, or for a frame camera altitude (m) x pixel
    pitch / focal length, as in :mod:`orss.services.geometry.camera`."""
    # Imported here: the models are heavy and listing presets or examples does not need them.
    from orss.instrument.spec.models import FramingCamera, SensorSpec
    from orss.services.specs.documents import load_text

    spec = load_text(text.encode("utf-8"), kind="sensor", source=source)
    sensor = cast(SensorSpec, spec)
    camera = sensor.camera
    if isinstance(camera, FramingCamera):
        return (
            sensor.platform.altitude_m
            * camera.pixel_pitch_um
            * 1e-6
            / (camera.focal_length_mm * 1e-3)
        )
    return camera.gsd_m


def schema_kinds() -> tuple[str, ...]:
    """The names :func:`get_schema` accepts."""
    # Imported here: the models are heavy and listing presets or examples does not need them.
    from orss.services.specs.schema_export import SCHEMA_KINDS

    return SCHEMA_KINDS


def get_schema(kind: str) -> dict[str, Any]:
    """The JSON Schema of one kind of document.

    Raises:
        UnknownSchemaError: ``kind`` is not one of :func:`schema_kinds`.
    """
    from orss.services.specs.schema_export import json_schema

    if kind not in schema_kinds():
        raise UnknownSchemaError(
            f"no schema {_shown(kind)}; schemas are {', '.join(schema_kinds())}"
        )
    return json_schema(kind)


def list_all_presets() -> tuple[PresetInfo, ...]:
    """Every sensor and atmosphere preset."""
    kinds: tuple[PresetKind, ...] = ("sensor", "atmosphere")
    return tuple(PresetInfo(kind=k, id=i) for k in kinds for i in list_presets(k))


def get_preset(kind: str, preset_id: str) -> PresetText:
    """One preset with its document text.

    Raises:
        UnknownPresetError: no such kind or id.
    """
    for info in list_all_presets():
        if (info.kind, info.id) == (kind, preset_id):
            text = preset_file(info.kind, info.id).read_text(encoding="utf-8")
            gsd = _nadir_gsd_m(text, f"preset:{info.id}") if info.kind == "sensor" else None
            return PresetText(kind=info.kind, id=info.id, text=text, nadir_gsd_m=gsd)
    known = ", ".join(f"{i.kind}/{i.id}" for i in list_all_presets())
    raise UnknownPresetError(f"no preset {_shown(kind)}/{_shown(preset_id)}; presets are {known}")


def _example_root() -> Path:
    package = Path(orss.__file__).parent
    bundled = package / "examples"  # in an installed wheel
    return bundled if bundled.is_dir() else package.parents[1] / "examples"


def _examples() -> Iterator[tuple[ExampleSummary, Path]]:
    root = _example_root()
    for path in sorted(root.rglob("*.yaml")):
        relative = path.relative_to(root)
        if len(relative.parts) == 1 and path.name.endswith(".run.yaml"):
            kind, name = "run", path.name.removesuffix(".run.yaml")
        elif len(relative.parts) == 2 and relative.parts[0] in _EXAMPLE_KINDS:
            kind, name = _EXAMPLE_KINDS[relative.parts[0]], path.stem
        else:
            continue
        yield ExampleSummary(kind=kind, name=name, path=relative.as_posix()), path


#: Files that ship and load by name but are not offered as examples: the release smoke test
#: needs a car park that runs without 3D models, so its cars are boxes.
_UNLISTED = frozenset({"car_park_demo.run.yaml", "scenes/car_park_demo.yaml"})


def list_examples() -> tuple[ExampleSummary, ...]:
    """The example documents shipped with ORSS (the repository's ``examples/``), but for the
    test scene."""
    return tuple(summary for summary, _ in _examples() if summary.path not in _UNLISTED)


def get_example(kind: str, name: str) -> Example:
    """One example with its text.

    Raises:
        UnknownExampleError: no such example.
    """
    for summary, path in _examples():
        if (summary.kind, summary.name) == (kind, name):
            text = path.read_text(encoding="utf-8")
            gsd = _nadir_gsd_m(text, f"example:{name}") if kind == "sensor" else None
            return Example(**summary.model_dump(), text=text, nadir_gsd_m=gsd)
    known = ", ".join(f"{s.kind}/{s.name}" for s in list_examples())
    raise UnknownExampleError(f"no example {_shown(kind)}/{_shown(name)}; examples are {known}")
