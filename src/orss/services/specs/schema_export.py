"""JSON Schema for every spec document, for form generators, editors and LLMs.

One file per document kind, ``<kind>.schema.json``, in JSON Schema draft 2020-12
as produced by pydantic in validation mode: titles, descriptions, enums
(``enum``/``const``), bounds, defaults and the ``type`` discriminator of every
union are present. Output is deterministic byte for byte (fixed key order from
the models, two-space indent, final newline), so the committed files in
``schemas/`` can be checked for staleness.

The schemas describe shape and single-field bounds. Cross-field rules (for
example that every material reference is defined) are enforced only by ORSS
validation, whose issues say what to change.
"""

import json
from pathlib import Path
from typing import Any

from orss.services.specs.base import field_title
from orss.services.specs.documents import SPEC_MODELS

__all__ = [
    "JSON_SCHEMA_DIALECT",
    "SCHEMA_ID_BASE",
    "export_json_schemas",
    "json_schema",
    "render_json_schemas",
    "schema_file_name",
    "stale_json_schemas",
]

JSON_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
SCHEMA_ID_BASE = "https://github.com/null-jones/open-remote-sensing-simulator/schemas/"
"""Prefix of each schema's ``$id``. An identifier, not necessarily a fetchable URL."""


def schema_file_name(kind: str) -> str:
    """File name of a kind's schema, for example ``scene.schema.json``."""
    return f"{kind}.schema.json"


def json_schema(kind: str) -> dict[str, Any]:
    """The JSON Schema of one document kind."""
    model = SPEC_MODELS[kind]
    schema = model.model_json_schema(mode="validation")
    for definition in [schema, *schema.get("$defs", {}).values()]:
        for name, prop in definition.get("properties", {}).items():
            # Pydantic leaves the title off fields that are a bare $ref to another model.
            prop.setdefault("title", field_title(name))
    return {
        "$schema": JSON_SCHEMA_DIALECT,
        "$id": SCHEMA_ID_BASE + schema_file_name(kind),
        **schema,
    }


def render_json_schemas() -> dict[str, str]:
    """Every schema as text, keyed by file name, in a fixed order."""
    return {
        schema_file_name(kind): json.dumps(json_schema(kind), indent=2, ensure_ascii=False) + "\n"
        for kind in SPEC_MODELS
    }


def export_json_schemas(out_dir: Path) -> list[Path]:
    """Write every schema into ``out_dir`` (created if needed); return the paths written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, text in render_json_schemas().items():
        path = out_dir / name
        path.write_bytes(text.encode("utf-8"))
        written.append(path)
    return written


def stale_json_schemas(out_dir: Path) -> list[str]:
    """Names of schema files in ``out_dir`` that are missing or differ from the models."""
    stale = []
    for name, text in render_json_schemas().items():
        path = out_dir / name
        if not path.is_file() or path.read_bytes() != text.encode("utf-8"):
            stale.append(name)
    return stale
