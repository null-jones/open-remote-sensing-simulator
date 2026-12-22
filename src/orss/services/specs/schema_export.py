"""JSON Schema for every spec document, for form generators, editors and LLMs.

One file per document kind, ``<kind>.schema.json`` (the four spec documents, the dataset
document and ``material_pack_build_request``), in JSON Schema draft 2020-12
as produced by pydantic in validation mode: titles (with units), descriptions,
enums (``enum``/``const``), bounds, defaults and the ``type`` discriminator of
every union are present, plus the cross-field rules JSON Schema can express
(unique outputs, exactly one of path or preset, surface pressure or elevation,
a time sun requires an origin). Output is deterministic byte for byte (key order
from the models, two-space indent, final newline), so the committed files in
``schemas/`` can be checked for staleness.

Writing is atomic per file (write a temporary file, then rename) and refuses
symbolic links in the output directory. Every failure is a
:class:`~orss.errors.SchemaExportError` with a one-line message.
"""

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from orss.errors import SchemaExportError
from orss.factory.spec import DatasetSpec
from orss.materials.request import BUILD_REQUEST_KIND, build_request_json_schema
from orss.services.specs.documents import SPEC_MODELS
from orss.specs.base import field_title

__all__ = [
    "JSON_SCHEMA_DIALECT",
    "SCHEMA_ID_BASE",
    "SCHEMA_KINDS",
    "SchemaCheck",
    "check_json_schemas",
    "export_json_schemas",
    "json_schema",
    "render_json_schemas",
    "schema_file_name",
    "stale_json_schemas",
]

JSON_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
SCHEMA_ID_BASE = "https://github.com/null-jones/open-remote-sensing-simulator/schemas/"
"""Prefix of each schema's ``$id``. An identifier, not necessarily a fetchable URL."""
SCHEMA_SUFFIX = ".schema.json"


def schema_file_name(kind: str) -> str:
    """File name of a kind's schema, for example ``scene.schema.json``."""
    return f"{kind}{SCHEMA_SUFFIX}"


def _add_titles(schema: dict[str, Any]) -> None:
    """Give every property a title (form label with unit)."""
    for definition in [schema, *schema.get("$defs", {}).values()]:
        properties = definition.get("properties", {})
        for name, prop in properties.items():
            # Pydantic leaves the title off fields that are a bare $ref to another model.
            prop.setdefault("title", field_title(name))


_MODELS = {**SPEC_MODELS, "dataset": DatasetSpec}
SCHEMA_KINDS = (*_MODELS, BUILD_REQUEST_KIND)
"""Every schema written: the spec document kinds and the dataset document, then the
material-pack build request (a JSON document, not a spec: it has no ``kind`` property and its
``schema_version`` is the string ``"1.0.0"``)."""


def json_schema(kind: str) -> dict[str, Any]:
    """The JSON Schema of one document kind (or of the material-pack build request)."""
    if kind == BUILD_REQUEST_KIND:
        return build_request_json_schema()
    model = _MODELS[kind]
    schema = model.model_json_schema(mode="validation")
    _add_titles(schema)
    return {
        "$schema": JSON_SCHEMA_DIALECT,
        "$id": SCHEMA_ID_BASE + schema_file_name(kind),
        **schema,
    }


def render_json_schemas() -> dict[str, str]:
    """Every schema as text, keyed by file name, in a fixed order."""
    return {
        schema_file_name(kind): json.dumps(json_schema(kind), indent=2, ensure_ascii=False) + "\n"
        for kind in SCHEMA_KINDS
    }


def _prepare_directory(out_dir: Path) -> None:
    if out_dir.is_symlink():
        raise SchemaExportError(f"{out_dir} is a symbolic link; give a real directory")
    if out_dir.exists() and not out_dir.is_dir():
        raise SchemaExportError(f"{out_dir} exists and is not a directory")
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SchemaExportError(f"cannot create {out_dir}: {exc.strerror or exc}") from None


def _write_atomic(path: Path, data: bytes) -> None:
    if path.is_symlink():
        raise SchemaExportError(f"{path} is a symbolic link; refusing to write through it")
    if path.exists() and not path.is_file():
        raise SchemaExportError(f"{path} exists and is not a regular file")
    try:
        handle, temporary = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
    except OSError as exc:
        raise SchemaExportError(f"cannot write in {path.parent}: {exc.strerror or exc}") from None
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        Path(temporary).replace(path)
    except OSError as exc:
        Path(temporary).unlink(missing_ok=True)
        raise SchemaExportError(f"cannot write {path}: {exc.strerror or exc}") from None


def export_json_schemas(out_dir: Path) -> list[Path]:
    """Write every schema into ``out_dir`` (created if needed); return the paths written.

    Raises :class:`~orss.errors.SchemaExportError` if the directory or a target
    file cannot be used.
    """
    _prepare_directory(out_dir)
    written = []
    for name, text in render_json_schemas().items():
        path = out_dir / name
        _write_atomic(path, text.encode("utf-8"))
        written.append(path)
    return written


@dataclass(frozen=True, slots=True)
class SchemaCheck:
    """Result of comparing a directory with the current schemas."""

    stale: tuple[str, ...]
    """Expected files that are missing or differ."""
    extra: tuple[str, ...]
    """``*.schema.json`` files that no document kind produces."""

    @property
    def ok(self) -> bool:
        """True when the directory holds exactly the current schemas."""
        return not self.stale and not self.extra


def check_json_schemas(out_dir: Path) -> SchemaCheck:
    """Compare ``out_dir`` with the current schemas without writing anything."""
    if out_dir.exists() and not out_dir.is_dir():
        raise SchemaExportError(f"{out_dir} exists and is not a directory")
    expected = render_json_schemas()
    stale = []
    for name, text in expected.items():
        path = out_dir / name
        try:
            current = path.read_bytes() if path.is_file() and not path.is_symlink() else None
        except OSError:
            current = None
        if current != text.encode("utf-8"):
            stale.append(name)
    extra = (
        sorted(p.name for p in out_dir.glob(f"*{SCHEMA_SUFFIX}") if p.name not in expected)
        if out_dir.is_dir()
        else []
    )
    return SchemaCheck(tuple(stale), tuple(extra))


def stale_json_schemas(out_dir: Path) -> list[str]:
    """Names of expected schema files in ``out_dir`` that are missing or differ."""
    return list(check_json_schemas(out_dir).stale)
