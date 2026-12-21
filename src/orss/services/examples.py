"""The example documents shipped with ORSS (the repository's ``examples/`` directory)."""

from collections.abc import Iterator
from pathlib import Path

from pydantic import BaseModel, ConfigDict

import orss

__all__ = ["Example", "ExampleSummary", "get_example", "list_examples"]

_KINDS = {"scenes": "scene", "sensors": "sensor", "atmospheres": "atmosphere"}


class ExampleSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str
    name: str
    path: str


class Example(ExampleSummary):
    text: str


def _root() -> Path:
    package = Path(orss.__file__).parent
    bundled = package / "examples"  # in an installed wheel
    return bundled if bundled.is_dir() else package.parents[1] / "examples"


def _files() -> Iterator[tuple[ExampleSummary, Path]]:
    root = _root()
    for path in sorted(root.rglob("*.yaml")):
        relative = path.relative_to(root)
        if len(relative.parts) == 1 and path.name.endswith(".run.yaml"):
            kind, name = "run", path.name.removesuffix(".run.yaml")
        elif len(relative.parts) == 2 and relative.parts[0] in _KINDS:
            kind, name = _KINDS[relative.parts[0]], path.stem
        else:
            continue
        yield ExampleSummary(kind=kind, name=name, path=relative.as_posix()), path


def list_examples() -> tuple[ExampleSummary, ...]:
    """Every example document, empty if this installation carries none."""
    return tuple(summary for summary, _ in _files())


def get_example(kind: str, name: str) -> Example | None:
    """One example with its text, or ``None``."""
    for summary, path in _files():
        if (summary.kind, summary.name) == (kind, name):
            return Example(**summary.model_dump(), text=path.read_text(encoding="utf-8"))
    return None
