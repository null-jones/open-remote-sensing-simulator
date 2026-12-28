"""An example project that nothing has been done with is opened again instead of making
another one like it.

Unused: it still has the name the example gives (or that with a number), no job of it is
recorded, nothing is in ``outputs/``, and every document is one the example wrote and nobody
has saved since.
"""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from orss.errors import OrssError
from orss.services.car_park_example import MESSAGE, NAME, SIMPLE_MESSAGE
from orss.services.jobs import JobRunner
from orss.services.projects import Workspace, document_history

__all__ = [
    "SHIPPED_MESSAGE",
    "ExampleDocument",
    "ExampleName",
    "ExampleProject",
    "example_projects",
    "unused_example",
]

ExampleName = Literal["car-park", "flat-site"]

#: The revision message of an example document copied from the shipped ones.
SHIPPED_MESSAGE = "From the shipped example"


class ExampleDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["sensor", "scene", "run"]
    name: str


class ExampleProject(BaseModel):
    """An example a client can make a project of."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: ExampleName
    name: str = Field(description="What the project is called.")
    description: str
    line: str = Field(description="A few words on what opens.")
    run: str = Field(description="The run document to open.")
    documents: tuple[ExampleDocument, ...] = Field(
        description="Shipped documents to save, in the order they refer to each other; empty "
        "where the server writes the documents (createCarParkExample)."
    )
    message: str = Field(description="Revision message to save each shipped document with.")


def _shipped(kind: Literal["sensor", "scene", "run"], name: str) -> ExampleDocument:
    return ExampleDocument(kind=kind, name=name)


#: The one definition of each example.
_EXAMPLES: dict[ExampleName, ExampleProject] = {
    "car-park": ExampleProject(
        key="car-park",
        name="Car park",
        description="A car park seen by a multispectral camera on a drone.",
        line="Parked cars, from a drone",
        run=NAME,
        documents=(),
        message=SHIPPED_MESSAGE,
    ),
    "flat-site": ExampleProject(
        key="flat-site",
        name="Flat site",
        description="Three grey panels on grass, seen by the drone camera.",
        line="Grey panels, from a drone",
        run="flat_site",
        documents=(
            _shipped("sensor", "uav_multispectral"),
            _shipped("scene", "flat_site"),
            _shipped("run", "flat_site"),
        ),
        message=SHIPPED_MESSAGE,
    ),
}


def example_projects() -> tuple[ExampleProject, ...]:
    """The examples, the one to start with first."""
    return tuple(_EXAMPLES.values())


def unused_example(workspace: Workspace, runner: JobRunner, which: ExampleName) -> str | None:
    """The slug of the newest unused project of example ``which``, or ``None``.

    Raises:
        ValueError: ``which`` is not an example.
    """
    if which not in _EXAMPLES:
        raise ValueError(f"which must be one of {', '.join(_EXAMPLES)}; got {which!r}")
    example = _EXAMPLES[which]
    name, run = example.name, example.run
    # what writes the example saves with these
    messages = frozenset({example.message} if example.documents else {MESSAGE, SIMPLE_MESSAGE})
    named = re.compile(rf"{re.escape(name)}( \d+)?")
    projects = workspace.list(limit=1000).projects
    for project in sorted(projects, key=lambda p: p.created_utc, reverse=True):
        slug = project.slug
        if slug is None or not named.fullmatch(project.name):
            continue
        try:
            if _unused(workspace, runner, slug, run, messages):
                return slug
        except OrssError:  # a damaged or vanished project is not one to open
            continue
    return None


def _unused(
    workspace: Workspace, runner: JobRunner, slug: str, run: str, messages: frozenset[str]
) -> bool:
    found = workspace.describe(slug)
    if found.outputs_entries or found.problems:
        return False
    if ("run", run) not in {(d.kind, d.name) for d in found.documents}:
        return False
    if runner.list_jobs(project=slug, limit=1).jobs:
        return False
    root = workspace.path(slug)
    for document in found.documents:
        history = document_history(root, document.kind, document.name, limit=10)
        if any(r.message not in messages or r.author != "studio" for r in history.revisions):
            return False
    return True
