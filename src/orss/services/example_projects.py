"""An example project that nothing has been done with is opened again instead of making
another one like it.

Unused: it still has the name the example gives (or that with a number), no job of it is
recorded, nothing is in ``outputs/``, and every document is one the example wrote and nobody
has saved since.
"""

import re
from typing import Literal

from orss.errors import OrssError
from orss.services.car_park_example import MESSAGE, NAME, SIMPLE_MESSAGE
from orss.services.jobs import JobRunner
from orss.services.projects import Workspace, document_history

__all__ = ["SHIPPED_MESSAGE", "ExampleName", "unused_example"]

ExampleName = Literal["car-park", "flat-site"]

#: The revision message of an example document copied from the shipped ones.
SHIPPED_MESSAGE = "From the shipped example"

#: Of each example: the project name it gives, its run document, and the messages it saves with.
_EXAMPLES: dict[str, tuple[str, str, frozenset[str]]] = {
    "car-park": ("Car park", NAME, frozenset({MESSAGE, SIMPLE_MESSAGE})),
    "flat-site": ("Flat site", "flat_site_sentinel2", frozenset({SHIPPED_MESSAGE})),
}


def unused_example(workspace: Workspace, runner: JobRunner, which: ExampleName) -> str | None:
    """The slug of the newest unused project of example ``which``, or ``None``.

    Raises:
        ValueError: ``which`` is not an example.
    """
    if which not in _EXAMPLES:
        raise ValueError(f"which must be one of {', '.join(_EXAMPLES)}; got {which!r}")
    name, run, messages = _EXAMPLES[which]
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
