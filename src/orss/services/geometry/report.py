"""One saved run, checked and tied to the revisions it was checked at.

:func:`report_run` is what an interface shows for a run document: the summary, the geometry
problems with where each named object is written in the scene document, a text form of both,
and a key that changes whenever anything the plan picture is drawn from changes.
"""

import hashlib
import json
import os
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

import orss
from orss.errors import OrssError, RevisionConflictError
from orss.scene.spec.models import ScatterChoice, SceneObject
from orss.services.geometry.advice import framing, sun_limit
from orss.services.geometry.models import (
    Framing,
    GeometryProblem,
    ObjectCounts,
    Qualities,
    RunSummary,
    SunLimit,
)
from orss.services.geometry.run import (
    RunCheck,
    check_project_run,
    materials_needed_problem,
    missing_models_of,
    run_qualities,
    with_disk_warning,
)
from orss.services.geometry.text import render_check
from orss.services.projects import IssueInfo, RunSnapshot, get_document, snapshot_run

__all__ = [
    "LocatedProblem",
    "ObjectSource",
    "PinnedInput",
    "RunReport",
    "report_run",
    "run_report",
]

_ATTEMPTS = 3


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class PinnedInput(_Model):
    """What the run used for its scene, sensor or atmosphere."""

    kind: str
    reference: str
    """The path or preset id as the run writes it."""
    name: str | None
    """The document's name; null for a preset."""
    revision: int | None


class ObjectSource(_Model):
    """Where an object of the expanded scene is written in the scene document."""

    id: str
    section: str | None
    """``objects`` or ``scatter``; null if the object was not found in the text."""
    key: str | None
    """The entry's id: a scatter copy is written under its scatter entry."""
    line: int | None
    """Line of the entry in the scene document's text, from 1."""


class LocatedProblem(_Model):
    code: str
    message: str
    count: int
    objects: tuple[ObjectSource, ...] = ()


class RunReport(_Model):
    """A run's summary and geometry checks at the revisions in ``inputs``."""

    run: str
    revision: int
    inputs: tuple[PinnedInput, ...]
    summary: RunSummary
    counts: ObjectCounts
    problems: tuple[LocatedProblem, ...] = ()
    partly_in_view: tuple[ObjectSource, ...] = ()
    """``counts.partly_in_view_names`` (the first few), with where each is written."""
    notes: tuple[str, ...] = ()
    terrain: str | None = None
    """The terrain the plan picture shows, in words; null on flat ground."""
    warnings: tuple[IssueInfo, ...] = ()
    """Warnings of the documents themselves."""
    simple_shapes: bool = False
    """Some vehicle of the scene is a solid and not a model."""
    framing: Framing | None = None
    """A scene small in the image, with the crop that would fit it; or an image cut so."""
    sun_limit: SunLimit | None = None
    """A sun too low for the atmosphere, with the nearest time it is high enough."""
    materials_problem: str | None = None
    """The run takes spectra from a material pack and no usable one is configured, so it
    cannot be simulated: why, in a phrase."""
    qualities: Qualities
    """``preview`` and ``full``: each ``can_run``, with the ``reason`` if not."""
    text: str
    """The summary and problems as short plain text."""
    key: str = Field(description="Changes when the plan picture may have changed.")


_Place = tuple[str, str, int]  # section, entry id, line


def _lines(text: str) -> dict[tuple[str, str], _Place]:
    """Where every entry of ``objects`` and ``scatter`` is written in a scene document's
    text, by ``(section, id)``; a ``("group", id)`` is at its first member."""
    found: dict[tuple[str, str], _Place] = {}
    root = yaml.compose(text, Loader=yaml.SafeLoader)
    if not isinstance(root, yaml.MappingNode):
        return found
    for section, body in root.value:
        if section.value in ("objects", "scatter") and isinstance(body, yaml.MappingNode):
            for key, entry in body.value:
                place = (str(section.value), str(key.value), key.start_mark.line + 1)
                found[(place[0], place[1])] = place
                if isinstance(entry, yaml.MappingNode):
                    for field, value in entry.value:
                        if field.value == "group":
                            found.setdefault(("group", str(value.value)), place)
    return found


def _sources(
    names: tuple[str, ...], lines: dict[tuple[str, str], _Place]
) -> tuple[ObjectSource, ...]:
    sources = []
    for name in names:
        # A scatter copy is called "<entry>-0001"; a problem may name a group.
        places = (
            ("objects", name),
            ("scatter", name),
            ("group", name),
            ("scatter", name.rpartition("-")[0]),
        )
        section, key, line = next((lines[p] for p in places if p in lines), (None, None, None))
        sources.append(ObjectSource(id=name, section=section, key=key, line=line))
    return tuple(sources)


def _locate(problem: GeometryProblem, lines: dict[tuple[str, str], _Place]) -> LocatedProblem:
    return LocatedProblem(
        code=problem.code,
        message=problem.message,
        count=problem.count,
        objects=_sources(problem.objects, lines),
    )


def _simple_shapes(check: RunCheck) -> bool:
    """Whether a vehicle of the scene is a solid rather than a model, whatever wrote it."""
    expansion = check.bundle.expansion
    kinds: list[SceneObject | ScatterChoice] = list(expansion.written.objects.values())
    kinds += [choice for _, choice in expansion.used_choices()]
    return any(o.semantic_class == "vehicle" and o.geometry.type != "mesh" for o in kinds)


def _revisions(snapshot: RunSnapshot) -> list[str]:
    pins = (snapshot.scene, snapshot.sensor, snapshot.atmosphere)
    return [snapshot.run.revision_id] + [
        p.reference if p.revision is None else p.revision.revision_id for p in pins
    ]


def report_run(root: str | os.PathLike[str], run_name: str) -> tuple[RunReport, RunCheck]:
    """The report of a saved run and the check it came from (whose ``plan_png()`` draws the
    plan of the same revisions). A run too large to simulate is still reported; ``qualities``
    says which quality can run.

    Raises:
        DocumentNotFoundError, SpecValidationError: as
            :func:`~orss.services.geometry.check_project_run`.
        RevisionConflictError: the documents kept changing; try again.
    """
    for _ in range(_ATTEMPTS):
        snapshot = snapshot_run(root, run_name)
        check = check_project_run(root, run_name)
        check = with_disk_warning(check, Path(root) / "outputs")
        if _revisions(snapshot_run(root, run_name)) == _revisions(snapshot):
            break
    else:
        raise RevisionConflictError("the documents of the run kept changing; try again")

    inputs = []
    lines: dict[tuple[str, str], _Place] = {}
    for pin in (snapshot.scene, snapshot.sensor, snapshot.atmosphere):
        name = None
        if pin.revision is not None:
            name = pin.revision.name
            if pin.kind == "scene":
                text = get_document(root, "scene", name, revision=pin.revision.revision_id).text
                try:
                    lines = _lines(text)
                except yaml.YAMLError as exc:  # pragma: no cover - the text was validated
                    raise OrssError(f"the scene could not be read: {exc}") from None
        inputs.append(
            PinnedInput(
                kind=pin.kind,
                reference=pin.reference,
                name=name,
                revision=None if pin.revision is None else pin.revision.number,
            )
        )
    meshes = sorted((k, repr(v)) for k, v in check.mesh_bounds.items())
    key = json.dumps([orss.__version__, _revisions(snapshot), meshes])
    report = RunReport(
        run=run_name,
        revision=snapshot.run.number,
        inputs=tuple(inputs),
        summary=check.summary,
        counts=check.geometry.counts,
        problems=tuple(_locate(p, lines) for p in check.geometry.problems),
        partly_in_view=_sources(check.geometry.counts.partly_in_view_names, lines),
        notes=check.geometry.notes,
        terrain=check.terrain_text(),
        warnings=tuple(
            IssueInfo.from_issue(i) for i in (*missing_models_of(check), *check.warnings)
        ),
        text=render_check(check),
        framing=framing(check),
        sun_limit=sun_limit(check),
        materials_problem=materials_needed_problem(check),
        simple_shapes=_simple_shapes(check),
        qualities=run_qualities(check, Path(root) / "outputs"),
        key=hashlib.sha256(key.encode()).hexdigest()[:32],
    )
    return report, check


def run_report(root: str | os.PathLike[str], run_name: str) -> RunReport:
    """:func:`report_run` without the check."""
    return report_run(root, run_name)[0]
