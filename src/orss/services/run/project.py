"""Load a project's run at the document revisions a job pinned."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from orss.atmosphere.spec.models import AtmosphereSpec
from orss.errors import SpecValidationError
from orss.instrument.spec.models import SensorSpec
from orss.scene.copies import Expansion
from orss.scene.spec import SceneSpec
from orss.services.jobs.models import JobInput
from orss.services.projects import get_document
from orss.services.specs.acquisition import effective_acquisition
from orss.services.specs.crosscheck import (
    RunBundle,
    effective_grid,
    expand_scene,
    validate_run_documents,
)
from orss.services.specs.documents import DocumentKind, check_text
from orss.services.specs.presets import load_preset
from orss.services.specs.run import RunSpec
from orss.specs.codes import IssueCode
from orss.specs.issues import Issue

__all__ = ["load_project_bundle"]


def load_project_bundle(
    root: str | os.PathLike[str], inputs: Sequence[JobInput]
) -> tuple[RunBundle, Path]:
    """The run bundle of pinned revisions (as ``JobRunner.submit(run_name=...)`` records them)
    and the directory its relative paths start at.

    Raises:
        SpecValidationError: no run among the inputs, or a document that does not validate.
    """
    pinned: dict[tuple[str, str], str] = {(str(i.kind), i.name): i.revision_id for i in inputs}
    runs = [i for i in inputs if i.kind == "run"]
    if len(runs) != 1:
        raise SpecValidationError(
            [
                Issue(
                    "run",
                    "",
                    IssueCode.REQUIRED,
                    "submit the job with run_name, so that the run's documents are pinned",
                )
            ]
        )
    issues: list[Issue] = []

    def read(kind: DocumentKind, name: str) -> object:
        if (kind, name) not in pinned:
            raise SpecValidationError(
                [
                    Issue(
                        "run",
                        f"/{kind}",
                        IssueCode.REQUIRED,
                        f"the job pins no revision of {kind} {name!r}; submit it with run_name, "
                        "which pins every document of the run",
                    )
                ]
            )
        text = get_document(root, kind, name, pinned[kind, name]).text
        result = check_text(text, kind=kind, source=f"{kind}s/{name}.yaml")
        issues.extend(result.issues)
        if not result.ok:
            raise SpecValidationError(result.issues)
        return result.spec

    run = read("run", runs[0].name)
    assert isinstance(run, RunSpec)  # noqa: S101 - checked by check_text

    def referenced(kind: Literal["scene", "sensor", "atmosphere"]) -> object:
        ref = getattr(run, kind)
        if getattr(ref, "preset", None) is not None:
            return load_preset(kind, ref.preset)
        return read(kind, ref.path.rpartition("/")[2].removesuffix(".yaml"))

    scene, sensor, atmosphere = (referenced(k) for k in ("scene", "sensor", "atmosphere"))
    assert isinstance(scene, SceneSpec)  # noqa: S101
    assert isinstance(sensor, SensorSpec)  # noqa: S101
    assert isinstance(atmosphere, AtmosphereSpec)  # noqa: S101
    cross = validate_run_documents(run, scene, sensor, atmosphere)
    if any(i.is_error for i in cross):
        raise SpecValidationError(cross)
    base = Path(root) / "documents"
    bundle = RunBundle(
        run,
        scene,
        sensor,
        atmosphere,
        effective_grid(run, sensor),
        effective_acquisition(run.acquisition, scene, sensor),
        Expansion.of(expand_scene(scene, base, "scenes")),
        tuple(i for i in (*issues, *cross) if not i.is_error),
    )
    return bundle, base
