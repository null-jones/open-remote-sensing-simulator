"""What an edit of one document does to the runs that use it, before or after saving it."""

import os
from dataclasses import dataclass

from orss.errors import OrssError, SpecLoadError, SpecValidationError
from orss.services.errors_info import error_info
from orss.services.geometry.models import GeometryProblem, GeometryReport
from orss.services.geometry.run import check_project_run
from orss.services.projects.edits import runs_using
from orss.services.projects.models import IssueInfo

__all__ = ["MAX_RUN_EFFECTS", "RunEffect", "RunEffects", "run_effects"]

MAX_RUN_EFFECTS = 20
"""Most runs one call checks."""


@dataclass(frozen=True)
class RunEffect:
    """One run with the edit in place."""

    run: str
    errors: tuple[IssueInfo, ...] = ()
    """Why the run is not valid; empty when it is."""
    was_invalid: bool = False
    """It was not valid before the edit either."""
    new_problems: tuple[GeometryProblem, ...] = ()
    """Layout problems it did not have before, or that now cover more objects."""
    new_warnings: tuple[IssueInfo, ...] = ()
    """Document warnings it did not have before."""


@dataclass(frozen=True)
class RunEffects:
    effects: tuple[RunEffect, ...] = ()
    not_checked: int = 0


@dataclass(frozen=True)
class _State:
    errors: tuple[IssueInfo, ...] = ()
    warnings: tuple[IssueInfo, ...] = ()
    geometry: GeometryReport | None = None


def _state(root: str | os.PathLike[str], run: str, overrides: dict[tuple[str, str], str]) -> _State:
    try:
        check = check_project_run(root, run, overrides)
    except (SpecValidationError, SpecLoadError) as exc:
        return _State(errors=tuple(IssueInfo.from_issue(i) for i in exc.issues if i.is_error))
    except OrssError as exc:
        info = error_info(exc)
        error = IssueInfo(
            document="run",
            source="",
            path="",
            line=None,
            severity="error",
            code=info.code,
            message=info.message,
            value=None,
        )
        return _State(errors=(error,))
    return _State(
        warnings=tuple(IssueInfo.from_issue(i) for i in check.warnings),
        geometry=check.geometry,
    )


def _new_problems(before: _State, after: GeometryReport) -> tuple[GeometryProblem, ...]:
    if before.geometry is None:
        return after.problems
    old = {p.code: p for p in before.geometry.problems}
    named = set(before.geometry.flagged)
    return tuple(
        p
        for p in after.problems
        if p.code not in old
        or p.count > old[p.code].count
        or set(p.objects) - set(old[p.code].objects) - named
    )


def run_effects(
    root: str | os.PathLike[str],
    kind: str,
    name: str,
    *,
    before: str | None = None,
    after: str | None = None,
    is_new: bool = False,
) -> RunEffects:
    """Check the runs that use a document with its text as it was and as it will be.

    Args:
        before: the document's text before the edit; ``None`` means the current revision.
        after: its text after the edit; ``None`` means the current revision. So a dry run
            gives ``after`` and a saved edit gives ``before``.
        is_new: the document did not exist before the edit, so nothing was wrong then.

    Raises:
        InvalidProjectError and the other errors of
            :func:`~orss.services.projects.edits.runs_using`.
    """
    runs = (name,) if kind == "run" else runs_using(root, kind, name)
    key = (kind, name)
    effects = []
    for run in runs[:MAX_RUN_EFFECTS]:
        now = _state(root, run, {} if after is None else {key: after})
        then = _State()
        if not is_new and (now.errors or now.warnings or (now.geometry and now.geometry.problems)):
            then = _state(root, run, {} if before is None else {key: before})
        known = {(w.code, w.document, w.path) for w in then.warnings}
        effects.append(
            RunEffect(
                run=run,
                errors=now.errors,
                was_invalid=bool(now.errors and then.errors),
                new_problems=() if now.geometry is None else _new_problems(then, now.geometry),
                new_warnings=tuple(
                    w for w in now.warnings if (w.code, w.document, w.path) not in known
                ),
            )
        )
    return RunEffects(tuple(effects), len(runs) - len(effects))
