"""The tools: one argument model and one handler each.

A handler parses nothing and decides nothing: it turns arguments into a service call and
shapes what comes back. A new operation (rendering) adds one entry to :data:`TOOLS`.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import mcp_types as types
from pydantic import BaseModel, ConfigDict, Field

from orss.errors import SpecLoadError, SpecValidationError
from orss.mcp import content, results
from orss.mcp.content import DocumentKind
from orss.services.jobs import JobRunner, JobStatus
from orss.services.projects import (
    IssueInfo,
    Workspace,
    diff_documents,
    document_history,
    get_document,
    list_documents,
    patch_document,
    restore_revision,
    save_document,
    snapshot_run,
)
from orss.services.specs.documents import check_data, check_text, dump_text
from orss.services.specs.preset_catalog import PresetKind, list_presets
from orss.services.specs.presets import load_preset
from orss.services.specs.schema_export import json_schema

__all__ = ["TOOLS", "Context", "ToolSpec"]

AUTHOR = "mcp"
"""The revision author recorded for writes made through this server."""
MAX_RUNS_CHECKED = 20
"""Most runs one call checks or names."""
CHECK_SCOPE = "documents and their consistency only; not geometry, visibility or realism"
"""Said with every run check, so that ``valid`` is not read as "sensible"."""
MAX_WAIT_S = 30.0
"""Longest one watch_job call waits, well inside client tool timeouts."""


@dataclass(frozen=True)
class Context:
    """What every handler works on: the one workspace given at start and its job runner."""

    workspace: Workspace
    runner: JobRunner


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


Project = Field(description="Project slug, as listed by open_project.", max_length=64)
Name = Field(description="Document name, for example 'main'.", max_length=64)
Message = Field(default="", description="Why, for the history (one or two sentences).")
Base = Field(
    default=None,
    description="The revision number you read and are changing. Required by write_document for "
    "an existing document; omit for a new one.",
)
Limit = Field(default=20, ge=1, le=100, description="Most items returned.")
Cursor = Field(default=None, description="next_cursor of the previous page.", max_length=500)


class NoArgs(_Args):
    pass


class OpenProject(_Args):
    project: str | None = Field(
        default=None, max_length=64, description="Slug to open; omit to list the projects."
    )
    limit: int = Limit
    cursor: str | None = Cursor


class CreateProject(_Args):
    project: str = Field(
        max_length=64, description="New slug: lowercase letters, digits, _ and -, for example demo."
    )
    name: str = Field(description="Human-readable name (one line).")
    description: str = Field(default="")


class GetDocument(_Args):
    project: str = Project
    kind: DocumentKind
    name: str = Name
    revision: int | str | None = Field(default=None, description="Default: the current one.")
    offset: int = Field(default=0, ge=0, description="Character to start at, for long documents.")
    max_chars: int = Field(default=20_000, ge=100, le=100_000)


class WriteDocument(_Args):
    project: str = Project
    kind: DocumentKind
    name: str = Name
    content: str | dict[str, Any] = Field(description="The whole document: YAML text or an object.")
    base_revision: int | str | None = Base
    dry_run: bool = Field(default=False, description="Only validate; save nothing.")
    message: str = Message


class PatchDocument(_Args):
    project: str = Project
    kind: DocumentKind
    name: str = Name
    patch: list[Any] | dict[str, Any] | str = Field(
        description="A JSON Patch (a list, e.g. "
        '[{"op":"replace","path":"/sun/solar_zenith_deg","value":30}]) or a JSON Merge Patch '
        "(an object holding only what changes; null deletes a key)."
    )
    base_revision: int | str | None = Field(
        default=None, description="Optional: fail if the current revision is not this one."
    )
    dry_run: bool = Field(default=False, description="Only validate; save nothing.")
    message: str = Message
    return_text: bool = Field(default=False, description="Also return the resulting YAML.")


class CheckDocuments(_Args):
    project: str | None = Field(
        default=None, max_length=64, description="Check the saved runs of this project."
    )
    run: str | None = Field(
        default=None, max_length=64, description="With project: one run. Omit to check all."
    )
    content: str | dict[str, Any] | None = Field(
        default=None, description="Instead: one document to validate on its own."
    )
    kind: DocumentKind | None = Field(default=None, description="Kind of content, if not in it.")


class GetSchema(_Args):
    kind: DocumentKind
    detail: Literal["examples", "json_schema"] = Field(
        default="examples",
        description="examples: a minimal and a commented full document. json_schema: every "
        "field with its bounds and defaults (long).",
    )


class DescribePreset(_Args):
    kind: PresetKind | None = None
    preset: str | None = Field(default=None, max_length=80, description="Omit to list all.")
    full: bool = Field(default=False, description="Return the whole preset document.")


class ListJobs(_Args):
    project: str | None = Field(default=None, max_length=64)
    states: list[Literal["queued", "starting", "running", "succeeded", "failed", "cancelled"]] = (
        Field(default_factory=list, description="Empty: all states.")
    )
    limit: int = Limit
    cursor: str | None = Cursor


class WatchJob(_Args):
    job_id: str = Field(max_length=64)
    wait_s: float = Field(
        default=0, ge=0, le=MAX_WAIT_S, description="Wait up to this long for the job to end."
    )


class CancelJob(_Args):
    job_id: str = Field(max_length=64)


class GetHistory(_Args):
    project: str = Project
    kind: DocumentKind
    name: str = Name
    compare_from: int | str | None = Field(
        default=None, description="Give a revision to see what changed since it, not the list."
    )
    compare_to: int | str | None = Field(default=None, description="Default: the current one.")
    limit: int = Limit
    cursor: str | None = Cursor


class Restore(_Args):
    project: str = Project
    kind: DocumentKind
    name: str = Name
    revision: int | str = Field(description="The revision whose content to bring back.")
    base_revision: int | str = Field(description="The current revision number.")
    message: str = Message


def _get_guide(context: Context, args: NoArgs) -> types.CallToolResult:
    listing = context.workspace.list(limit=20)
    return results.result(
        {
            "projects": [p.slug for p in listing.projects],
            "more_projects": listing.has_more or None,
        },
        content.GUIDE,
    )


def _open_project(context: Context, args: OpenProject) -> types.CallToolResult:
    workspace = context.workspace
    if args.project is None:
        listing = workspace.list(limit=args.limit, cursor=args.cursor)
        return results.result(
            {
                "projects": [{"project": p.slug, "name": p.name} for p in listing.projects],
                "problems": [p.model_dump() for p in listing.problems],
                "next_cursor": listing.next_cursor,
            }
        )
    manifest = workspace.describe(args.project).manifest
    documents = list_documents(workspace.path(args.project), limit=args.limit, cursor=args.cursor)
    return results.result(
        {
            "project": args.project,
            "name": manifest.name,
            "description": manifest.description,
            "documents": [
                {
                    "kind": d.kind,
                    "name": d.name,
                    "revision": d.revision_count,
                    "problem": d.problem,
                }
                for d in documents.documents
            ],
            "documents_total": documents.total,
            "problems": [p.model_dump() for p in documents.problems],
            "next_cursor": documents.next_cursor,
        }
    )


def _create_project(context: Context, args: CreateProject) -> types.CallToolResult:
    context.workspace.create(args.project, args.name, args.description)
    return results.result({"created": True, "project": args.project})


def _get_document(context: Context, args: GetDocument) -> types.CallToolResult:
    found = get_document(
        context.workspace.path(args.project), args.kind, args.name, revision=args.revision
    )
    page = found.text[args.offset : args.offset + args.max_chars]
    end = args.offset + len(page)
    return results.result(
        {
            "kind": found.kind,
            "name": found.name,
            "revision": found.revision.number,
            "is_current": found.is_current,
            "total_chars": len(found.text),
            "next_offset": end if end < len(found.text) else None,
            **(results.issues(found.data_issues) if found.data_issues else {}),
        },
        page,
    )


def _project_runs(root: Path, kind: str, saved: bool) -> list[str] | None:
    """The project's runs, returned after an edit that may have broken one saved earlier."""
    if not saved or kind == "run":
        return None
    return [d.name for d in list_documents(root, "run", limit=MAX_RUNS_CHECKED).documents] or None


def _write_document(context: Context, args: WriteDocument) -> types.CallToolResult:
    root = context.workspace.path(args.project)
    saved = save_document(
        root,
        args.kind,
        args.name,
        args.content,
        base_revision=args.base_revision,
        author=AUTHOR,
        message=args.message,
        dry_run=args.dry_run,
    )
    return results.result(
        {
            "valid": saved.valid,
            "saved": saved.created,
            "dry_run": saved.dry_run or None,
            "revision": None if saved.revision is None else saved.revision.number,
            "message": saved.message,
            "project_runs": _project_runs(root, args.kind, saved.created),
            **results.issues(saved.issues or saved.warnings),
        }
    )


def _patch_document(context: Context, args: PatchDocument) -> types.CallToolResult:
    patch = args.patch
    is_list = patch.lstrip().startswith("[") if isinstance(patch, str) else isinstance(patch, list)
    root = context.workspace.path(args.project)
    done = patch_document(
        root,
        args.kind,
        args.name,
        patch,
        patch_format="json_patch" if is_list else "merge_patch",
        base_revision=args.base_revision,
        dry_run=args.dry_run,
        author=AUTHOR,
        message=args.message,
    )
    blocks = [done.text] if args.return_text and done.text is not None else []
    return results.result(
        {
            "valid": done.valid,
            "saved": done.saved,
            "changed": done.changed if done.valid else None,
            "dry_run": done.dry_run or None,
            "revision": None if done.revision is None else done.revision.number,
            "message": done.message,
            "project_runs": _project_runs(root, args.kind, done.saved),
            **results.issues(done.issues),
        },
        *blocks,
    )


def _check_documents(context: Context, args: CheckDocuments) -> types.CallToolResult:
    if args.content is not None and args.project is None and args.run is None:
        if isinstance(args.content, str):
            checked = check_text(args.content, kind=args.kind)
        else:
            checked = check_data(args.content, args.kind)
        found = tuple(IssueInfo.from_issue(i) for i in checked.issues)
        return results.result({"valid": checked.ok, **results.issues(found)})
    if args.content is not None or args.project is None:
        return results.failure(
            "invalid_arguments",
            "give either project (and optionally run) to check saved runs with everything they "
            "refer to, or content alone to check one document",
        )
    root = context.workspace.path(args.project)
    if args.run is not None:
        checked_run = _check_run(root, args.run)
        return results.result({**checked_run, "scope": CHECK_SCOPE})
    runs = list_documents(root, "run", limit=MAX_RUNS_CHECKED)
    checks = [_check_run(root, d.name) for d in runs.documents]
    if not checks:
        return results.failure(
            "no_runs", "the project has no run document yet, so there is nothing to check"
        )
    return results.result(
        {
            "valid": all(c["valid"] for c in checks),
            "runs": checks,
            "runs_not_checked": runs.total - len(checks) or None,
            "scope": CHECK_SCOPE,
        }
    )


def _check_run(root: Path, run: str) -> dict[str, Any]:
    try:
        pinned = snapshot_run(root, run)
    except (SpecValidationError, SpecLoadError) as exc:
        broken = tuple(IssueInfo.from_issue(i) for i in exc.issues)
        return {"run": run, "valid": False, **results.issues(broken)}
    references = {
        kind: ref.reference if ref.revision is None else f"{ref.reference} r{ref.revision.number}"
        for kind, ref in (
            ("scene", pinned.scene),
            ("sensor", pinned.sensor),
            ("atmosphere", pinned.atmosphere),
        )
    }
    return {"run": run, "valid": True, "revision": pinned.run.number, "uses": references}


def _get_schema(context: Context, args: GetSchema) -> types.CallToolResult:
    if args.detail == "json_schema":
        return results.result(json_schema(args.kind))
    return results.result(
        {
            "kind": args.kind,
            "blocks": ["minimal example", "full example"],
            "note": "The run examples refer to documents saved under the name 'main'.",
        },
        content.example(args.kind, "minimal"),
        content.example(args.kind, "full"),
    )


def _describe_preset(context: Context, args: DescribePreset) -> types.CallToolResult:
    kinds: tuple[PresetKind, ...] = ("sensor", "atmosphere")
    if args.preset is None:
        chosen = kinds if args.kind is None else (args.kind,)
        return results.result({f"{kind}_presets": list(list_presets(kind)) for kind in chosen})
    kind = args.kind or ("atmosphere" if args.preset in list_presets("atmosphere") else "sensor")
    spec = load_preset(kind, args.preset)
    summary: dict[str, Any] = {"kind": kind, "preset": args.preset, "metadata": spec.metadata}
    if args.full:
        return results.result(summary, dump_text(spec))
    if kind == "atmosphere":
        summary["model"] = getattr(spec, "model")  # noqa: B009 - a union of spec types
    else:
        table = spec.band_table()  # type: ignore[union-attr]
        summary["band_count"] = len(table)
        summary["range_nm"] = [table[0].center_nm, table[-1].center_nm]
        if len(table) <= 30:
            summary["bands"] = [
                {"id": b.id, "center_nm": b.center_nm, "fwhm_nm": b.fwhm_nm} for b in table
            ]
        summary["camera"] = getattr(spec, "camera")  # noqa: B009
        summary["platform"] = getattr(spec, "platform")  # noqa: B009
    return results.result(summary)


_JOB_FIELDS = {
    "job_id",
    "operation",
    "label",
    "project",
    "state",
    "submitted_utc",
    "queue_position",
    "output_path",
    "cancel_requested",
}


def _job(status: JobStatus) -> dict[str, Any]:
    data = status.model_dump(mode="json", include=_JOB_FIELDS)
    data.update(progress=status.progress.fraction, stage=status.progress.stage)
    data["cancel_requested"] = status.cancel_requested or None
    return data


def _list_jobs(context: Context, args: ListJobs) -> types.CallToolResult:
    listing = context.runner.list_jobs(
        project=args.project,
        states=args.states or None,
        limit=args.limit,
        cursor=args.cursor,
    )
    return results.result(
        {
            "jobs": [_job(j) for j in listing.jobs],
            "problems": [p.model_dump() for p in listing.problems],
            "next_cursor": listing.next_cursor,
        }
    )


def _watch_job(context: Context, args: WatchJob) -> types.CallToolResult:
    if args.wait_s > 0:
        waited = context.runner.wait(args.job_id, args.wait_s)
        status, timed_out = waited.status, waited.timed_out
    else:
        status, timed_out = context.runner.status(args.job_id), False
    data = _job(status)
    data.update(
        timed_out=timed_out or None,
        log_tail=list(status.log_tail),
        error=status.error,
        warnings=list(status.warnings),
        outputs_partial=status.outputs_partial or None,
    )
    if status.state == "succeeded":
        data["result"] = context.runner.result(args.job_id).result
    return results.result(data)


def _cancel_job(context: Context, args: CancelJob) -> types.CallToolResult:
    return results.result(_job(context.runner.cancel(args.job_id)))


_HISTORY_FIELDS = {"timestamp_utc", "author", "message"}


def _get_history(context: Context, args: GetHistory) -> types.CallToolResult:
    root = context.workspace.path(args.project)
    if args.compare_from is not None:
        diff = diff_documents(root, args.kind, args.name, args.compare_from, args.compare_to)
        return results.result(
            {
                "from": diff.from_revision.number,
                "to": diff.to_revision.number,
                "identical": diff.identical,
            },
            diff.unified_diff[:20_000],
        )
    found = document_history(root, args.kind, args.name, limit=args.limit, cursor=args.cursor)
    return results.result(
        {
            "total": found.total,
            "revisions": [
                {"revision": r.number, **r.model_dump(mode="json", include=_HISTORY_FIELDS)}
                for r in found.revisions
            ],
            "next_cursor": found.next_cursor,
        }
    )


def _restore(context: Context, args: Restore) -> types.CallToolResult:
    root = context.workspace.path(args.project)
    saved = restore_revision(
        root,
        args.kind,
        args.name,
        args.revision,
        base_revision=args.base_revision,
        author=AUTHOR,
        message=args.message,
    )
    return results.result(
        {
            "valid": saved.valid,
            "saved": saved.created,
            "revision": None if saved.revision is None else saved.revision.number,
            "message": saved.message,
            "project_runs": _project_runs(root, args.kind, saved.created),
            **results.issues(saved.issues or saved.warnings),
        }
    )


@dataclass(frozen=True)
class ToolSpec:
    """One tool: what a model reads about it, its arguments and its handler."""

    name: str
    description: str
    arguments: type[_Args]
    handler: Callable[[Context, Any], types.CallToolResult]
    read_only: bool = True

    def definition(self) -> types.Tool:
        schema = self.arguments.model_json_schema()
        schema.pop("title", None)
        for field in schema.get("properties", {}).values():
            field.pop("title", None)
        schema.setdefault("properties", {})
        return types.Tool(
            name=self.name,
            description=self.description,
            input_schema=schema,
            annotations=types.ToolAnnotations(
                read_only_hint=self.read_only,
                destructive_hint=False,
                open_world_hint=False,
            ),
        )


TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        "get_guide",
        "Start here. Returns how ORSS works (documents, workflow, conventions, what is not "
        "available yet) and the existing projects.",
        NoArgs,
        _get_guide,
    ),
    ToolSpec(
        "open_project",
        "List the projects (no argument), or show one project's documents with their current "
        "revision numbers. Use before reading or changing documents.",
        OpenProject,
        _open_project,
    ),
    ToolSpec(
        "create_project",
        "Make a new empty project. Returns its slug.",
        CreateProject,
        _create_project,
        read_only=False,
    ),
    ToolSpec(
        "get_schema",
        "How to write a scene, sensor, atmosphere or run. Returns a minimal and a commented full "
        "example to copy; detail=json_schema lists every field and bound. Use before writing.",
        GetSchema,
        _get_schema,
    ),
    ToolSpec(
        "describe_preset",
        "The ready-made sensors (real satellites and more) and atmospheres a run can use instead "
        "of writing one. No preset argument lists them; with one returns bands, camera or model.",
        DescribePreset,
        _describe_preset,
    ),
    ToolSpec(
        "get_document",
        "Read a saved document as YAML, with its revision number (needed to overwrite it).",
        GetDocument,
        _get_document,
    ),
    ToolSpec(
        "write_document",
        "Create or replace a whole document. It is validated first and saved only if valid; "
        "returns valid, saved, revision and any issues with their paths. The stored YAML is "
        "normalised: comments and values equal to their default are dropped (put notes in "
        "metadata.description). To change a few values use patch_document.",
        WriteDocument,
        _write_document,
        read_only=False,
    ),
    ToolSpec(
        "patch_document",
        "Change part of a saved document without resending it. Validated first and saved only if "
        "valid; dry_run=true tries it out. Returns valid, saved, revision and issues.",
        PatchDocument,
        _patch_document,
        read_only=False,
    ),
    ToolSpec(
        "check_documents",
        "Validate without saving. Give project (and run, or omit it for every run) to check "
        "saved runs against the current scene, sensor and atmosphere (do this after any edit), "
        "or content alone to check one document. Returns valid and the issues. It checks that "
        "the documents are consistent, not that the scene is physically sensible.",
        CheckDocuments,
        _check_documents,
    ),
    ToolSpec(
        "get_history",
        "The revisions of a document, newest first (who, when, why), or with compare_from a diff "
        "of what changed.",
        GetHistory,
        _get_history,
    ),
    ToolSpec(
        "restore_revision",
        "Undo: save an earlier revision's content as a new revision. Nothing is lost.",
        Restore,
        _restore,
        read_only=False,
    ),
    ToolSpec(
        "list_jobs",
        "Long operations (rendering, when it exists) run as jobs. Lists them, newest first. "
        "No tool starts a job yet.",
        ListJobs,
        _list_jobs,
    ),
    ToolSpec(
        "watch_job",
        "A job's state, progress, log, error or result. wait_s waits for it to finish instead "
        "of polling.",
        WatchJob,
        _watch_job,
    ),
    ToolSpec(
        "cancel_job",
        "Ask a queued or running job to stop. Safe to repeat.",
        CancelJob,
        _cancel_job,
        read_only=False,
    ),
)
