"""Documents with revisions: save, get, list, history, diff, restore, patch, verify.

A revision stores the text as it was written, with its comments and layout. What a document
*means* is its canonical form, whose SHA-256 is the revision's ``content_hash``; ``text_hash``
is that of the stored text. See :mod:`orss.services.projects.content`.

Every function takes the project root first and works on one document, identified by its
``kind`` (``scene``, ``sensor``, ``atmosphere`` or ``run``) and ``name`` (see
:func:`~orss.services.projects.check_document_name`). Results are frozen pydantic models; errors
are :class:`~orss.errors.OrssError` subclasses whose messages say what to do next.

A run document refers to the other documents by path relative to ``documents/``:
``scenes/<name>.yaml``, ``sensors/<name>.yaml``, ``atmospheres/<name>.yaml`` (or, for sensor and
atmosphere, a preset). Saving a run validates it against the *current* revisions of those
documents with :func:`orss.services.specs.crosscheck.validate_run_documents`.
"""

import difflib
import json
import os
import re
import secrets
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal, cast

from orss import _os
from orss.errors import (
    DocumentNotFoundError,
    InvalidArgumentError,
    InvalidCursorError,
    InvalidPatchError,
    InvalidProjectError,
    OrssError,
    ProjectIOError,
    RevisionConflictError,
    SpecError,
    SpecValidationError,
)
from orss.scene.spec.models import SceneSpec
from orss.services._common import (
    BIDI_CHARACTERS,
    DEFAULT_PAGE,
    Problem,
    check_flag,
    check_page_limit,
    decode_cursor,
    encode_cursor,
    escape_text,
    has_invisible_characters,
)
from orss.services.material_classes import class_catalog, with_configured_pack
from orss.services.projects import journal
from orss.services.projects._guard import public
from orss.services.projects._paths import check_document_name
from orss.services.projects._store import (
    Clock,
    Committed,
    Layout,
    check_base,
    check_kind,
    commit_revision,
    find_revision,
    head_revision,
    list_document_names,
    open_layout,
    read_history,
    read_page,
    read_text,
    refresh_view,
    require_head,
    require_unedited,
    scan_documents,
    utc_now,
)
from orss.services.projects.content import (
    Content,
    as_it_stands,
    comments_emptied_warning,
    prepare,
    says,
)
from orss.services.projects.fastedit import edit_one_entry
from orss.services.projects.models import (
    KIND_DIRECTORIES,
    Change,
    DiffResult,
    DocumentContent,
    DocumentKind,
    DocumentList,
    DocumentSummary,
    HistoryResult,
    IssueInfo,
    PatchResult,
    PinnedReference,
    RunSnapshot,
    SaveResult,
    VerifyResult,
    strict_json,
)
from orss.services.projects.patching import (
    apply_json_patch,
    apply_merge_patch,
    load_patch_text,
)
from orss.services.projects.textpatch import patch_text
from orss.services.specs.crosscheck import validate_run_documents
from orss.services.specs.documents import (
    AnySpec,
    TextFormat,
    check_data,
    check_text,
    parse_text,
)
from orss.services.specs.presets import load_preset
from orss.services.specs.run import RunSpec
from orss.services.specs.serialization import MAX_DEPTH, MAX_NODES, to_plain
from orss.specs.codes import IssueCode, Severity
from orss.specs.issues import MAX_ISSUES, Issue, json_pointer, sort_issues

__all__ = [
    "delete_document",
    "diff_documents",
    "document_history",
    "get_document",
    "list_documents",
    "patch_document",
    "restore_revision",
    "save_document",
    "snapshot_run",
    "verify_project",
]

type RevisionRef = str | int
PatchFormat = Literal["json_patch", "merge_patch"]

_AUTHOR_MAX = 200
_MESSAGE_MAX = 2000
_REFERENCE = re.compile(r"(scenes|sensors|atmospheres)/([a-z0-9][a-z0-9_-]*)\.yaml")
_PLURAL_KIND = {"scenes": "scene", "sensors": "sensor", "atmospheres": "atmosphere"}


def _kind(kind: object) -> DocumentKind:
    return cast(DocumentKind, check_kind(kind))


def _check_text_field(value: object, field: str, limit: int, *, multiline: bool) -> str:
    if not isinstance(value, str):
        raise InvalidArgumentError(f"{field} must be a string; got {type(value).__name__}")
    if len(value) > limit:
        raise InvalidArgumentError(f"{field} has {len(value)} characters; at most {limit} allowed")
    bad = has_invisible_characters(value, keep_newlines=multiline)
    if bad is not None:
        if bad in BIDI_CHARACTERS:
            raise InvalidArgumentError(
                f"{field} contains the bidirectional control character U+{ord(bad):04X}, which "
                "can make text display differently from what it says; remove it"
            )
        raise InvalidArgumentError(
            f"{field} contains the control, zero-width, byte-order-mark, tag or otherwise "
            f"invisible character U+{ord(bad):04X}; use plain "
            f"{'text (newlines and tabs are allowed)' if multiline else 'single-line text'}"
        )
    return value


def _who(author: str, message: str) -> tuple[str, str]:
    author = _check_text_field(author, "author", _AUTHOR_MAX, multiline=False).strip()
    if not author:
        raise InvalidArgumentError("author must not be empty; give a name such as 'claude'")
    return author, _check_text_field(message, "message", _MESSAGE_MAX, multiline=True)


# ---------------------------------------------------------------------- validation


def _mesh_issues(layout: Layout, scene: object, source: str) -> list[Issue]:
    """A warning for every mesh or table the scene names that is not a file under
    ``documents/scenes``."""
    if not isinstance(scene, SceneSpec):
        return []
    base = layout.documents_dir("scene")
    issues: list[Issue] = []
    surfaces: list[tuple[tuple[str | int, ...], object]] = [
        (("objects", key), obj.geometry) for key, obj in scene.objects.items()
    ]
    surfaces += [
        (("scatter", key, "choices", index), choice.geometry)
        for key, entry in scene.scatter.items()
        for index, choice in enumerate(entry.choices)
    ]
    for where, geometry in surfaces:
        mesh = getattr(geometry, "path", None)
        if mesh is None or len(issues) >= MAX_ISSUES:
            continue
        if not _is_file_below(base, mesh):
            issues.append(
                Issue(
                    "scene",
                    json_pointer([*where, "geometry", "path"]),
                    IssueCode.MESH_NOT_FOUND,
                    f"there is no file documents/scenes/{escape_text(mesh, 200)} in the project; "
                    "nothing can be simulated until it is there. Use a box, plane, sphere or "
                    "cylinder instead, or put the file there",
                    mesh,
                    severity=Severity.WARNING,
                    source=source,
                )
            )
    for key, entry in scene.scatter.items():
        path = getattr(entry.layout, "path", None)  # only a table layout names a file
        if path is None or len(issues) >= MAX_ISSUES:
            continue
        if not _is_file_below(base, path):
            issues.append(
                Issue(
                    "scene",
                    json_pointer(["scatter", key, "layout", "path"]),
                    IssueCode.REFERENCE_NOT_FOUND,
                    f"there is no file documents/scenes/{escape_text(path, 200)} in the project; "
                    "nothing can be simulated until it is there. Import the table with "
                    "`orss scene import-table` beside the project's scenes",
                    path,
                    severity=Severity.WARNING,
                    source=source,
                )
            )
    return issues


def _is_file_below(base: Path, relative: str) -> bool:
    """Whether ``relative`` names a regular file below ``base``, through no symbolic link."""
    parts = PurePosixPath(relative).parts
    walked = base
    if not parts or ".." in parts or PurePosixPath(relative).is_absolute():
        return False
    if PureWindowsPath(relative).drive:  # 'C:/x' joined to a folder leaves it on Windows
        return False
    for part in parts:
        walked = walked / part
        if _os.is_link_path(walked):
            return False
    return walked.is_file()


def _reference(
    layout: Layout,
    run: RunSpec,
    which: Literal["scene", "sensor", "atmosphere"],
    coming: tuple[str, AnySpec] | None = None,
) -> tuple[AnySpec | None, list[Issue], str]:
    ref = getattr(run, which)
    pointer = f"/{which}/path"
    preset = getattr(ref, "preset", None)
    if preset is not None:
        try:
            return load_preset(which, preset), [], f"preset:{preset}"
        except SpecError as exc:  # pragma: no cover - the run model checks preset ids
            return None, list(exc.issues), f"preset:{preset}"
    path = ref.path
    match = _REFERENCE.fullmatch(path)
    if match is None or _PLURAL_KIND[match.group(1)] != which:
        want = f"{KIND_DIRECTORIES[which]}/<name>.yaml"
        return (
            None,
            [
                Issue(
                    "run",
                    pointer,
                    IssueCode.INVALID_PATH,
                    f"inside a project a {which} reference must be '{want}', the name of a saved "
                    f"{which} document; got {path!r}",
                    path,
                )
            ],
            path,
        )
    name = match.group(2)
    if which == "scene" and coming is not None and name == coming[0]:
        return coming[1], _mesh_issues(layout, coming[1], path), path
    head = head_revision(layout, which, name)
    if head is None:
        have = ", ".join(f"{n}.yaml" for n in list_document_names(layout, which)[:20]) or "none"
        return (
            None,
            [
                Issue(
                    "run",
                    pointer,
                    IssueCode.REFERENCE_NOT_FOUND,
                    f"the project has no {which} document {name!r}; save it first. Saved "
                    f"{KIND_DIRECTORIES[which]}: {have}",
                    path,
                )
            ],
            path,
        )
    result = check_text(read_text(layout, head), kind=which, source=path, catalog=class_catalog())
    issues = with_configured_pack(result.issues, result.spec)
    issues += _mesh_issues(layout, result.spec, path)
    return (result.spec if result.ok else None), issues, path


def _run_issues(
    layout: Layout, run: RunSpec, coming: tuple[str, AnySpec] | None = None
) -> list[Issue]:
    """Cross-document issues of ``run`` against the project's current documents."""
    issues: list[Issue] = []
    found: dict[str, AnySpec | None] = {}
    sources: dict[str, str] = {"run": ""}
    for which in ("scene", "sensor", "atmosphere"):
        spec, problems, source = _reference(layout, run, which, coming)
        found[which] = spec
        sources[which] = source
        issues += problems
    scene, sensor, atmosphere = found["scene"], found["sensor"], found["atmosphere"]
    if (
        not any(i.is_error for i in issues)
        and isinstance(scene, SceneSpec)
        and sensor is not None
        and atmosphere is not None
    ):
        cross = validate_run_documents(run, scene, sensor, atmosphere)  # type: ignore[arg-type]
        issues += [
            Issue(
                i.document,
                i.path,
                i.code,
                i.message,
                i.value,
                i.line,
                i.severity,
                sources.get(i.document, ""),
            )
            for i in cross
        ]
    return sort_issues(issues)


def _validated(
    layout: Layout,
    kind: DocumentKind,
    name: str,
    content: object,
    text_format: TextFormat,
    coming: tuple[str, AnySpec] | None = None,
) -> tuple[AnySpec | None, list[Issue]]:
    source = f"{KIND_DIRECTORIES[kind]}/{name}.yaml"
    if isinstance(content, str | bytes):
        result = check_text(
            content, text_format=text_format, kind=kind, source=source, catalog=class_catalog()
        )
    else:
        result = check_data(content, kind, source=source, catalog=class_catalog())
    issues = with_configured_pack(result.issues, result.spec)
    issues += _mesh_issues(layout, result.spec, source)
    if result.spec is not None and result.ok and isinstance(result.spec, RunSpec):
        issues += [
            Issue(
                i.document,
                i.path,
                i.code,
                i.message,
                i.value,
                i.line,
                i.severity,
                i.source or source,
            )
            for i in _run_issues(layout, result.spec, coming)
        ]
    ok = result.spec is not None and not any(i.is_error for i in issues)
    return (result.spec if ok else None), issues


def _infos(issues: Sequence[Issue]) -> tuple[IssueInfo, ...]:
    return tuple(IssueInfo.from_issue(i) for i in issues)


def _view_warnings(done: Committed, kind: DocumentKind) -> tuple[IssueInfo, ...]:
    found = []
    if done.view_warning is not None:
        found.append(IssueInfo.warning(kind, "view_not_updated", done.view_warning))
    if done.view_replaced is not None and done.created:
        found.append(IssueInfo.warning(kind, "view_replaced", done.view_replaced))
    return tuple(found)


def _check_text_format(text_format: object) -> TextFormat:
    if text_format not in ("yaml", "json"):
        raise InvalidArgumentError(f"text_format must be 'yaml' or 'json'; got {text_format!r}")
    return text_format


def _bounded_content(
    content: str | bytes | Mapping[str, object],
) -> str | bytes | Mapping[str, object]:
    """Refuse hostile in-memory content before it reaches a recursive validator.

    Text is bounded by the spec reader itself (size, depth and value counts are checked before
    parsing). A parsed mapping is checked here, iteratively, for the same limits and for plain
    JSON-like data, so a deeply nested dict raises :class:`InvalidProjectError` rather than
    exhausting the stack inside pydantic.
    """
    if isinstance(content, str | bytes):
        return content
    if not isinstance(content, Mapping):
        raise InvalidProjectError(
            f"content must be YAML or JSON text or a mapping; got {type(content).__name__}"
        )
    nodes = 0
    stack: list[tuple[object, int]] = [(content, 1)]
    while stack:
        item, depth = stack.pop()
        nodes += 1
        if nodes > MAX_NODES:
            raise InvalidProjectError(
                f"content has more than {MAX_NODES} values; split the document"
            )
        if depth > MAX_DEPTH + 1:
            raise InvalidProjectError(
                f"content nests mappings and lists more than {MAX_DEPTH} levels deep"
            )
        if isinstance(item, Mapping):
            stack.extend((child, depth + 1) for child in item.values())
        elif isinstance(item, list | tuple):
            stack.extend((child, depth + 1) for child in item)
    return content


# ---------------------------------------------------------------------- public API


def _invalid_result(
    layout: Layout,
    kind: DocumentKind,
    name: str,
    issues: Sequence[Issue],
    *,
    verb: str,
    dry_run: bool,
) -> SaveResult:
    """The result for a document that does not validate: ``valid=False``, every issue listed,
    nothing saved. (Invalid content is an outcome to read and fix, not an exception; see
    :func:`save_document`.)"""
    errors = sum(i.is_error for i in issues)
    head = head_revision(layout, kind, name)
    prefix = "Dry run: the" if dry_run else "Nothing was saved: the"
    outcome = "" if verb == "nothing was saved" else f"; {verb}"
    return SaveResult(
        kind=kind,
        name=name,
        created=False,
        revision=None,
        previous_revision_id=None if head is None else head.revision_id,
        message=f"{prefix} {kind} is not valid ({errors} error(s)){outcome}. Fix the issues "
        "listed in 'issues' and try again.",
        dry_run=dry_run,
        valid=False,
        issues=_infos(issues),
    )


@public
def save_document(
    root: str | os.PathLike[str],
    kind: str,
    name: str,
    content: str | bytes | Mapping[str, object],
    *,
    base_revision: RevisionRef | None = None,
    author: str = "anonymous",
    message: str = "",
    text_format: TextFormat = "yaml",
    dry_run: bool = False,
    clock: Clock | None = None,
    announce: Callable[[str], None] | None = None,
) -> SaveResult:
    """Validate a document and save it as a new revision.

    The document is validated as a spec of ``kind`` (and, for a run, against the documents it
    references). **A document that does not validate is a result, not an exception**: the
    result has ``valid=False``, ``created=False``, ``revision=None`` and every error and
    warning in ``issues``, and nothing is saved. (:func:`patch_document` and
    :func:`restore_revision` do the same, so an interface reads one shape for every edit;
    malformed arguments, a stale ``base_revision`` and a damaged project still raise.) If the
    canonical YAML text of a document is larger than the size limit (4 MiB) the result is
    invalid with a ``too_large`` issue, since it could not be read back.

    **What is stored.** YAML text is stored as given, with ``\n`` line ends, a final newline and
    no byte-order mark; its comments and layout are kept, and it may not hold a control,
    zero-width, bidirectional or other invisible character. A mapping or JSON text holds no
    comments: if it means what the current revision means, that revision's text stays;
    otherwise the canonical YAML is stored (with a ``comments_not_kept`` warning if the text it
    replaces had comments). If the text given would not read back as what was validated, the
    canonical YAML is stored instead, with the same warning.

    If the text equals the current revision's, no revision is created, ``created`` is false and
    ``revision`` is the current revision. A change of comments or layout alone is a new
    revision with the same ``content_hash``.

    Once the revision is saved the save has succeeded: if ``documents/`` cannot be updated
    afterwards the result carries a ``view_not_updated`` warning instead of raising. If the
    project is deleted while the save is running, the save raises
    :class:`ProjectNotFoundError` (it is never reported as saved when it was lost).

    With ``dry_run`` everything is checked and nothing is written: the result has
    ``dry_run=True``, ``valid`` and every error and warning in ``issues``; a wrong
    ``base_revision`` still raises the conflict.

    Args:
        root: the project directory.
        kind: ``scene``, ``sensor``, ``atmosphere`` or ``run``.
        name: document name, ``[a-z0-9][a-z0-9_-]{0,63}``.
        content: YAML or JSON text (see ``text_format``), or an already parsed mapping.
        base_revision: the revision this edit is based on (number, id or id prefix); it must be
            the current revision, and is required unless the document does not exist yet.
        author: who saves (at most 200 characters, one line, no control, zero-width,
            byte-order-mark, tag or bidirectional characters).
        message: why (at most 2000 characters, same rule; newlines and tabs allowed).
        text_format: ``"yaml"`` or ``"json"``, for text content.
        dry_run: validate and report without saving (exactly ``True`` or ``False``).
        clock: returns the time (a timezone-aware ``datetime``); defaults to the system clock.
        announce: told the id of a new revision just before it is written
            (:mod:`orss.services.projects.journal`).

    Raises:
        RevisionConflictError: ``base_revision`` is not the current revision (names it).
        InvalidDocumentNameError, InvalidProjectError, ProjectNotFoundError, UnsafePathError,
        ProjectIOError.
    """
    return _save(
        root, kind, name, content, base_revision=base_revision, author=author, message=message,
        text_format=text_format, dry_run=dry_run, clock=clock, announce=announce,
    )  # fmt: skip


@public
def save_run_before_scene(
    root: str | os.PathLike[str],
    name: str,
    content: Mapping[str, object],
    scene_name: str,
    scene: Mapping[str, object],
    *,
    base_revision: RevisionRef | None = None,
    author: str = "anonymous",
    message: str = "",
    announce: Callable[[str], None] | None = None,
) -> SaveResult:
    """:func:`save_document` of a run whose scene is to be saved next.

    A writer of both saves the run first, so that a process killed in between leaves no scene
    that looks finished. The run is checked against ``scene``, the content about to be saved as
    ``scene_name``, instead of the scene of that name in the project. Not for interfaces: it is
    the only way to save a run whose scene is not there, so only a writer of both may use it.

    Raises:
        SpecValidationError: ``scene`` is not a valid scene; nothing is saved.
    """
    checked = check_data(scene, "scene", catalog=class_catalog())
    if checked.spec is None or not checked.ok:
        raise SpecValidationError(list(checked.issues))
    coming = (scene_name, checked.spec)
    return _save(
        root, "run", name, content, base_revision=base_revision, author=author, message=message,
        coming=coming, announce=announce,
    )  # fmt: skip


def _save(
    root: str | os.PathLike[str],
    kind: str,
    name: str,
    content: str | bytes | Mapping[str, object],
    *,
    base_revision: RevisionRef | None,
    author: str,
    message: str,
    text_format: TextFormat = "yaml",
    dry_run: bool = False,
    clock: Clock | None = None,
    coming: tuple[str, AnySpec] | None = None,
    announce: Callable[[str], None] | None = None,
) -> SaveResult:
    """The body of :func:`save_document`; ``coming`` is a scene not saved yet."""
    check_flag(dry_run, "dry_run")
    layout = open_layout(root)
    doc_kind = _kind(kind)
    check_document_name(name)
    author, message = _who(author, message)
    fmt = _check_text_format(text_format)
    content = _bounded_content(content)
    spec, issues = _validated(layout, doc_kind, name, content, fmt, coming)
    found = prepare(layout, doc_kind, name, spec, issues, content, fmt)
    if found is None:
        return _invalid_result(
            layout, doc_kind, name, issues, verb="nothing was saved", dry_run=dry_run
        )
    done = commit_revision(
        layout,
        doc_kind,
        name,
        found.text,
        canonical=found.canonical,
        base=base_revision,
        author=author,
        message=message,
        restored_from=None,
        clock=clock or utc_now,
        dry_run=dry_run,
        announce=announce,
    )
    warnings = _infos([i for i in issues if not i.is_error]) + found.warnings
    if dry_run:
        if done.revision is not None:
            note = f"no revision would be created: revision {done.revision.number} has this content"
        else:
            note = f"it would be saved as revision {done.next_number}"
        sentence = f"Dry run: the {kind} {name!r} is valid; {note}. Nothing was saved."
    elif done.created:
        assert done.revision is not None  # noqa: S101
        sentence = f"Saved {kind} {name!r} as revision {done.revision.number}."
        if done.previous is not None and done.previous.content_hash == done.revision.content_hash:
            sentence = sentence[:-1] + " (only comments or layout changed; it means the same)."
    else:
        assert done.revision is not None  # noqa: S101
        sentence = (
            f"No change: {kind} {name!r} already has exactly this content in its current "
            f"revision {done.revision.number}; no revision was created."
        )
    return SaveResult(
        kind=doc_kind,
        name=name,
        created=done.created,
        revision=done.revision,
        previous_revision_id=done.previous.revision_id if done.previous else None,
        message=sentence,
        warnings=warnings + _view_warnings(done, doc_kind),
        dry_run=dry_run,
        valid=True,
        issues=_infos(issues) if dry_run else (),
    )


@public
def get_document(
    root: str | os.PathLike[str], kind: str, name: str, revision: RevisionRef | None = None
) -> DocumentContent:
    """The text of a document's current revision, or of ``revision`` (number, id or prefix).

    ``text`` is the exact stored YAML, comments and layout included, verified against its
    recorded SHA-256 on every read. ``data`` is the same document as plain data with every
    default filled in, the form that :func:`patch_document` addresses (and
    ``diff_documents(..., filled=True)`` compares); integers beyond +-(2^53 - 1) appear there as
    decimal strings (see ``stringified_integers``). If the stored text no longer validates,
    ``data`` is null and ``data_issues`` says why; the text is still returned.

    Raises:
        DocumentNotFoundError, RevisionNotFoundError, CorruptRevisionError, and the project
        errors of :func:`save_document`.
    """
    layout = open_layout(root)
    doc_kind = _kind(kind)
    head = require_head(layout, doc_kind, name)
    info = head if revision is None else find_revision(layout, doc_kind, name, revision)
    text = read_text(layout, info)
    result = check_text(text, kind=doc_kind)
    data: Any = None
    stringified: tuple[str, ...] = ()
    if result.spec is not None:
        data, stringified = strict_json(result.spec.model_dump(mode="json"))
    return DocumentContent(
        kind=doc_kind,
        name=name,
        revision=info,
        is_current=info.revision_id == head.revision_id,
        text=text,
        data=data,
        data_issues=() if result.spec is not None else _infos(result.issues),
        stringified_integers=stringified,
        digital_numbers=getattr(result.spec, "has_digital_numbers", None),
    )


@public
def revision_number(root: str | os.PathLike[str], kind: str, name: str) -> int | None:
    """The number of a document's current revision, ``None`` if there is no such document.
    It reads that document alone: a page of :func:`list_documents` does not hold them all.

    Raises:
        CorruptRevisionError, InvalidDocumentNameError and the project errors of
        :func:`save_document`.
    """
    try:
        return document_history(root, kind, name, limit=1).revisions[0].number
    except DocumentNotFoundError:
        return None


def _summary(layout: Layout, kind: DocumentKind, name: str) -> DocumentSummary:
    try:
        head = head_revision(layout, kind, name)
    except OrssError as exc:
        return DocumentSummary(
            kind=kind, name=name, revision_count=None, current=None, problem=str(exc)
        )
    if head is None:  # pragma: no cover - raced with a removal
        return DocumentSummary(
            kind=kind, name=name, revision_count=None, current=None, problem="no revisions"
        )
    return DocumentSummary(kind=kind, name=name, revision_count=head.number, current=head)


@public
def list_documents(
    root: str | os.PathLike[str],
    kind: str | None = None,
    *,
    limit: int = DEFAULT_PAGE,
    cursor: str | None = None,
) -> DocumentList:
    """A page of the documents of the project (of one ``kind`` if given), each with its current
    revision.

    Sorted by kind (scene, sensor, atmosphere, run) then name. At most ``limit`` (1 to 1000,
    default 50) are returned; ``total`` counts all, ``has_more`` says whether another page
    follows and ``next_cursor`` (an opaque string, ``None`` on the last page) goes in
    ``cursor`` to fetch it. A cursor made for another listing (another ``kind``, another
    function) is refused. Only the newest record of each document is read, so the call does
    not slow down as histories grow. A document whose records are damaged is listed with
    ``problem`` set instead of failing the call, and entries of the revision store that cannot
    be documents (a symbolic link, a stray file) are in ``problems``.

    Raises:
        InvalidProjectError: ``limit`` is not 1 to 1000.
        InvalidCursorError: ``cursor`` is malformed or belongs to another listing.
    """
    layout = open_layout(root)
    kinds = [_kind(kind)] if kind is not None else list(KIND_DIRECTORIES)
    size = check_page_limit(limit)
    scope = f"documents:{kind if kind is not None else 'any'}"
    after = None if cursor is None else decode_cursor(cursor, scope)
    entries: list[tuple[DocumentKind, str]] = []
    problems: list[Problem] = []
    for k in kinds:
        names, found = scan_documents(layout, k)
        entries += [(cast(DocumentKind, k), n) for n in names]
        problems += found
    total = len(entries)
    if after is not None:
        order = {k: i for i, k in enumerate(KIND_DIRECTORIES)}
        a_kind, _, a_name = str(after).partition("/")
        if a_kind not in order or not a_name:
            raise InvalidCursorError(
                "cursor is malformed; pass back the next_cursor of a previous page unchanged"
            )
        entries = [e for e in entries if (order[e[0]], e[1]) > (order[a_kind], a_name)]
    page = entries[:size]
    documents = tuple(_summary(layout, k, n) for k, n in page)
    more = len(entries) > size
    return DocumentList(
        documents=documents,
        total=total,
        next_cursor=encode_cursor(scope, f"{page[-1][0]}/{page[-1][1]}") if more else None,
        has_more=more,
        problems=tuple(problems),
    )


@public
def delete_document(root: str | os.PathLike[str], kind: str, name: str) -> None:
    """Remove the document ``name`` of ``kind`` with its whole history. The stored texts that
    other revisions may share stay. Nothing else of the project is touched.

    Raises:
        DocumentNotFoundError: there is no such document.
        ProjectNotFoundError, InvalidProjectError, ProjectIOError.
    """
    layout = open_layout(root)
    doc_kind = _kind(kind)
    check_document_name(name)
    require_head(layout, doc_kind, name)
    directory = layout.revisions_dir(doc_kind, name)
    # out of sight in one step (a hidden name is not listed), then removed
    trash = directory.with_name(f".deleting-{name}-{secrets.token_hex(4)}")
    try:
        _os.rename(directory, trash)
        view = layout.documents_dir(doc_kind) / f"{name}.yaml"
        view.unlink(missing_ok=True)
    except OSError as exc:
        raise ProjectIOError(f"cannot delete {doc_kind} {name!r}: {exc.strerror or exc}") from exc
    _os.remove_tree(trash, ignore_errors=True)


@public
def document_history(
    root: str | os.PathLike[str],
    kind: str,
    name: str,
    *,
    limit: int = DEFAULT_PAGE,
    cursor: str | None = None,
) -> HistoryResult:
    """A page of a document's revisions, newest first.

    At most ``limit`` (1 to 1000, default 50) revisions are returned, starting from the
    newest, or from where ``cursor`` (the ``next_cursor`` of the previous page, opaque) left
    off. ``total`` is the number of revisions; ``has_more`` and a non-null ``next_cursor`` say
    that older revisions remain. Only the records of the page are read, and the parent links
    inside it are checked; ``verify_project`` checks the whole chain.

    Raises:
        InvalidProjectError: ``limit`` is not 1 to 1000.
        InvalidCursorError: ``cursor`` is malformed or belongs to another document or listing.
    """
    layout = open_layout(root)
    doc_kind = _kind(kind)
    head = require_head(layout, doc_kind, name)
    size = check_page_limit(limit)
    scope = f"history:{doc_kind}/{name}"
    before: int | None = None
    if cursor is not None:
        position = decode_cursor(cursor, scope)
        if isinstance(position, str) or position < 2:
            raise InvalidCursorError(
                "cursor is malformed; pass back the next_cursor of a previous page unchanged"
            )
        before = position
    page, oldest = read_page(layout, doc_kind, name, head, before=before, limit=size)
    return HistoryResult(
        kind=doc_kind,
        name=name,
        total=head.number,
        revisions=tuple(page),
        next_cursor=None if oldest is None else encode_cursor(scope, oldest),
        has_more=oldest is not None,
    )


def _plain(text: str, kind: str) -> object:
    """The canonical plain form (defaults left out), or the data as written if the text no
    longer validates."""
    result = check_text(text, kind=cast(DocumentKind, kind))
    if result.spec is None:
        return parse_text(text, "yaml", cast(DocumentKind, kind)).data
    return to_plain(result.spec)


def _full(text: str, kind: str) -> Any:
    """The document as plain data with every default filled in (what patches address)."""
    result = check_text(text, kind=cast(DocumentKind, kind))
    if result.spec is None:
        raise SpecValidationError(result.errors)
    return result.spec.model_dump(mode="json")


def _pointer(base: str, key: object) -> str:
    return base + "/" + str(key).replace("~", "~0").replace("/", "~1")


def _changes(old: object, new: object, path: str, out: list[Change]) -> None:
    if isinstance(old, dict) and isinstance(new, dict):
        for key in old:
            if key not in new:
                out.append(Change(op="removed", path=_pointer(path, key), before=old[key]))
            else:
                _changes(old[key], new[key], _pointer(path, key), out)
        for key in new:
            if key not in old:
                out.append(Change(op="added", path=_pointer(path, key), after=new[key]))
    elif isinstance(old, list) and isinstance(new, list):
        for i in range(max(len(old), len(new))):
            if i >= len(new):
                out.append(Change(op="removed", path=_pointer(path, i), before=old[i]))
            elif i >= len(old):
                out.append(Change(op="added", path=_pointer(path, i), after=new[i]))
            else:
                _changes(old[i], new[i], _pointer(path, i), out)
    elif old != new or isinstance(old, bool) != isinstance(new, bool):
        out.append(Change(op="changed", path=path, before=old, after=new))  # type: ignore[arg-type]


@public
def diff_documents(
    root: str | os.PathLike[str],
    kind: str,
    name: str,
    from_revision: RevisionRef,
    to_revision: RevisionRef | None = None,
    *,
    filled: bool = False,
) -> DiffResult:
    """Compare two revisions (``to_revision`` defaults to the current one).

    ``changes`` lists each added, removed or changed value by RFC 6901 JSON Pointer (arrays are
    compared index by index, so inserting an item shifts the items after it);
    ``unified_diff`` is the line diff of the stored texts, so it shows changes of comments and
    layout, which ``changes`` does not. ``identical`` compares meaning, ``text_identical`` text.

    By default the canonical forms are compared, in which a field at its default value
    is absent. With ``filled=True`` the forms with every default filled in are compared, so the
    pointers are exactly the ones :func:`patch_document` addresses (and ``get_document(...).data``
    shows). Integers beyond +-(2^53 - 1) are given as strings (``stringified_integers``).
    """
    check_flag(filled, "filled")
    layout = open_layout(root)
    doc_kind = _kind(kind)
    old = find_revision(layout, doc_kind, name, from_revision)
    new = (
        require_head(layout, doc_kind, name)
        if to_revision is None
        else find_revision(layout, doc_kind, name, to_revision)
    )
    old_text, new_text = read_text(layout, old), read_text(layout, new)
    changes: list[Change] = []
    if filled:
        _changes(_full(old_text, doc_kind), _full(new_text, doc_kind), "", changes)
    else:
        _changes(_plain(old_text, doc_kind), _plain(new_text, doc_kind), "", changes)
    stringified: list[str] = []
    safe: list[Change] = []
    for change in changes:
        before, a = strict_json(change.before, change.path)
        after, b = strict_json(change.after, change.path)
        stringified += [*a, *b]
        safe.append(Change(op=change.op, path=change.path, before=before, after=after))
    unified = "".join(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"{KIND_DIRECTORIES[doc_kind]}/{name}.yaml@{old.number}",
            tofile=f"{KIND_DIRECTORIES[doc_kind]}/{name}.yaml@{new.number}",
        )
    )
    return DiffResult(
        kind=doc_kind,
        name=name,
        from_revision=old,
        to_revision=new,
        identical=old.content_hash == new.content_hash,
        text_identical=old.text_hash == new.text_hash,
        filled=filled,
        changes=tuple(safe),
        unified_diff=unified,
        stringified_integers=tuple(stringified),
    )


@public
def restore_revision(
    root: str | os.PathLike[str],
    kind: str,
    name: str,
    revision: RevisionRef,
    *,
    base_revision: RevisionRef | None = None,
    author: str = "anonymous",
    message: str = "",
    clock: Clock | None = None,
) -> SaveResult:
    """Make ``revision``'s text the current text, as a *new* revision (history is kept). Its
    comments and layout come back with it.

    The old content is validated again (a run is checked against the current documents it
    refers to). ``base_revision`` defaults to the current revision, since a restore replaces
    the content whatever it is; name it to require that nobody saved in between. When the
    content already equals the current revision, nothing is created and the result carries the
    current revision. If the old content no longer validates (a run whose scene was since
    changed), the result has ``valid=False`` and the issues, like :func:`save_document`.
    """
    layout = open_layout(root)
    doc_kind = _kind(kind)
    author, message = _who(author, message)
    head = require_head(layout, doc_kind, name)
    old = find_revision(layout, doc_kind, name, revision)
    text = read_text(layout, old)
    spec, issues = _validated(layout, doc_kind, name, text, "yaml")
    found = prepare(layout, doc_kind, name, spec, issues, text, "yaml")
    if found is None:
        return _invalid_result(
            layout,
            doc_kind,
            name,
            issues,
            verb=f"revision {old.number} was not restored (its content no longer validates)",
            dry_run=False,
        )
    done = commit_revision(
        layout,
        doc_kind,
        name,
        found.text,
        canonical=found.canonical,
        base=head.revision_id if base_revision is None else base_revision,
        author=author,
        message=message or f"Restore revision {old.number}",
        restored_from=old.revision_id,
        clock=clock or utc_now,
    )
    assert done.revision is not None  # noqa: S101
    sentence = (
        f"Restored {kind} {name!r} to the content of revision {old.number} as revision "
        f"{done.revision.number}."
        if done.created
        else f"No change: the current revision {done.revision.number} already has the content "
        f"of revision {old.number}; no revision was created."
    )
    return SaveResult(
        kind=doc_kind,
        name=name,
        created=done.created,
        revision=done.revision,
        previous_revision_id=done.previous.revision_id if done.previous else None,
        message=sentence,
        warnings=_infos([i for i in issues if not i.is_error])
        + found.warnings
        + _view_warnings(done, doc_kind),
    )


PATCH_ATTEMPTS = 5
"""Times a patch without ``base_revision`` is re-applied when another save gets in first."""


@public
def patch_document(
    root: str | os.PathLike[str],
    kind: str,
    name: str,
    patch: object,
    *,
    patch_format: PatchFormat = "json_patch",
    base_revision: RevisionRef | None = None,
    dry_run: bool = False,
    author: str = "anonymous",
    message: str = "",
    clock: Clock | None = None,
) -> PatchResult:
    """Apply a JSON Patch (RFC 6902) or JSON Merge Patch (RFC 7386) to the current revision.

    The patch addresses the document *with every default filled in* (so ``/samples_per_pixel``
    can be replaced although the canonical text omits it while it has its default value; fields
    that are optional and unset are present as ``null``). The patched document is validated.
    If valid and different, it is saved as a new revision (unless ``dry_run``). **A patched
    document that does not validate is a result, not an exception** (as for
    :func:`save_document`): ``valid=False``, nothing saved, ``issues`` lists the problems in the
    spec issue format and ``document`` holds the patched data so the next patch can fix it. A
    patch that does nothing returns ``changed=False``, ``saved=False`` and the current revision
    in ``revision``. A path that does not exist raises :class:`PatchPathError` listing what
    exists at its parent.

    **The text is edited, not rewritten**: only what the patch changes is written anew, and
    comments, order and style elsewhere stay (:mod:`orss.services.projects.textpatch`). A patch
    that changes nothing of the meaning changes nothing at all. In the rare case that the
    edited text does not read back as the patched document, the canonical YAML is stored and
    ``issues`` holds a ``comments_not_kept`` warning.

    Without ``base_revision`` the patch is applied to whatever is current: if another save
    gets in between, it is re-applied to the new revision (up to :data:`PATCH_ATTEMPTS` times).
    The result's ``base_revision_number`` says which revision it was applied to.

    A patch is bounded: at most 500 operations, plain JSON values, and the patched document
    must stay within the document limits (values and bytes of compact JSON) after every
    operation (more than that is an :class:`InvalidPatchError` that names the document and its
    size; a document that is itself over the patch limits says so). A valid patched document
    whose canonical text exceeds the size limit is reported as invalid with a ``too_large``
    issue.

    Args:
        patch: for ``json_patch``, a list of operations such as
            ``[{"op": "replace", "path": "/seed", "value": 7}]``; for ``merge_patch`` an object
            such as ``{"metadata": {"name": "New"}}`` (``null`` deletes a key). A JSON string
            holding either is also accepted (strict JSON: no ``NaN``/``Infinity``, no
            duplicate keys).
        base_revision: optionally require the patch to apply to this revision; it must be the
            current one, else :class:`RevisionConflictError`.
        dry_run: validate and return the would-be document without saving (exactly ``True``
            or ``False``).

    Raises:
        InvalidPatchError, PatchPathError, PatchTestFailedError: the patch is malformed or does
            not fit the document. RevisionConflictError, DocumentNotFoundError, ...
    """
    for attempt in range(1, PATCH_ATTEMPTS + 1):
        try:
            return _patch_once(
                root,
                kind,
                name,
                patch,
                patch_format=patch_format,
                base_revision=base_revision,
                dry_run=dry_run,
                author=author,
                message=message,
                clock=clock,
            )
        except RevisionConflictError:
            if base_revision is not None or attempt == PATCH_ATTEMPTS:
                raise
    raise AssertionError("unreachable")  # pragma: no cover


def _patch_once(
    root: str | os.PathLike[str],
    kind: str,
    name: str,
    patch: object,
    *,
    patch_format: PatchFormat,
    base_revision: RevisionRef | None,
    dry_run: bool,
    author: str,
    message: str,
    clock: Clock | None,
) -> PatchResult:
    """One application of a patch to the current revision (see :func:`patch_document`)."""
    check_flag(dry_run, "dry_run")
    layout = open_layout(root)
    doc_kind = _kind(kind)
    author, message = _who(author, message)
    if patch_format not in ("json_patch", "merge_patch"):
        raise InvalidPatchError(
            f"patch_format must be 'json_patch' or 'merge_patch'; got {_shown_value(patch_format)}"
        )
    if isinstance(patch, str):
        patch = load_patch_text(patch)
    head = require_head(layout, doc_kind, name)
    if base_revision is not None:
        check_base(layout, doc_kind, name, head, base_revision)
    head_text = read_text(layout, head)
    current = _full(head_text, doc_kind)
    label = f"{doc_kind} {name!r}"
    patched: Any = (
        apply_json_patch(current, patch, label=label)
        if patch_format == "json_patch"
        else apply_merge_patch(current, patch, label=label)
    )
    spec, issues = _validated(layout, doc_kind, name, patched, "yaml")
    edited: Content | None = None
    if spec is not None:
        if says(head_text, doc_kind, spec):
            edited = Content(head_text, head_text)
        elif (
            doc_kind == "scene"
            and patch_format == "json_patch"
            and (quick := edit_one_entry(head_text, patch, current)) is not None
        ):
            edited = as_it_stands(doc_kind, name, spec, quick[1].spec, quick[0])
        if edited is None:
            emptied: list[bool] = []
            new_text = patch_text(
                head_text, patch, current, patch_format=patch_format, emptied=emptied
            )
            edited = prepare(
                layout,
                doc_kind,
                name,
                spec,
                issues,
                patched,
                "yaml",
                patching=True,
                edited=new_text,
            )
            if edited is not None and emptied and not edited.warnings:
                edited = replace(edited, warnings=(comments_emptied_warning(doc_kind),))
    shown, stringified = strict_json(patched)
    base: dict[str, Any] = {
        "kind": doc_kind,
        "name": name,
        "dry_run": dry_run,
        "base_revision_id": head.revision_id,
        "base_revision_number": head.number,
        "issues": _infos(issues),
        "document": shown,
        "stringified_integers": stringified,
    }
    if edited is None:
        different = json.dumps(patched, sort_keys=True) != json.dumps(current, sort_keys=True)
        return PatchResult(
            **base,
            valid=False,
            saved=False,
            changed=different,
            revision=None,
            text=None,
            message=f"The patched {kind} is not valid ({sum(i.is_error for i in issues)} "
            "error(s)); nothing was saved. Fix the issues and patch again.",
        )
    text = edited.text
    if edited.warnings:
        base["issues"] = base["issues"] + edited.warnings
    if text == head_text:
        return PatchResult(
            **base,
            valid=True,
            saved=False,
            changed=False,
            revision=head,
            text=text,
            message="No change: the patch leaves the document as it is; no revision created.",
        )
    if dry_run:
        require_unedited(layout, doc_kind, name, head)
        return PatchResult(
            **base,
            valid=True,
            saved=False,
            changed=True,
            revision=None,
            text=text,
            message="Dry run: the patched document is valid; nothing was saved.",
        )
    done = commit_revision(
        layout,
        doc_kind,
        name,
        text,
        canonical=edited.canonical,
        base=head.revision_id,
        author=author,
        message=message,
        restored_from=None,
        clock=clock or utc_now,
    )
    base["issues"] = base["issues"] + _view_warnings(done, doc_kind)
    assert done.revision is not None  # noqa: S101
    return PatchResult(
        **base,
        valid=True,
        saved=done.created,
        changed=True,
        revision=done.revision,
        text=text,
        message=f"Saved the patched {kind} {name!r} as revision {done.revision.number}.",
    )


def _shown_value(value: object) -> str:
    return escape_text(repr(value), 60)


def _pin(
    layout: Layout, run: RunSpec, which: Literal["scene", "sensor", "atmosphere"]
) -> PinnedReference:
    ref = getattr(run, which)
    preset = getattr(ref, "preset", None)
    if preset is not None:
        return PinnedReference(kind=which, source="preset", reference=preset, revision=None)
    path = ref.path
    match = _REFERENCE.fullmatch(path)
    if match is None or _PLURAL_KIND[match.group(1)] != which:
        raise SpecValidationError(
            [
                Issue(
                    "run",
                    f"/{which}/path",
                    IssueCode.INVALID_PATH,
                    f"inside a project a {which} reference must be "
                    f"'{KIND_DIRECTORIES[which]}/<name>.yaml', the name of a saved {which} "
                    f"document; got {path!r}",
                    path,
                )
            ]
        )
    head = require_head(layout, which, match.group(2))
    return PinnedReference(kind=which, source="document", reference=path, revision=head)


_PIN_KINDS: tuple[Literal["scene", "sensor", "atmosphere"], ...] = (
    "scene",
    "sensor",
    "atmosphere",
)


def _pinned_spec(
    layout: Layout,
    run: RunSpec,
    which: Literal["scene", "sensor", "atmosphere"],
    pin: PinnedReference,
    text: str | None = None,
) -> tuple[AnySpec | None, list[Issue], str]:
    """The spec a pin refers to (read at the pinned revision, not the current one), its issues
    and the source name used in them."""
    if pin.revision is None:
        preset = getattr(getattr(run, which), "preset", None)
        try:
            return load_preset(which, preset), [], f"preset:{preset}"
        except SpecError as exc:  # pragma: no cover - the run model checks preset ids
            return None, list(exc.issues), f"preset:{preset}"
    if text is None:
        text = read_text(layout, pin.revision)
    result = check_text(text, kind=which, source=pin.reference, catalog=class_catalog())
    issues = with_configured_pack(result.issues, result.spec)
    issues += _mesh_issues(layout, result.spec, pin.reference)
    return (result.spec if result.ok else None), issues, pin.reference


def _check_pinned_set(
    layout: Layout,
    run: RunSpec,
    pins: Mapping[Any, PinnedReference],
    texts: Mapping[str, str] | None = None,
) -> list[Issue]:
    """Validate the pinned revisions with the rules the store applies when a run is saved
    (each document, then :func:`validate_run_documents` across the four).

    Raises:
        SpecValidationError: some pinned document does not validate or the set is inconsistent
            (for example the scene's materials do not cover the sensor's bands).
    """
    issues: list[Issue] = []
    found: dict[str, AnySpec | None] = {}
    sources: dict[str, str] = {"run": ""}
    for which in _PIN_KINDS:
        spec, problems, source = _pinned_spec(
            layout, run, which, pins[which], (texts or {}).get(which)
        )
        found[which] = spec
        sources[which] = source
        issues += problems
    scene, sensor, atmosphere = found["scene"], found["sensor"], found["atmosphere"]
    if (
        not any(i.is_error for i in issues)
        and isinstance(scene, SceneSpec)
        and sensor is not None
        and atmosphere is not None
    ):
        issues += [
            Issue(
                i.document,
                i.path,
                i.code,
                i.message,
                i.value,
                i.line,
                i.severity,
                sources.get(i.document, ""),
            )
            for i in validate_run_documents(run, scene, sensor, atmosphere)  # type: ignore[arg-type]
        ]
    if any(i.is_error for i in issues):
        raise SpecValidationError(sort_issues(issues))
    return sort_issues(issues)


@public
def candidate_run(
    root: str | os.PathLike[str], run_name: str, overrides: Mapping[tuple[str, str], str]
) -> tuple[str, dict[str, str], tuple[IssueInfo, ...]]:
    """A run as it would be with some documents' text replaced: what
    :func:`snapshot_run` checks, without saving anything.

    Args:
        overrides: ``{(kind, name): text}`` used instead of the current revision.

    Returns:
        The run's text, the text of each referenced document by kind (presets are left out)
        and the warnings of the set.

    Raises:
        DocumentNotFoundError, SpecValidationError: as :func:`snapshot_run`.
    """
    layout = open_layout(root)
    run_text = overrides.get(("run", run_name))
    if run_text is None:
        run_text = read_text(layout, require_head(layout, "run", run_name))
    result = check_text(run_text, kind="run")
    if not isinstance(result.spec, RunSpec):
        raise SpecValidationError(result.errors)
    pins = {which: _pin(layout, result.spec, which) for which in _PIN_KINDS}
    texts: dict[str, str] = {}
    for which, pin in pins.items():
        if pin.revision is None:
            continue
        name = pin.reference.rpartition("/")[2].removesuffix(".yaml")
        replaced = overrides.get((which, name))
        texts[which] = read_text(layout, pin.revision) if replaced is None else replaced
    warnings = [
        *(i for i in result.issues if not i.is_error),
        *_check_pinned_set(layout, result.spec, pins, texts),
    ]
    return run_text, texts, _infos(sort_issues(warnings))


@public
def snapshot_run(root: str | os.PathLike[str], run_name: str) -> RunSnapshot:
    """The run document's current revision and the revisions of the scene, sensor and atmosphere
    it references, pinned.

    A job that records the snapshot can read exactly these revisions later with
    ``get_document(root, kind, name, revision=<revision_id>)`` whatever is saved meanwhile. A
    reference to a preset is pinned as the preset id (``revision`` null). The pinned set is
    validated with the same rules a run is saved under: each document must validate and
    :func:`~orss.services.specs.crosscheck.validate_run_documents` must pass on the four, so a
    scene edited after the run was saved cannot be pinned into a set no job could run. The
    snapshot is consistent: if the run document or a pinned document changes while it is being
    taken, it is taken again.

    Raises:
        DocumentNotFoundError: the run, or a document it references, does not exist.
        SpecValidationError: the run document does not validate, a reference is not of the form
            ``scenes/<name>.yaml`` (``sensors/``, ``atmospheres/``), or the pinned set is
            inconsistent (``issues`` lists every problem).
        RevisionConflictError: the documents kept changing for five attempts; retry.
    """
    layout = open_layout(root)
    head = None
    for _ in range(5):
        head = require_head(layout, "run", run_name)
        result = check_text(read_text(layout, head), kind="run")
        if not isinstance(result.spec, RunSpec):
            raise SpecValidationError(result.errors)
        pins = {w: _pin(layout, result.spec, w) for w in ("scene", "sensor", "atmosphere")}
        warnings = [
            *(i for i in result.issues if not i.is_error),
            *_check_pinned_set(layout, result.spec, pins),
        ]
        again = head_revision(layout, "run", run_name)
        stable = again is not None and again.revision_id == head.revision_id
        for which, pin in pins.items():
            if pin.revision is not None:
                match = _REFERENCE.fullmatch(pin.reference)
                assert match is not None  # noqa: S101 - _pin matched it
                now = head_revision(layout, which, match.group(2))
                stable = stable and now is not None and now.revision_id == pin.revision.revision_id
        if stable:
            return RunSnapshot(
                run=head,
                scene=pins["scene"],
                sensor=pins["sensor"],
                atmosphere=pins["atmosphere"],
                warnings=_infos(sort_issues(warnings)),
            )
    assert head is not None  # noqa: S101
    raise RevisionConflictError(
        f"run {run_name!r} or a document it refers to kept changing while the snapshot was "
        "being taken (5 attempts); try again when the saves have stopped",
        current_revision_id=head.revision_id,
        current_number=head.number,
    )


@public
def verify_project(root: str | os.PathLike[str], *, repair_views: bool = False) -> VerifyResult:
    """Check every revision record and content file against its hash, every parent link, and
    that each ``documents/`` file equals the current revision.

    Problems are listed, not raised: damaged records, files and views, and entries of the
    revision store that cannot be documents (a symbolic link, a stray file). With
    ``repair_views`` an out-of-date or missing ``documents/`` file is rewritten from the
    current revision (revision data is never changed). See ``docs/guides/projects.md`` for what a
    passing check does and does not prove.
    """
    check_flag(repair_views, "repair_views")
    journal.recover(open_layout(root).root)
    layout = open_layout(root)
    problems: list[str] = []
    repaired: list[str] = []
    checked = 0
    for kind in KIND_DIRECTORIES:
        names, found = scan_documents(layout, kind)
        problems += [p.message for p in found]
        for name in names:
            try:
                history = read_history(layout, kind, name)
                for info in history:
                    read_text(layout, info)
                checked += len(history)
                expected = read_text(layout, history[-1])
            except OrssError as exc:
                problems.append(str(exc))
                continue
            except OSError as exc:
                problems.append(f"{kind} {name!r}: {exc.strerror or exc}")
                continue
            view = layout.documents_dir(kind) / f"{name}.yaml"
            try:
                actual = (
                    view.read_text("utf-8")
                    if view.is_file() and not _os.is_link_path(view)
                    else None
                )
            except (OSError, UnicodeDecodeError):
                actual = None
            if actual != expected:
                label = f"documents/{KIND_DIRECTORIES[kind]}/{name}.yaml"
                if repair_views:
                    why = refresh_view(layout, kind, name)
                    if why is None:
                        repaired.append(label)
                    else:
                        problems.append(f"{label} could not be repaired: {why}")
                else:
                    problems.append(
                        f"{label} does not match the current revision {history[-1].number}; "
                        "run verify_project with repair_views=True"
                    )
    return VerifyResult(
        ok=not problems,
        revisions_checked=checked,
        problems=tuple(problems),
        repaired=tuple(repaired),
    )
