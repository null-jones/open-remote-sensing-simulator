"""Documents with revisions: save, get, list, history, diff, restore, patch, verify.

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
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from orss.errors import (
    InvalidPatchError,
    InvalidProjectError,
    OrssError,
    SpecError,
    SpecValidationError,
)
from orss.scene.spec.models import SceneSpec
from orss.services.projects._paths import check_document_name
from orss.services.projects._store import (
    Clock,
    Layout,
    check_kind,
    commit_revision,
    conflict,
    find_revision,
    head_revision,
    list_document_names,
    materialise,
    open_layout,
    read_history,
    read_text,
    require_head,
    utc_now,
)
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
    SaveResult,
    VerifyResult,
)
from orss.services.projects.patching import apply_json_patch, apply_merge_patch
from orss.services.specs.crosscheck import validate_run_documents
from orss.services.specs.documents import (
    AnySpec,
    TextFormat,
    check_data,
    check_text,
    dump_text,
    parse_text,
)
from orss.services.specs.presets import load_preset
from orss.services.specs.run import RunSpec
from orss.specs.codes import IssueCode
from orss.specs.issues import Issue, sort_issues

__all__ = [
    "diff_documents",
    "document_history",
    "get_document",
    "list_documents",
    "patch_document",
    "restore_revision",
    "save_document",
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
        raise InvalidProjectError(f"{field} must be a string; got {type(value).__name__}")
    if len(value) > limit:
        raise InvalidProjectError(f"{field} has {len(value)} characters; at most {limit} allowed")
    bad = [c for c in value if (ord(c) < 32 and not (multiline and c in "\n\t")) or ord(c) == 127]
    if bad or "\ud800" <= max(value, default="a") <= "\udfff":
        raise InvalidProjectError(
            f"{field} contains control or invalid characters; use plain "
            f"{'text' if multiline else 'single-line text'}"
        )
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise InvalidProjectError(f"{field} contains an unpaired surrogate") from None
    return value


def _who(author: str, message: str) -> tuple[str, str]:
    author = _check_text_field(author, "author", _AUTHOR_MAX, multiline=False).strip()
    if not author:
        raise InvalidProjectError("author must not be empty; give a name such as 'claude'")
    return author, _check_text_field(message, "message", _MESSAGE_MAX, multiline=True)


# ---------------------------------------------------------------------- validation


def _reference(
    layout: Layout, run: RunSpec, which: Literal["scene", "sensor", "atmosphere"]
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
    result = check_text(read_text(layout, head), kind=which, source=path)
    return (result.spec if result.ok else None), list(result.issues), path


def _run_issues(layout: Layout, run: RunSpec) -> list[Issue]:
    """Cross-document issues of ``run`` against the project's current documents."""
    issues: list[Issue] = []
    found: dict[str, AnySpec | None] = {}
    sources: dict[str, str] = {"run": ""}
    for which in ("scene", "sensor", "atmosphere"):
        spec, problems, source = _reference(layout, run, which)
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
) -> tuple[AnySpec | None, list[Issue]]:
    source = f"{KIND_DIRECTORIES[kind]}/{name}.yaml"
    if isinstance(content, str | bytes):
        result = check_text(content, text_format=text_format, kind=kind, source=source)
    else:
        result = check_data(content, kind, source=source)
    issues = list(result.issues)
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
            for i in _run_issues(layout, result.spec)
        ]
    ok = result.spec is not None and not any(i.is_error for i in issues)
    return (result.spec if ok else None), issues


def _infos(issues: Sequence[Issue]) -> tuple[IssueInfo, ...]:
    return tuple(IssueInfo.from_issue(i) for i in issues)


# ---------------------------------------------------------------------- public API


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
    clock: Clock | None = None,
) -> SaveResult:
    """Validate a document and save it as a new revision.

    The document is validated as a spec of ``kind`` (and, for a run, against the documents it
    references); if it has errors nothing is saved and :class:`SpecValidationError` lists them.
    The canonical YAML text is stored; its SHA-256 is the revision's ``content_hash``. If that
    equals the current revision's, no revision is created and the result says so.

    Args:
        root: the project directory.
        kind: ``scene``, ``sensor``, ``atmosphere`` or ``run``.
        name: document name, ``[a-z0-9][a-z0-9_-]{0,63}``.
        content: YAML or JSON text (see ``text_format``), or an already parsed mapping.
        base_revision: the revision this edit is based on (number, id or id prefix); ``None``
            only when the document does not exist yet.
        author: who saves (at most 200 characters, one line).
        message: why (at most 2000 characters).
        text_format: ``"yaml"`` or ``"json"``, for text content.
        clock: returns the time (UTC); defaults to the system clock.

    Raises:
        SpecValidationError: the document is invalid (``issues`` lists every problem).
        RevisionConflictError: ``base_revision`` is not the current revision (names it).
        InvalidDocumentNameError, InvalidProjectError, ProjectNotFoundError, UnsafePathError.
    """
    layout = open_layout(root)
    doc_kind = _kind(kind)
    check_document_name(name)
    author, message = _who(author, message)
    spec, issues = _validated(layout, doc_kind, name, content, text_format)
    if spec is None:
        raise SpecValidationError([i for i in issues if i.is_error])
    done = commit_revision(
        layout,
        doc_kind,
        name,
        dump_text(spec),
        base=base_revision,
        author=author,
        message=message,
        restored_from=None,
        clock=clock or utc_now,
    )
    warnings = _infos([i for i in issues if not i.is_error])
    if done.created:
        text = f"Saved {kind} {name!r} as revision {done.revision.number}."
    else:
        text = (
            f"No change: {kind} {name!r} already has exactly this content in its current "
            f"revision {done.revision.number}; no revision was created."
        )
    return SaveResult(
        kind=doc_kind,
        name=name,
        created=done.created,
        revision=done.revision,
        previous_revision_id=done.previous.revision_id if done.previous else None,
        message=text,
        warnings=warnings,
    )


def get_document(
    root: str | os.PathLike[str], kind: str, name: str, revision: RevisionRef | None = None
) -> DocumentContent:
    """The text of a document's current revision, or of ``revision`` (number, id or prefix).

    The content is verified against its recorded SHA-256 on every read.

    Raises:
        DocumentNotFoundError, RevisionNotFoundError, CorruptRevisionError, and the project
        errors of :func:`save_document`.
    """
    layout = open_layout(root)
    doc_kind = _kind(kind)
    head = require_head(layout, doc_kind, name)
    info = head if revision is None else find_revision(layout, doc_kind, name, revision)
    return DocumentContent(
        kind=doc_kind,
        name=name,
        revision=info,
        is_current=info.revision_id == head.revision_id,
        text=read_text(layout, info),
    )


def list_documents(root: str | os.PathLike[str], kind: str | None = None) -> DocumentList:
    """The documents of the project (of one ``kind`` if given), each with its current revision."""
    layout = open_layout(root)
    kinds = [_kind(kind)] if kind is not None else list(KIND_DIRECTORIES)
    found: list[DocumentSummary] = []
    for k in kinds:
        for name in list_document_names(layout, k):
            history = read_history(layout, k, name)
            found.append(
                DocumentSummary(
                    kind=cast(DocumentKind, k),
                    name=name,
                    revision_count=len(history),
                    current=history[-1],
                )
            )
    return DocumentList(documents=tuple(found))


def document_history(
    root: str | os.PathLike[str], kind: str, name: str, limit: int | None = None
) -> HistoryResult:
    """A document's revisions, newest first (at most ``limit``), with ``total`` counting all.

    The parent links and every record's hash are verified.
    """
    layout = open_layout(root)
    doc_kind = _kind(kind)
    check_document_name(name)
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise InvalidProjectError(f"limit must be a positive integer or null; got {limit!r}")
    history = read_history(layout, doc_kind, name)
    newest_first = list(reversed(history))
    return HistoryResult(
        kind=doc_kind,
        name=name,
        total=len(history),
        revisions=tuple(newest_first if limit is None else newest_first[:limit]),
    )


def _plain(text: str, kind: str) -> object:
    return parse_text(text, "yaml", cast(DocumentKind, kind)).data


def _full(text: str, kind: str) -> Any:
    """The document as plain data with every default filled in (what patches address)."""
    result = check_text(text, kind=cast(DocumentKind, kind))
    if result.spec is None:  # pragma: no cover - stored documents were valid when saved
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


def diff_documents(
    root: str | os.PathLike[str],
    kind: str,
    name: str,
    from_revision: RevisionRef,
    to_revision: RevisionRef | None = None,
) -> DiffResult:
    """Compare two revisions (``to_revision`` defaults to the current one).

    ``changes`` lists each added, removed or changed value by RFC 6901 JSON Pointer (arrays are
    compared index by index, so inserting an item shifts the items after it);
    ``unified_diff`` is the line diff of the canonical YAML.
    """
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
    _changes(_plain(old_text, doc_kind), _plain(new_text, doc_kind), "", changes)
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
        changes=tuple(changes),
        unified_diff=unified,
    )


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
    """Make ``revision``'s content the current content, as a *new* revision (history is kept).

    The old content is validated again (a run is checked against the current documents it
    refers to). ``base_revision`` defaults to the current revision, since a restore replaces
    the content whatever it is; name it to require that nobody saved in between. When the
    content already equals the current revision, nothing is created.
    """
    layout = open_layout(root)
    doc_kind = _kind(kind)
    author, message = _who(author, message)
    head = require_head(layout, doc_kind, name)
    old = find_revision(layout, doc_kind, name, revision)
    text = read_text(layout, old)
    spec, issues = _validated(layout, doc_kind, name, text, "yaml")
    if spec is None:
        raise SpecValidationError([i for i in issues if i.is_error])
    done = commit_revision(
        layout,
        doc_kind,
        name,
        text,
        base=head.revision_id if base_revision is None else base_revision,
        author=author,
        message=message or f"Restore revision {old.number}",
        restored_from=old.revision_id,
        clock=clock or utc_now,
    )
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
        warnings=_infos([i for i in issues if not i.is_error]),
    )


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
    If valid and different, it is saved as a new revision (unless ``dry_run``); if invalid,
    nothing is saved and ``issues`` lists the problems in the spec issue format, with the
    patched ``document`` so the next patch can fix it. A path that does not exist raises
    :class:`PatchPathError` listing what exists at its parent.

    Args:
        patch: for ``json_patch``, a list of operations such as
            ``[{"op": "replace", "path": "/seed", "value": 7}]``; for ``merge_patch`` an object
            such as ``{"metadata": {"name": "New"}}`` (``null`` deletes a key). A JSON string
            holding either is also accepted.
        base_revision: optionally require the patch to apply to this revision; it must be the
            current one, else :class:`RevisionConflictError`.
        dry_run: validate and return the would-be document without saving.

    Raises:
        InvalidPatchError, PatchPathError, PatchTestFailedError: the patch is malformed or does
            not fit the document. RevisionConflictError, DocumentNotFoundError, ...
    """
    layout = open_layout(root)
    doc_kind = _kind(kind)
    author, message = _who(author, message)
    if patch_format not in ("json_patch", "merge_patch"):
        raise InvalidPatchError(
            f"patch_format must be 'json_patch' or 'merge_patch'; got {patch_format!r}"
        )
    if isinstance(patch, str):
        try:
            patch = json.loads(patch)
        except ValueError as exc:
            raise InvalidPatchError(f"the patch is a string but not valid JSON: {exc}") from None
    head = require_head(layout, doc_kind, name)
    if base_revision is not None and (
        find_revision(layout, doc_kind, name, base_revision).revision_id != head.revision_id
    ):
        raise conflict(doc_kind, name, head, base_revision)
    current = _full(read_text(layout, head), doc_kind)
    patched: Any = (
        apply_json_patch(current, patch)
        if patch_format == "json_patch"
        else apply_merge_patch(current, patch)
    )
    spec, issues = _validated(layout, doc_kind, name, patched, "yaml")
    base: dict[str, Any] = {
        "kind": doc_kind,
        "name": name,
        "dry_run": dry_run,
        "base_revision_id": head.revision_id,
        "issues": _infos(issues),
        "document": patched,
    }
    if spec is None:
        return PatchResult(
            **base,
            valid=False,
            saved=False,
            changed=True,
            revision=None,
            text=None,
            message=f"The patched {kind} is not valid ({sum(i.is_error for i in issues)} "
            "error(s)); nothing was saved. Fix the issues and patch again.",
        )
    text = dump_text(spec)
    changed = text != read_text(layout, head)
    if not changed:
        return PatchResult(
            **base,
            valid=True,
            saved=False,
            changed=False,
            revision=None,
            text=text,
            message="No change: the patch leaves the document as it is; no revision created.",
        )
    if dry_run:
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
        base=head.revision_id,
        author=author,
        message=message,
        restored_from=None,
        clock=clock or utc_now,
    )
    return PatchResult(
        **base,
        valid=True,
        saved=done.created,
        changed=True,
        revision=done.revision,
        text=text,
        message=f"Saved the patched {kind} {name!r} as revision {done.revision.number}.",
    )


def verify_project(root: str | os.PathLike[str], *, repair_views: bool = False) -> VerifyResult:
    """Check every revision record and content file against its hash, every parent link, and
    that each ``documents/`` file equals the current revision.

    Problems are listed, not raised. With ``repair_views`` an out-of-date or missing
    ``documents/`` file is rewritten from the current revision (revision data is never changed).
    """
    layout = open_layout(root)
    problems: list[str] = []
    repaired: list[str] = []
    checked = 0
    for kind in KIND_DIRECTORIES:
        for name in list_document_names(layout, kind):
            try:
                history = read_history(layout, kind, name)
                for info in history:
                    read_text(layout, info)
                checked += len(history)
            except OrssError as exc:
                problems.append(str(exc))
                continue
            view = layout.documents_dir(kind) / f"{name}.yaml"
            expected = read_text(layout, history[-1])
            try:
                actual = (
                    view.read_text("utf-8") if view.is_file() and not view.is_symlink() else None
                )
            except (OSError, UnicodeDecodeError):
                actual = None
            if actual != expected:
                label = f"documents/{KIND_DIRECTORIES[kind]}/{name}.yaml"
                if repair_views:
                    materialise(layout, kind, name)
                    repaired.append(label)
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
