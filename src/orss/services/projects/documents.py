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
import os
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from orss.errors import (
    DocumentNotFoundError,
    InvalidPatchError,
    InvalidProjectError,
    OrssError,
    SpecError,
    SpecValidationError,
)
from orss.scene.spec.models import SceneSpec
from orss.services.projects._guard import check_limit, public
from orss.services.projects._paths import check_document_name
from orss.services.projects._store import (
    Clock,
    Layout,
    canonical_size_issue,
    check_kind,
    commit_revision,
    conflict,
    find_revision,
    head_revision,
    list_document_names,
    names_head,
    open_layout,
    read_history,
    read_page,
    read_text,
    refresh_view,
    require_head,
    scan_documents,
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
    "snapshot_run",
    "verify_project",
]

type RevisionRef = str | int
PatchFormat = Literal["json_patch", "merge_patch"]

_AUTHOR_MAX = 200
_MESSAGE_MAX = 2000
_BIDI = frozenset("\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
_FORBIDDEN_CATEGORIES = frozenset({"Cc", "Cs", "Zl", "Zp"})
_REFERENCE = re.compile(r"(scenes|sensors|atmospheres)/([a-z0-9][a-z0-9_-]*)\.yaml")
_PLURAL_KIND = {"scenes": "scene", "sensors": "sensor", "atmospheres": "atmosphere"}


def _kind(kind: object) -> DocumentKind:
    return cast(DocumentKind, check_kind(kind))


def _check_text_field(value: object, field: str, limit: int, *, multiline: bool) -> str:
    if not isinstance(value, str):
        raise InvalidProjectError(f"{field} must be a string; got {type(value).__name__}")
    if len(value) > limit:
        raise InvalidProjectError(f"{field} has {len(value)} characters; at most {limit} allowed")
    for char in value:
        if multiline and char in "\n\t":
            continue
        if char in _BIDI:
            raise InvalidProjectError(
                f"{field} contains the bidirectional control character U+{ord(char):04X}, which "
                "can make text display differently from what it says; remove it"
            )
        if unicodedata.category(char) in _FORBIDDEN_CATEGORIES:
            raise InvalidProjectError(
                f"{field} contains the control or invalid character U+{ord(char):04X}; use plain "
                f"{'text (newlines and tabs are allowed)' if multiline else 'single-line text'}"
            )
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


def _canonical(
    spec: AnySpec | None, kind: DocumentKind, name: str, issues: list[Issue]
) -> tuple[AnySpec | None, str | None]:
    """The canonical text of a validated spec, or ``(None, None)`` after adding a ``too_large``
    issue to ``issues`` when that text is over the size limit."""
    if spec is None:
        return None, None
    text = dump_text(spec)
    too_large = canonical_size_issue(kind, name, text)
    if too_large is not None:
        issues.append(too_large)
        return None, None
    return spec, text


def _view_warning(done_warning: str | None, kind: DocumentKind) -> tuple[IssueInfo, ...]:
    if done_warning is None:
        return ()
    return (IssueInfo.warning(kind, "view_not_updated", done_warning),)


def _check_text_format(text_format: object) -> TextFormat:
    if text_format not in ("yaml", "json"):
        raise InvalidProjectError(f"text_format must be 'yaml' or 'json'; got {text_format!r}")
    return text_format


# ---------------------------------------------------------------------- public API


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
) -> SaveResult:
    """Validate a document and save it as a new revision.

    The document is validated as a spec of ``kind`` (and, for a run, against the documents it
    references); if it has errors nothing is saved and :class:`SpecValidationError` lists them.
    The canonical YAML text is stored; its SHA-256 is the revision's ``content_hash``. If that
    equals the current revision's, no revision is created and the result says so. A document
    whose canonical text is larger than the size limit (4 MiB) is refused with a ``too_large``
    issue, since it could not be read back.

    Once the revision is saved the save has succeeded: if ``documents/`` cannot be updated
    afterwards the result carries a ``view_not_updated`` warning instead of raising.

    With ``dry_run`` everything is checked and nothing is written: the result has
    ``dry_run=True``, ``valid``, and every error and warning in ``issues`` (an invalid document
    is reported there, not raised); a wrong ``base_revision`` still raises the conflict.

    Args:
        root: the project directory.
        kind: ``scene``, ``sensor``, ``atmosphere`` or ``run``.
        name: document name, ``[a-z0-9][a-z0-9_-]{0,63}``.
        content: YAML or JSON text (see ``text_format``), or an already parsed mapping.
        base_revision: the revision this edit is based on (number, id or id prefix); it must be
            the current revision, and is required unless the document does not exist yet.
        author: who saves (at most 200 characters, one line, no control or bidirectional
            characters).
        message: why (at most 2000 characters).
        text_format: ``"yaml"`` or ``"json"``, for text content.
        dry_run: validate and report without saving.
        clock: returns the time (a timezone-aware ``datetime``); defaults to the system clock.

    Raises:
        SpecValidationError: the document is invalid (``issues`` lists every problem).
        RevisionConflictError: ``base_revision`` is not the current revision (names it).
        InvalidDocumentNameError, InvalidProjectError, ProjectNotFoundError, UnsafePathError,
        ProjectIOError.
    """
    layout = open_layout(root)
    doc_kind = _kind(kind)
    check_document_name(name)
    author, message = _who(author, message)
    fmt = _check_text_format(text_format)
    spec, issues = _validated(layout, doc_kind, name, content, fmt)
    spec, text = _canonical(spec, doc_kind, name, issues)
    errors = [i for i in issues if i.is_error]
    if spec is None or text is None:
        if dry_run:
            return SaveResult(
                kind=doc_kind,
                name=name,
                created=False,
                revision=None,
                previous_revision_id=None,
                message=f"Dry run: the {kind} is not valid ({len(errors)} error(s)); nothing "
                "was saved.",
                dry_run=True,
                valid=False,
                issues=_infos(issues),
            )
        raise SpecValidationError(errors)
    done = commit_revision(
        layout,
        doc_kind,
        name,
        text,
        base=base_revision,
        author=author,
        message=message,
        restored_from=None,
        clock=clock or utc_now,
        dry_run=dry_run,
    )
    warnings = _infos([i for i in issues if not i.is_error])
    if dry_run:
        if done.revision is not None:
            note = f"no revision would be created: revision {done.revision.number} has this content"
        else:
            note = f"it would be saved as revision {done.next_number}"
        sentence = f"Dry run: the {kind} {name!r} is valid; {note}. Nothing was saved."
    elif done.created:
        assert done.revision is not None  # noqa: S101
        sentence = f"Saved {kind} {name!r} as revision {done.revision.number}."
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
        warnings=warnings + _view_warning(done.view_warning, doc_kind),
        dry_run=dry_run,
        valid=True,
        issues=_infos(issues) if dry_run else (),
    )


@public
def get_document(
    root: str | os.PathLike[str], kind: str, name: str, revision: RevisionRef | None = None
) -> DocumentContent:
    """The text of a document's current revision, or of ``revision`` (number, id or prefix).

    ``text`` is the exact stored canonical YAML, verified against its recorded SHA-256 on every
    read. ``data`` is the same document as plain data with every default filled in, the form
    that :func:`patch_document` addresses (and ``diff_documents(..., filled=True)`` compares);
    integers beyond +-(2^53 - 1) appear there as decimal strings (see
    ``stringified_integers``). If the stored text no longer validates, ``data`` is null and
    ``data_issues`` says why; the text is still returned.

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
    )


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
    limit: int | None = None,
    after: str | None = None,
) -> DocumentList:
    """The documents of the project (of one ``kind`` if given), each with its current revision.

    Sorted by kind (scene, sensor, atmosphere, run) then name. At most ``limit`` (default 50,
    at most 1000) are returned; ``total`` counts all, and a non-null ``next_cursor`` goes in
    ``after`` for the next page. Only the newest record of each document is read, so the call
    does not slow down as histories grow. A document whose records are damaged is listed with
    ``problem`` set instead of failing the call, and entries of the revision store that cannot
    be documents (a symbolic link, a stray file) are named in ``problems``.
    """
    layout = open_layout(root)
    kinds = [_kind(kind)] if kind is not None else list(KIND_DIRECTORIES)
    size = check_limit(limit)
    if after is not None and (not isinstance(after, str) or "/" not in after):
        raise InvalidProjectError(
            f"after must be the next_cursor of a previous page, such as 'scene/flat'; got {after!r}"
        )
    entries: list[tuple[DocumentKind, str]] = []
    problems: list[str] = []
    for k in kinds:
        names, found = scan_documents(layout, k)
        entries += [(cast(DocumentKind, k), n) for n in names]
        problems += found
    total = len(entries)
    if after is not None:
        order = {k: i for i, k in enumerate(KIND_DIRECTORIES)}
        a_kind, _, a_name = after.partition("/")
        if a_kind not in order:
            raise InvalidProjectError(f"after {after!r} does not start with a document kind")
        entries = [e for e in entries if (order[e[0]], e[1]) > (order[a_kind], a_name)]
    page = entries[:size]
    documents = tuple(_summary(layout, k, n) for k, n in page)
    more = len(entries) > size
    return DocumentList(
        documents=documents,
        total=total,
        next_cursor=f"{page[-1][0]}/{page[-1][1]}" if more else None,
        problems=tuple(problems),
    )


@public
def document_history(
    root: str | os.PathLike[str],
    kind: str,
    name: str,
    limit: int | None = None,
    *,
    before: int | None = None,
) -> HistoryResult:
    """A page of a document's revisions, newest first.

    At most ``limit`` (default 50, at most 1000) revisions are returned, older than revision
    number ``before`` (default: from the newest). ``total`` is the number of revisions; a
    non-null ``next_cursor`` goes in ``before`` for the next page. Only the records of the page
    are read, and the parent links inside it are checked; ``verify_project`` checks the whole
    chain.
    """
    layout = open_layout(root)
    doc_kind = _kind(kind)
    head = require_head(layout, doc_kind, name)
    size = check_limit(limit)
    if before is not None and (
        isinstance(before, bool) or not isinstance(before, int) or before < 1
    ):
        raise InvalidProjectError(
            f"before must be a revision number (1 or more) or null; got {before!r}"
        )
    page, cursor = read_page(layout, doc_kind, name, head, before=before, limit=size)
    return HistoryResult(
        kind=doc_kind, name=name, total=head.number, revisions=tuple(page), next_cursor=cursor
    )


def _plain(text: str, kind: str) -> object:
    return parse_text(text, "yaml", cast(DocumentKind, kind)).data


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
    ``unified_diff`` is the line diff of the canonical YAML.

    By default the stored (canonical) forms are compared, in which a field at its default value
    is absent. With ``filled=True`` the forms with every default filled in are compared, so the
    pointers are exactly the ones :func:`patch_document` addresses (and ``get_document(...).data``
    shows). Integers beyond +-(2^53 - 1) are given as strings (``stringified_integers``).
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
    spec, canonical = _canonical(spec, doc_kind, name, issues)
    if spec is None or canonical is None:
        raise SpecValidationError([i for i in issues if i.is_error])
    done = commit_revision(
        layout,
        doc_kind,
        name,
        canonical,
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
        + _view_warning(done.view_warning, doc_kind),
    )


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
    If valid and different, it is saved as a new revision (unless ``dry_run``); if invalid,
    nothing is saved and ``issues`` lists the problems in the spec issue format, with the
    patched ``document`` so the next patch can fix it. A path that does not exist raises
    :class:`PatchPathError` listing what exists at its parent.

    A patch is bounded: at most 500 operations, plain JSON values, and the patched document
    must stay within the document limits after every operation (more than that is an
    :class:`InvalidPatchError`). A valid patched document whose canonical text exceeds the size
    limit is reported as invalid with a ``too_large`` issue.

    Args:
        patch: for ``json_patch``, a list of operations such as
            ``[{"op": "replace", "path": "/seed", "value": 7}]``; for ``merge_patch`` an object
            such as ``{"metadata": {"name": "New"}}`` (``null`` deletes a key). A JSON string
            holding either is also accepted (strict JSON: no ``NaN``/``Infinity``, no
            duplicate keys).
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
        patch = load_patch_text(patch)
    head = require_head(layout, doc_kind, name)
    if base_revision is not None and not names_head(head, base_revision):
        find_revision(layout, doc_kind, name, base_revision)  # an unusable reference is not this
        raise conflict(doc_kind, name, head, base_revision)
    current = _full(read_text(layout, head), doc_kind)
    patched: Any = (
        apply_json_patch(current, patch)
        if patch_format == "json_patch"
        else apply_merge_patch(current, patch)
    )
    spec, issues = _validated(layout, doc_kind, name, patched, "yaml")
    spec, text = _canonical(spec, doc_kind, name, issues)
    shown, stringified = strict_json(patched)
    base: dict[str, Any] = {
        "kind": doc_kind,
        "name": name,
        "dry_run": dry_run,
        "base_revision_id": head.revision_id,
        "issues": _infos(issues),
        "document": shown,
        "stringified_integers": stringified,
    }
    if spec is None or text is None:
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
    if done.view_warning is not None:
        base["issues"] = base["issues"] + _view_warning(done.view_warning, doc_kind)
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


@public
def snapshot_run(root: str | os.PathLike[str], run_name: str) -> RunSnapshot:
    """The run document's current revision and the revisions of the scene, sensor and atmosphere
    it references, pinned.

    A job that records the snapshot can read exactly these revisions later with
    ``get_document(root, kind, name, revision=<revision_id>)`` whatever is saved meanwhile. A
    reference to a preset is pinned as the preset id (``revision`` null). The snapshot is
    consistent: if the run document changes while it is being taken, it is taken again.

    Raises:
        DocumentNotFoundError: the run, or a document it references, does not exist.
        SpecValidationError: the run document does not validate, or a reference is not of the
            form ``scenes/<name>.yaml`` (``sensors/``, ``atmospheres/``).
    """
    layout = open_layout(root)
    for _ in range(5):
        head = require_head(layout, "run", run_name)
        result = check_text(read_text(layout, head), kind="run")
        if not isinstance(result.spec, RunSpec):
            raise SpecValidationError(result.errors)
        pins = {w: _pin(layout, result.spec, w) for w in ("scene", "sensor", "atmosphere")}
        again = head_revision(layout, "run", run_name)
        if again is not None and again.revision_id == head.revision_id:
            return RunSnapshot(
                run=head, scene=pins["scene"], sensor=pins["sensor"], atmosphere=pins["atmosphere"]
            )
    raise DocumentNotFoundError(  # pragma: no cover - needs a writer that never stops
        f"run {run_name!r} kept changing while it was being read; try again"
    )


@public
def verify_project(root: str | os.PathLike[str], *, repair_views: bool = False) -> VerifyResult:
    """Check every revision record and content file against its hash, every parent link, and
    that each ``documents/`` file equals the current revision.

    Problems are listed, not raised: damaged records, files and views, and entries of the
    revision store that cannot be documents (a symbolic link, a stray file). With
    ``repair_views`` an out-of-date or missing ``documents/`` file is rewritten from the
    current revision (revision data is never changed). See ``docs/projects.md`` for what a
    passing check does and does not prove.
    """
    layout = open_layout(root)
    problems: list[str] = []
    repaired: list[str] = []
    checked = 0
    for kind in KIND_DIRECTORIES:
        names, found = scan_documents(layout, kind)
        problems += found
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
                    view.read_text("utf-8") if view.is_file() and not view.is_symlink() else None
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
