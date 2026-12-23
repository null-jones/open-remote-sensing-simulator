"""Hand edits of ``documents/`` and which runs use a document.

The revisions are the source of truth and ``documents/`` is a view of the current ones, but
people edit those files. A save refuses to overwrite one that holds changes no revision has
(:class:`~orss.errors.DocumentEditedError`); :func:`file_edits` finds such files,
:func:`take_in_edits` makes one a new revision and :func:`discard_document_edit` puts the
current revision back. Whatever is replaced stays in ``revisions/objects``.
"""

import os
import re
from dataclasses import dataclass

from orss import _os
from orss.errors import (
    DocumentEditedError,
    DocumentNotFoundError,
    HandEditNotDiscardableError,
    OrssError,
)
from orss.services.projects._guard import public
from orss.services.projects._paths import check_document_name
from orss.services.projects._store import (
    Clock,
    Layout,
    ViewState,
    commit_revision,
    head_revision,
    keep_view,
    list_document_names,
    open_layout,
    read_text,
    read_view,
    refresh_view,
    require_head,
    utc_now,
    view_state,
)
from orss.services.projects.content import prepare
from orss.services.projects.documents import (
    _infos,
    _invalid_result,
    _kind,
    _validated,
    _view_warnings,
    _who,
)
from orss.services.projects.models import (
    KIND_DIRECTORIES,
    DocumentKind,
    FileEdit,
    IssueInfo,
    SaveResult,
)
from orss.services.specs.documents import parse_text
from orss.services.specs.serialization import MAX_DOCUMENT_BYTES
from orss.specs.codes import IssueCode
from orss.specs.issues import Issue

__all__ = [
    "MAX_FILE_EDITS",
    "FileEditContent",
    "discard_document_edit",
    "file_edit_content",
    "file_edits",
    "runs_using",
    "take_in_edits",
]

MAX_FILE_EDITS = 100
"""Most differing files :func:`file_edits` lists."""

_VIEW_NAME = re.compile(r"([a-z0-9][a-z0-9_-]{0,63})\.yaml")


def _path(kind: DocumentKind, name: str) -> str:
    return f"documents/{KIND_DIRECTORIES[kind]}/{name}.yaml"


def _describe(kind: DocumentKind, name: str, number: int | None, state: ViewState) -> str:
    path = _path(kind, name)
    if number is None:
        return (
            f"{path} was written by hand and has never been saved; take_in_edits makes it "
            "revision 1"
        )
    if state.holds is not None:
        return (
            f"{path} holds the content of revision {state.holds}, not of the current revision "
            f"{number}; the next save replaces it unless it is taken in as a new revision first"
        )
    return (
        f"{path} was edited by hand and is not what revision {number} holds; the documents here "
        "are the saved revisions, so the edit has no effect and saving is refused until it is "
        "taken in as a new revision or discarded"
    )


def _file_edit(kind: DocumentKind, name: str, number: int | None, state: ViewState) -> FileEdit:
    return FileEdit(
        kind=kind,
        name=name,
        path=_path(kind, name),
        revision=number,
        holds_revision=state.holds,
        message=_describe(kind, name, number, state),
    )


@public
def file_edits(root: str | os.PathLike[str]) -> tuple[FileEdit, ...]:
    """Every ``documents/<kind>/<name>.yaml`` that does not hold its document's current
    revision, at most :data:`MAX_FILE_EDITS`, by kind and name. Files that are missing, are
    not regular files or have other names are not listed (``verify_project`` checks views).

    Raises:
        InvalidProjectError, ProjectNotFoundError, UnsafePathError, ProjectIOError,
        CorruptRevisionError.
    """
    layout = open_layout(root)
    found: list[FileEdit] = []
    for raw in KIND_DIRECTORIES:
        kind = _kind(raw)
        directory = layout.documents_dir(kind)
        if not directory.is_dir():
            continue
        for entry in sorted(e.name for e in directory.iterdir()):
            match = _VIEW_NAME.fullmatch(entry)
            if match is None or len(found) >= MAX_FILE_EDITS:
                continue
            name = match.group(1)
            try:
                check_document_name(name)
            except OrssError:
                continue
            head = head_revision(layout, kind, name)
            state = view_state(layout, kind, name, head)
            if state is None:
                continue
            number = None if head is None else head.number
            found.append(_file_edit(kind, name, number, state))
    return tuple(found)


@dataclass(frozen=True, slots=True)
class FileEditContent:
    """A changed file as needed to decide between :func:`take_in_edits` and
    :func:`discard_document_edit`. Nothing is written to find it."""

    edit: FileEdit
    data: bytes | None
    """The file, cut at one byte over the document limit; ``None`` if it cannot be read."""
    saved: str | None
    """The current revision's text; ``None``: never saved."""
    valid: bool
    """:func:`take_in_edits` would accept the file."""
    issues: tuple[IssueInfo, ...]
    """Why not, and any warnings."""
    new_revision: bool
    """Taking it in would store a revision whose text differs from ``saved``."""
    saved_valid: bool
    """The current text still validates, so it can be restored over another revision."""


def _peek(layout: Layout, kind: DocumentKind, name: str) -> bytes | None:
    """:func:`read_view` for showing and refusing: ``None`` for a file that cannot be read."""
    try:
        return read_view(layout, kind, name)
    except DocumentEditedError:
        return None


@public
def file_edit_content(root: str | os.PathLike[str], kind: str, name: str) -> FileEditContent:
    """What :func:`take_in_edits` would make of the file under ``documents/``.

    Raises:
        DocumentNotFoundError: the file does not differ from its document.
    """
    layout = open_layout(root)
    doc_kind = _kind(kind)
    check_document_name(name)
    head = head_revision(layout, doc_kind, name)
    state = view_state(layout, doc_kind, name, head)
    path = layout.documents_dir(doc_kind) / f"{name}.yaml"
    data = _peek(layout, doc_kind, name)
    if state is None:
        # A file that is there and cannot be read differs for all anyone knows.
        if data is not None or _os.is_link_path(path) or not path.is_file():
            raise DocumentNotFoundError(
                f"the file of the {doc_kind} document {name!r} has no hand edit"
            )
        state = ViewState(edited=True)
    edit = _file_edit(doc_kind, name, None if head is None else head.number, state)
    saved = None if head is None else read_text(layout, head)
    saved_valid = False
    if saved is not None:
        _, of_saved = _validated(layout, doc_kind, name, saved, "yaml")
        saved_valid = not any(i.is_error for i in of_saved)

    found = None
    if data is None or len(data) > MAX_DOCUMENT_BYTES:
        code = IssueCode.SYNTAX_ERROR if data is None else IssueCode.TOO_LARGE
        why = "cannot be read" if data is None else f"is over {MAX_DOCUMENT_BYTES} bytes"
        issues = [Issue(doc_kind, "", code, f"{_path(doc_kind, name)} {why}")]
    else:
        spec, issues = _validated(layout, doc_kind, name, data, "yaml")
        found = prepare(layout, doc_kind, name, spec, issues, data, "yaml")
    warnings = () if found is None else found.warnings
    return FileEditContent(
        edit=edit,
        data=data,
        saved=saved,
        valid=found is not None,
        issues=_infos(issues) + warnings,
        new_revision=found is not None and found.text != saved,
        saved_valid=saved_valid,
    )


def _unchanged(layout: Layout, kind: DocumentKind, name: str, message: str) -> SaveResult:
    head = require_head(layout, kind, name)
    return SaveResult(
        kind=kind,
        name=name,
        created=False,
        revision=head,
        previous_revision_id=head.revision_id,
        message=message,
    )


@public
def take_in_edits(
    root: str | os.PathLike[str],
    kind: str,
    name: str,
    *,
    author: str = "anonymous",
    message: str = "",
    clock: Clock | None = None,
) -> SaveResult:
    """Validate the file under ``documents/`` and save it as a new revision.

    An edit that does not validate is a result (``valid=False``) and the file is left as it
    is. A valid one is stored as written, comments and layout included (with ``\n`` line ends
    and a final newline; the file is rewritten to match). An edit of comments or layout alone
    is a new revision too. Without an edit nothing happens.

    Raises:
        DocumentNotFoundError: there is neither a document nor a file of that name.
        RevisionConflictError: another save got in; call again.
    """
    layout = open_layout(root)
    doc_kind = _kind(kind)
    check_document_name(name)
    author, message = _who(author, message)
    head = head_revision(layout, doc_kind, name)
    data = read_view(layout, doc_kind, name)
    if data is None and head is None:
        raise DocumentNotFoundError(f"there is no {doc_kind} document or file {name!r}")
    if data is None or view_state(layout, doc_kind, name, head) is None:
        return _unchanged(layout, doc_kind, name, "No change: the file has no hand edit.")
    if len(data) > MAX_DOCUMENT_BYTES:
        issues = [
            Issue(
                doc_kind,
                "",
                IssueCode.TOO_LARGE,
                f"{_path(doc_kind, name)} is over {MAX_DOCUMENT_BYTES} bytes",
            )
        ]
        return _invalid_result(
            layout, doc_kind, name, issues, verb="the file is unchanged", dry_run=False
        )
    spec, issues = _validated(layout, doc_kind, name, data, "yaml")
    found = prepare(layout, doc_kind, name, spec, issues, data, "yaml")
    if found is None:
        return _invalid_result(
            layout, doc_kind, name, issues, verb="the file is unchanged", dry_run=False
        )
    keep_view(layout, doc_kind, name)
    done = commit_revision(
        layout,
        doc_kind,
        name,
        found.text,
        canonical=found.canonical,
        base=None if head is None else head.revision_id,
        author=author,
        message=message or "Take in a hand edit of the file",
        restored_from=None,
        clock=clock or utc_now,
        taking_in=True,
    )
    assert done.revision is not None  # noqa: S101
    # The file may differ from the stored text in its line ends alone.
    refresh_view(layout, doc_kind, name)
    if done.created:
        sentence = f"Took in the edited file as revision {done.revision.number}."
    else:
        sentence = (
            f"No change: the file differs from revision {done.revision.number} only in line "
            "ends or a byte-order mark; it was rewritten from that revision."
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


@public
def discard_document_edit(root: str | os.PathLike[str], kind: str, name: str) -> SaveResult:
    """Put the current revision's text back into ``documents/``, keeping the file's bytes in
    ``revisions/objects`` (the result's message names them).

    Raises:
        HandEditNotDiscardableError: the file is too large or cannot be read, so no copy of it
            can be kept, or it was never saved as a document. It is left as it is.
        DocumentNotFoundError: the document has no revision (delete the file by hand).
        ProjectIOError: the file could not be rewritten.
    """
    layout = open_layout(root)
    doc_kind = _kind(kind)
    check_document_name(name)
    _require_keepable(layout, doc_kind, name)
    head = require_head(layout, doc_kind, name)
    read_text(layout, head)
    if view_state(layout, doc_kind, name, head) is None:
        return _unchanged(layout, doc_kind, name, "No change: the file has no hand edit.")
    digest = keep_view(layout, doc_kind, name)
    failed = refresh_view(layout, doc_kind, name)
    if failed is not None:
        raise OSError(failed)
    kept = (
        "" if digest is None else f" The discarded text is kept in revisions/objects/{digest}.yaml."
    )
    return _unchanged(
        layout,
        doc_kind,
        name,
        f"Discarded the edit; the file holds revision {head.number} again.{kept}",
    )


def _require_keepable(layout: Layout, kind: DocumentKind, name: str) -> None:
    """Refuse to discard a file of which no copy can be kept, or that was never saved."""
    path = layout.documents_dir(kind) / f"{name}.yaml"
    if _os.is_link_path(path) or not path.is_file():
        return
    shown = _path(kind, name)
    data = _peek(layout, kind, name)
    if data is None or len(data) > MAX_DOCUMENT_BYTES:
        why = "cannot be read" if data is None else f"is over {MAX_DOCUMENT_BYTES} bytes"
        raise HandEditNotDiscardableError(
            f"{shown} {why}, so no copy of it can be kept and it was left as it is. Move it "
            "out of the project yourself."
        )
    if head_revision(layout, kind, name) is None:
        raise HandEditNotDiscardableError(
            f"{shown} was never saved as a document, so there is nothing to put back and it "
            "was left as it is. Take it in, or move the file away yourself."
        )


@public
def runs_using(root: str | os.PathLike[str], kind: str, name: str) -> tuple[str, ...]:
    """Names of the run documents whose current revision refers to the ``kind`` document
    ``name`` (``scene``, ``sensor`` or ``atmosphere``), sorted. A run that cannot be read is
    included, since it cannot be ruled out."""
    layout = open_layout(root)
    doc_kind = _kind(kind)
    check_document_name(name)
    if doc_kind == "run":
        return ()
    wanted = f"{KIND_DIRECTORIES[doc_kind]}/{name}.yaml"
    found = []
    for run in list_document_names(layout, "run"):
        try:
            data = parse_text(read_text(layout, require_head(layout, "run", run)), "yaml").data
        except OrssError:
            found.append(run)
            continue
        reference = data.get(doc_kind) if isinstance(data, dict) else None
        if isinstance(reference, dict) and reference.get("path") == wanted:
            found.append(run)
    return tuple(sorted(found))
