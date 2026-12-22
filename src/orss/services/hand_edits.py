"""Files under ``documents/`` changed by hand: what differs, and taking in or setting aside.

The revisions are the source of truth (see :mod:`orss.services.projects.edits`, which finds
the changed files and takes them in). This adds what a person needs before choosing: the
difference, whether the file can be taken in, and whether discarding it can be undone.
"""

import difflib
import hashlib
import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from orss.errors import DocumentNotFoundError, RevisionConflictError
from orss.services.projects import (
    FileEdit,
    IssueInfo,
    SaveResult,
    discard_document_edit,
    file_edits,
    restore_revision,
    take_in_edits,
)

# The bytes of a changed file are only readable through the store, and only the checks that
# `take_in_edits` itself makes can say whether it will accept them.
from orss.services.projects._store import (
    Layout,
    head_revision,
    open_layout,
    read_text,
    read_view,
)
from orss.services.projects.documents import _canonical, _infos, _validated
from orss.services.projects.models import DocumentKind
from orss.services.specs.serialization import MAX_DOCUMENT_BYTES

__all__ = ["HandEdit", "SetAside", "describe_hand_edit", "set_aside_hand_edit"]

_MAX_DIFF_CHARS = 200_000

Recovery = Literal["history", "file", "none"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HandEdit(_Model):
    """One changed file, as needed to decide what to do with it."""

    edit: FileEdit
    digest: str = Field(description="SHA-256 of the file; send it back to act on this text.")
    diff: str = Field(description="Unified diff from the saved revision to the file.")
    can_take_in: bool
    issues: tuple[IssueInfo, ...] = ()
    """Why it cannot be taken in, and any warnings."""
    can_discard: bool
    recovery: Recovery = Field(
        description="Where the file's text is after discarding: a revision in the history, only "
        "a file in the revision store, or nowhere."
    )
    recovery_note: str = Field(description="One or two sentences saying the same.")


class SetAside(_Model):
    """Outcome of discarding a hand edit."""

    recovery: Recovery
    message: str


def _find(root: str | os.PathLike[str], kind: str, name: str) -> FileEdit:
    for edit in file_edits(root):
        if edit.kind == kind and edit.name == name:
            return edit
    raise DocumentNotFoundError(f"the file of the {kind} document {name!r} has no hand edit")


def _still_valid(layout: Layout, kind: DocumentKind, name: str, text: str) -> bool:
    """Whether the saved text could be restored over another revision."""
    _, issues = _validated(layout, kind, name, text, "yaml")
    return not any(i.is_error for i in issues)


def describe_hand_edit(root: str | os.PathLike[str], kind: str, name: str) -> HandEdit:
    """The difference between a changed file and the saved revision, and the choices.

    Raises:
        DocumentNotFoundError: the file does not differ from its document.
    """
    edit = _find(root, kind, name)
    layout = open_layout(root)
    data = read_view(layout, edit.kind, name) or b""
    head = head_revision(layout, edit.kind, name)
    saved = "" if head is None else read_text(layout, head)
    text = data[:MAX_DOCUMENT_BYTES].decode("utf-8", "replace")
    label = "not saved" if head is None else f"revision {head.number}"
    diff = "".join(
        difflib.unified_diff(
            saved.splitlines(keepends=True),
            text.splitlines(keepends=True),
            fromfile=label,
            tofile=edit.path,
        )
    )
    spec, issues = _validated(layout, edit.kind, name, data, "yaml")
    _, canonical = _canonical(spec, edit.kind, name, issues)
    valid = canonical is not None and not any(i.is_error for i in issues)
    recovery: Recovery
    if head is None:
        recovery, note = (
            "none",
            "This file was never saved as a document, so it cannot be discarded here. "
            "Take it in, or delete the file yourself.",
        )
    elif len(data) > MAX_DOCUMENT_BYTES:
        recovery, note = (
            "none",
            "The file is too large to be kept. Discarding it destroys it: copy it first.",
        )
    elif edit.holds_revision is not None:
        recovery, note = (
            "history",
            f"The file holds revision {edit.holds_revision}, which stays in the history.",
        )
    elif valid and canonical != saved and _still_valid(layout, edit.kind, name, saved):
        recovery, note = (
            "history",
            "The edit is first saved as a revision and then the current one is restored, so "
            "you can get it back from the history.",
        )
    else:
        why = (
            "cannot be saved as a revision"
            if not valid
            else "differs only in layout or comments, which revisions do not hold"
        )
        recovery, note = (
            "file",
            f"The edit {why}, so it will NOT be in the history. A copy is kept as "
            f"revisions/objects/{hashlib.sha256(data).hexdigest()}.yaml in the project.",
        )
    return HandEdit(
        edit=edit,
        digest=hashlib.sha256(data).hexdigest(),
        diff=diff[:_MAX_DIFF_CHARS],
        can_take_in=valid,
        issues=_infos(issues),
        can_discard=head is not None,
        recovery=recovery,
        recovery_note=note,
    )


def set_aside_hand_edit(
    root: str | os.PathLike[str],
    kind: str,
    name: str,
    *,
    digest: str,
    author: str = "anonymous",
) -> SetAside:
    """Discard a hand edit, keeping it in the history where that is possible.

    Args:
        digest: of the text the caller looked at; a file changed since is left alone.

    Raises:
        DocumentNotFoundError: there is no hand edit, or no saved revision to go back to.
        RevisionConflictError: the file or the document changed meanwhile.
    """
    seen = describe_hand_edit(root, kind, name)
    if seen.digest != digest:
        raise RevisionConflictError("the file changed again; look at the difference once more")
    if not seen.can_discard:
        raise DocumentNotFoundError(seen.recovery_note)
    if seen.recovery == "history" and seen.edit.holds_revision is None:
        current = seen.edit.revision
        assert current is not None  # noqa: S101 - can_discard
        taken = take_in_edits(
            root, kind, name, author=author, message="Hand edit of the file, then set aside"
        )
        assert taken.revision is not None  # noqa: S101 - checked to be valid
        restored: SaveResult = restore_revision(
            root,
            kind,
            name,
            current,
            base_revision=taken.revision.revision_id,
            author=author,
            message=f"Discarded the hand edit kept as revision {taken.revision.number}",
        )
        if not restored.valid:
            raise RevisionConflictError(
                f"the edit was saved as revision {taken.revision.number}, but revision "
                f"{current} could not be restored: {restored.message}"
            )
        return SetAside(
            recovery="history",
            message=f"Discarded. The edit is revision {taken.revision.number} in the history.",
        )
    done = discard_document_edit(root, kind, name)
    return SetAside(
        recovery=seen.recovery,
        message=f"{done.message} {seen.recovery_note}" if seen.recovery != "file" else done.message,
    )
