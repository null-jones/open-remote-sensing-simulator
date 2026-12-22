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

from orss.errors import HandEditNotDiscardableError, RevisionConflictError
from orss.services.projects import (
    FileEdit,
    IssueInfo,
    SaveResult,
    discard_document_edit,
    file_edit_content,
    restore_revision,
    take_in_edits,
)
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


def describe_hand_edit(root: str | os.PathLike[str], kind: str, name: str) -> HandEdit:
    """The difference between a changed file and the saved revision, and the choices.

    Discarding is offered only where nothing is lost that could not be kept: a file over the
    size limit, or one that cannot be read, has to be moved away by hand.

    Raises:
        DocumentNotFoundError: the file does not differ from its document.
    """
    found = file_edit_content(root, kind, name)
    edit, saved = found.edit, found.saved
    data = found.data or b""
    text = data[:MAX_DOCUMENT_BYTES].decode("utf-8", "replace")
    label = "not saved" if edit.revision is None else f"revision {edit.revision}"
    diff = "".join(
        difflib.unified_diff(
            (saved or "").splitlines(keepends=True),
            text.splitlines(keepends=True),
            fromfile=label,
            tofile=edit.path,
        )
    )
    can_discard = False
    recovery: Recovery = "none"
    if saved is None:
        note = (
            "This file was never saved as a document, so it cannot be discarded here. "
            "Take it in, or move the file away yourself."
        )
    elif found.data is None:
        note = (
            f"The file cannot be read, so no copy of it can be kept and it is not discarded "
            f"here. Move {edit.path} out of the project yourself."
        )
    elif len(data) > MAX_DOCUMENT_BYTES:
        note = (
            f"The file is too large for a copy to be kept, so it is not discarded here. Move "
            f"{edit.path} out of the project yourself, then discard."
        )
    elif edit.holds_revision is not None:
        can_discard, recovery = True, "history"
        note = f"The file holds revision {edit.holds_revision}, which stays in the history."
    elif found.new_revision and found.saved_valid:
        can_discard, recovery = True, "history"
        note = (
            "The edit is first saved as a revision and then the current one is restored, so "
            "you can get it back from the history."
        )
    else:
        can_discard, recovery = True, "file"
        if not found.valid:
            why = "cannot be saved as a revision"
        elif not found.new_revision:
            why = "differs only in line ends or a byte-order mark, which revisions do not keep"
        else:
            why = "cannot be followed by the saved revision, which no longer validates"
        note = (
            f"The edit {why}, so it will NOT be in the history. A copy is kept as "
            f"revisions/objects/{hashlib.sha256(data).hexdigest()}.yaml in the project."
        )
    return HandEdit(
        edit=edit,
        digest=hashlib.sha256(data).hexdigest(),
        diff=diff[:_MAX_DIFF_CHARS],
        can_take_in=found.valid,
        issues=found.issues,
        can_discard=can_discard,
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
        DocumentNotFoundError: there is no hand edit.
        HandEditNotDiscardableError: discarding would destroy work that cannot be kept, or
            there is no saved revision to go back to.
        RevisionConflictError: the file or the document changed meanwhile.
    """
    seen = describe_hand_edit(root, kind, name)
    if seen.digest != digest:
        raise RevisionConflictError("the file changed again; look at the difference once more")
    if not seen.can_discard:
        raise HandEditNotDiscardableError(seen.recovery_note)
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
