"""Rejected documents kept for a short while, so that a typo does not cost a full resend.

A :class:`DraftStore` lives in one server process (nothing is written to disk). A document that
did not validate is put in it and gets a ``draft_id``; :func:`patch_draft` applies a patch to
the draft and saves it when it validates. A draft written as text keeps its comments and
layout through those patches.
"""

import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from orss.errors import DraftNotFoundError, InvalidPatchError, OrssError
from orss.services.projects import SaveResult, save_document
from orss.services.projects.content import (
    comments_emptied_warning,
    comments_lost_warning,
    normalise_text,
)
from orss.services.projects.documents import PatchFormat, RevisionRef
from orss.services.projects.models import IssueInfo
from orss.services.projects.patching import (
    apply_json_patch,
    apply_merge_patch,
    load_patch_text,
    same_json,
)
from orss.services.projects.textpatch import patch_text
from orss.services.specs.documents import parse_text
from orss.services.specs.layout import comment_lines

__all__ = ["DRAFT_TTL_S", "MAX_DRAFTS", "MAX_DRAFT_CHARS", "Draft", "DraftStore", "patch_draft"]

DRAFT_TTL_S = 900.0
"""How long a draft is kept, seconds."""
MAX_DRAFTS = 20
"""Most drafts kept; the oldest goes first."""
MAX_DRAFT_CHARS = 4 * 1024 * 1024
"""Most text of a document kept as a draft."""


@dataclass(frozen=True, slots=True)
class Draft:
    """A rejected document: where it was meant to go, its content as plain data and, if it was
    written as text, that text."""

    draft_id: str
    root: str
    kind: str
    name: str
    data: Any
    base_revision: RevisionRef | None
    expires_s: float
    text: str | None = None


class DraftStore:
    """Bounded, expiring drafts. ``clock`` returns seconds (monotonic)."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._drafts: dict[str, Draft] = {}
        self._made = 0

    def keep(
        self,
        root: str | os.PathLike[str],
        kind: str,
        name: str,
        content: object,
        base_revision: RevisionRef | None,
        *,
        draft_id: str | None = None,
    ) -> str | None:
        """Keep a rejected ``content`` (text or a mapping) and return its id; ``None`` if it
        cannot be patched (unreadable text, not a mapping, or too large)."""
        data = content
        text = None
        if isinstance(content, str | bytes):
            if len(content) > MAX_DRAFT_CHARS:
                return None
            try:
                data = parse_text(content, "yaml").data
            except OrssError:
                return None
            text = normalise_text(content)
        if not isinstance(data, dict):
            return None
        with self._lock:
            self._expire()
            if draft_id is None:
                self._made += 1
                draft_id = f"draft-{self._made}"
            self._drafts.pop(draft_id, None)
            while len(self._drafts) >= MAX_DRAFTS:
                del self._drafts[next(iter(self._drafts))]
            self._drafts[draft_id] = Draft(
                draft_id,
                os.fspath(root),
                kind,
                name,
                data,
                base_revision,
                self._clock() + DRAFT_TTL_S,
                text,
            )
        return draft_id

    def get(self, root: str | os.PathLike[str], kind: str, name: str, draft_id: str) -> Draft:
        """The draft ``draft_id`` of that document.

        Raises:
            DraftNotFoundError: unknown, expired or of another document.
        """
        with self._lock:
            self._expire()
            draft = self._drafts.get(draft_id)
        if draft is None or (draft.root, draft.kind, draft.name) != (os.fspath(root), kind, name):
            raise DraftNotFoundError(
                f"there is no draft {draft_id[:40]!r} for this {kind} document (drafts last "
                f"{DRAFT_TTL_S / 60:.0f} minutes); send the whole document again"
            )
        return draft

    def drop(self, draft_id: str) -> None:
        with self._lock:
            self._drafts.pop(draft_id, None)

    def _expire(self) -> None:
        now = self._clock()
        for key in [k for k, d in self._drafts.items() if d.expires_s <= now]:
            del self._drafts[key]


def patch_draft(
    store: DraftStore,
    root: str | os.PathLike[str],
    kind: str,
    name: str,
    draft_id: str,
    patch: object,
    *,
    patch_format: PatchFormat = "json_patch",
    base_revision: RevisionRef | None = None,
    dry_run: bool = False,
    author: str = "anonymous",
    message: str = "",
) -> SaveResult:
    """Apply ``patch`` to a draft as it was written (defaults are not filled in) and save the
    outcome like :func:`~orss.services.projects.save_document`. A result that is still invalid
    updates the draft under the same id; a saved one removes it.

    ``base_revision`` replaces the one the draft was written with (needed when an existing
    document was written without one)."""
    draft = store.get(root, kind, name, draft_id)
    if isinstance(patch, str):
        patch = load_patch_text(patch)
    if patch_format not in ("json_patch", "merge_patch"):
        raise InvalidPatchError("patch_format must be 'json_patch' or 'merge_patch'")
    apply = apply_json_patch if patch_format == "json_patch" else apply_merge_patch
    patched = apply(draft.data, patch, label=f"{kind} draft {name!r}")
    content, warnings = _patched_text(draft, patch, patch_format, patched)
    saved = save_document(
        root,
        kind,
        name,
        content,
        base_revision=draft.base_revision if base_revision is None else base_revision,
        author=author,
        message=message,
        dry_run=dry_run,
    )
    if not dry_run:
        if saved.valid:
            store.drop(draft_id)
        else:
            base = draft.base_revision if base_revision is None else base_revision
            store.keep(root, kind, name, content, base, draft_id=draft_id)
    codes = {issue.code for issue in saved.issues}
    missing = tuple(w for w in warnings if w.code not in codes)
    return saved.model_copy(update={"issues": saved.issues + missing}) if missing else saved


def _patched_text(
    draft: Draft, patch: object, patch_format: PatchFormat, patched: Any
) -> tuple[Any, tuple[IssueInfo, ...]]:
    """The draft's text with the patch applied, if it says exactly what ``patched`` does;
    else ``patched`` itself. And what to tell the caller about comments that are gone."""
    if draft.text is None:
        return patched, ()
    emptied: list[bool] = []
    text = patch_text(draft.text, patch, draft.data, patch_format=patch_format, emptied=emptied)
    if text is not None:
        try:
            data = parse_text(text, "yaml").data
        except OrssError:
            text = None
        else:
            if same_json(data, patched):
                return text, (comments_emptied_warning(draft.kind),) if emptied else ()
    if next(comment_lines(draft.text), None) is None:
        return patched, ()
    why = "the layout of the draft cannot be edited"
    return patched, (comments_lost_warning(draft.kind, why),)
