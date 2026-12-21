"""Rejected documents kept for a short while, so that a typo does not cost a full resend.

A :class:`DraftStore` lives in one server process (nothing is written to disk). A document that
did not validate is put in it and gets a ``draft_id``; :func:`patch_draft` applies a patch to
the draft and saves it when it validates.
"""

import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from orss.errors import DraftNotFoundError, InvalidPatchError, OrssError
from orss.services.projects import SaveResult, save_document
from orss.services.projects.documents import PatchFormat, RevisionRef
from orss.services.projects.patching import (
    apply_json_patch,
    apply_merge_patch,
    load_patch_text,
)
from orss.services.specs.documents import parse_text

__all__ = ["DRAFT_TTL_S", "MAX_DRAFTS", "MAX_DRAFT_CHARS", "Draft", "DraftStore", "patch_draft"]

DRAFT_TTL_S = 900.0
"""How long a draft is kept, seconds."""
MAX_DRAFTS = 20
"""Most drafts kept; the oldest goes first."""
MAX_DRAFT_CHARS = 4 * 1024 * 1024
"""Most text of a document kept as a draft."""


@dataclass(frozen=True, slots=True)
class Draft:
    """A rejected document: where it was meant to go and its content as plain data."""

    draft_id: str
    root: str
    kind: str
    name: str
    data: Any
    base_revision: RevisionRef | None
    expires_s: float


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
        if isinstance(content, str | bytes):
            if len(content) > MAX_DRAFT_CHARS:
                return None
            try:
                data = parse_text(content, "yaml").data
            except OrssError:
                return None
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
    saved = save_document(
        root,
        kind,
        name,
        patched,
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
            store.keep(root, kind, name, patched, base, draft_id=draft_id)
    return saved
