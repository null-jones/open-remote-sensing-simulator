"""Undoing a write of several documents that did not finish.

A job that writes several documents says so first: :func:`start` records, in
``cache/unfinished-write.json`` of the project, each document and the revision it had. When the
last one is written the job removes the record (:func:`finish`). A record that is still there
means the writing process failed or was killed; :func:`recover` then takes back what it wrote.
It runs when the job fails, at the next attempt, and when the project is opened or checked.

Writer and recovery hold the same lock (:func:`locked`), so a record is only undone when no
one is writing. Only what the writer itself wrote is taken back: a document is left as it is
unless its current revision has the writer's author and message and follows the recorded one.
"""

import contextlib
import json
import os
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

from orss._fsutil import atomic_write
from orss.errors import OrssError
from orss.services import file_lock

__all__ = ["finish", "locked", "recover", "start", "undo"]

_FILE = "unfinished-write.json"
_LOCK = "place.lock"
_MAX_BYTES = 64 * 1024
_UNDONE = "Restored: the new one was not written whole"


class _BusyError(Exception):
    pass


@contextlib.contextmanager
def locked(root: str | os.PathLike[str], waiting: Callable[[], None]) -> Iterator[None]:
    """Hold the project's writing lock; ``waiting`` is called while another holds it and may
    raise to give up."""
    cache = Path(root) / "cache"
    cache.mkdir(exist_ok=True)
    with file_lock.held(cache / _LOCK, lambda owner: waiting(), remove=True):
        yield


def start(
    root: str | os.PathLike[str],
    documents: Sequence[tuple[str, str, int | None]],
    *,
    author: str,
    message: str,
) -> None:
    """Record ``(kind, name, revision number before, or None)`` of the documents that will be
    written, in this order. The caller holds the lock."""
    record = {"author": author, "message": message, "documents": [list(d) for d in documents]}
    atomic_write(Path(root) / "cache", _FILE, json.dumps(record).encode(), overwrite=True)


def finish(root: str | os.PathLike[str]) -> None:
    """Remove the record: everything was written."""
    (Path(root) / "cache" / _FILE).unlink(missing_ok=True)


def undo(root: str | os.PathLike[str]) -> None:
    """Take back what the recorded writer wrote, last first, and remove the record. The caller
    holds the lock. A step that cannot be taken is left out."""
    # Imported here: the document services call back into this module.
    from orss.services.projects.documents import (
        delete_document,
        document_history,
        restore_revision,
    )

    path = Path(root) / "cache" / _FILE
    try:
        if path.is_symlink() or path.stat().st_size > _MAX_BYTES:
            raise ValueError
        record = json.loads(path.read_bytes())
        author, message = str(record["author"]), str(record["message"])
        documents = [(str(k), str(n), p) for k, n, p in record["documents"]]
    except (OSError, ValueError, KeyError, TypeError):
        documents, author, message = [], "", ""  # nothing that can be acted on
    for kind, name, before in reversed(documents):
        with contextlib.suppress(OrssError, OSError, TypeError):
            head = document_history(root, kind, name, limit=1).revisions[0]
            if (head.author, head.message, head.number) != (author, message, (before or 0) + 1):
                continue
            if before is None:
                delete_document(root, kind, name)
            else:
                restore_revision(
                    root, kind, name, before, base_revision=head.number, author=author,
                    message=_UNDONE,
                )  # fmt: skip
    with contextlib.suppress(OSError):
        finish(root)


def _busy() -> None:
    raise _BusyError


def recover(root: str | os.PathLike[str]) -> None:
    """Undo an unfinished write of the project if there is one and no one is writing. It never
    raises for a project that cannot be changed."""
    if not (Path(root) / "cache" / _FILE).exists():
        return
    with contextlib.suppress(_BusyError, OrssError, OSError), locked(root, _busy):
        undo(root)
