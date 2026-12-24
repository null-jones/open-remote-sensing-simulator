"""Undoing a write of several documents that did not finish.

A job that writes several documents says so first: :func:`start` records, in
``cache/unfinished-write.json`` of the project, each document and the revision it had. Before
each revision is written the job adds its id to the record (:func:`made`), and when the last one
is written it removes the record (:func:`finish`). A record that is still there means the writing
process failed or was killed; :func:`recover` then takes back what it wrote. It runs when the job
fails, at the next attempt, and when the project is opened or checked.

Writer and recovery hold the same lock (:func:`locked`), so a record is only undone when no
one is writing. Only what the writer itself wrote is taken back: a document is changed only if
its current revision is the very one whose id the record holds. Where that cannot be told
(a damaged record, or one without the ids) nothing is changed, and that is said.
"""

import contextlib
import json
import logging
import os
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

from orss._fsutil import atomic_write
from orss.errors import DocumentNotFoundError, OrssError, RevisionNotFoundError
from orss.services import file_lock

__all__ = ["finish", "locked", "made", "recover", "start", "undo"]

_FILE = "unfinished-write.json"
_LOCK = "place.lock"
_MAX_BYTES = 64 * 1024
_UNDONE = "Restored: the new one was not written whole"
_UNSURE = (
    "A write into this project did not finish, and which revisions it made cannot be told: "
    "nothing was removed or changed"
)

_log = logging.getLogger(__name__)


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
    record = {
        "author": author,
        "message": message,
        "documents": [[kind, name, before, None] for kind, name, before in documents],
    }
    _write(root, record)


def made(root: str | os.PathLike[str], kind: str, name: str, revision_id: str) -> None:
    """Record the id of a revision that is about to be written. The caller holds the lock."""
    record = json.loads((Path(root) / "cache" / _FILE).read_bytes())
    for entry in record["documents"]:
        if entry[:2] == [kind, name]:
            entry[3] = revision_id
    _write(root, record)


def _write(root: str | os.PathLike[str], record: object) -> None:
    atomic_write(Path(root) / "cache", _FILE, json.dumps(record).encode(), overwrite=True)


def finish(root: str | os.PathLike[str]) -> None:
    """Remove the record: everything was written."""
    (Path(root) / "cache" / _FILE).unlink(missing_ok=True)


def undo(root: str | os.PathLike[str]) -> tuple[str, ...]:
    """Take back what the recorded writer wrote, last first, and remove the record. The caller
    holds the lock. What is left as it is although the writer wrote it, or may have, is said in
    the sentences returned."""
    path = Path(root) / "cache" / _FILE
    try:
        if path.is_symlink() or path.stat().st_size > _MAX_BYTES:
            raise ValueError
        record = json.loads(path.read_bytes())
        author = str(record["author"])
        documents = [
            (str(k), str(n), None if p is None else int(p), None if i is None else str(i))
            for k, n, p, i in record["documents"]
        ]
    except FileNotFoundError:
        return ()
    except (OSError, ValueError, KeyError, TypeError):
        documents, author = [], ""
        left = [_UNSURE]
    else:
        left = []
    for kind, name, before, revision_id in reversed(documents):
        if revision_id is None:
            continue  # it was not written
        try:
            said = _take_back(root, kind, name, before, revision_id, author)
        except (OrssError, OSError) as exc:
            said = f"The {kind} {name!r} could not be taken back: {exc}"
        if said:
            left.append(said)
    with contextlib.suppress(OSError):
        finish(root)
    for sentence in left:
        _log.warning("%s", sentence)
    return tuple(left)


def _take_back(
    root: str | os.PathLike[str],
    kind: str,
    name: str,
    before: int | None,
    revision_id: str,
    author: str,
) -> str | None:
    # Imported here: the document services call back into this module.
    from orss.services.projects.documents import (
        delete_document,
        document_history,
        get_document,
        restore_revision,
    )

    try:
        head = document_history(root, kind, name, limit=1).revisions[0]
    except DocumentNotFoundError:
        return None  # it was never written
    if head.revision_id != revision_id:
        try:
            get_document(root, kind, name, revision=revision_id)
        except RevisionNotFoundError:
            return None  # it was never written: the current revision is someone else's
        return f"The {kind} {name!r} was saved again after the unfinished write; it is left as is"
    if before is None:
        delete_document(root, kind, name)
    else:
        restore_revision(
            root, kind, name, before, base_revision=head.number, author=author, message=_UNDONE
        )
    return None


def _busy() -> None:
    raise _BusyError


def recover(root: str | os.PathLike[str]) -> None:
    """Undo an unfinished write of the project if there is one and no one is writing. It never
    raises for a project that cannot be changed."""
    if not (Path(root) / "cache" / _FILE).exists():
        return
    with contextlib.suppress(_BusyError, OrssError, OSError), locked(root, _busy):
        undo(root)
