"""Validated scenes kept in memory, so that each distinct scene text is validated once.

Validating a scene of 5,000 objects takes seconds (it places every scattered copy), and one
edit or check used to do it three or four times. :func:`orss.services.specs.documents.check_text`
now keeps what validation found, for the life of the process.

**Key.** The SHA-256 of the text's bytes, their number, the text format (YAML or JSON) and the
reader's limits (bytes, depth, values). Nothing else decides the result: validating a scene
document opens no file (``tests/services/specs/test_scene_cache.py`` holds this), so there is no
base folder or file time in the key. Meshes, elevation files and material packs are read by
their users *after* validation, on every call, and a change to one is seen there. What does
depend on the caller, the material catalogue, the source name and the line numbers, is applied
to the stored result on every call. The other limits of a scene are constants of the code.

**Canonical text.** The canonical YAML of a text is a function of the text alone and takes
half a second to write for 5,000 boxes, so an edit keeps it here too, under a key of its own.
So is the YAML of each object, material and scatter entry, under its value, so that the
canonical text of an edited document writes only what the edit changed.

**Isolation.** An entry is the pickled bytes of the result, and every hit unpickles its own
copy: nothing a caller does to the model (its mappings are plain dicts) can reach another
caller. The bytes are made here from validated objects and never leave the process, which is
what makes unpickling them safe.

**Size.** Entries are bounded by the sum of their bytes, dropping those unused longest. A
validated scene is about five times its text (6.5 MB for 5,000 boxes, which is what it holds in
memory); its canonical text and the text of its entries are each counted with 1 KB besides
their bytes (another 7 MB for 5,000 boxes).
``ORSS_SCENE_CACHE_MB`` sets the bound; ``ORSS_SCENE_CACHE=off`` (or a size of 0) switches the
cache off.

This module imports the standard library only.
"""

import hashlib
import os
import threading
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager

__all__ = [
    "DEFAULT_SIZE_MB",
    "SCENE_CACHE_SIZE_VARIABLE",
    "SCENE_CACHE_VARIABLE",
    "SceneCache",
    "keep_entry",
    "remember_canonical",
    "remembered_canonical",
    "written_entry",
]

SCENE_CACHE_VARIABLE = "ORSS_SCENE_CACHE"
SCENE_CACHE_SIZE_VARIABLE = "ORSS_SCENE_CACHE_MB"
DEFAULT_SIZE_MB = 128
_OFF = ("off", "0", "none")
_ENTRY_BYTES = 1024
"""Counted for each entry besides its value: more than the key and the objects' headers take."""

type Key = tuple[bytes, int, str, tuple[int, ...]]


def limit_bytes() -> int:
    """The size the cache may grow to, read from the environment on each call; 0 is off."""
    if os.environ.get(SCENE_CACHE_VARIABLE, "").strip().lower() in _OFF:
        return 0
    try:
        megabytes = int(os.environ.get(SCENE_CACHE_SIZE_VARIABLE, DEFAULT_SIZE_MB))
    except ValueError:
        megabytes = DEFAULT_SIZE_MB
    return max(megabytes, 0) * 1_000_000


def _canonical_key(text: str | bytes) -> Key:
    # A form of its own, so that it can never be taken for a validated scene.
    return text_key(text, "canonical", ())


def remembered_canonical(text: str | bytes) -> str | None:
    """The canonical YAML of what the scene ``text`` says, if :func:`remember_canonical` had it."""
    if limit_bytes() == 0:
        return None
    found = SCENES.get(_canonical_key(text))
    return None if found is None else found.decode("utf-8")


def remember_canonical(text: str | bytes, canonical: str) -> None:
    """Keep the canonical YAML of a scene text, to be written from the text once only. The
    caller has established that reading ``text`` gives a document with this canonical form."""
    limit = limit_bytes()
    if limit:
        SCENES.put(_canonical_key(text), canonical.encode("utf-8"), limit)


def written_entry(token: bytes) -> str | None:
    """The YAML of one entry of a document, if :func:`keep_entry` had it."""
    found = SCENES.get(text_key(token, "entry", ()))
    return None if found is None else found.decode("utf-8")


def keep_entry(token: bytes, written: str) -> None:
    limit = limit_bytes()
    if limit:
        SCENES.put(text_key(token, "entry", ()), written.encode("utf-8"), limit)


def text_key(text: str | bytes, text_format: str, limits: tuple[int, ...]) -> Key:
    data = text if isinstance(text, bytes) else text.encode("utf-8", "surrogatepass")
    return hashlib.sha256(data).digest(), len(data), text_format, limits


class SceneCache:
    """Byte entries by key, least recently used first out, safe to use from several threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: OrderedDict[Key, bytes] = OrderedDict()
        self._size = 0
        # One lock per key that somebody is working on, with the number of threads at it.
        self._working: dict[Key, tuple[threading.Lock, int]] = {}

    @property
    def size_bytes(self) -> int:
        return self._size

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: Key) -> bytes | None:
        with self._lock:
            found = self._entries.get(key)
            if found is not None:
                self._entries.move_to_end(key)
            return found

    def put(self, key: Key, value: bytes, limit: int) -> None:
        """Keep ``value``, unless it alone is larger than ``limit``."""
        with self._lock:
            old = self._entries.pop(key, None)
            self._size -= 0 if old is None else len(old) + _ENTRY_BYTES
            if len(value) + _ENTRY_BYTES <= limit:
                self._entries[key] = value
                self._size += len(value) + _ENTRY_BYTES
            while self._size > limit:
                _, dropped = self._entries.popitem(last=False)
                self._size -= len(dropped) + _ENTRY_BYTES

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._size = 0

    @contextmanager
    def working_on(self, key: Key) -> Iterator[None]:
        """Held by one thread at a time for one key, so that others wait for its result
        instead of computing it too. An exception releases it, and the next one tries."""
        with self._lock:
            lock, users = self._working.get(key) or (threading.Lock(), 0)
            self._working[key] = (lock, users + 1)
        try:
            with lock:
                yield
        finally:
            with self._lock:
                lock, users = self._working[key]
                if users == 1:
                    del self._working[key]
                else:
                    self._working[key] = (lock, users - 1)

    def reset_after_fork(self) -> None:
        """A forked child must not wait for a lock a thread of its parent held."""
        self._lock = threading.Lock()
        self._working = {}


SCENES = SceneCache()
"""The cache of this process."""

if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=SCENES.reset_after_fork)
