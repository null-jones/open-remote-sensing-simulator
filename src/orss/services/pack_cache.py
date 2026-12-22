"""The cache of the starter material packs that runs build from the OpenSpecLib release:
building them takes some 45 CPU seconds, reading a saved one a fraction of a second.

An entry's name is a digest of everything a pack is made from: the bytes of the release files
read, the code and catalogues under ``orss.materials`` and ``orss.core`` (which hold the pack
rules and the definition), and the versions of the libraries that do the arithmetic. It is
written atomically (:meth:`~orss.materials.pack.MaterialPack.save`), and read with the pack's
own checks: a damaged entry is removed and built again.

One process builds an entry at a time: it holds an ``flock`` on a file beside it and writes there
how far it is. Others wait, then read what it saved; the lock of a process that died is free.

``ORSS_PACK_CACHE`` names the directory, or ``off``; default: the user's cache directory.
``ORSS_TABLE_CACHE=off``, the switch of the atmosphere tables, turns it off too unless
``ORSS_PACK_CACHE`` says otherwise. ``ORSS_PACK_CACHE_MB`` bounds the size (default 200); the
entries unused longest go first.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import sys
import time
from collections.abc import Callable, Sequence
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

from orss._fsutil import try_lock
from orss.errors import MaterialError
from orss.materials.pack import MaterialPack
from orss.materials.starter import starter_pack, starter_sources, starter_transmittance_pack

__all__ = [
    "PACK_CACHE_SIZE_VARIABLE",
    "PACK_CACHE_VARIABLE",
    "PackBeingBuilt",
    "build_share",
    "cached_pack",
    "cached_starter_pack",
    "cached_starter_transmittance_pack",
    "pack_cache_root",
    "starter_pack_cached",
]

PACK_CACHE_VARIABLE = "ORSS_PACK_CACHE"
PACK_CACHE_SIZE_VARIABLE = "ORSS_PACK_CACHE_MB"
_TABLE_CACHE_VARIABLE = "ORSS_TABLE_CACHE"
_DEFAULT_SIZE_MB = 200
_OFF = ("off", "0", "none")
_FOLDER_NAME = re.compile(r"[0-9a-f]{16}")
_ENTRY_NAME = re.compile(r"[0-9a-f]{64}\.parquet")
#: how often a waiting process looks again
_WAIT_S = 0.2

#: ``progress(share)``: how much of a build is done, 0 to 1, or ``None`` if that is not known.
#: Called while building and while waiting for another process to.
ShareCallback = Callable[[float | None], None]


class PackBeingBuilt(Exception):  # noqa: N818 - a state to wait out, not an error
    """Another process is building the pack, and the caller would not wait."""


def pack_cache_root() -> Path | None:
    """The cache directory, or ``None`` when the cache is off or no home is known."""
    given = os.environ.get(PACK_CACHE_VARIABLE, "").strip()
    switch = given or os.environ.get(_TABLE_CACHE_VARIABLE, "").strip()
    if switch.lower() in _OFF:
        return None
    if given:
        return Path(given)
    try:
        if sys.platform == "darwin":
            base = Path.home() / "Library" / "Caches"
        else:
            base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    except RuntimeError:  # no home directory
        return None
    return base / "orss" / "material-packs"


@lru_cache(maxsize=1)
def _fingerprint() -> str:
    """Of the code and catalogues that decide what a pack holds."""
    package = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for part in ("materials", "core"):
        for source in sorted((package / part).rglob("*")):
            if source.is_file() and source.suffix != ".pyc":
                digest.update(source.relative_to(package).as_posix().encode())
                digest.update(source.read_bytes())
    for name in ("numpy", "pyarrow", "pydantic"):
        digest.update(f"{name}={version(name)};".encode())
    digest.update(f"{sys.version_info[:2]}".encode())
    return digest.hexdigest()[:16]


def _key(kind: str, sources: Sequence[Path]) -> str:
    digest = hashlib.sha256(f"{kind}\0".encode())
    for source in sources:
        with source.open("rb") as handle:
            digest.update(f"{source.name}\0".encode())
            digest.update(hashlib.file_digest(handle, "sha256").digest())
    return digest.hexdigest()


def _limit_bytes() -> int:
    try:
        megabytes = int(os.environ.get(PACK_CACHE_SIZE_VARIABLE, _DEFAULT_SIZE_MB))
    except ValueError:
        megabytes = _DEFAULT_SIZE_MB
    return max(megabytes, 0) * 1_000_000


def _trim(root: Path, limit_bytes: int) -> None:
    """Remove the entries unused longest until the cache fits. Only files named like entries,
    in directories named like fingerprints, are ever touched."""
    entries: list[tuple[float, int, Path]] = []
    with contextlib.suppress(OSError):
        for folder in root.iterdir():
            if not _FOLDER_NAME.fullmatch(folder.name) or folder.is_symlink():
                continue
            for path in folder.iterdir():
                if _ENTRY_NAME.fullmatch(path.name):
                    with contextlib.suppress(OSError):
                        stat = path.lstat()
                        entries.append((stat.st_mtime, stat.st_size, path))
    total = sum(size for _, size, _ in entries)
    for _, size, path in sorted(entries):
        if total <= limit_bytes:
            break
        with contextlib.suppress(OSError):
            path.unlink()
            total -= size
            path.parent.rmdir()  # only if now empty


def _entry(kind: str, sources: Sequence[Path]) -> Path | None:
    root = pack_cache_root()
    return None if root is None else root / _fingerprint() / f"{_key(kind, sources)}.parquet"


def _read(path: Path) -> MaterialPack | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        pack = MaterialPack.load(path)
    except (MaterialError, OSError):
        with contextlib.suppress(OSError):
            path.unlink()
        return None
    with contextlib.suppress(OSError):
        os.utime(path)  # used now: trimmed last
    return pack


def _share_in(fd: int) -> float | None:
    with contextlib.suppress(OSError, ValueError):
        share = float(os.pread(fd, 16, 0))
        if 0.0 <= share <= 1.0:
            return share
    return None


def _building_into(
    fd: int | None, progress: ShareCallback | None, check: Callable[[], None] | None
) -> ShareCallback:
    """What a build tells how far it is: written for those waiting, passed on to the caller."""

    def tell(share: float | None) -> None:
        if check is not None:
            check()
        if fd is not None and share is not None:
            with contextlib.suppress(OSError):
                os.pwrite(fd, f"{min(max(share, 0.0), 1.0):.4f}\n".encode(), 0)
        if progress is not None:
            progress(share)

    return tell


def _wait_for_lock(
    path: Path,
    wait: bool,
    progress: ShareCallback | None,
    check: Callable[[], None] | None,
) -> int | None:
    """The held lock of ``path``, or ``None`` if it cannot be had at all."""
    while True:
        if check is not None:
            check()
        try:
            fd = try_lock(path)
        except OSError:
            return None
        if fd is not None:
            return fd
        if not wait:
            raise PackBeingBuilt
        if progress is not None:
            share = None
            with contextlib.suppress(OSError):
                reading = os.open(path, os.O_RDONLY)
                try:
                    share = _share_in(reading)
                finally:
                    os.close(reading)
            progress(share)
        time.sleep(_WAIT_S)


def cached_pack(
    kind: str,
    sources: Sequence[Path],
    build: Callable[[ShareCallback], MaterialPack],
    *,
    progress: ShareCallback | None = None,
    check_cancelled: Callable[[], None] | None = None,
    wait: bool = True,
) -> MaterialPack:
    """``build(tell)``, through the cache. ``sources`` are the data files ``build`` reads,
    ``kind`` tells apart packs made from the same files; ``build`` may call ``tell`` with the
    share it has done. A cache that cannot be used costs time, never the result.

    Args:
        progress: called while this call builds or waits, not when the pack is there.
        check_cancelled: called meanwhile; what it raises stops the call.
        wait: whether to wait for another process that is building the same pack.

    Raises:
        PackBeingBuilt: another process is building and ``wait`` is false.
    """
    path = _entry(kind, sources)
    tell = _building_into(None, progress, check_cancelled)
    if path is None:
        tell(None)
        return build(tell)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        tell(None)
        return build(tell)
    if (pack := _read(path)) is not None:
        return pack
    lock = _wait_for_lock(path.with_suffix(".lock"), wait, progress, check_cancelled)
    try:
        if (pack := _read(path)) is not None:  # built while this one waited
            return pack
        if lock is not None:
            with contextlib.suppress(OSError):
                os.ftruncate(lock, 0)
        tell = _building_into(lock, progress, check_cancelled)
        tell(0.0)
        pack = build(tell)
        with contextlib.suppress(MaterialError, OSError):
            pack.save(path, overwrite=True)
    finally:
        if lock is not None:
            os.close(lock)
    _trim(path.parent.parent, _limit_bytes())
    return pack


def cached_starter_pack(
    *,
    progress: ShareCallback | None = None,
    check_cancelled: Callable[[], None] | None = None,
    wait: bool = True,
) -> MaterialPack:
    """:func:`~orss.materials.starter.starter_pack` of ``ORSS_OPENSPECLIB_DIR``, cached."""

    def build(tell: ShareCallback) -> MaterialPack:
        return starter_pack(progress=lambda _, done, total: tell(done / max(total, 1)))

    return cached_pack(
        "reflectance",
        starter_sources(),
        build,
        progress=progress,
        check_cancelled=check_cancelled,
        wait=wait,
    )


def cached_starter_transmittance_pack() -> MaterialPack:
    """:func:`~orss.materials.starter.starter_transmittance_pack`, cached."""
    return cached_pack(
        "transmittance",
        starter_sources(transmittance=True),
        lambda _: starter_transmittance_pack(),
    )


@lru_cache(maxsize=4)
def _lock_of(stamps: tuple[tuple[str, int, int], ...], root: str) -> Path:
    """Of the reflectance entry; the files are hashed again only when they change."""
    sources = [Path(name) for name, _, _ in stamps]
    return Path(root) / _fingerprint() / f"{_key('reflectance', sources)}.lock"


def build_share() -> tuple[bool, float | None]:
    """Whether some process is building the reflectance pack now, and the share done."""
    root = pack_cache_root()
    if root is None:
        return False, None
    try:
        found = [(p, p.stat()) for p in starter_sources()]
        lock = _lock_of(tuple((str(p), s.st_size, s.st_mtime_ns) for p, s in found), str(root))
        free = try_lock(lock, shared=True, create=False)
        if free is not None:
            os.close(free)
            return False, None
        reading = os.open(lock, os.O_RDONLY)
        try:
            return True, _share_in(reading)
        finally:
            os.close(reading)
    except (OSError, MaterialError):
        return False, None


def starter_pack_cached() -> bool:
    """Whether :func:`cached_starter_pack` has an entry to read, so need not build.

    Raises:
        StarterPackDataError: no release folder was given or files are missing.
        OSError: a release file cannot be read.
    """
    if pack_cache_root() is None:
        return False
    path = _entry("reflectance", starter_sources())
    return path is not None and path.is_file()
