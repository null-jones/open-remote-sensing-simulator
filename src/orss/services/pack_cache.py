"""The cache of the starter material packs that runs build from the OpenSpecLib release:
building them takes some 45 CPU seconds, reading a saved one a fraction of a second.

An entry's name is a digest of everything a pack is made from: the bytes of the release files
read, the code and catalogues under ``orss.materials`` and ``orss.core`` (which hold the pack
rules and the definition), and the versions of the libraries that do the arithmetic. It is
written atomically (:meth:`~orss.materials.pack.MaterialPack.save`), so runs at the same time
are safe, and read with the pack's own checks: a damaged entry is removed and built again.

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
from collections.abc import Callable, Sequence
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

from orss.errors import MaterialError
from orss.materials.pack import MaterialPack
from orss.materials.starter import starter_pack, starter_sources, starter_transmittance_pack

__all__ = [
    "PACK_CACHE_SIZE_VARIABLE",
    "PACK_CACHE_VARIABLE",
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


def cached_pack(
    kind: str, sources: Sequence[Path], build: Callable[[], MaterialPack]
) -> MaterialPack:
    """``build()``, through the cache. ``sources`` are the data files ``build`` reads, ``kind``
    tells apart packs made from the same files. A cache that cannot be used costs time, never
    the result."""
    root = pack_cache_root()
    if root is None:
        return build()
    folder = root / _fingerprint()
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        return build()
    path = folder / f"{_key(kind, sources)}.parquet"
    if path.is_file() and not path.is_symlink():
        try:
            pack = MaterialPack.load(path)
        except (MaterialError, OSError):
            with contextlib.suppress(OSError):
                path.unlink()
        else:
            with contextlib.suppress(OSError):
                os.utime(path)  # used now: trimmed last
            return pack
    pack = build()
    with contextlib.suppress(MaterialError, OSError):
        pack.save(path, overwrite=True)
    _trim(root, _limit_bytes())
    return pack


def cached_starter_pack() -> MaterialPack:
    """:func:`~orss.materials.starter.starter_pack` of ``ORSS_OPENSPECLIB_DIR``, cached."""
    return cached_pack("reflectance", starter_sources(), starter_pack)


def cached_starter_transmittance_pack() -> MaterialPack:
    """:func:`~orss.materials.starter.starter_transmittance_pack`, cached."""
    return cached_pack(
        "transmittance", starter_sources(transmittance=True), starter_transmittance_pack
    )


def starter_pack_cached() -> bool:
    """Whether :func:`cached_starter_pack` has an entry to read, so need not build.

    Raises:
        StarterPackDataError: no release folder was given or files are missing.
        OSError: a release file cannot be read.
    """
    root = pack_cache_root()
    if root is None:
        return False
    return (root / _fingerprint() / f"{_key('reflectance', starter_sources())}.parquet").is_file()
