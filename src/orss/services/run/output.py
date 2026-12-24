"""The output directory of a run: what may be replaced, and how nothing half-made is left.

A run is assembled in a staging directory and moved into place when complete. ``summary.json``
lists every file the run wrote; only those are ever removed again. The staging directory is
removed when the run ends in any way: by the run itself, by a small watcher process if the run
is killed, and by a later run if both died.

A *finished* run is never removed. It first takes a name that nothing here deletes,
``.<output>.finished-<token>``, then moves into place; where that fails it stays and the error
names it. A run killed while it was replacing an earlier one leaves that one under
``.<output>.old-<token>``; the next run into the same place puts it back.
"""

from __future__ import annotations

import json
import os
import signal
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import FrameType

from orss import _os
from orss.errors import RunOutputError

__all__ = [
    "MARKER",
    "PICTURE_GEOTIFF_NAME",
    "PRODUCT_NAME",
    "QUICKLOOK_NAME",
    "SUMMARY_NAME",
    "Terminated",
    "check_output",
    "move_results",
    "recover_output",
    "replace_output",
    "staging_directory",
    "stop_on_sigterm",
    "sweep_dead_runs",
    "written_files",
]

PRODUCT_NAME = "product.zarr"
QUICKLOOK_NAME = "quicklook.png"
PICTURE_GEOTIFF_NAME = "quicklook.tif"
"""The picture with its place on the map; only for a scene with an ``origin``."""
SUMMARY_NAME = "summary.json"
#: ``kind`` of a run's summary.
MARKER = "orss.run_output"
_LOCK = ".lock"
#: Files a file browser adds on its own; they never stand in the way.
_IGNORED = frozenset({".DS_Store"})
_MAX_SUMMARY_BYTES = 10_000_000
_NAMED = 5
# Waits for the run's end of the pipe to close, then removes what the run left behind.
# Where a file of the run is still open for a moment after it ended (Windows), it tries again.
_WATCHER = (
    "import os, shutil, sys, time\n"
    "sys.stdin.buffer.read()\n"
    "for _ in range(20):\n"
    "    shutil.rmtree(sys.argv[1], ignore_errors=True)\n"
    "    if not os.path.exists(sys.argv[1]):\n"
    "        break\n"
    "    time.sleep(0.25)\n"
)
#: The lock each staging directory of this process is held by.
_HELD: dict[Path, int] = {}
#: Finished staging directories that could not be renamed: not to be removed.
_KEPT: set[Path] = set()


class Terminated(KeyboardInterrupt):
    """The process was asked to stop (SIGTERM)."""


def written_files(directory: Path) -> list[str]:
    """Every file under ``directory`` as relative POSIX paths, sorted, lock files aside."""
    found = []
    for folder, _, names in os.walk(directory):
        relative = Path(folder).relative_to(directory)
        found += [(relative / n).as_posix() for n in names if n != _LOCK]
    return sorted(found)


def _manifest(output: Path) -> frozenset[str] | None:
    """The files the run in ``output`` says it wrote; ``None`` if it does not hold a run."""
    marker = output / SUMMARY_NAME
    try:
        if _os.is_link_path(marker) or not marker.is_file():
            return None
        if marker.stat().st_size > _MAX_SUMMARY_BYTES:
            return None
        summary = json.loads(marker.read_text(encoding="utf-8"))
        if summary.get("kind") != MARKER:
            return None
        files = summary.get("files", [])
        return frozenset(f for f in files if isinstance(f, str))
    except (ValueError, AttributeError, TypeError):
        return None


def _strangers(output: Path, files: frozenset[str]) -> list[str]:
    """What is in ``output`` that the earlier run did not write."""
    folders = {p.as_posix() for f in files for p in Path(f).parents}
    found: list[str] = []
    pending = [output]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                name = Path(entry.path).relative_to(output).as_posix()
                if entry.is_dir(follow_symlinks=False):
                    if name in folders:
                        pending.append(Path(entry.path))
                    else:
                        found.append(f"{name}/")
                elif entry.name not in _IGNORED and (
                    entry.is_symlink() or entry.is_junction() or name not in files
                ):
                    found.append(name)
    return sorted(found)


def check_output(output: Path, overwrite: bool) -> None:
    """Refuse an output directory that holds anything but, with ``overwrite``, exactly what an
    earlier run wrote.

    Raises:
        RunOutputError: naming what is in the way.
    """
    if _os.is_link_path(output) or (output.exists() and not output.is_dir()):
        raise RunOutputError(f"{output} exists and is not a directory; choose another --output")
    if not output.exists() or all(p.name in _IGNORED for p in output.iterdir()):
        return
    files = _manifest(output)
    if files is None:
        raise RunOutputError(
            f"{output} is not empty and does not hold an earlier run; choose another --output"
        )
    if not overwrite:
        raise RunOutputError(f"{output} already holds a run; pass --overwrite to replace it")
    if not files:
        raise RunOutputError(
            f"the run in {output} does not list the files it wrote, so none of them can be "
            "removed safely; delete the directory yourself or choose another --output"
        )
    strangers = _strangers(output, files)
    if strangers:
        more = len(strangers) - _NAMED
        raise RunOutputError(
            f"{output} holds what the earlier run did not write: "
            f"{', '.join(strangers[:_NAMED])}{f' and {more} more' if more > 0 else ''}; move "
            "these away or choose another --output"
        )


def _remove_written(directory: Path, files: frozenset[str]) -> None:
    """Remove the listed files (never through a link) and the directories that leaves empty."""
    for folder, folders, names in os.walk(directory, topdown=False):
        relative = Path(folder).relative_to(directory)
        for name in names:
            if name in _IGNORED or (relative / name).as_posix() in files:
                Path(folder, name).unlink(missing_ok=True)
        for name in folders:
            path = Path(folder, name)
            if not _os.is_link_path(path) and not any(path.iterdir()):
                path.rmdir()
    if not any(directory.iterdir()):
        directory.rmdir()


def _set_apart(staging: Path, finished: Path) -> None:
    """Rename a finished run to a name that no cleanup removes."""
    try:
        release_lock(staging)  # here, so that no caller can forget it: Windows needs it
        _os.replace(staging, finished)
    except BaseException as exc:
        _KEPT.add(staging)
        if not isinstance(exc, OSError):
            raise
        raise RunOutputError(
            f"the run finished, but its results could not be moved; they are kept in {staging} "
            f"({exc.strerror or exc})"
        ) from exc


def _kept_in(finished: Path, why: object) -> RunOutputError:
    return RunOutputError(
        f"the run finished, but could not be put in place; its results are kept in "
        f"{finished} ({why})"
    )


def replace_output(staging: Path, output: Path, token: str, overwrite: bool) -> str | None:
    """Move the finished ``staging`` directory to ``output``, replacing an earlier run.

    Returns:
        A warning if part of the earlier run's directory was kept.

    Raises:
        RunOutputError: the run could not be put in place; it names where the results are.
    """
    finished = output.parent / f".{output.name}.finished-{token}"
    _set_apart(staging, finished)
    old = output.parent / f".{output.name}.old-{token}"
    try:
        check_output(output, overwrite)
        if not output.exists():
            _os.replace(finished, output)
            return None
        files = _manifest(output) or frozenset()
        try:
            _os.replace(output, old)
            _os.replace(finished, output)
        except BaseException:
            if not os.path.lexists(output) and old.exists():
                _os.replace(old, output)
            raise
    except OSError as exc:
        raise _kept_in(finished, exc.strerror or exc) from exc
    except RunOutputError as exc:
        raise _kept_in(finished, exc) from exc
    try:
        _remove_written(old, files)
    except OSError as exc:
        return f"the earlier output could not be removed completely; the rest is in {old} ({exc})"
    if old.exists():
        return f"files added to the earlier output while the run finished are kept in {old}"
    return None


def move_results(staging: Path, output: Path, token: str, names: Iterable[str]) -> None:
    """Move the files ``names`` of the finished ``staging`` into the directory ``output``,
    in the order given.

    Raises:
        RunOutputError: a file could not be moved; it names where the results are.
    """
    finished = output / f".finished-{token}"
    _set_apart(staging, finished)
    try:
        for name in names:
            if (finished / name).exists():
                _os.replace(finished / name, output / name)
    except OSError as exc:
        raise _kept_in(finished, exc.strerror or exc) from exc
    _os.remove_tree(finished, ignore_errors=True)


def recover_output(output: Path) -> list[str]:
    """Put back the earlier run that an interrupted replacement left aside, if ``output`` is
    missing.

    Only a whole run is put back: its summary and every file that lists.

    Returns:
        What to tell the user: what was put back, and where finished results lie.
    """
    if os.path.lexists(output) or not output.parent.is_dir():
        return []

    def whole(old: Path) -> bool:
        if _os.is_link_path(old) or not old.is_dir():
            return False
        files = _manifest(old)
        return bool(files) and all((old / name).is_file() for name in files or ())

    prefix = f".{output.name}."
    found = [p for p in output.parent.iterdir() if p.name.startswith(prefix)]
    olds = [p for p in found if p.name.startswith(f"{prefix}old-") and whole(p)]
    if not olds:
        return []
    newest = max(olds, key=lambda p: p.stat().st_mtime_ns)
    try:
        _os.replace(newest, output)
    except OSError as exc:
        return [f"an earlier run was left in {newest} and could not be put back ({exc})"]
    notes = [f"put back the earlier run that an interrupted replacement left in {newest}"]
    notes += [
        f"the run that was to replace it is kept in {p}"
        for p in found
        if p.name.startswith(f"{prefix}finished-")
    ]
    return notes


def _locked(path: Path) -> int | None:
    """An open descriptor holding the lock of ``path``, or ``None`` if another process does."""
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if _os.lock(descriptor):
            return descriptor
    except OSError:
        pass
    os.close(descriptor)
    return None


def sweep_dead_runs(parent: Path, name: str) -> None:
    """Remove the staging directories of runs into ``parent/name`` whose process is gone.
    A live run holds its directory's lock and is left alone."""
    if not parent.is_dir():
        return
    for path in parent.iterdir():
        lock = path / _LOCK
        if not path.name.startswith(f".{name}.partial-") or _os.is_link_path(path):
            continue
        if _os.is_link_path(lock) or not lock.is_file():
            continue
        descriptor = _locked(lock)
        if descriptor is not None:
            released = _os.release_for_move(descriptor)
            try:
                _os.remove_tree(path, ignore_errors=True)
            finally:
                if not released:
                    os.close(descriptor)


def _unlock(staging: Path) -> None:
    """Close the run's lock where an open file would stop the directory from being moved."""
    descriptor = _HELD.get(staging)
    if descriptor is not None and _os.release_for_move(descriptor):
        del _HELD[staging]


@contextmanager
def staging_directory(staging: Path) -> Iterator[Path]:
    """Make ``staging``, keep it locked while the run lives, and remove what remains of it."""
    staging.mkdir()
    watcher = None
    try:
        if (descriptor := _locked(staging / _LOCK)) is not None:
            _HELD[staging] = descriptor
        watcher = _os.spawn_watcher(_WATCHER, str(staging))
        yield staging
    except BaseException as exc:
        _os.release_frames(exc)
        raise
    finally:
        _unlock(staging)
        if staging in _KEPT:
            _KEPT.discard(staging)
            if watcher is not None:
                watcher.kill()  # it would remove what has to stay
        else:
            _os.remove_tree(staging, ignore_errors=True)
        if watcher is not None:
            assert watcher.stdin is not None  # noqa: S101
            watcher.stdin.close()
            watcher.wait()
        if (descriptor := _HELD.pop(staging, None)) is not None:
            os.close(descriptor)


def release_lock(staging: Path) -> None:
    """Drop the lock file from a finished ``staging`` just before it becomes the output."""
    _unlock(staging)
    (staging / _LOCK).unlink(missing_ok=True)


@contextmanager
def stop_on_sigterm() -> Iterator[None]:
    """Turn SIGTERM into :class:`Terminated`, so that a run cleans up as for Ctrl-C.
    Only in the main thread (elsewhere signals cannot be handled)."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def stop(_signal: int, _frame: FrameType | None) -> None:
        raise Terminated

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)
