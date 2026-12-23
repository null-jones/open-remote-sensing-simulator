"""Getting everything that is missing (WP-2.14l).

The command line, the HTTP routes and the job (:mod:`orss.services.data_jobs`) call this; none
of them holds logic of its own. Downloads are those of :mod:`orss.services.data`.

The gas table normally comes with the application, else it is a ready-made file named in the
catalogue. Building it from HITRAN with the user's own key (:mod:`orss.atmosphere.gas_build`) is
for the command line only, where it is asked for by name; the build resumes after an
interruption. The key is read by the build from ``HITRAN_API_KEY`` or the mode-600 file.
"""

from __future__ import annotations

import errno
import importlib.util
import os
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from orss._folders import data_dir
from orss._fsutil import try_lock
from orss.atmosphere.gas_build.hitran import HitranClient, read_api_key
from orss.errors import (
    DataBusyError,
    DataCancelledError,
    DataError,
    DataFailReason,
    DataSpaceError,
    GasBuildError,
    OrssError,
    UnknownDataError,
)
from orss.services.data import (
    BuiltData,
    Catalogue,
    DataProgress,
    DataStatus,
    get_data,
    list_data,
    load_catalogue,
    mark_changed,
)
from orss.services.find_data import gas_table_problem

__all__ = [
    "KEY_HELP",
    "DataOverview",
    "GasBuilder",
    "SetupItem",
    "SetupProgress",
    "SetupResult",
    "data_listing",
    "data_overview",
    "fetch_data",
    "hitran_key_is_set",
    "plan_setup",
]

#: two lines, for a gas table that cannot be built without a key (the command line only)
KEY_HELP = (
    "No HITRAN key: register (free) at https://hitran.org and copy the key from your profile page."
    "\nSave it in ~/.config/orss/hitran_api_key and run: chmod 600 ~/.config/orss/hitran_api_key"
)
_NO_BUILDER = "the gas table builder is not installed (the 'gas-table' extra of ORSS)"
_NOT_INCLUDED = "Not included in this copy of ORSS, and there is no download for it."
_BUILD_SPACE_BYTES = 400_000_000
_BUILD_PROCESSES = 2
#: a build takes far longer than its downloads; its share of the overall progress
_BUILD_WEIGHT = 4


@dataclass(frozen=True)
class SetupProgress:
    """How far a fetch of several data sets is."""

    name: str
    fraction: float
    """Of the whole request, 0 to 1."""
    text: str


@dataclass(frozen=True)
class SetupItem:
    """What became of one data set."""

    name: str
    title: str
    outcome: Literal["fetched", "present", "failed", "skipped"]
    detail: str = ""
    reason: DataFailReason | None = None
    """For a failure: ``DataError.reason``."""


def _reason(exc: BaseException) -> DataFailReason:
    if isinstance(exc, DataError):
        return exc.reason
    if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT):
        return "disk_full"
    return "other"


@dataclass(frozen=True)
class SetupResult:
    items: tuple[SetupItem, ...]

    @property
    def ok(self) -> bool:
        """Nothing failed (a gas table skipped for want of a key is not a failure)."""
        return all(i.outcome != "failed" for i in self.items)


#: builds the table in ``directory``; ``report(fraction, text)``, ``check()`` raises to stop
type GasBuilder = Callable[[Path, Callable[[float, str], None], Callable[[], None]], None]


def hitran_key_is_set() -> bool:
    """Whether a usable key is in the environment or the key file. Its value is not returned."""
    try:
        read_api_key()
    except GasBuildError:
        return False
    return True


def _builder_installed() -> bool:
    return all(importlib.util.find_spec(n) is not None for n in ("sasktran2", "hapi"))


def data_listing(
    catalogue: Catalogue | None = None, *, root: Path | None = None
) -> tuple[DataStatus, ...]:
    """:func:`~orss.services.data.list_data`, saying what cannot be fetched and why."""
    listed = []
    catalogue = catalogue or load_catalogue()
    downloadable = {b.name for b in catalogue.built if b.ready is not None}
    for status in list_data(catalogue, root=root):
        if (
            status.kind == "build"
            and status.name not in downloadable
            and status.state in ("missing", "partial")
        ):
            status = replace(status, blocked=_NOT_INCLUDED)
        listed.append(status)
    return tuple(listed)


@dataclass(frozen=True)
class DataOverview:
    items: tuple[DataStatus, ...]
    total_bytes: int
    """About what "everything missing" downloads."""


def data_overview(catalogue: Catalogue | None = None, *, root: Path | None = None) -> DataOverview:
    """Everything a data page shows. Nothing is read from the network."""
    items = data_listing(catalogue, root=root)
    total = sum((s.bytes or 0) - (s.present_bytes if s.kind == "fetch" else 0)
                for s in items if s.needed)  # fmt: skip
    return DataOverview(items, total)


def plan_setup(
    names: Sequence[str] | None = None,
    catalogue: Catalogue | None = None,
    *,
    root: Path | None = None,
    build: bool = False,
) -> tuple[DataStatus, ...]:
    """What :func:`fetch_data` would get, in order. ``names`` none or empty: everything needed;
    else those, and what their builds need that is missing. Nothing is read from the network.

    ``build`` builds the named data here, also where there is a download of it (the command line
    only).

    Raises:
        UnknownDataError: a name the catalogue does not have, or one that can only be built
            and ``build`` is not set.
    """
    catalogue = catalogue or load_catalogue()
    if build:
        catalogue = _building(catalogue, names or ())
    listed = {s.name: s for s in data_listing(catalogue, root=root)}
    if names:
        wanted = set(names)
        for name in names:
            if name not in catalogue.names():
                catalogue.get(name)  # says what is wrong with it
            for built in catalogue.built:
                if built.name == name and built.ready is None:
                    if not build:
                        raise UnknownDataError(
                            f"{name} comes with the application and cannot be downloaded"
                        )
                    wanted |= {n for n in built.needs if listed[n].state != "installed"}
    else:
        wanted = {s.name for s in listed.values() if s.needed}
    return tuple(listed[n] for n in catalogue.names() if n in wanted)


def _building(catalogue: Catalogue, names: Sequence[str]) -> Catalogue:
    """``catalogue`` with no ready-made file for ``names``, so that they are built."""
    without = {"ready": None, "ready_folder": None, "ready_notice": None}
    built = [b.model_copy(update=without) if b.name in names else b for b in catalogue.built]
    return catalogue.model_copy(update={"built": built})


def _gas_builder(directory: Path, report: Callable[[float, str], None],
                 check: Callable[[], None]) -> None:  # fmt: skip
    """Download the lines (into ``directory``), then build ``gas_table.npz`` there."""
    from orss.atmosphere.gas_build.build import build_table
    from orss.atmosphere.gas_build.lines import CIA_FILES, MOLECULES, download_all

    files = len(MOLECULES) + len(CIA_FILES)
    done = 0

    def downloading(text: str) -> None:
        nonlocal done
        finished = any(word in text for word in ("lines,", "already downloaded", ": downloaded"))
        done = min(done + finished, files)
        report(0.3 * done / files, f"HITRAN: {text}" if len(text) < 100 else "HITRAN")

    download_all(directory, HitranClient(), downloading, check=check)

    def building(done_chunks: int, chunks: int, minutes_left: float) -> None:
        report(
            0.3 + 0.7 * done_chunks / chunks,
            f"building, part {done_chunks} of {chunks}, about {max(minutes_left, 1):.0f} min left",
        )

    report(0.3, f"building (about 30 minutes with {_BUILD_PROCESSES} processes)")
    build_table(
        directory,
        jobs=min(_BUILD_PROCESSES, os.cpu_count() or 1),
        report=lambda _: None,
        progress=building,
        check=check,
    )


def _build(
    built: BuiltData,
    catalogue: Catalogue,
    root: Path,
    builder: GasBuilder,
    report: Callable[[float, str], None],
    check: Callable[[], None],
) -> Literal["fetched", "present"]:
    directory = root / built.folder
    table = directory / built.file
    if table.is_file() and gas_table_problem(table) is None:
        return "present"
    for name in built.needs:
        needed = catalogue.get(name)
        if not all((root / needed.folder / f.file).is_file() for f in needed.files):
            raise DataError(f"the {name} file is missing; fetch it first")
    if builder is _gas_builder:
        if not _builder_installed():
            raise GasBuildError(_NO_BUILDER)
        try:
            read_api_key()
        except GasBuildError as exc:
            raise GasBuildError(f"{KEY_HELP}\n({exc})") from None
    directory.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(directory).free
    if free < _BUILD_SPACE_BYTES:
        raise DataSpaceError(
            f"building the gas table needs {_BUILD_SPACE_BYTES / 1e6:.0f} MB free in {directory}, "
            f"and there are {free / 1e6:.0f} MB; free some space and try again"
        )
    builder(directory, report, check)
    problem = gas_table_problem(table)
    if problem is not None:
        raise GasBuildError(f"the table that was built is not used: {table} {problem}")
    mark_changed(root)
    return "fetched"


def fetch_data(
    names: Sequence[str] | None = None,
    catalogue: Catalogue | None = None,
    *,
    root: Path | None = None,
    progress: Callable[[SetupProgress], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    builder: GasBuilder | None = None,
    build: bool = False,
) -> SetupResult:
    """Fetch and build what is missing (or ``names``), one after the other; one failure does not
    stop the others. The caller has shown :func:`plan_setup` to the user and asked.

    Args:
        names: as for :func:`plan_setup`.
        root: the data folder; default :func:`orss._folders.data_dir`.
        progress: called as the work goes on.
        cancelled: ``True`` stops; what was downloaded and computed is kept.
        builder: makes the gas table; default the HITRAN build (tests give a stand-in).
        build: build ``names`` here from HITRAN with the user's own key, not download them.

    Raises:
        UnknownDataError: as :func:`plan_setup` (before anything is done).
        DataBusyError: another fetch is running.
        DataCancelledError: ``cancelled`` said so.
        DataError: no data folder is known.
    """
    catalogue = catalogue or load_catalogue()
    found = root or data_dir()
    if found is None:
        raise DataError("no home directory is known, so there is no data folder to use")
    if build:
        catalogue = _building(catalogue, names or ())
    plan = plan_setup(names, catalogue, root=found, build=build)
    found.mkdir(parents=True, exist_ok=True)
    lock = try_lock(found / ".fetch.lock")
    if lock is None:
        raise DataBusyError("data is being fetched already; wait for it to finish or cancel it")
    try:
        return _fetch(plan, catalogue, found, progress, cancelled, builder or _gas_builder)
    finally:
        os.close(lock)


def _fetch(
    plan: tuple[DataStatus, ...],
    catalogue: Catalogue,
    root: Path,
    progress: Callable[[SetupProgress], None] | None,
    cancelled: Callable[[], bool] | None,
    builder: GasBuilder,
) -> SetupResult:
    builds = {b.name: b for b in catalogue.built}
    weights = [(s.bytes or 0) * (_BUILD_WEIGHT if s.kind == "build" else 1) for s in plan]
    total, before = max(sum(weights), 1), 0

    def check() -> None:
        if cancelled is not None and cancelled():
            raise DataCancelledError("stopped; what was downloaded is kept, run again to go on")

    items = []
    for status, weight in zip(plan, weights, strict=True):
        check()
        name = status.name

        def report(share: float, text: str, name: str = name, before: int = before,
                   weight: int = weight) -> None:  # fmt: skip
            if progress is not None:
                progress(SetupProgress(name, (before + share * weight) / total, f"{name}: {text}"))

        report(0.0, "starting")
        outcome: Literal["fetched", "present", "failed", "skipped"]
        detail, reason = "", None
        try:
            built = builds.get(name)
            if built is not None and built.ready is None:
                outcome = _build(built, catalogue, root, builder, report, check)
            else:

                def arrived(p: DataProgress, report: Callable[[float, str], None] = report) -> None:
                    report(p.done_bytes / p.total_bytes, p.file)

                had = status.state == "installed"
                get_data(name, catalogue, root=root, progress=arrived, cancelled=cancelled)
                outcome = "present" if had else "fetched"
        except DataCancelledError:
            raise
        except (OrssError, OSError) as exc:
            outcome, detail, reason = "failed", str(exc), _reason(exc)
        items.append(SetupItem(name, status.title, outcome, detail, reason))
        before += weight
    if progress is not None and plan:
        progress(SetupProgress(plan[-1].name, 1.0, "done"))
    return SetupResult(tuple(items))
