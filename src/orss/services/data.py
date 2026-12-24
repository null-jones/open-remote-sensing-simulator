"""Data on request (WP-2.14h): the catalogue of data ORSS can use, and fetching it.

Nothing is fetched unless a caller asks. The addresses, sizes and SHA-256 sums are in
``data_catalogue.yaml`` beside this module; none is read from the network. A download asks only
the hosts the catalogue lists, over https, and sends no credentials and no detail of the user or
the computer: the User-Agent is ``orss/<version>``. Proxy variables such as ``HTTPS_PROXY`` are
honoured. Files are not archives, so nothing is unpacked, and nothing is run.

Files are built in a hidden folder beside the destination (``.<name>.partial``), which keeps a
cut-off download. Only files with the stated size and SHA-256 are renamed out of it.

The work functions take ``progress`` and ``cancelled`` callbacks, so that a dialog can use them
as the command line does.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import http.client
import json
import os
import secrets
import shutil
import socket
import ssl
import stat
import threading
import urllib.error
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from functools import cache
from http.client import HTTPMessage
from importlib.resources import files
from pathlib import Path, PurePosixPath
from typing import IO, Any, Literal, Self
from urllib.parse import urljoin, urlsplit

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import orss
from orss import _os
from orss._folders import data_dir, included_dir
from orss._fsutil import FILE_NAME_PATTERN, atomic_write, try_lock
from orss.atmosphere.gas_build.lines import read_manifest
from orss.errors import (
    DataBusyError,
    DataCancelledError,
    DataDownloadError,
    DataError,
    DataSpaceError,
    DataVerificationError,
    GasBuildError,
    OrssError,
    UnknownDataError,
)
from orss.services.find_data import CHANGE_MARK, data_in_use, gas_table_rejected

__all__ = [
    "BuiltData",
    "Catalogue",
    "DataFile",
    "DataProgress",
    "DataSet",
    "DataStatus",
    "InstallPlan",
    "ManualData",
    "Removal",
    "data_root",
    "download_file",
    "file_sha256",
    "get_data",
    "import_data",
    "list_data",
    "load_catalogue",
    "mark_changed",
    "plan_install",
    "plan_removal",
    "remove_data",
    "stop_if_cancelled",
    "write_failed",
]

_PIECE_BYTES = 1 << 16
_FREE_MARGIN_BYTES = 100_000_000
_MAX_REDIRECTS = 5
_TIMEOUT_S = 60.0


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _inside(relative: str) -> str:
    """``relative`` if it is a path of plain names below the data folder."""
    parts = PurePosixPath(relative).parts
    if not parts or not all(FILE_NAME_PATTERN.fullmatch(part) for part in parts):
        raise ValueError(f"{relative!r} is not a relative path of plain names")
    return relative


class DataFile(_Model):
    """One file of a data set."""

    file: str
    url: str
    bytes: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    licence: str
    citation: str
    fallback: list[str] = Field(default_factory=list)
    """Other addresses of the same file, tried in order if ``url`` fails; the size and checksum
    are the same."""

    @property
    def addresses(self) -> tuple[str, ...]:
        return (self.url, *self.fallback)

    @field_validator("file")
    @classmethod
    def _plain(cls, value: str) -> str:
        if not FILE_NAME_PATTERN.fullmatch(value):
            raise ValueError(f"{value!r} is not a plain file name")
        return value


#: what a data set gives a simulation; the file of ozone only goes into making the gas table
type Provides = Literal["spectra", "sun", "gas"]


class DataSet(_Model):
    """A data set that ORSS can fetch."""

    name: str
    title: str
    purpose: str
    folder: str
    page: str
    licence: str
    files: list[DataFile] = Field(min_length=1)
    provides: Provides | None = None
    optional: bool = False
    """No normal run needs it: never needed, so "fetch everything" does not get it."""

    _folder = field_validator("folder")(_inside)

    @property
    def bytes(self) -> int:
        """Size of all files, bytes."""
        return sum(f.bytes for f in self.files)


class ManualData(_Model):
    """Data that people fetch themselves; ``put`` is where it goes in the data folder."""

    name: str
    title: str
    purpose: str
    page: str
    terms: str
    put: str | None = None


class BuiltData(_Model):
    """Data ORSS makes on this computer from downloads (the gas table). ``ready``, a file with
    an address and a checksum, replaces the making with a download."""

    name: str
    title: str
    purpose: str
    folder: str
    file: str
    page: str
    licence: str
    needs: list[str] = Field(default_factory=list)
    download_bytes: int = Field(gt=0)
    minutes: int = Field(gt=0)
    ready: DataFile | None = None
    ready_folder: str | None = None
    """Where ``ready`` goes, if not ``folder``: a download must not sit where one builds."""
    ready_notice: DataFile | None = None
    """The notice that goes beside ``ready``."""
    provides: Provides | None = None

    _folder = field_validator("folder")(_inside)

    @field_validator("ready_folder")
    @classmethod
    def _ready_folder(cls, value: str | None) -> str | None:
        return None if value is None else _inside(value)

    @field_validator("file")
    @classmethod
    def _plain(cls, value: str) -> str:
        if not FILE_NAME_PATTERN.fullmatch(value):
            raise ValueError(f"{value!r} is not a plain file name")
        return value

    @model_validator(mode="after")
    def _ready_is_the_file(self) -> Self:
        if self.ready is not None and self.ready.file != self.file:
            raise ValueError(f"ready.file must be {self.file!r}")
        return self

    def as_download(self) -> DataSet | None:
        """The download that replaces the making, if there is one."""
        if self.ready is None:
            return None
        return DataSet(
            name=self.name,
            title=self.title,
            purpose=self.purpose,
            folder=self.ready_folder or self.folder,
            page=self.page,
            licence=self.ready.licence,
            files=[self.ready, *([self.ready_notice] if self.ready_notice else [])],
            provides=self.provides,
        )


class Catalogue(_Model):
    """The data sets, and the hosts and schemes a download may use.

    ``schemes`` is not a field of the file: only code can widen it, as the tests do for a server
    on the loopback interface.
    """

    schema_version: Literal["1.0.0"]
    hosts: frozenset[str]
    datasets: list[DataSet]
    built: list[BuiltData] = Field(default_factory=list)
    manual: list[ManualData] = Field(default_factory=list)
    schemes: frozenset[str] = frozenset({"https"})

    def get(self, name: str) -> DataSet:
        """The data set ``name``.

        Raises:
            UnknownDataError: there is none, or it is not downloaded as files.
        """
        for built in self.built:
            if built.name == name:
                if download := built.as_download():
                    return download
                raise UnknownDataError(f"{name} is made on this computer, not downloaded")
        for dataset in self.datasets:
            if dataset.name == name:
                return dataset
        for entry in self.manual:
            if entry.name == name:
                raise UnknownDataError(
                    f"{name} is not fetched by ORSS; fetch it yourself from {entry.page}: "
                    f"{entry.terms}"
                )
        known = ", ".join(self.names())
        raise UnknownDataError(f"no data set {name[:60]!r}; there are: {known}")

    def names(self) -> tuple[str, ...]:
        """What ``orss data get`` fetches, in the order it is fetched: a built entry after what
        it needs."""
        return (*(d.name for d in self.datasets), *(b.name for b in self.built))

    def allows(self, url: str) -> bool:
        """Whether a download may ask ``url``."""
        try:
            parts = urlsplit(url)
            port = parts.port
        except ValueError:
            return False
        if parts.scheme not in self.schemes or parts.hostname not in self.hosts:
            return False
        if parts.username is not None or parts.password is not None:
            return False
        return parts.scheme != "https" or port in (None, 443)


@cache
def load_catalogue() -> Catalogue:
    """The catalogue that ships with ORSS."""
    text = (files("orss.services") / "data_catalogue.yaml").read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    if "schemes" in raw:
        raise ValueError("data_catalogue.yaml cannot set schemes")
    catalogue = Catalogue.model_validate(raw)
    listed = [f for d in catalogue.datasets for f in d.files]
    listed += [f for b in catalogue.built for f in (b.ready, b.ready_notice) if f is not None]
    refused = [u for f in listed for u in f.addresses if not catalogue.allows(u)]
    if refused:
        raise ValueError(f"data_catalogue.yaml: addresses outside its hosts: {refused}")
    return catalogue


@dataclass(frozen=True)
class DataProgress:
    """How far a fetch or import is; bytes of the whole data set."""

    name: str
    file: str
    done_bytes: int
    total_bytes: int


type Progress = Callable[[DataProgress], None]
type Cancelled = Callable[[], bool]


@dataclass(frozen=True)
class DataStatus:
    """One entry of the catalogue, what of it is here and what is in use.

    Attributes:
        kind: ``"fetch"``, ``"build"`` (made on this computer) or ``"manual"``.
        state: ``"installed"`` (in the data folder), ``"included"`` (came with the
            application), ``"elsewhere"`` (ORSS takes it from a variable or the checkout, or,
            for a manual entry, does not look for it), ``"partial"`` or ``"missing"``.
            Installed means that the files are there with the stated size; ``get`` also
            compares their SHA-256.
        bytes: size of the whole set (for a build, about what it downloads), or ``None`` if the
            catalogue does not state it.
        present_bytes: bytes of it that are already downloaded or installed.
        path: where it goes, or ``None``.
        in_use: the file or folder ORSS takes this kind of data from now, or ``None``.
        in_use_from: why that one: a variable, the checkout or the data folder.
        needed: whether "fetch everything" would fetch or build it; never for an optional one.
        optional: no normal run needs it (the catalogue says so).
        minutes: about how long a build takes, else ``None``.
        blocked: why it cannot be fetched or built here, or ``None``.
    """

    name: str
    kind: Literal["fetch", "build", "manual"]
    title: str
    purpose: str
    state: Literal["installed", "included", "partial", "missing", "elsewhere"]
    bytes: int | None
    present_bytes: int
    licence: str
    page: str
    path: str | None
    files: tuple[DataFile, ...] = ()
    in_use: str | None = None
    in_use_from: str = ""
    needed: bool = False
    minutes: int | None = None
    blocked: str | None = None
    notice: str = ""
    provides: Provides | None = None
    optional: bool = False


@dataclass(frozen=True)
class InstallPlan:
    """What installing a set would do.

    Attributes:
        path: the folder it goes to, links above it followed.
        fetch_bytes: bytes a download would ask for; 0 also when all is there.
        needed: whether any file has to be put in place.
        replaces: files already in the folder that differ and would be replaced.
    """

    path: Path
    fetch_bytes: int
    needed: bool
    replaces: tuple[str, ...]


@dataclass(frozen=True)
class Removal:
    """What removing a set deletes and what it leaves because ORSS did not install it."""

    path: Path
    removed: tuple[str, ...]
    kept: tuple[str, ...]


def data_root(root: Path | None) -> Path:
    found = root or data_dir()
    if found is None:
        raise DataError("no home directory is known, so there is no data folder to use")
    return found


def _folder(dataset: DataSet, root: Path) -> Path:
    """Where the set goes. Links above the set's own folder are followed, once, here; all work
    is done on the path this returns."""
    folder = root / dataset.folder
    return folder.parent.resolve() / folder.name


def _size(path: Path) -> int | None:
    """The size of the regular file ``path``, or ``None``."""
    try:
        return path.stat().st_size if path.is_file() else None
    except OSError:
        return None


def _partial(folder: Path) -> Path:
    return folder.with_name(f".{folder.name}.partial")


def _included(folder: str, files: tuple[tuple[str, int | None], ...]) -> bool:
    """Whether the application came with every file (and of the stated size, where stated)."""
    base = included_dir() / folder
    return all(
        (_size(base / name) is not None) and size in (None, _size(base / name))
        for name, size in files
    )


def _status(dataset: DataSet, root: Path) -> DataStatus:
    folder = _folder(dataset, root)
    present, complete = 0, True
    for file in dataset.files:
        if _size(folder / file.file) == file.bytes:
            present += file.bytes
            continue
        complete = False
        staged = _partial(folder)
        kept = _size(staged / file.file) or _size(staged / f"{file.file}.part") or 0
        present += min(kept, file.bytes)
    state: Literal["installed", "included", "partial", "missing"]
    state = "installed" if complete else "partial" if present else "missing"
    if not complete and _included(dataset.folder, tuple((f.file, f.bytes) for f in dataset.files)):
        state = "included"
    return DataStatus(
        dataset.name,
        "fetch",
        dataset.title,
        dataset.purpose,
        state,
        dataset.bytes,
        present,
        dataset.licence,
        dataset.page,
        str(folder),
        tuple(dataset.files),
        provides=dataset.provides,
        optional=dataset.optional,
    )


def _built_status(built: BuiltData, root: Path) -> DataStatus:
    if download := built.as_download():
        return _status(download, root)
    folder = (root / built.folder).resolve()
    path = folder / built.file
    state: Literal["installed", "included", "partial", "missing"] = "missing"
    if path.is_file():
        state = "installed"
    elif _included(built.folder, ((built.file, None),)):
        state = "included"
    elif folder.is_dir() and any(folder.iterdir()):
        state = "partial"
    return DataStatus(
        built.name,
        "build",
        built.title,
        built.purpose,
        state,
        built.download_bytes,
        _size(path) or 0,
        built.licence,
        built.page,
        str(folder),
        minutes=built.minutes,
        provides=built.provides,
    )


def _manual_status(entry: ManualData, root: Path) -> DataStatus:
    path = None if entry.put is None else root / entry.put
    state: Literal["installed", "missing", "elsewhere"] = "elsewhere"
    if path is not None:
        state = "installed" if path.is_file() else "missing"
    return DataStatus(
        entry.name,
        "manual",
        entry.title,
        entry.purpose,
        state,
        None,
        0,
        entry.terms,
        entry.page,
        None if path is None else str(path),
    )


def _with_use(status: DataStatus, used: dict[str, tuple[str, str]]) -> DataStatus:
    if (kind := status.provides) is None or kind not in used:
        return status
    path, why = used[kind]
    if status.optional and Path(path).name == "packs":
        return status  # the data files are in use, not anything of this extra
    state = status.state
    if status.kind != "manual" and state in ("missing", "partial"):
        state = "elsewhere"
    notice = _notice(path) if status.provides == "gas" else ""
    return replace(status, state=state, in_use=path, in_use_from=why, notice=notice)


def _notice(path: str) -> str:
    """The ``source_terms`` a gas table carries; ``""`` if it cannot be read."""
    try:
        with np.load(path, allow_pickle=False) as table:
            return str(json.loads(str(table["metadata"]))["source_terms"])[:2000]
    except (OSError, EOFError, ValueError, KeyError, TypeError, zipfile.BadZipFile, zlib.error):
        return ""


def _wanted(listed: list[DataStatus], catalogue: Catalogue) -> list[DataStatus]:
    """``listed`` with ``needed`` set: what is not here, a gas table that would not be used, or
    a folder of spectra that lacks a file; a set that only a build needs, when that build is.
    What is optional is never needed."""
    by_name = {s.name: s for s in listed}
    needed = {s.name: s.kind != "manual" and s.state in ("missing", "partial") for s in listed}
    # nothing is built unasked
    needed.update({b.name: False for b in catalogue.built if b.ready is None})
    for dataset in catalogue.datasets:
        in_use = by_name[dataset.name].in_use
        if in_use is None or by_name[dataset.name].state == "installed":
            continue
        if dataset.name == "spectra" and Path(in_use).parts[-2:] == Path(dataset.folder).parts:
            # the folder of data files in use, which may lack one that was taken out
            needed[dataset.name] = any(not (Path(in_use) / f.file).is_file() for f in dataset.files)
    for built in catalogue.built:
        status = by_name[built.name]
        if built.provides == "gas" and built.ready and status.in_use is not None:
            # one that was installed is judged, whatever a variable names besides
            installed = status.state == "installed" and status.path is not None
            own = str(Path(status.path) / built.file) if installed else status.in_use  # type: ignore[arg-type]
            needed[built.name] = gas_table_rejected(Path(own))
    only_for_builds = {n for b in catalogue.built for n in b.needs}
    for name in only_for_builds:
        users = [b for b in catalogue.built if name in b.needs]
        # a build reads it from the data folder, wherever else it may also be
        needed[name] = by_name[name].state != "installed" and any(
            needed[b.name] and b.ready is None for b in users
        )
    # the one place that leaves optional data out, of the count and of the total size alike
    return [replace(s, needed=needed[s.name] and not s.optional) for s in listed]


def list_data(
    catalogue: Catalogue | None = None, *, root: Path | None = None
) -> tuple[DataStatus, ...]:
    """Every entry of the catalogue with what is there and what is in use. Nothing is read from
    the network.

    Args:
        catalogue: default the shipped one.
        root: the data folder; default :func:`orss._folders.data_dir`.

    Raises:
        DataError: no data folder is known.
    """
    catalogue = catalogue or load_catalogue()
    found = data_root(root)
    used = data_in_use()
    listed = [
        *(_status(d, found) for d in catalogue.datasets),
        *(_built_status(b, found) for b in catalogue.built),
        *(_manual_status(m, found) for m in catalogue.manual),
    ]
    return tuple(_wanted([_with_use(s, used) for s in listed], catalogue))


def mark_changed(root: Path | None = None) -> None:
    """Note that data was installed or removed, so that a running server looks again
    (:func:`orss.services.find_data.refresh_data`). Never raises: the data is in place."""
    with contextlib.suppress(OSError, OrssError):
        folder = data_root(root)
        folder.mkdir(parents=True, exist_ok=True)
        atomic_write(
            folder, CHANGE_MARK, secrets.token_hex(8).encode(), overwrite=True, allow_hidden=True
        )


def _mode(path: Path) -> int | None:
    """The type of what is at ``path``, a link not followed, or ``None`` if nothing is."""
    try:
        return path.lstat().st_mode
    except FileNotFoundError:
        return None


@contextlib.contextmanager
def _alone(name: str, folder: Path) -> Iterator[None]:
    """Be the only process that writes or removes this data set."""
    for path in (folder, _partial(folder)):
        if _os.is_link_path(path):
            raise DataError(
                f"{path} is a symbolic link; ORSS does not write or remove through a link in "
                "place of the set's own folder. Put a folder there, or link a folder above it"
            )
        if path.exists() and not path.is_dir():
            raise DataError(f"{path} is not a folder; move it away and try again")
    folder.parent.mkdir(parents=True, exist_ok=True)
    descriptor = try_lock(folder.with_name(f".{folder.name}.lock"))
    if descriptor is None:
        raise DataBusyError(f"another orss process is working on {name}; wait for it to finish")
    try:
        yield
    finally:
        os.close(descriptor)


def _check_in_the_way(dataset: DataSet, folder: Path) -> None:
    """Refuse what is not a plain file where a file is to be written or taken from."""
    staged = _partial(folder)
    for file in dataset.files:
        for path in (staged / file.file, staged / f"{file.file}.part"):
            mode = _mode(path)
            if mode is not None and not stat.S_ISREG(mode):
                raise DataError(f"{path} is a link or not a plain file; delete it and try again")
        for path in (folder / file.file, staged / f"{file.file}.import"):
            if path.is_dir():
                raise DataError(f"{path} is a folder in the way; move it away and try again")


def _check_space(dataset: DataSet, folder: Path, needed: int) -> None:
    free = shutil.disk_usage(folder.parent).free
    if free < needed + _FREE_MARGIN_BYTES:
        raise DataSpaceError(
            f"{dataset.name} needs {(needed + _FREE_MARGIN_BYTES) / 1e6:.0f} MB free in "
            f"{folder.parent}, and there are {free / 1e6:.0f} MB; free some space and try again"
        )


def stop_if_cancelled(cancelled: Cancelled | None) -> None:
    if cancelled is not None and cancelled():
        raise DataCancelledError("stopped; what was downloaded is kept, run again to go on")


def file_sha256(path: Path, cancelled: Cancelled | None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while piece := handle.read(_PIECE_BYTES):
            stop_if_cancelled(cancelled)
            digest.update(piece)
    return digest.hexdigest()


def _is_right(path: Path, file: DataFile, cancelled: Cancelled | None) -> bool:
    return _size(path) == file.bytes and file_sha256(path, cancelled) == file.sha256


def write_failed(exc: OSError, path: Path) -> DataError:
    if exc.errno in (errno.ENOSPC, errno.EDQUOT):
        return DataSpaceError(
            f"the disk is full while writing {path}; free some space and run again to go on"
        )
    return DataError(f"cannot write {path}: {exc.strerror or exc}")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Redirects are followed by :func:`_open`, which checks every address. urllib's own
    handler must not even read the address: it fails on a malformed one and leaves the
    connection open."""

    def http_error_302(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
    ) -> None:
        return None

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def _unreachable(host: str | None, reason: object) -> DataDownloadError:
    if isinstance(reason, ssl.SSLError):
        return DataDownloadError(
            f"no secure connection to {host} ({str(reason)!r}); a proxy or a wrong clock can cause "
            "this. Nothing was fetched from it"
        )
    if isinstance(reason, TimeoutError):
        return DataDownloadError(f"{host} did not answer in time; try again")
    if isinstance(reason, socket.gaierror):
        reason = "the name cannot be looked up"
    return DataDownloadError(f"cannot reach {host} ({str(reason)!r}); check the network connection")


#: set (by the tests) to refuse every download from another computer
LOCAL_ONLY = "ORSS_DOWNLOADS_LOCAL_ONLY"


def _hostname(url: str) -> str | None:
    try:
        return urlsplit(url).hostname
    except ValueError:
        return None


def _open(catalogue: Catalogue, url: str, start: int, timeout_s: float) -> Any:
    """The response for ``url`` from byte ``start``, after allowed redirects."""
    opener = urllib.request.build_opener(_NoRedirect)
    headers = {"User-Agent": f"orss/{orss.__version__}", "Accept-Encoding": "identity"}
    if start:
        headers["Range"] = f"bytes={start}-"
    bad = "the server sent an address that cannot be read; a proxy or captive portal can cause this"
    for _ in range(_MAX_REDIRECTS + 1):
        if os.environ.get(LOCAL_ONLY) and _hostname(url) not in ("127.0.0.1", "localhost", "::1"):
            raise DataDownloadError(f"{LOCAL_ONLY} is set: only this computer is downloaded from")
        if not catalogue.allows(url):
            try:
                parts = urlsplit(url)
                where = f"{parts.scheme}://{parts.hostname}"
            except ValueError:
                raise DataDownloadError(bad) from None
            raise DataDownloadError(
                f"the download was sent to {where!r}, which is not an address ORSS downloads "
                "from; a proxy or captive portal can cause this"
            )
        host = urlsplit(url).hostname
        request = urllib.request.Request(url, headers=headers)  # noqa: S310 - checked above
        try:
            return opener.open(request, timeout=timeout_s)
        except urllib.error.HTTPError as exc:
            location = exc.headers.get("Location")
            exc.close()
            if exc.code == 416 and "Range" in headers:
                del headers["Range"]
                continue  # nothing there to go on from: ask for the whole file
            if exc.code in (301, 302, 303, 307, 308) and location:
                try:
                    url = urljoin(url, location)
                except ValueError:
                    raise DataDownloadError(bad) from None
                continue
            raise DataDownloadError(
                f"{host} answered with error {exc.code} ({str(exc.reason)!r}); "
                + (
                    "the file is not there: update ORSS"
                    if exc.code in (404, 410)
                    else "try again later"
                )
            ) from None
        except urllib.error.URLError as exc:
            raise _unreachable(host, exc.reason) from None
        except (OSError, http.client.HTTPException) as exc:
            raise _unreachable(host, exc) from None
        except ValueError:  # for example a redirect to an address that is not ASCII
            raise DataDownloadError(bad) from None
    raise DataDownloadError(f"more than {_MAX_REDIRECTS} redirects; try again later")


def _is_the_rest(response: Any, start: int, file: DataFile) -> bool:
    expected = f"bytes {start}-{file.bytes - 1}/{file.bytes}"
    return bool(response.headers.get("Content-Range") == expected)


def _ask(catalogue: Catalogue, file: DataFile, have: int, timeout_s: float) -> tuple[Any, int]:
    """A response for ``file`` and the byte it is to be asked from: once more for the whole
    file if the server does not send the rest that was asked for."""
    response = _open(catalogue, file.url, have, timeout_s)
    if have and response.status == 206 and not _is_the_rest(response, have, file):
        response.close()
        return _open(catalogue, file.url, 0, timeout_s), 0
    return response, have


def _ask_unless_cancelled(
    catalogue: Catalogue,
    file: DataFile,
    have: int,
    timeout_s: float,
    cancelled: Cancelled | None,
) -> tuple[Any, int]:
    """:func:`_ask`, looking at ``cancelled`` while the headers are still coming: a server
    that drips them would otherwise hold the call. An abandoned answer is closed."""
    if cancelled is None:
        return _ask(catalogue, file, have, timeout_s)
    answered = threading.Event()
    lock = threading.Lock()
    box: list[tuple[Any, int] | BaseException] = []
    abandoned = False

    def ask() -> None:
        result: tuple[Any, int] | BaseException
        try:
            result = _ask(catalogue, file, have, timeout_s)
        except BaseException as exc:  # handed to the caller
            result = exc
        with lock:
            if abandoned and not isinstance(result, BaseException):
                result[0].close()
            box.append(result)
        answered.set()

    threading.Thread(target=ask, name="orss-data-open", daemon=True).start()
    while not answered.wait(0.2):
        if cancelled():
            with lock:
                abandoned = True
                for late in box:
                    if not isinstance(late, BaseException):
                        late[0].close()
            stop_if_cancelled(cancelled)
    result = box[0]
    if isinstance(result, BaseException):
        raise result
    return result


def _starts_at(response: Any, start: int, file: DataFile) -> int:
    """The byte the response begins at, after checking that it can be the file."""
    kind = response.headers.get("Content-Type", "")
    if kind.split(";")[0].strip().lower() in ("text/html", "application/xhtml+xml"):
        raise DataDownloadError(
            f"the server sent a web page instead of {file.file}; a proxy, a captive portal "
            "(sign in to the network first) or an error page can cause this"
        )
    if response.status == 206:
        if not _is_the_rest(response, start, file):
            raise DataDownloadError(f"the server sent another part of {file.file} than asked")
    elif response.status == 200:
        start = 0  # it does not go on from where asked, so from the beginning
    else:
        raise DataDownloadError(f"the server answered {file.file} with status {response.status}")
    length = response.headers.get("Content-Length")
    if length is not None and length != str(file.bytes - start):
        raise DataVerificationError(
            f"the server offers {length[:20]!r} bytes of {file.file} and ORSS expects "
            f"{file.bytes - start}; nothing of it was written. Update ORSS or try again later"
        )
    return start


def download_file(
    catalogue: Catalogue,
    file: DataFile,
    part: Path,
    *,
    report: Callable[[int], None],
    cancelled: Cancelled | None,
    timeout_s: float,
) -> None:
    """Bring ``part`` to the full length of ``file``, going on from what it holds."""
    have = _size(part) or 0
    if have > file.bytes:
        _os.remove_file(part)
        have = 0
    report(have)
    if have == file.bytes:
        return
    cut = "the download of {} was cut off after {:.1f} of {:.1f} MB; run again to go on"
    opened, have = _ask_unless_cancelled(catalogue, file, have, timeout_s, cancelled)
    with opened as response:
        have = _starts_at(response, have, file)
        flags = os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        flags |= getattr(os, "O_BINARY", 0) | (os.O_APPEND if have else os.O_TRUNC)
        try:
            out = os.fdopen(os.open(part, flags, 0o644), "ab" if have else "wb")
        except OSError as exc:
            raise write_failed(exc, part) from None
        try:
            while True:
                stop_if_cancelled(cancelled)
                try:
                    piece = response.read1(_PIECE_BYTES)
                except (OSError, http.client.HTTPException):
                    raise DataDownloadError(
                        cut.format(file.file, have / 1e6, file.bytes / 1e6), reason="interrupted"
                    ) from None
                if not piece:
                    break
                have += len(piece)
                if have > file.bytes:
                    out.close()
                    _os.remove_file(part)
                    raise DataVerificationError(
                        f"{file.file} is larger than the {file.bytes} bytes ORSS expects; it "
                        "was deleted. Update ORSS or try again later"
                    )
                try:
                    out.write(piece)
                except OSError as exc:
                    raise write_failed(exc, part) from None
                report(have)
        finally:
            try:
                out.close()
            except OSError as exc:
                raise write_failed(exc, part) from None
    if have < file.bytes:
        raise DataDownloadError(
            cut.format(file.file, have / 1e6, file.bytes / 1e6), reason="interrupted"
        )


def _publish(dataset: DataSet, folder: Path) -> None:
    """Move the verified files of the hidden folder to where they are found."""
    staged = _partial(folder)
    wanted = [f.file for f in dataset.files if (staged / f.file).is_file()]
    extras = [p for p in staged.iterdir() if p.name not in wanted]
    if (
        not folder.exists()
        and len(wanted) == len(dataset.files)
        and not any(p.is_dir() for p in extras)
    ):
        for extra in extras:
            _os.remove_file(extra)
        _os.rename(staged, folder)  # all at once
        return
    folder.mkdir(exist_ok=True)
    for name in wanted:
        _os.replace(staged / name, folder / name)
    with contextlib.suppress(OSError):
        staged.rmdir()


def _install(
    dataset: DataSet,
    root: Path,
    fetch: Callable[[DataFile, Path, Callable[[int], None]], None],
    *,
    progress: Progress | None,
    cancelled: Cancelled | None,
) -> DataStatus:
    """Put every file of ``dataset`` that is not right in place, with ``fetch(file, staged
    folder, report)`` leaving a verified file in the hidden folder."""
    folder = _folder(dataset, root)
    try:
        with _alone(dataset.name, folder):
            _check_in_the_way(dataset, folder)
            staged = _partial(folder)
            done = 0
            missing = []
            for file in dataset.files:
                if _is_right(folder / file.file, file, cancelled):
                    done += file.bytes
                else:
                    missing.append(file)
            if missing:
                kept = sum(
                    _size(staged / f.file) or _size(staged / f"{f.file}.part") or 0 for f in missing
                )
                _check_space(dataset, folder, max(sum(f.bytes for f in missing) - kept, 0))
                staged.mkdir(exist_ok=True)
            for file in missing:
                stop_if_cancelled(cancelled)

                def report(have: int, name: str = file.file, before: int = done) -> None:
                    if progress is not None:
                        progress(DataProgress(dataset.name, name, before + have, dataset.bytes))

                if not _is_right(staged / file.file, file, cancelled):
                    fetch(file, staged, report)
                done += file.bytes
                report(0, before=done)
            if missing:
                _publish(dataset, folder)
                mark_changed(root)
            else:
                with contextlib.suppress(OSError):
                    staged.rmdir()  # empty, left by a process that was killed
    except OSError as exc:
        raise write_failed(exc, folder) from None
    return _status(dataset, root)


def plan_install(
    name: str, catalogue: Catalogue | None = None, *, root: Path | None = None
) -> InstallPlan:
    """What :func:`get_data` or :func:`import_data` would do, found by comparing the SHA-256
    of what is there. Nothing is written.

    Raises:
        UnknownDataError, DataError: as :func:`get_data`.
    """
    dataset = (catalogue or load_catalogue()).get(name)
    folder = _folder(dataset, data_root(root))
    staged = _partial(folder)
    fetch, needed, replaces = 0, False, []
    try:
        _check_in_the_way(dataset, folder)
        for file in dataset.files:
            final = folder / file.file
            if _is_right(final, file, None):
                continue
            needed = True
            if _mode(final) is not None:
                replaces.append(file.file)
            if not _is_right(staged / file.file, file, None):
                fetch += file.bytes - min(_size(staged / f"{file.file}.part") or 0, file.bytes)
    except OSError as exc:
        raise DataError(f"cannot read {folder}: {exc.strerror or exc}") from None
    return InstallPlan(folder, fetch, needed, tuple(replaces))


def get_data(
    name: str,
    catalogue: Catalogue | None = None,
    *,
    root: Path | None = None,
    progress: Progress | None = None,
    cancelled: Cancelled | None = None,
    timeout_s: float = _TIMEOUT_S,
) -> DataStatus:
    """Download what is missing of the data set ``name``. The caller has asked the user.

    A cut-off download is kept and the next call goes on from it. Nothing appears in the
    destination before its size and SHA-256 have been compared.

    Args:
        name: a data set of the catalogue.
        catalogue: default the shipped one.
        root: the data folder; default :func:`orss._folders.data_dir`.
        progress: called as bytes arrive.
        cancelled: asked between pieces; ``True`` stops.
        timeout_s: how long a silent server is waited for, seconds.

    Raises:
        UnknownDataError: no such data set.
        DataDownloadError: the server cannot be reached or does not send the file.
        DataVerificationError: wrong size or SHA-256.
        DataSpaceError: not enough free space.
        DataBusyError: another process is working on it.
        DataCancelledError: ``cancelled`` said so.
        DataError: the data folder cannot be written.
    """
    catalogue = catalogue or load_catalogue()
    dataset = catalogue.get(name)

    def fetch(file: DataFile, staged: Path, report: Callable[[int], None]) -> None:
        for url in file.fallback:  # all but the last may fail
            try:
                from_one(file, staged, report)
                return
            except (DataDownloadError, DataVerificationError):
                file = file.model_copy(update={"url": url})
        from_one(file, staged, report)

    def from_one(file: DataFile, staged: Path, report: Callable[[int], None]) -> None:
        part = staged / f"{file.file}.part"
        while True:
            resumed = bool(_size(part))
            download_file(
                catalogue, file, part, report=report, cancelled=cancelled, timeout_s=timeout_s
            )
            if file_sha256(part, cancelled) == file.sha256:
                break
            _os.remove_file(part)
            if resumed:  # what was kept from before may be what is wrong
                continue
            raise DataVerificationError(
                f"{file.file} has the wrong SHA-256 checksum (damaged or changed on the way); "
                "it was deleted. Run again"
            )
        _os.replace(part, staged / file.file)

    return _install(dataset, data_root(root), fetch, progress=progress, cancelled=cancelled)


def import_data(
    name: str,
    source: Path,
    catalogue: Catalogue | None = None,
    *,
    root: Path | None = None,
    progress: Progress | None = None,
    cancelled: Cancelled | None = None,
) -> DataStatus:
    """Install the data set ``name`` from files already on this computer, with the same checks
    as :func:`get_data` and without the network.

    Args:
        source: a folder holding the set's files under their own names (those already
            installed may be left out). Other arguments are those of :func:`get_data`.

    Raises:
        UnknownDataError, DataVerificationError, DataSpaceError, DataBusyError,
        DataCancelledError: as :func:`get_data`.
        DataError: ``source`` is not a folder or lacks a file.
    """
    catalogue = catalogue or load_catalogue()
    dataset = catalogue.get(name)
    found = data_root(root)
    if not source.is_dir():
        names = ", ".join(f.file for f in dataset.files)
        raise DataError(f"{source} is not a folder; give the folder that holds {names}")
    folder = _folder(dataset, found)
    try:
        lacking = [
            f.file
            for f in dataset.files
            if _size(folder / f.file) != f.bytes and not (source / f.file).is_file()
        ]
    except OSError as exc:
        raise DataError(f"cannot read {source}: {exc.strerror or exc}") from None
    if lacking:
        raise DataError(f"{source} lacks {', '.join(lacking)}; download them from {dataset.page}")

    def copy(file: DataFile, staged: Path, report: Callable[[int], None]) -> None:
        given = source / file.file
        wrong = f"{given} is not the file of the catalogue (%s); nothing was installed from it"
        unreadable = f"cannot read {given}: %s; nothing was installed from it"
        try:
            if not given.is_file():
                raise DataError(f"{given} is missing or not a regular file")
            size = given.stat().st_size
            if size != file.bytes:
                raise DataVerificationError(wrong % f"{size} bytes, expected {file.bytes}")
            read = given.open("rb")
        except OSError as exc:
            raise DataError(unreadable % (exc.strerror or exc)) from None
        temporary = staged / f"{file.file}.import"
        digest = hashlib.sha256()
        have = 0
        with read:
            _os.remove_file(temporary, missing_ok=True)  # a link there would be written through
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
            try:
                with os.fdopen(os.open(temporary, flags, 0o644), "wb") as out:
                    while have <= file.bytes:
                        try:
                            piece = read.read(_PIECE_BYTES)
                        except OSError as exc:
                            raise DataError(unreadable % (exc.strerror or exc)) from None
                        if not piece:
                            break
                        stop_if_cancelled(cancelled)
                        digest.update(piece)
                        out.write(piece)
                        have += len(piece)
                        report(min(have, file.bytes))
                if have != file.bytes or digest.hexdigest() != file.sha256:
                    raise DataVerificationError(wrong % "wrong SHA-256 checksum")
                _os.replace(temporary, staged / file.file)
            finally:
                _os.remove_file(temporary, missing_ok=True)

    return _install(dataset, found, copy, progress=progress, cancelled=cancelled)


def _sort_for_removal(dataset: DataSet, folder: Path) -> tuple[list[Path], list[Path]]:
    """The paths to delete, and the files to keep: a file in the folder under a set's name
    that is a link or does not have the set's content was not installed by ORSS."""
    delete: list[Path] = []
    keep: list[Path] = []
    staged = _partial(folder)
    for file in dataset.files:
        final = folder / file.file
        mode = _mode(final)
        if mode is not None:
            ours = stat.S_ISREG(mode) and _is_right(final, file, None)
            (delete if ours else keep).append(final)
        for name in (file.file, f"{file.file}.part", f"{file.file}.import"):
            if _mode(staged / name) is not None:
                delete.append(staged / name)
    return delete, keep


def _built(catalogue: Catalogue, name: str) -> BuiltData | None:
    return next((b for b in catalogue.built if b.name == name), None)


def _built_for_removal(built: BuiltData, folder: Path) -> tuple[list[Path], list[Path]]:
    """What making ``built`` leaves in ``folder``: the table, its reports, the downloaded
    line and collision files the manifest lists (one that differs from it is kept), and the
    unfinished parts."""
    delete: list[Path] = []
    keep: list[Path] = []
    try:
        listed = read_manifest(folder)["files"]
        names = [built.file, "held_out.npz", "accuracy.txt", "build"]
        if listed:
            names.append("manifest.json")
        for name in names:
            if _mode(folder / name) is not None:
                delete.append(folder / name)
        for name, entry in listed.items():
            if not FILE_NAME_PATTERN.fullmatch(name):
                continue
            path = folder / name
            mode = _mode(path)
            if mode is not None:
                ours = stat.S_ISREG(mode) and file_sha256(path, None) == entry.get("sha256")
                (delete if ours else keep).append(path)
            for extra in (f"{name}.part", f"{name}.extension", f"{Path(name).stem}.header"):
                if (extra != f"{Path(name).stem}.header" or name.endswith(".data")) and _mode(
                    folder / extra
                ) is not None:
                    delete.append(folder / extra)
    except OSError as exc:
        raise DataError(f"cannot read {folder}: {exc.strerror or exc}") from None
    except GasBuildError as exc:
        raise DataError(str(exc)) from None
    return delete, keep


def _remove_built(built: BuiltData, root: Path) -> Removal:
    folder = (root / built.folder).resolve()
    if not folder.is_dir():
        return Removal(folder, (), ())
    removed: list[str] = []
    lock = try_lock(root / ".fetch.lock")  # no build or fetch at the same time
    if lock is None:
        raise DataBusyError("data is being fetched already; wait for it to finish or cancel it")
    try:
        with _alone(built.name, root / built.folder):
            delete, keep = _built_for_removal(built, folder)
            for path in delete:
                if path.is_dir() and not _os.is_link_path(path):
                    _os.remove_tree(path)
                else:
                    _os.remove_file(path)
                removed.append(path.name)
            with contextlib.suppress(OSError):
                folder.rmdir()
    except OSError as exc:
        raise DataError(
            f"cannot remove {built.name} from {folder}: {exc.strerror or exc}"
        ) from None
    finally:
        os.close(lock)
    if removed:
        mark_changed(root)
    return Removal(folder, tuple(removed), tuple(p.name for p in keep))


def plan_removal(
    name: str, catalogue: Catalogue | None = None, *, root: Path | None = None
) -> Removal:
    """What :func:`remove_data` would delete and keep. Nothing is written.

    Raises:
        UnknownDataError, DataError: as :func:`get_data`.
    """
    catalogue = catalogue or load_catalogue()
    if built := _built(catalogue, name):
        folder = (data_root(root) / built.folder).resolve()
        delete, keep = _built_for_removal(built, folder)
        return Removal(folder, tuple(p.name for p in delete), tuple(p.name for p in keep))
    dataset = catalogue.get(name)
    folder = _folder(dataset, data_root(root))
    try:
        delete, keep = _sort_for_removal(dataset, folder)
    except OSError as exc:
        raise DataError(f"cannot read {folder}: {exc.strerror or exc}") from None
    return Removal(folder, tuple(p.name for p in delete), tuple(p.name for p in keep))


def remove_data(
    name: str, catalogue: Catalogue | None = None, *, root: Path | None = None
) -> Removal:
    """Delete what ORSS installed of the data set ``name`` and any unfinished download of it.
    Other files, and files under a set's name whose content differs, are kept.

    Raises:
        UnknownDataError, DataBusyError: as :func:`get_data`.
        DataError: a file cannot be deleted, or a link is in place of the set's folder.
    """
    catalogue = catalogue or load_catalogue()
    if built := _built(catalogue, name):
        return _remove_built(built, data_root(root))
    dataset = catalogue.get(name)
    folder = _folder(dataset, data_root(root))
    removed: list[str] = []
    keep: list[Path] = []
    if not folder.parent.is_dir():
        return Removal(folder, (), ())
    try:
        with _alone(dataset.name, folder):
            delete, keep = _sort_for_removal(dataset, folder)
            for path in delete:
                _os.remove_file(path)
                removed.append(path.name)
            for empty in (_partial(folder), folder):
                with contextlib.suppress(OSError):
                    empty.rmdir()
    except OSError as exc:
        raise DataError(f"cannot remove {name} from {folder}: {exc.strerror or exc}") from None
    if removed:
        mark_changed(root)
    return Removal(folder, tuple(removed), tuple(p.name for p in keep))
