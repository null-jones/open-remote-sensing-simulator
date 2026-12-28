"""Builds the release folder of ORSS and its archive (WP-2.14c, ADR-0008).

``python scripts/build_release.py [--out DIR] [--cache DIR] [--data DIR] [--no-archive]``

The folder holds its own Python (python-build-standalone, an exact version whose checksum is
below), the packages of ``uv.lock`` without development packages, the ``orss`` and
``orss-core`` wheels built from this checkout, the third-party notices and two launchers,
``orss`` and ``orss-studio`` (which is ``orss studio``; ``.cmd`` files on Windows).
It also holds the data that ORSS needs for a run (spectra, the measured sun, the gas table)
and their notices, under ``orss/data/``: taken from ``--data`` (a folder of the files of the
data release) or downloaded from that release, and compared with the sizes and SHA-256 sums of
``data_catalogue.yaml``.
Beside the archive (``.tar.gz``, on Windows ``.zip``) it writes ``<archive>.sha256``.
It is built for the system the script runs on. It needs uv, git, the pinned Rust toolchain
(docs/development/rust.md) and a built Studio; the mise task ``release-folder`` sees to the
last. Only the standard library, PyYAML (to read the catalogue) and ``scripts/notices.py``
beside it.
"""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import hashlib
import importlib.util
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import Any

from orss import _os

ROOT = Path(__file__).resolve().parents[1]

PYTHON_VERSION = "3.12.16"
#: The python-build-standalone release the interpreter comes from.
PYTHON_RELEASE = "20261215"
PYTHON_SERIES = PYTHON_VERSION.rsplit(".", 1)[0]
_DOWNLOADS = "https://github.com/astral-sh/python-build-standalone/releases/download"
#: The folder inside the archive.
FOLDER = "orss"
#: Extras of a download (ADR-0008, 1.3); ``core`` is the wheel built here.
EXTRAS = ("solar",)


@dataclass(frozen=True)
class Target:
    """One system a folder can be built for."""

    name: str
    triple: str
    #: SHA-256 of the interpreter archive, from the release's ``SHA256SUMS``.
    sha256: str
    #: ``uv pip install --python-platform``: which wheels may be taken.
    wheel_platform: str
    #: Set while wheels are chosen and built: the oldest system the folder runs on.
    environment: tuple[tuple[str, str], ...]
    #: Extra arguments of ``maturin build``.
    maturin: tuple[str, ...]
    #: The build fails if the archive is larger, in MB (10^6 bytes).
    archive_limit_mb: int
    #: The build fails if the unpacked folder is larger, in MB.
    folder_limit_mb: int

    @property
    def windows(self) -> bool:
        return "windows" in self.triple

    @property
    def app(self) -> bool:
        """Whether the download is an application in a disk image (``scripts/mac_app.py``)."""
        return "apple" in self.triple

    @property
    def archive_name(self) -> str:
        suffix = "dmg" if self.app else "zip" if self.windows else "tar.gz"
        return f"ORSS-{self.name}.{suffix}"

    @property
    def interpreter(self) -> str:
        return (
            f"cpython-{PYTHON_VERSION}+{PYTHON_RELEASE}-{self.triple}-install_only_stripped.tar.gz"
        )

    @property
    def url(self) -> str:
        return f"{_DOWNLOADS}/{PYTHON_RELEASE}/{self.interpreter.replace('+', '%2B')}"


TARGETS = {
    "macos-arm64": Target(
        name="macos-arm64",
        triple="aarch64-apple-darwin",
        sha256="608715a9847420a9928bdf8d2fb8138b85fdd688880a5f957c25513160597255",
        wheel_platform="aarch64-apple-darwin",
        # macOS 14: SciPy's small wheel needs it (ADR-0008, 2.1)
        environment=(("MACOSX_DEPLOYMENT_TARGET", "14.0"),),
        maturin=(),
        # measured 122 and 389 MB before the data came with it (ADR-0008, 1.1 had 120 and
        # 373), about 22 MB more with it. The image was 146 MB with LZFSE, which replaced LZMA
        # (117 MB) because macOS took minutes to start an application from that one
        archive_limit_mb=160,
        folder_limit_mb=430,
    ),
    "linux-x64": Target(
        name="linux-x64",
        triple="x86_64-unknown-linux-gnu",
        sha256="482ab7e324d42b0701f9ae88a8a86e9591b84a9a89d69e91d760796474609aad",
        wheel_platform="x86_64-manylinux_2_28",
        environment=(),
        # fails on a build machine whose glibc is newer: build in a manylinux_2_28 container
        maturin=("--compatibility", "manylinux_2_28"),
        # no Linux folder measured: estimated from the wheels, 195 and 567 MB
        archive_limit_mb=230,
        folder_limit_mb=650,
    ),
    "windows-x64": Target(
        name="windows-x64",
        triple="x86_64-pc-windows-msvc",
        sha256="51ce1061f62891598a63d3adefd55d4e6381ac82f2d2dbc7fe352511789831da",
        wheel_platform="x86_64-pc-windows-msvc",
        environment=(),
        maturin=(),
        # no Windows folder has been measured: estimated from the wheels, 178 and 485 MB
        archive_limit_mb=200,
        folder_limit_mb=600,
    ),
}
_SYSTEMS = {
    ("Darwin", "arm64"): "macos-arm64",
    ("Linux", "x86_64"): "linux-x64",
    ("Windows", "AMD64"): "windows-x64",
}


class ReleaseError(Exception):
    """The folder cannot be built, or is not in order."""


# ------------------------------------------------------------------ choosing


def target_for(system: str, machine: str) -> Target:
    """The target of ``platform.system()`` and ``platform.machine()``."""
    name = _SYSTEMS.get((system, machine))
    if name is None:
        known = ", ".join(TARGETS)
        raise ReleaseError(f"no release folder is built for {system} {machine}; only for {known}.")
    return TARGETS[name]


def verify_checksum(path: Path, expected: str) -> None:
    """Refuse (and delete) a file whose SHA-256 is not ``expected``."""
    with path.open("rb") as handle:
        found = hashlib.file_digest(handle, "sha256").hexdigest()
    if found != expected:
        path.unlink()
        raise ReleaseError(f"{path.name}: SHA-256 is {found}, expected {expected}; file deleted")


_STDLIB = f"python/lib/python{PYTHON_SERIES}"
_SITE = f"{_STDLIB}/site-packages"
#: The same two on Windows, where the interpreter is ``python/python.exe``.
_WINDOWS_STDLIB = "python/Lib"
_WINDOWS_SITE = f"{_WINDOWS_STDLIB}/site-packages"


def _is_windows(folder: Path) -> bool:
    return (folder / "python" / "python.exe").is_file()


def stdlib_folder(folder: Path) -> Path:
    """The standard library of the folder's own Python."""
    return folder / (_WINDOWS_STDLIB if _is_windows(folder) else _STDLIB)


def site_folder(folder: Path) -> Path:
    """Where the folder's packages are installed."""
    return stdlib_folder(folder) / "site-packages"


def interpreter_path(folder: Path) -> Path:
    name = "python.exe" if _is_windows(folder) else f"bin/python{PYTHON_SERIES}"
    return folder / "python" / name


#: What is taken out of the interpreter and the installed packages, as patterns of whole paths
#: relative to the folder. Whole files only: no binary is changed. Tk, pip, the standard
#: library's own tests and the C headers, then the parts of pyarrow that ORSS does not use:
#: Flight and S3, each a library that only its own binding links. Substrait stays: pyarrow's
#: core (``libarrow_python``) links ``libarrow_substrait``, so nothing imports without it.
_EITHER_STDLIB = f"(?:{_STDLIB}|{_WINDOWS_STDLIB})"
_EITHER_SITE = f"(?:{_SITE}|{_WINDOWS_SITE})"
_UNWANTED = tuple(
    re.compile(pattern)
    for pattern in (
        rf"{_EITHER_STDLIB}/(test|tkinter|idlelib|turtledemo|ensurepip|__phello__)",
        rf"{_EITHER_STDLIB}/turtle\.py",
        rf"{_STDLIB}/config-{PYTHON_SERIES}[^/]*",
        rf"{_STDLIB}/lib-dynload/_tkinter\.[^/]+",
        # Holds Berkeley DB (the Sleepycat licence, copyleft) on Linux; ORSS does not use it,
        # and Python's dbm falls back to dbm.dumb without it.
        rf"{_STDLIB}/lib-dynload/_dbm\.[^/]+",
        r"python/lib/(lib)?(tcl|tk|itcl|tdbc|thread|sqlite3\.)[0-9.]*[^/]*",
        r"python/lib/(pkgconfig|libpython[^/]*\.a)",
        r"python/(include|share)",
        r"python/(libs|tcl|Scripts)",
        r"python/DLLs/(_tkinter\.|tcl|tk)[^/]*",
        rf"{_EITHER_SITE}/pip(-[^/]+\.dist-info)?",
        rf"{_EITHER_SITE}/pyarrow/(include|tests|src|includes)",
        rf"{_EITHER_SITE}/pyarrow/[^/]+\.(pyx|pxd|pxi)",
        rf"{_EITHER_SITE}/pyarrow/(lib)?arrow_(python_)?flight[^/]*",
        rf"{_EITHER_SITE}/pyarrow/(lib)?arrow_s3\.[^/]+",
        rf"{_EITHER_SITE}/pyarrow/_(flight|s3fs)\.[^/]+",
        rf"{_EITHER_SITE}/pyarrow/flight\.py",
        # pywin32 brings more than ORSS's dependencies import (win32api, win32con, win32job,
        # pywintypes). adodbapi is LGPL-2.1; the others are an editor, a web server plug-in,
        # shell extensions and a service host.
        rf"{_WINDOWS_SITE}/(adodbapi|pythonwin|isapi|win32comext)",
        rf"{_WINDOWS_SITE}/win32/pythonservice\.exe",
        rf"{_WINDOWS_SITE}/PyWin32\.chm",
        rf"{_WINDOWS_SITE}/pywin32-[^/]+\.dist-info/licenses/(adodbapi|pythonwin|isapi)",
    )
)
#: The source of libquadmath (LGPL) that a release carries beside its downloads
#: (``scripts/libquadmath_source.py``).
SOURCE_ARCHIVE = "ORSS-libquadmath-source.tar.xz"
#: Must not be in a download, whatever the patterns above do.
_FORBIDDEN = "adodbapi"
#: In ``python/bin`` only the interpreter stays: the scripts there name paths of the build.
# Lies in an output folder that this script made, and may empty.
_MARK = ".orss-release-build"
_PROGRAMS = frozenset({"python", "python3", f"python{PYTHON_SERIES}"})
#: Files of ``*.dist-info`` that record where and how a package was installed.
_INSTALL_RECORDS = frozenset({"direct_url.json", "uv_cache.json", "REQUESTED"})


def unwanted(path: str) -> bool:
    """Whether the file or folder at ``path`` (relative to the folder, with ``/``) is left out."""
    parts = PurePosixPath(path).parts
    if parts[:2] == ("python", "bin") and len(parts) == 3:
        return parts[2] not in _PROGRAMS
    if parts[-1] in _INSTALL_RECORDS and parts[-2].endswith(".dist-info"):
        return True
    if "__pycache__" in parts:
        return True  # all byte-code is compiled anew
    return any(pattern.fullmatch(path) for pattern in _UNWANTED)


def check_forbidden(folder: Path) -> None:
    """Fail a build that still holds :data:`_FORBIDDEN` (an LGPL package inside pywin32) or
    Python's ``_dbm`` (Berkeley DB)."""
    found = [
        path.relative_to(folder).as_posix()
        for path in archive_order(folder)
        if _FORBIDDEN in path.name.lower()
    ]
    if found:
        raise ReleaseError(f"{_FORBIDDEN} (LGPL-2.1) is in the folder: {found[:5]}")
    if dbm := sorted(folder.rglob("_dbm.*")):
        raise ReleaseError(f"_dbm (Berkeley DB) is in the folder: {dbm[0].name}")


def trim(folder: Path) -> list[str]:
    """Remove what :func:`unwanted` names; the removed paths, sorted."""
    removed = []
    for directory, subfolders, files in folder.walk():
        for name in list(subfolders):
            path = directory / name
            relative = path.relative_to(folder).as_posix()
            if unwanted(relative):
                subfolders.remove(name)
                removed.append(relative)
                if path.is_symlink():
                    path.unlink()
                else:
                    shutil.rmtree(path)
        for name in files:
            path = directory / name
            relative = path.relative_to(folder).as_posix()
            if unwanted(relative):
                removed.append(relative)
                path.unlink()
    return sorted(removed)


#: The scripts at the top of the folder, and the words each puts before its own arguments.
LAUNCHERS: Mapping[str, tuple[str, ...]] = {"orss": (), "orss-studio": ("studio",)}


def launcher_text(words: Sequence[str] = ()) -> str:
    """A POSIX shell script at the top of the folder: ``orss``, with ``words`` before the
    arguments it is given.

    It finds the folder from its own path (through symbolic links). ``-I`` makes the
    interpreter ignore ``PYTHON*`` variables, the user's site-packages and the working
    directory; the variables are also removed or set for the processes ORSS starts, which
    inherit the environment and not the option.
    """
    given = "".join(f" {shlex.quote(word)}" for word in words)
    return f"""#!/bin/sh
# Starts the ORSS of this folder, wherever the folder is.
self=$0
while [ -h "$self" ]; do
  target=$(readlink "$self")
  case $target in
    /*) self=$target ;;
    *) self=$(dirname -- "$self")/$target ;;
  esac
done
here=$(CDPATH= cd -- "$(dirname -- "$self")" && pwd -P) || exit 1
unset PYTHONPATH PYTHONHOME PYTHONPLATLIBDIR PYTHONUSERBASE PYTHONEXECUTABLE
unset PYTHONSTARTUP PYTHONPYCACHEPREFIX PYTHONWARNINGS PYTHONBREAKPOINT
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
exec "$here/python/bin/python{PYTHON_SERIES}" -I -B -c \\
  'import sys; sys.argv[0] = "orss"; from orss.cli.main import main; main()'{given} "$@"
"""


def windows_launcher_text(words: Sequence[str] = (), *, pause: bool = False) -> str:
    """The same for Windows, as a ``.cmd`` file at the top of the folder.

    Delayed expansion is off, so that ``!`` in a path stays. ``%~dp0`` (the folder of the
    script, with its last separator) is read in a subroutine: in the script's own lines it is
    wrong when the script was found by a quoted name. The words are of :data:`LAUNCHERS`; the
    arguments given are passed on as ``cmd`` got them. With ``pause``, the window of a double
    click stays open after a failure; with no console input ``pause`` returns at once.
    """
    given = "".join(f" {word}" for word in words)
    unset = (
        "PYTHONPATH PYTHONHOME PYTHONPLATLIBDIR PYTHONUSERBASE PYTHONEXECUTABLE "
        "PYTHONSTARTUP PYTHONPYCACHEPREFIX PYTHONWARNINGS PYTHONBREAKPOINT"
    )
    lines = [
        "@echo off",
        "rem Starts the ORSS of this folder, wherever the folder is.",
        "setlocal DisableDelayedExpansion",
        "call :here",
        *(f'set "{name}="' for name in unset.split()),
        "set PYTHONNOUSERSITE=1",
        "set PYTHONDONTWRITEBYTECODE=1",
        '"%ORSS_HERE%python\\python.exe" -I -B -c '
        "\"import sys; sys.argv[0] = 'orss'; from orss.cli.main import main; main()\""
        f"{given} %*",
        'set "ORSS_STATUS=%ERRORLEVEL%"',
        *(['if not "%ORSS_STATUS%"=="0" pause'] if pause else []),
        "exit /b %ORSS_STATUS%",
        ":here",
        'set "ORSS_HERE=%~dp0"',
        "goto :eof",
    ]
    return "".join(f"{line}\n" for line in lines)


#: The launcher a user double-clicks: its window stays open when it fails.
_DOUBLE_CLICKED = "orss-studio"


def write_launchers(folder: Path, target: Target) -> None:
    for name, words in LAUNCHERS.items():
        if target.windows:
            launcher = folder / f"{name}.cmd"
            text = windows_launcher_text(words, pause=name == _DOUBLE_CLICKED)
            launcher.write_text(text, encoding="ascii", newline="\r\n")
        else:
            launcher = folder / name
            launcher.write_text(launcher_text(words), encoding="utf-8")
            launcher.chmod(0o755)


# ------------------------------------------------------------------ the data

CATALOGUE = ROOT / "src" / "orss" / "services" / "data_catalogue.yaml"
#: The folder of the catalogue whose data sets come with the application.
DATA_VERSION = "data-v1"


@dataclass(frozen=True)
class DataFile:
    """A file of the data release, as the catalogue pins it."""

    folder: str
    name: str
    urls: tuple[str, ...]
    bytes: int
    sha256: str


def included_files(catalogue: Mapping[str, Any]) -> list[DataFile]:
    """The files of the catalogue that come with the application, those in ``data-v1/``.

    Raises:
        ReleaseError: there is none, or a data file is listed without its notice.
    """
    sets = [(entry["folder"], entry["files"]) for entry in catalogue["datasets"]]
    for entry in catalogue.get("built", []):
        if ready := [entry[key] for key in ("ready", "ready_notice") if entry.get(key)]:
            sets.append((entry.get("ready_folder") or entry["folder"], ready))
    found = [
        DataFile(
            folder,
            file["file"],
            (file["url"], *file.get("fallback", ())),
            file["bytes"],
            file["sha256"],
        )
        for folder, listed_files in sets
        if folder.startswith(f"{DATA_VERSION}/")
        for file in listed_files
    ]
    if not found:
        raise ReleaseError(f"the catalogue lists no data in {DATA_VERSION}/")
    listed = {(file.folder, file.name) for file in found}
    for file in found:
        if file.name.endswith(".NOTICE.txt"):
            continue
        stem = file.name.rpartition(".")[0]
        # the sun's file has the publisher's name; its notice is "solar.NOTICE.txt"
        notice = "solar" if file.name.endswith(".nc") else stem
        if (file.folder, f"{notice}.NOTICE.txt") not in listed:
            raise ReleaseError(f"{file.name}: the catalogue lists no {notice}.NOTICE.txt for it")
    return found


def _difference(path: Path, file: DataFile) -> str | None:
    """Why ``path`` is not the pinned ``file``, or ``None``."""
    if not path.is_file():
        return "is missing"
    if path.stat().st_size != file.bytes:
        return f"has {path.stat().st_size} bytes, the catalogue says {file.bytes}"
    with path.open("rb") as handle:
        found = hashlib.file_digest(handle, "sha256").hexdigest()
    return None if found == file.sha256 else f"has SHA-256 {found}, expected {file.sha256}"


def fetch_data_file(file: DataFile, cache: Path) -> Path:
    """``file`` from the cache, else downloaded from its addresses and compared."""
    path = cache / DATA_VERSION / file.name
    if _difference(path, file) is None:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    failed = []
    for url in file.urls:
        _say(f"downloading {url}")
        try:
            with urllib.request.urlopen(url, timeout=120) as answer:  # noqa: S310 - https
                partial.write_bytes(answer.read())
        except OSError as error:
            failed.append(f"{url}: {error}")
            continue
        problem = _difference(partial, file)
        if problem is None:
            _os.replace(partial, path)
            return path
        _os.remove_file(partial)
        failed.append(f"{url}: {problem}")
    raise ReleaseError(f"{file.name} cannot be had:\n" + "\n".join(failed))


def gather_data(source: Path | None, cache: Path) -> dict[DataFile, Path]:
    """Where each included file is, compared with the catalogue: in ``source`` (every one that
    is missing or differs is named), else downloaded.

    Raises:
        ReleaseError: a file is missing or differs.
    """
    import yaml

    files = included_files(yaml.safe_load(CATALOGUE.read_text(encoding="utf-8")))
    if source is None:
        return {file: fetch_data_file(file, cache) for file in files}
    problems = [
        f"{source / file.name} {problem}"
        for file in files
        if (problem := _difference(source / file.name, file))
    ]
    if problems:
        raise ReleaseError("the data is not that of the catalogue:\n" + "\n".join(problems))
    return {file: source / file.name for file in files}


def add_data(folder: Path, data: Mapping[DataFile, Path]) -> None:
    """Copy the data to ``orss/data/`` of the installed package."""
    for file, path in data.items():
        target = site_folder(folder) / "orss" / "data" / file.folder / file.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    _say(f"data: {sum(file.bytes for file in data) / 1e6:.1f} MB in {len(data)} files")


# ------------------------------------------------------------------ the archive


def archive_order(folder: Path) -> list[Path]:
    """Every file, link and folder below ``folder``, in an order that does not depend on the
    file system: by path, part by part, a folder before what it holds."""
    found = []
    for directory, subfolders, files in folder.walk():
        found += [directory / name for name in (*subfolders, *files)]
    return sorted(found, key=lambda path: path.relative_to(folder).parts)


def write_archive(folder: Path, archive: Path, mtime: int) -> None:
    """``folder`` as ``orss/`` in a ``tar.gz`` with fixed times, owners and modes."""

    def normal(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.mtime = mtime
        if info.issym():
            info.mode = 0o777
        else:
            info.mode = 0o755 if info.isdir() or info.mode & 0o111 else 0o644
        return info

    with (
        archive.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6) as packed,
        tarfile.open(fileobj=packed, mode="w", format=tarfile.PAX_FORMAT) as tar,
    ):
        tar.add(folder, arcname=FOLDER, recursive=False, filter=normal)
        for path in archive_order(folder):
            name = f"{FOLDER}/{path.relative_to(folder).as_posix()}"
            tar.add(path, arcname=name, recursive=False, filter=normal)


def write_zip(folder: Path, archive: Path, mtime: int) -> None:
    """``folder`` as ``orss/`` in a ``zip`` with one fixed time (UTC, zip has no zone)."""
    moment = datetime.fromtimestamp(max(mtime, 315532800), UTC)  # zip starts in 1980
    stamp = moment.timetuple()[:6]
    with zipfile.ZipFile(archive, "w") as packed:
        for path in archive_order(folder):
            if path.is_dir():
                continue
            name = f"{FOLDER}/{path.relative_to(folder).as_posix()}"
            info = zipfile.ZipInfo(name, date_time=stamp)
            info.external_attr = 0o644 << 16
            packed.writestr(info, path.read_bytes(), zipfile.ZIP_DEFLATED, compresslevel=6)


def write_checksum(archive: Path) -> Path:
    """``<archive>.sha256`` beside it, in the form ``sha256sum -c`` reads."""
    with archive.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    sums = archive.with_name(archive.name + ".sha256")
    sums.write_text(f"{digest}  {archive.name}\n", encoding="utf-8", newline="\n")
    return sums


def check_size(what: str, size: int, limit_mb: int) -> None:
    """Fail a build whose ``what`` has more than ``limit_mb`` million bytes."""
    if size > limit_mb * 1_000_000:
        raise ReleaseError(
            f"{what} is {size / 1e6:.1f} MB, over the limit of {limit_mb} MB. Find what grew "
            "(the sizes by package are above) before raising the limit in "
            "scripts/build_release.py."
        )


def tree_size(path: Path) -> int:
    """Bytes of the files below ``path``, or of the file; links count nothing."""
    if path.is_symlink():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(tree_size(child) for child in path.iterdir())


def package_sizes(folder: Path) -> list[tuple[str, int]]:
    """Bytes by installed package, largest first; the rest of the folder as ``Python``."""
    site = site_folder(folder)
    sizes: dict[str, int] = {}
    for found in metadata.distributions(path=[str(site)]):
        tops = {file.parts[0] for file in found.files or [] if file.parts[0] != ".."}
        tops.discard("__pycache__")
        sizes[found.metadata["Name"]] = sum(
            tree_size(site / top) for top in sorted(tops) if (site / top).exists()
        )
    sizes["Python"] = tree_size(folder) - sum(sizes.values())
    return sorted(sizes.items(), key=lambda item: (-item[1], item[0]))


def find_build_paths(
    folder: Path, paths: Iterable[Path], only: Callable[[str], bool] | None = None
) -> list[str]:
    """Files that contain one of ``paths``: a download must not tell where it was built.
    With ``only``, the files whose path below the folder it accepts."""
    needles = sorted({os.fsencode(text) for path in paths for text in (str(path), path.as_posix())})
    found = []
    for path in archive_order(folder):
        relative = path.relative_to(folder).as_posix()
        if only is not None and not only(relative):
            continue
        if needles and path.is_file() and not path.is_symlink():
            content = path.read_bytes()
            if any(needle in content for needle in needles):
                found.append(relative)
    return found


def is_ours(relative: str) -> bool:
    """Whether a file of the folder was written by this build or by our two packages."""
    parts = relative.split("/")
    for site in (_SITE, _WINDOWS_SITE):
        if relative.startswith(f"{site}/"):
            return parts[len(site.split("/"))].startswith("orss")
    return len(parts) == 1


def private_paths(
    root: Path, out: Path, environ: Mapping[str, str]
) -> tuple[list[Path], list[Path]]:
    """The paths of the build machine that must not be in the folder: in any file, and in the
    files of :func:`is_ours`.

    On GitHub's machines the home folder is one that others build in too (``/Users/runner``,
    ``C:\\Users\\runneradmin``), and wheels from PyPI name it: there it is looked for only in
    our own files.
    """
    everywhere = [root, out]
    home = Path(environ.get("HOME") or environ.get("USERPROFILE") or "/")
    homes = [home] if len(home.parts) > 2 else []  # "/root" also occurs in others' binaries
    if environ.get("GITHUB_ACTIONS") == "true":
        return everywhere, homes
    return everywhere + homes, []


def check_private_paths(folder: Path, root: Path, out: Path, environ: Mapping[str, str]) -> None:
    everywhere, ours = private_paths(root, out, environ)
    found = {*find_build_paths(folder, everywhere), *find_build_paths(folder, ours, is_ours)}
    if found:
        names = "\n".join(sorted(found)[:20])
        raise ReleaseError("these files name a path of this computer:\n" + names)


#: The file of the folder that says which commit it was built from.
COMMIT_FILE = "COMMIT.txt"


def record_commit(folder: Path, env: Mapping[str, str]) -> None:
    """``COMMIT.txt``: the commit of the checkout, and whether the checkout had changes."""
    commit = _run(["git", "rev-parse", "HEAD"], env).strip()
    changed = _run(["git", "status", "--porcelain"], env).strip()
    if changed:
        _say(f"the checkout has uncommitted changes:\n{changed}")
        commit += " with uncommitted changes"
    (folder / COMMIT_FILE).write_text(commit + "\n", encoding="utf-8", newline="\n")


# ------------------------------------------------------------------ building


def _say(text: str) -> None:
    sys.stdout.write(f"release: {text}\n")
    sys.stdout.flush()


def _run(command: Sequence[str | Path], env: Mapping[str, str], cwd: Path = ROOT) -> str:
    """Run a fixed tool; its output, or :class:`ReleaseError` with what it said."""
    words = [str(word) for word in command]
    program = shutil.which(words[0], path=env.get("PATH"))
    if program is None:
        raise ReleaseError(f"{words[0]} is not on PATH")
    done = subprocess.run(  # noqa: S603 - our own commands
        [program, *words[1:]],
        cwd=cwd,
        env=dict(env),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if done.returncode:
        raise ReleaseError(f"{' '.join(words[:3])} failed:\n{done.stdout}{done.stderr}".rstrip())
    return done.stdout


def _script(name: str) -> ModuleType:
    """Another script of this folder, as a module."""
    spec = importlib.util.spec_from_file_location(f"orss_{name}", ROOT / "scripts" / f"{name}.py")
    assert spec is not None  # noqa: S101 - a file of the repository
    assert spec.loader is not None  # noqa: S101
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def fetch_interpreter(target: Target, cache: Path) -> Path:
    """The interpreter archive of ``target``, downloaded once, its checksum checked."""
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / target.interpreter
    if not archive.is_file():
        _say(f"downloading {target.url}")
        partial = archive.with_name(archive.name + ".part")
        with urllib.request.urlopen(target.url, timeout=120) as answer:  # noqa: S310 - https
            partial.write_bytes(answer.read())
        verify_checksum(partial, target.sha256)
        partial.replace(archive)
    verify_checksum(archive, target.sha256)
    return archive


def build_wheels(target: Target, wheels: Path, env: Mapping[str, str]) -> list[Path]:
    """The ``orss`` and ``orss-core`` wheels of this checkout."""
    if not (ROOT / "studio" / "dist" / "index.html").is_file():
        raise ReleaseError("the Web Studio is not built: run `mise run studio-build`")
    rust = _script("rust")
    toolchain = rust.find_toolchain(ROOT, env)
    if toolchain is None:
        raise ReleaseError(
            f"orss-core needs the Rust {rust.pinned_version()} toolchain (docs/development/rust.md)"
        )
    shutil.rmtree(wheels, ignore_errors=True)
    _say("building the orss wheel")
    _run(["uv", "build", "--wheel", "--out-dir", wheels, ROOT], env)
    _say("building the orss-core wheel")
    # Panic messages hold source paths: rewrite those of this machine.
    cargo_home = toolchain.get("CARGO_HOME") or str(Path.home() / ".cargo")
    remapped = {cargo_home: "cargo", str(ROOT): "orss"}
    flags = [f"--remap-path-prefix={old}={new}" for old, new in remapped.items()]
    toolchain = {**toolchain, "CARGO_ENCODED_RUSTFLAGS": "\x1f".join(flags)}
    toolchain.setdefault("PYO3_PYTHON", sys.executable)
    command: list[str | Path] = ["uv", "run", "--locked", "maturin", "build", "--release"]
    command += ["--locked", "--strip", "--manifest-path", ROOT / "rust" / "python" / "Cargo.toml"]
    _run([*command, *target.maturin, "--out", wheels], toolchain)
    return sorted(wheels.glob("*.whl"))


def install(folder: Path, target: Target, wheels: Sequence[Path], env: Mapping[str, str]) -> None:
    """The locked packages, with their hashes required, then our two wheels."""
    export: list[str | Path] = ["uv", "export", "--locked", "--no-dev", "--no-emit-project"]
    export += ["--no-emit-package", "orss-core", "--no-header"]
    export += [f"--extra={extra}" for extra in EXTRAS]
    requirements = folder.parent / "requirements.txt"
    requirements.write_text(_run(export, env), encoding="utf-8")
    python = interpreter_path(folder)
    pip: list[str | Path] = ["uv", "pip", "install", "--python", python, "--link-mode", "copy"]
    pip += ["--python-platform", target.wheel_platform, "--only-binary", ":all:", "--no-deps"]
    _say("installing the locked packages")
    _run([*pip, "--require-hashes", "--requirements", requirements], env)
    _say("installing orss and orss-core")
    _run([*pip, *wheels], env)
    requirements.unlink()


def scrub_sboms(folder: Path, root: Path) -> None:
    """maturin writes where the crates lay into the SBOM of ``orss-core``: name no checkout."""
    for path in site_folder(folder).glob("*.dist-info/sboms/*.json"):
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace(root.as_uri(), "file:///orss"), encoding="utf-8")


def rewrite_records(folder: Path) -> None:
    """``RECORD`` of each package, without the files that were left out (their hashes tell
    where and when the package was installed), and right about the SBOMs changed above."""
    site = site_folder(folder)
    for record in sorted(site.glob("*.dist-info/RECORD")):
        with record.open(encoding="utf-8", newline="") as handle:
            rows = [row for row in csv.reader(handle) if row and (site / row[0]).exists()]
        for row in rows:
            if "/sboms/" in row[0]:
                content = (site / row[0]).read_bytes()
                digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest())
                row[1:] = [f"sha256={digest.decode().rstrip('=')}", str(len(content))]
        with record.open("w", encoding="utf-8", newline="") as handle:
            csv.writer(handle, lineterminator="\n").writerows(rows)


#: Microsoft's C++ runtime files, by name (hashed names that wheel tools give included).
_MICROSOFT_FILE = re.compile(r"(?i)^(msvcp|vcruntime|concrt|vcomp|vccorlib|mfc)[^/]*\.dll$")
_PYARROW_LIBS = "pyarrow.libs"
_ATOMIC_WAIT = re.compile(r"(?i)^msvcp140_atomic_wait-[0-9a-f]+\.dll$")
_REDIST_FILES = ("msvcp140.dll", "msvcp140_atomic_wait.dll")
#: Set in the release workflow: a build that cannot replace the file fails.
REQUIRE_REDIST = "ORSS_REQUIRE_MSVC_REDIST"


def redist_folder(env: Mapping[str, str]) -> Path | None:
    """The newest x64 CRT folder of Visual Studio's redistributable files that holds
    :data:`_REDIST_FILES`, or ``None``. Visual Studio is found with ``vswhere``."""
    upper = {name.upper(): value for name, value in env.items()}
    programs = upper.get("PROGRAMFILES(X86)")
    if not programs:
        return None
    vswhere = Path(programs) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.is_file():
        return None
    command: list[str | Path] = [
        vswhere,
        "-products",
        "*",
        "-property",
        "installationPath",
        "-utf8",
    ]
    found = []
    for line in _run(command, env).splitlines():
        if not line.strip():
            continue
        pattern = "VC/Redist/MSVC/*/x64/Microsoft.VC*.CRT"
        for folder in Path(line.strip()).glob(pattern):
            version = folder.parents[1].name.split(".")
            if all(part.isdigit() for part in version) and all(
                (folder / name).is_file() for name in _REDIST_FILES
            ):
                found.append((tuple(int(part) for part in version), folder.name, folder))
    return max(found)[2] if found else None


def _record_of(site: Path, name: str) -> Path:
    (record,) = site.glob(f"{name}-*.dist-info/RECORD")
    return record


def _note_file(site: Path, record: Path, file: Path) -> None:
    """The row of ``file`` in ``record``, with its hash and size, replacing an older one."""
    relative = file.relative_to(site).as_posix()
    content = file.read_bytes()
    digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).decode().rstrip("=")
    with record.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.reader(handle) if row and row[0] != relative]
    rows.append([relative, f"sha256={digest}", str(len(content))])
    with record.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows(rows)


def replace_microsoft_runtime(folder: Path, env: Mapping[str, str]) -> list[str]:
    """Put Microsoft's unchanged ``msvcp140_atomic_wait`` in place of pyarrow's changed one.

    pyarrow's wheel holds it as ``pyarrow.libs/msvcp140_atomic_wait-<hash>.dll``, rewritten
    to import the hashed name of msvcp140, so it lost Microsoft's signature. Windows finds a
    library by the name that an importer asks for, not by what is in it: the original bytes
    under the hashed name satisfy arrow's libraries. The original imports ``msvcp140.dll``
    by that name, so the original of that goes beside it, where pyarrow's ``add_dll_directory``
    finds it. Returns the files left changed (empty if none, or if all were replaced).

    Raises:
        ReleaseError: :data:`REQUIRE_REDIST` is set and the files cannot be replaced.
    """
    site = site_folder(folder)
    libraries = site / _PYARROW_LIBS
    changed = [
        path
        for path in sorted(libraries.glob("*.dll"))
        if _ATOMIC_WAIT.match(path.name) and _script("notices")._signed(path) is False
    ]
    if not changed:
        return []
    source = redist_folder(env)
    if source is None:
        said = (
            "no Visual Studio redistributable folder with msvcp140_atomic_wait.dll was found: "
            f"{', '.join(path.name for path in changed)} stays as the wheel changed it, and "
            "this download may not be passed on (licence gap)"
        )
        if env.get(REQUIRE_REDIST) == "1":
            raise ReleaseError(said)
        _say(said)
        return [path.name for path in changed]
    record = _record_of(site, "pyarrow")
    for path in changed:
        shutil.copyfile(source / "msvcp140_atomic_wait.dll", path)
        _note_file(site, record, path)
    shutil.copyfile(source / "msvcp140.dll", libraries / "msvcp140.dll")
    _note_file(site, record, libraries / "msvcp140.dll")
    _say(f"took Microsoft's own msvcp140 and msvcp140_atomic_wait from {source.parents[1].name}")
    return []


def signature(path: Path, env: Mapping[str, str]) -> tuple[str, str]:
    """The status and signer of a Windows file, as ``Get-AuthenticodeSignature`` says."""
    script = (
        "$s = Get-AuthenticodeSignature -LiteralPath $env:ORSS_SIGNED_FILE; "
        "$s.Status.ToString(); if ($s.SignerCertificate) { $s.SignerCertificate.Subject }"
    )
    # Windows PowerShell started from PowerShell 7 takes its module path and then cannot load
    # the module of this command.
    clean = {k: v for k, v in env.items() if k.upper() != "PSMODULEPATH"}
    clean["ORSS_SIGNED_FILE"] = str(path)
    command = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script]
    lines = [line.strip() for line in _run(command, clean).splitlines() if line.strip()]
    return (lines[0] if lines else ""), (lines[1] if len(lines) > 1 else "")


def check_microsoft_signatures(
    folder: Path, env: Mapping[str, str], *, changed: Sequence[str] = ()
) -> list[str]:
    """Fail unless every Microsoft runtime file in the folder has a valid Microsoft signature;
    ``changed`` names those already reported as a licence gap. Returns the files checked."""
    checked = []
    for path in archive_order(folder):
        if not (path.is_file() and _MICROSOFT_FILE.match(path.name)) or path.name in changed:
            continue
        status, signer = signature(path, env)
        relative = path.relative_to(folder).as_posix()
        if status != "Valid" or "O=Microsoft Corporation" not in signer:
            raise ReleaseError(
                f"{relative}: no valid Microsoft signature (status {status!r}, {signer!r})"
            )
        _say(f"Microsoft signature valid: {relative}")
        checked.append(relative)
    return checked


def settle_microsoft_runtime(folder: Path, env: Mapping[str, str]) -> None:
    """On Windows: replace the changed Microsoft file, check every signature, and see that
    pyarrow still loads."""
    changed = replace_microsoft_runtime(folder, env)
    check_microsoft_signatures(folder, env, changed=changed)
    python = interpreter_path(folder)
    command: list[str | Path] = [python, "-I", "-B", "-c"]
    _run([*command, "import pyarrow, pyarrow.compute, pyarrow.parquet"], env, cwd=folder)


def write_notices(folder: Path) -> None:
    """``THIRD-PARTY-NOTICES.txt`` of what is in the folder; fails on a licence problem."""
    notices = _script("notices")
    site = [str(site_folder(folder))]
    names = sorted(
        {found.metadata["Name"] for found in metadata.distributions(path=site)},
        key=str.lower,
    )
    try:
        python = [
            notices.installed_package(name, site)
            for name in names
            if name not in ("orss", "orss-core")
        ]
        interpreter = notices.interpreter_package(stdlib_folder(folder), PYTHON_VERSION)
        packages = [interpreter, *python, *notices.studio_packages(ROOT / "studio")]
        if found := notices.problems(packages):
            raise ReleaseError("\n".join(found))
        for gap in notices.known_gaps(python):
            _say(f"known licence gap (ADR-0008, 4): {gap}")
        appendix = "\n\n".join((notices.crates_appendix(ROOT), notices.data_appendix(ROOT)))
        text = notices.render("Third-party software and data in ORSS", packages, appendix)
    except notices.NoticesError as error:
        raise ReleaseError(str(error)) from None
    (folder / "THIRD-PARTY-NOTICES.txt").write_text(text, encoding="utf-8")
    for name in ("LICENSE", "NOTICE"):
        shutil.copyfile(ROOT / name, folder / name)


def compile_bytecode(folder: Path) -> None:
    """Byte-code for everything, so that a read-only folder starts fast. It is never checked
    against its source (the archive changes times), and names no path of the build."""
    python = interpreter_path(folder)
    command: list[str | Path] = [python, "-s", "-P", "-B", "-m", "compileall", "-q", "-f"]
    command += ["--invalidation-mode", "unchecked-hash", "-s", folder, stdlib_folder(folder)]
    _say("compiling byte-code")
    env = {"PYTHONHASHSEED": "0", "PATH": os.defpath}
    env.update({k: v for k, v in os.environ.items() if k.upper() == "SYSTEMROOT"})  # Windows
    _run(command, env, cwd=folder)


def claim_output(out: Path) -> None:
    """Make ``out`` this script's own, and empty what an earlier build left in it.

    A build deletes ``out/orss`` and ``out/wheels``, so a folder that holds either without
    this script's mark (``src``, for one) is refused and left as it is.
    """
    mark = out / _MARK
    ours = (out / FOLDER, out / "wheels")
    if not mark.is_file() and (foreign := [path for path in ours if os.path.lexists(path)]):
        raise ReleaseError(
            f"{foreign[0]} was not made by this script and would be deleted: "
            "give another folder with --out"
        )
    out.mkdir(parents=True, exist_ok=True)
    mark.touch()
    for path in ours:
        shutil.rmtree(path, ignore_errors=True)


def source_note(out: Path) -> str | None:
    """What to say if the source of libquadmath, which a release carries beside its downloads,
    is not in ``out``; a build does not fetch it (it is 240 MB of GCC)."""
    name = SOURCE_ARCHIVE
    if (out / name).is_file():
        return None
    return (
        f"missing: {name} is not in {out.name}/. A release needs it beside the download "
        "(LGPL); make it with `mise run libquadmath-source` (needs the network once)"
    )


def build(
    out: Path,
    cache: Path,
    *,
    archive: bool,
    environ: Mapping[str, str],
    data: Path | None = None,
) -> Path:
    """Build ``out/orss`` and, with ``archive``, the download ``out/ORSS-<system>.tar.gz``
    (Windows: ``.zip``; macOS: ``.dmg``, with ``out/ORSS.app`` in it)."""
    target = target_for(platform.system(), platform.machine())
    env = {k: v for k, v in environ.items() if not k.startswith("PYTHON") and k != "VIRTUAL_ENV"}
    env.update(target.environment)
    out = out.resolve()
    folder = out / FOLDER
    claim_output(out)
    mtime = int(env.get("SOURCE_DATE_EPOCH") or _run(["git", "log", "-1", "--format=%ct"], env))
    env["SOURCE_DATE_EPOCH"] = str(mtime)

    files = gather_data(None if data is None else data.resolve(), cache.resolve())
    interpreter = fetch_interpreter(target, cache.resolve())
    wheels = build_wheels(target, out / "wheels", env)
    folder.mkdir()
    with tarfile.open(interpreter) as tar:
        tar.extractall(folder, filter="tar")
    install(folder, target, wheels, env)
    scrub_sboms(folder, ROOT)
    add_data(folder, files)
    # before the notices: they describe what is in the download
    removed = trim(folder)
    _say(f"left out {len(removed)} files and folders")
    check_forbidden(folder)
    if target.windows:
        settle_microsoft_runtime(folder, env)
    write_notices(folder)
    record_commit(folder, env)
    rewrite_records(folder)
    compile_bytecode(folder)
    write_launchers(folder, target)
    shutil.rmtree(out / "wheels")
    check_private_paths(folder, ROOT, out, env)

    for name, size in package_sizes(folder):
        _say(f"{size / 1e6:8.1f} MB  {name}")
    unpacked = tree_size(folder)
    _say(f"folder: {unpacked / 1e6:.1f} MB")
    check_size("the folder", unpacked, target.folder_limit_mb)
    if not archive:
        return folder
    packed = out / target.archive_name
    packed.unlink(missing_ok=True)
    partial = packed.with_name("partial-" + packed.name)  # hdiutil wants the .dmg ending
    _say("writing the archive")
    if target.app:
        mac = _script("mac_app")
        try:
            app = mac.package(
                folder,
                out,
                partial,
                version=_script("release").code_version(),
                deployment=dict(target.environment)["MACOSX_DEPLOYMENT_TARGET"],
                environ=environ,
            )
        except mac.AppError as error:
            raise ReleaseError(str(error)) from error
        check_private_paths(app, ROOT, out, env)
    else:
        (write_zip if target.windows else write_archive)(folder, partial, mtime)
    _say(f"archive: {partial.stat().st_size / 1e6:.1f} MB")
    check_size("the archive", partial.stat().st_size, target.archive_limit_mb)
    partial.replace(packed)
    write_checksum(packed)
    _say(f"wrote {packed}")
    if note := source_note(out):
        _say(note)
    return packed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "release")
    parser.add_argument("--cache", type=Path, default=ROOT / "build" / "release-cache")
    parser.add_argument("--data", type=Path, help="a folder with the files of the data release")
    parser.add_argument("--no-archive", action="store_true")
    options = parser.parse_args(argv)
    try:
        build(
            options.out,
            options.cache,
            archive=not options.no_archive,
            environ=os.environ,
            data=options.data,
        )
    except ReleaseError as error:
        print(f"release:\n{error}", file=sys.stderr)  # noqa: T201
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
