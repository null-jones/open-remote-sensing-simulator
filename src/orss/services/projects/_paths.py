"""Names and paths inside a project: every one is checked before it touches the disk.

Two kinds of name:

* **Document names** (:func:`check_document_name`): ``[a-z0-9][a-z0-9_-]{0,63}``, lowercase ASCII
  only. Lowercase removes case collisions (macOS and Windows file systems are case-insensitive)
  and ASCII removes Unicode normalisation collisions (``é`` as one code point or as ``e`` plus
  an accent are the same file on macOS). Windows device names (``con``, ``nul``, ``com1`` ...)
  are refused because ``con.yaml`` is a device there.
* **Project-relative paths** (:func:`resolve_in_project`) for files under ``outputs/`` and
  ``cache/`` (the only areas jobs write to): POSIX separators, each component
  ``[A-Za-z0-9_][A-Za-z0-9._-]{0,127}`` not ending in a dot and not a Windows device name; no
  absolute path, no ``..``, no NUL, no backslash. The project is opened first (its manifest and
  layout are checked, so the area directory itself cannot be a symbolic link). Then every
  existing component is examined with ``lstat``: a symbolic link, a hard-linked file (link
  count above one: another name for data possibly outside the project), a file where a
  directory is needed, or an entry that is neither a regular file nor a directory is refused, and
  so is a name that differs from an existing sibling only in letter case.
"""

import os
import re
import stat
from pathlib import Path

from orss import _os
from orss._fsutil import WINDOWS_DEVICE_NAMES
from orss.errors import (
    InvalidArgumentError,
    InvalidDocumentNameError,
    InvalidProjectError,
    UnsafePathError,
)

__all__ = [
    "DOCUMENT_NAME_MAX",
    "WINDOWS_DEVICE_NAMES",
    "check_document_name",
    "check_real_directory",
    "resolve_in_project",
    "resolve_input_file",
]

DOCUMENT_NAME_MAX = 64
_DOCUMENT_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_COMPONENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}")

_VALID_NAME_TEXT = (
    "use 1-64 characters from a-z 0-9 _ -, starting with a letter or digit (lowercase ASCII "
    "only), and not a Windows device name such as con, nul, com1"
)
_AREAS = ("outputs", "cache")
_MAX_RELATIVE_CHARS = 1024
_MAX_COMPONENTS = 16


def _shown(value: object) -> str:
    text = repr(value)
    return text if len(text) <= 80 else text[:79] + "\u2026"


def check_document_name(name: object) -> str:
    """Return ``name`` if it is a safe document name.

    Raises:
        InvalidDocumentNameError: it is not; the message says why and what would be valid.
    """
    if not isinstance(name, str):
        raise InvalidDocumentNameError(
            f"document name must be a string, got {type(name).__name__}; {_VALID_NAME_TEXT}"
        )
    if "\x00" in name:
        raise InvalidDocumentNameError(
            f"document name {_shown(name)} contains a NUL character; {_VALID_NAME_TEXT}"
        )
    if not _DOCUMENT_NAME.fullmatch(name):
        hint = ""
        if name and name != name.lower() and _DOCUMENT_NAME.fullmatch(name.lower()):
            hint = f" (did you mean {name.lower()!r}?)"
        elif not name.isascii():
            hint = " (non-ASCII is refused so names cannot collide after Unicode normalisation)"
        elif len(name) > DOCUMENT_NAME_MAX:
            hint = f" (it has {len(name)} characters)"
        raise InvalidDocumentNameError(
            f"invalid document name {_shown(name)}{hint}; {_VALID_NAME_TEXT}"
        )
    if name in WINDOWS_DEVICE_NAMES:
        raise InvalidDocumentNameError(
            f"document name {name!r} is a Windows device name; {_VALID_NAME_TEXT}"
        )
    return name


def check_real_directory(path: Path, what: str) -> None:
    """Require ``path`` to be an existing directory that is not a symbolic link.

    Raises:
        UnsafePathError: it is a symbolic link, or exists and is not a directory.
        FileNotFoundError: it does not exist.
    """
    info = os.lstat(path)
    if _os.is_link(info):
        raise UnsafePathError(
            f"refusing to use {what} {path.name!r}: it is a symbolic link; a project must not "
            "contain symbolic links"
        )
    if not stat.S_ISDIR(info.st_mode):
        raise UnsafePathError(f"{what} {path.name!r} is not a directory")


def _check_component(part: str, relative: str) -> None:
    if not _COMPONENT.fullmatch(part):
        raise UnsafePathError(
            f"unsafe path {_shown(relative)}: component {_shown(part)} is not portable; use 1-128 "
            "characters from A-Z a-z 0-9 . _ -, not starting with '.' or '-' (no '..', no empty "
            "component, no non-ASCII characters)"
        )
    if part.endswith("."):
        raise UnsafePathError(
            f"unsafe path {_shown(relative)}: component {_shown(part)} ends with '.', which "
            "Windows drops"
        )
    if part.split(".", 1)[0].lower() in WINDOWS_DEVICE_NAMES:
        raise UnsafePathError(
            f"unsafe path {_shown(relative)}: component {_shown(part)} is a Windows device name"
        )


def resolve_in_project(root: str | os.PathLike[str], area: str, relative: str) -> Path:
    """The absolute path of ``relative`` inside ``root/<area>``, checked to stay inside.

    ``area`` is ``outputs`` or ``cache`` (the places jobs write). ``root`` must be a valid
    project (it is opened, so a symbolic-link area directory is refused). Nothing is created.
    The result never passes through a symbolic link, never names a hard-linked file, and never
    differs only in letter case from an existing entry. ``relative`` has at most 16 components
    and 1024 characters.

    Raises:
        InvalidProjectError: ``area`` is not ``outputs`` or ``cache``, or ``root`` is not a
            usable path or project.
        ProjectNotFoundError: there is no project at ``root``.
        UnsafePathError: ``relative`` is absolute, contains ``..``, NUL, a backslash, a Windows
            device name, any non-portable component or is too long; or the existing part of the
            path passes through a symbolic link, a hard-linked file, a file where a directory
            is needed or a special file; or a sibling exists whose name differs only in letter
            case.
        ProjectIOError: the file system refused or failed a check (permission denied, ...).
    """
    try:
        return _resolve(root, area, relative)
    except OSError as exc:
        from orss.services.projects._guard import io_error  # import cycle

        raise io_error("resolve_in_project", exc) from exc


def _resolve(root: str | os.PathLike[str], area: str, relative: str) -> Path:
    from orss.services.projects._store import open_layout  # import cycle

    if not isinstance(area, str) or area not in _AREAS:
        raise InvalidProjectError(f"area must be one of {', '.join(_AREAS)}; got {_shown(area)}")
    layout = open_layout(root)
    if not isinstance(relative, str) or not relative:
        raise UnsafePathError(
            f"unsafe path {_shown(relative)}: give a non-empty relative POSIX path such as "
            "'run1/radiance.zarr'"
        )
    if "\x00" in relative:
        raise UnsafePathError(f"unsafe path {_shown(relative)}: contains a NUL character")
    if relative.startswith("/") or re.match(r"^[A-Za-z]:", relative) or relative.startswith("~"):
        raise UnsafePathError(
            f"unsafe path {_shown(relative)}: absolute paths are refused; give a path relative "
            f"to the project's {area}/ directory"
        )
    if "\\" in relative:
        raise UnsafePathError(
            f"unsafe path {_shown(relative)}: use '/' as the separator, not a backslash"
        )
    if len(relative) > _MAX_RELATIVE_CHARS or relative.count("/") >= _MAX_COMPONENTS:
        raise UnsafePathError(
            f"unsafe path {_shown(relative)}: at most {_MAX_COMPONENTS} components and "
            f"{_MAX_RELATIVE_CHARS} characters are accepted"
        )
    parts = relative.split("/")
    for part in parts:
        _check_component(part, relative)
    current = layout.root / area
    for index, part in enumerate(parts):
        try:
            with os.scandir(current) as entries:
                names = [entry.name for entry in entries]
        except FileNotFoundError:
            break
        except NotADirectoryError as exc:
            raise UnsafePathError(
                f"unsafe path {_shown(relative)}: {current.name!r} is not a directory"
            ) from exc
        clash = [n for n in names if n != part and n.casefold() == part.casefold()]
        if clash:
            raise UnsafePathError(
                f"unsafe path {_shown(relative)}: {clash[0]!r} already exists and differs from "
                f"{part!r} only in letter case, which collides on case-insensitive file systems"
            )
        current = current / part
        try:
            info = os.lstat(current)
        except FileNotFoundError:
            break
        if _os.is_link(info):
            raise UnsafePathError(
                f"unsafe path {_shown(relative)}: {part!r} is a symbolic link; symbolic links "
                "are refused inside a project"
            )
        if stat.S_ISREG(info.st_mode):
            if info.st_nlink > 1:
                raise UnsafePathError(
                    f"unsafe path {_shown(relative)}: {part!r} is a hard link (it has "
                    f"{info.st_nlink} names), so it may be the same data as a file outside the "
                    "project; hard links are refused"
                )
            if index < len(parts) - 1:
                raise UnsafePathError(
                    f"unsafe path {_shown(relative)}: {part!r} is a file, but a directory is "
                    "needed there"
                )
        elif not stat.S_ISDIR(info.st_mode):
            raise UnsafePathError(
                f"unsafe path {_shown(relative)}: {part!r} is a special file (a device, socket "
                "or pipe), which a project must not contain"
            )
    return layout.root / area / Path(*parts)


def resolve_input_file(root: str | os.PathLike[str], relative: str) -> Path:
    """The file a caller names inside the project folder, such as ``elevation/dem.tif``, to
    be read. Nothing outside the folder can be named: no absolute path, no ``..``, and no
    part of it may be a link.

    Raises:
        UnsafePathError: the path is not one inside the project, or not a plain file.
        InvalidArgumentError: there is no such file.
    """
    how = (
        "source: is a path inside the project folder with '/' between its parts, such as "
        "'elevation/dem.tif'; copy the file there first"
    )
    parts = relative.split("/") if isinstance(relative, str) else []
    if (
        not parts
        or len(relative) > _MAX_RELATIVE_CHARS
        or len(parts) > _MAX_COMPONENTS
        or not all(_COMPONENT.fullmatch(p) and not p.endswith(".") for p in parts)
    ):
        raise UnsafePathError(f"{how}; got {_shown(relative)}")
    path = Path(root)
    for index, part in enumerate(parts):
        path = path / part
        try:
            info = os.lstat(path)
        except OSError:
            raise InvalidArgumentError(
                f"source: the project has no file {_shown(relative)}; copy the elevation file "
                "into the project folder (the one that holds its project.yaml) and give its "
                "path from there"
            ) from None
        last = index == len(parts) - 1
        if _os.is_link(info):
            raise UnsafePathError(f"source: {_shown(relative)} goes through a symbolic link")
        if not (stat.S_ISREG if last else stat.S_ISDIR)(info.st_mode):
            raise UnsafePathError(f"source: {_shown(relative)} is not a plain file in a folder")
        if last and info.st_nlink > 1:
            raise UnsafePathError(f"source: {_shown(relative)} is a hard link to another file")
    return path
