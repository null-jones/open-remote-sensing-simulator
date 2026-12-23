"""Where ORSS keeps things on each system (ADR-0008, section 6.4).

====================  ================================  ==============================
Folder                macOS                             Windows / Linux and others
====================  ================================  ==============================
caches                ``~/Library/Caches/orss``         ``%LOCALAPPDATA%\\ORSS\\cache``
                                                        ``$XDG_CACHE_HOME/orss``, else
                                                        ``~/.cache/orss``
fetched data          ``~/Library/Application           ``%LOCALAPPDATA%\\ORSS\\data``
                      Support/ORSS``                    ``$XDG_DATA_HOME/orss``, else
                                                        ``~/.local/share/orss``
logs                  ``~/Library/Logs/ORSS``           ``%LOCALAPPDATA%\\ORSS\\logs``
                                                        ``$XDG_STATE_HOME/orss``, else
                                                        ``~/.local/state/orss``
workspace             ``~/ORSS``                        ``~/ORSS``
====================  ================================  ==============================

Each function returns ``None`` when no home directory is known. Nothing is created here. The
environment variables of the single caches and kinds of data are read by their users and win
over these.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

__all__ = ["cache_dir", "data_dir", "included_dir", "log_dir", "workspace_dir"]


def _system() -> str:
    return str(sys.platform)  # a plain string, so that no branch counts as unreachable


def _local_app_data() -> Path:
    given = os.environ.get("LOCALAPPDATA")
    return Path(given) if given else Path.home() / "AppData" / "Local"


def cache_dir() -> Path | None:
    """The folder the caches lie in."""
    try:
        if _system() == "darwin":
            return Path.home() / "Library" / "Caches" / "orss"
        if _system() == "win32":
            return _local_app_data() / "ORSS" / "cache"
        return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "orss"
    except RuntimeError:  # no home directory
        return None


def data_dir() -> Path | None:
    """The folder an installed ORSS looks in for spectra, packs and other data."""
    try:
        if _system() == "darwin":
            return Path.home() / "Library" / "Application Support" / "ORSS"
        if _system() == "win32":
            return _local_app_data() / "ORSS" / "data"
        given = Path(os.environ.get("XDG_DATA_HOME", ""))
        # the XDG specification has relative values ignored
        base = given if given.is_absolute() else Path.home() / ".local" / "share"
        return base / "orss"
    except RuntimeError:  # no home directory
        return None


def log_dir() -> Path | None:
    """The folder of the log of ``orss studio``."""
    try:
        if _system() == "darwin":
            return Path.home() / "Library" / "Logs" / "ORSS"
        if _system() == "win32":
            return _local_app_data() / "ORSS" / "logs"
        given = Path(os.environ.get("XDG_STATE_HOME", ""))
        base = given if given.is_absolute() else Path.home() / ".local" / "state"
        return base / "orss"
    except RuntimeError:  # no home directory
        return None


def workspace_dir() -> Path | None:
    """The workspace of an installed ORSS that was not told one. Not in Documents: macOS asks
    for permission there, and Windows often syncs it."""
    try:
        return Path.home() / "ORSS"
    except RuntimeError:  # no home directory
        return None


def included_dir() -> Path:
    """Data that came with the application: ``included/`` in the installed package (a release
    folder holds the package). Laid out as :func:`data_dir` is; the build script fills it."""
    return Path(__file__).resolve().parent / "included"
