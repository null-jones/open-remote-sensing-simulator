"""Finding spectra and models by itself, in a source checkout.

``orss serve`` uses what is found and ``orss doctor`` reports it; nothing else calls this, so
library code, command-line runs and the tests read only what their environment names.

The rules (WP-2.0f):

* Only in a source checkout, recognised from where the installed package is (``<root>/src/orss``
  beside the ORSS ``pyproject.toml``), never from the current directory.
* A variable that is set, even to nothing, wins: with ``ORSS_ASSET_LIBRARY`` set no models are
  looked for, with ``ORSS_MATERIAL_PACK`` or ``ORSS_OPENSPECLIB_DIR`` set no spectra.
* Spectra: the highest ``data/openspeclib/vX.Y.Z`` that holds every file the starter pack needs.
  A git worktree without one looks in the main checkout's ``data``.
* Models: ``<root>/../open-remote-sensing-assets/assets``, only if that folder's
  ``pyproject.toml`` names the ORSS asset package, the library loads, and the folders belong to
  this user (or root) and nobody else can write to them: they are outside the checkout.
"""

from __future__ import annotations

import os
import re
import stat
import subprocess
import sys
import threading
import tomllib
from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass, replace
from pathlib import Path

import orss
from orss.services.environment import ComponentStatus, EnvironmentReport, collect_report

__all__ = [
    "Finding",
    "Findings",
    "components",
    "doctor_report",
    "find_data",
    "library_loads",
    "use_found_data",
]

ASSET_VARIABLE = "ORSS_ASSET_LIBRARY"
RELEASE_VARIABLE = "ORSS_OPENSPECLIB_DIR"
PACK_VARIABLE = "ORSS_MATERIAL_PACK"
ASSET_REPOSITORY = "open-remote-sensing-assets"
ASSET_PACKAGE = "orss-assets"
_RELEASE_NAME = re.compile(r"v(\d+)\.(\d+)\.(\d+)")
_LOAD = (
    "import sys; from orss.scene.recipes.assets import AssetLibrary; "
    "AssetLibrary.open(sys.argv[1:])"
)
_LOAD_TIMEOUT_S = 120.0


@dataclass(frozen=True)
class Finding:
    """What was found of one kind of data.

    Attributes:
        variable: the environment variable that names it.
        path: the folder found, or ``None``.
        given: the environment already says where it is (or that there is none).
        note: where it is from, or why nothing is used.
    """

    variable: str
    path: Path | None = None
    given: bool = False
    note: str = ""


@dataclass(frozen=True)
class Findings:
    """Spectra and models as :func:`find_data` found them."""

    spectra: Finding
    models: Finding

    def environment(self) -> dict[str, str]:
        """The variables to set so that what was found is used."""
        found = (self.spectra, self.models)
        return {f.variable: str(f.path) for f in found if f.path is not None}

    def line(self) -> str:
        """One line for whoever starts the server."""
        parts = []
        for name, finding in (("spectra", self.spectra), ("models", self.models)):
            if finding.path is not None:
                parts.append(f"{name} {finding.path}" + _bracket(finding.note))
            else:
                parts.append(f"no {name}{_bracket(finding.note)}")
        return (
            f"Data: {'; '.join(parts)}. To choose yourself set {self.spectra.variable} or "
            f"{self.models.variable} (set to nothing: none)."
        )


def _bracket(note: str) -> str:
    return f" ({note})" if note else ""


def find_data(
    environ: Mapping[str, str] | None = None,
    package_file: str | os.PathLike[str] | None = None,
    *,
    load_library: bool = True,
) -> Findings | None:
    """What a source checkout has beside it; ``None`` if this is not a source checkout.

    Args:
        environ: the environment; default ``os.environ``. It is not changed.
        package_file: ``orss/__init__.py``; default the installed one.
        load_library: open a found asset library and drop one that does not load. A server
            passes ``False`` and asks :func:`library_loads` beside its start, which this takes
            some tenths of a second of.
    """
    environ = os.environ if environ is None else environ
    root = _checkout(Path(package_file or orss.__file__).resolve())
    if root is None:
        return None
    findings = Findings(_spectra(root, environ), _models(root, environ))
    models = findings.models
    if load_library and models.path is not None and not library_loads(models.path):
        findings = replace(
            findings, models=Finding(ASSET_VARIABLE, note=f"{models.path} does not load")
        )
    return findings


def use_found_data(
    say: Callable[[str], None],
    environ: MutableMapping[str, str] | None = None,
    package_file: str | os.PathLike[str] | None = None,
) -> threading.Thread | None:
    """Put what :func:`find_data` finds into ``environ`` for a server that is starting.

    ``say`` is given one line saying what is used. A found asset library is tried beside the
    start (the returned thread); one that does not load is taken out again, and ``say`` told.
    """
    environ = os.environ if environ is None else environ
    findings = find_data(environ, package_file, load_library=False)
    if findings is None:
        return None
    environ.update(findings.environment())
    say(findings.line())
    path = findings.models.path
    if path is None:
        return None

    def check() -> None:
        if not library_loads(path):
            environ.pop(ASSET_VARIABLE, None)
            say(f"The asset library {path} does not load, so it is not used.")

    thread = threading.Thread(target=check, name="orss-find-data", daemon=True)
    thread.start()
    return thread


def library_loads(path: Path) -> bool:
    """Whether the asset library at ``path`` opens, tried in another process."""
    try:
        done = subprocess.run(  # noqa: S603 - this interpreter and a fixed program
            [sys.executable, "-P", "-c", _LOAD, str(path)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=_LOAD_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


def components(findings: Findings | None) -> tuple[ComponentStatus, ...]:
    """The findings as ``orss doctor`` lists them."""
    if findings is None:
        return ()
    listed = []
    for name, finding in (
        ("Material spectra", findings.spectra),
        ("Asset library", findings.models),
    ):
        if finding.given:
            detail = finding.note
        elif finding.path is not None:
            detail = f"`orss serve` finds {finding.path}{_bracket(finding.note)}"
        else:
            detail = f"`orss serve` finds none{_bracket(finding.note)}; set {finding.variable}"
        available = finding.path is not None or (
            finding.given and finding.note.startswith("set by")
        )
        listed.append(ComponentStatus(name, False, available, detail))
    return tuple(listed)


def doctor_report() -> EnvironmentReport:
    """:func:`~orss.services.environment.collect_report` with what :func:`find_data` finds."""
    report = collect_report()
    return replace(report, components=(*report.components, *components(find_data())))


def _project_name(folder: Path) -> str | None:
    try:
        with (folder / "pyproject.toml").open("rb") as handle:
            name = tomllib.load(handle).get("project", {}).get("name")
    except (OSError, ValueError, AttributeError):
        return None
    return name if isinstance(name, str) else None


def _checkout(package_file: Path) -> Path | None:
    package = package_file.parent
    if package.name != "orss" or package.parent.name != "src":
        return None
    root = package.parent.parent
    return root if _project_name(root) == "orss" else None


def _main_checkout(root: Path) -> Path | None:
    """The main checkout of the git worktree ``root``, read from git's own files."""
    link = root / ".git"
    try:
        if not link.is_file():
            return None
        text = link.read_text(encoding="utf-8").strip()
        if not text.startswith("gitdir:"):
            return None
        own = (root / text.removeprefix("gitdir:").strip()).resolve()
        common = (own / (own / "commondir").read_text(encoding="utf-8").strip()).resolve()
    except (OSError, UnicodeDecodeError):
        return None
    return common.parent if common.name == ".git" else None


def _newest_release(data: Path) -> Path | None:
    from orss.errors import StarterPackDataError
    from orss.materials.starter import starter_sources

    try:
        named = [(_RELEASE_NAME.fullmatch(p.name), p) for p in data.iterdir() if p.is_dir()]
    except OSError:
        return None
    releases = sorted(
        ((tuple(int(n) for n in match.groups()), path) for match, path in named if match),
        reverse=True,
    )
    for _, path in releases:
        try:
            starter_sources(path)
        except StarterPackDataError:
            continue
        return path
    return None


def _spectra(root: Path, environ: Mapping[str, str]) -> Finding:
    for variable in (PACK_VARIABLE, RELEASE_VARIABLE):
        if variable in environ:
            note = f"set by {variable}" if environ[variable] else f"turned off by {variable}"
            return Finding(RELEASE_VARIABLE, given=True, note=note)
    main = _main_checkout(root)
    for checkout, note in ((root, ""), (main, "from the main checkout of this worktree")):
        if checkout is None:
            continue
        release = _newest_release(checkout / "data" / "openspeclib")
        if release is not None:
            return Finding(RELEASE_VARIABLE, release, note=note)
    return Finding(RELEASE_VARIABLE, note="no complete release in data/openspeclib")


def _only_this_user_writes(path: Path) -> bool:
    if sys.platform == "win32":
        return False  # no owner and mode to judge by
    try:
        status = path.stat()
    except OSError:
        return False
    others = stat.S_IWGRP | stat.S_IWOTH
    return status.st_uid in (os.getuid(), 0) and not status.st_mode & others


def _models(root: Path, environ: Mapping[str, str]) -> Finding:
    if ASSET_VARIABLE in environ:
        note = "set by" if environ[ASSET_VARIABLE] else "turned off by"
        return Finding(ASSET_VARIABLE, given=True, note=f"{note} {ASSET_VARIABLE}")
    repository = (root.parent / ASSET_REPOSITORY).resolve()
    library = (repository / "assets").resolve()
    if not library.is_dir():
        return Finding(ASSET_VARIABLE, note=f"no {ASSET_REPOSITORY} beside the checkout")
    if _project_name(repository) != ASSET_PACKAGE:
        return Finding(ASSET_VARIABLE, note=f"{repository} is not the {ASSET_PACKAGE} repository")
    checked = (repository, library, repository / "pyproject.toml")
    if not all(_only_this_user_writes(p) for p in checked):
        return Finding(ASSET_VARIABLE, note=f"other users can write to {repository}")
    return Finding(ASSET_VARIABLE, library, note="beside the checkout")
