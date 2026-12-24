"""Finding spectra, models, the measured sun and the gas table by itself.

``orss serve`` uses what is found and ``orss doctor`` reports it. ``run``, ``check``,
``dataset`` and ``mcp`` take the spectra by the same rule (:func:`use_spectra`). Library code
reads only what its environment names.

The rules (WP-2.0f, 2.0g, 2.14a):

* A source checkout is recognised from where the package is (``<root>/src/orss`` beside the ORSS
  ``pyproject.toml``), never from the current directory. An installed ORSS looks in its data
  folder instead (:func:`orss._folders.data_dir`): ``openspeclib/vX.Y.Z``, ``solar/``,
  ``hitran/gas_table.npz``, ``assets/`` and saved packs in ``packs/reflectance.parquet`` and
  ``packs/leaves.parquet``.
* One rule for spectra, the measured sun and the gas table: what a variable says, else the
  checkout's ``data/`` (for a worktree, then the main checkout's), else the data folder, else
  what came with the application (:func:`orss._folders.included_dir`). In the data folder a
  file the user put there (``solar/``, ``hitran/``, ``packs/``) comes before what ``orss data
  get`` fetched of this data release (``data-v1/``). A later ORSS looks in the folder of its
  own release, so files fetched by an earlier one do not hide the newer ones it comes with.
* A gas table that would be rejected is passed over if a good one comes after it.
* A variable that is set, even to nothing, wins: with ``ORSS_ASSET_LIBRARY`` set no models are
  looked for, with ``ORSS_MATERIAL_PACK`` or ``ORSS_OPENSPECLIB_DIR`` set no spectra, and so
  for ``ORSS_SOLAR_SPECTRUM`` and ``ORSS_GAS_TABLE``.
* Spectra: the highest ``data/openspeclib/vX.Y.Z`` that holds every file the starter pack needs.
  A git worktree without one looks in the main checkout's ``data``.
* Models: ``<root>/../open-remote-sensing-assets/assets``, only if that folder's
  ``pyproject.toml`` names the ORSS asset package, the library loads, and the folders belong to
  this user (or root) and nobody else can write to them: they are outside the checkout.
* Measured sun: the TSIS-1 file in ``data/solar`` (the main checkout's, for a worktree), if the
  ``solar`` extra is installed and it reads.
* Gas table: ``hitran/gas_table.npz``, likewise. It is opened and judged (it loads, its
  checksum holds, it has ozone and covers 400 to 2500 nm), one that fails is named, and a good
  one is used (:data:`GAS_BY_DEFAULT`): ``ORSS_GAS_TABLE=`` (empty) turns gas absorption off.
* What has to be opened is opened beside the start; jobs wait for it
  (:mod:`orss.services.settling`).
* What ORSS itself put into the environment is listed in ``ORSS_FOUND``, so that it is not
  taken for the user's word and can be looked for again when data is installed
  (:func:`refresh_data`).
"""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
import threading
import tomllib
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from pathlib import Path
from typing import Literal

import orss
from orss import _os, rust_core
from orss._folders import data_dir, included_dir
from orss.services import settling
from orss.services.data_files import DATA_VERSION, GAS_FILE, LEAVES_FOUND, SPECTRA_FOUND
from orss.services.environment import ComponentStatus, EnvironmentReport, collect_report
from orss.services.renderer_state import RendererState, check_renderer

__all__ = [
    "CHANGE_MARK",
    "Finding",
    "Findings",
    "components",
    "data_absence",
    "data_in_brief",
    "data_in_use",
    "doctor_report",
    "find_data",
    "gas_table_problem",
    "gas_table_rejected",
    "in_checkout",
    "library_loads",
    "refresh_data",
    "sun_problem",
    "use_data",
    "use_fetched_pack",
    "use_found_data",
    "use_spectra",
]

ASSET_VARIABLE = "ORSS_ASSET_LIBRARY"
RELEASE_VARIABLE = "ORSS_OPENSPECLIB_DIR"
PACK_VARIABLE = "ORSS_MATERIAL_PACK"
LEAF_VARIABLE = "ORSS_LEAF_PACK"
ASSET_REPOSITORY = "open-remote-sensing-assets"
ASSET_PACKAGE = "orss-assets"
SUN_VARIABLE = "ORSS_SOLAR_SPECTRUM"
GAS_VARIABLE = "ORSS_GAS_TABLE"
_SUN_FILE = "data/solar/hybrid_reference_spectrum_p1nm_resolution_c2022-11-30_with_unc.nc"
_GAS_FILE = "data/hitran/gas_table.npz"
_MAIN_NOTE = "from the main checkout of this worktree"
_DATA_NOTE = "in the data folder"
_INCLUDED_NOTE = "included with the application"
#: changed in the data folder whenever ORSS installs or removes data
CHANGE_MARK = ".changed"
_FOUND = "ORSS_FOUND"  # the variables ORSS set itself, comma separated
_NOTHING = ","  # not empty: Windows gives a job no empty variable, and it would not look again
_FOUND_MARK = "ORSS_FOUND_MARK"  # CHANGE_MARK's content at the last look
#: Whether a good gas table is used unasked. On (WP-2.0g): whoever has one built it, or was
#: given it, to have its bands in the image, and the cost is paid once per atmosphere and sensor.
GAS_BY_DEFAULT = True
#: the range a gas table must cover to serve every shipped reflective sensor, nm
_GAS_RANGE_NM = (400.0, 2500.0)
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
    """What :func:`find_data` found, one :class:`Finding` for each kind. Saved packs are looked
    for only when ORSS is installed."""

    spectra: Finding
    models: Finding
    sun: Finding
    gas: Finding
    pack: Finding | None = None
    leaves: Finding | None = None

    def named(self) -> tuple[tuple[str, str, Finding], ...]:
        """``(name in a line, name in doctor, finding)`` of each kind."""
        packs = (
            ("material pack", "Material pack", self.pack),
            ("leaf pack", "Leaf pack", self.leaves),
        )
        return (
            *((name, label, found) for name, label, found in packs if found is not None),
            ("spectra", "Material spectra", self.spectra),
            ("models", "Asset library", self.models),
            ("measured sun", "Measured sun", self.sun),
            ("gas table", "Gas table", self.gas),
        )

    def environment(self) -> dict[str, str]:
        """The variables to set so that what was found is used."""
        return {f.variable: str(f.path) for *_, f in self.named() if f.path is not None}

    def instead(self, name: str, finding: Finding) -> str | None:
        """What a run uses of a kind nothing was found of, or ``None``: with a material pack it
        needs no spectra release, and a release builds the packs."""
        if finding.path is not None or finding.given:
            return None
        if name == "spectra" and self.pack is not None and self.pack.path is not None:
            return "a run takes them from the material pack"
        if name in ("material pack", "leaf pack") and self.spectra.path is not None:
            return "built from the spectra release when a run needs it"
        return None

    def line(self, name: str, finding: Finding) -> str:
        """The line for whoever starts the server."""
        instead = self.instead(name, finding)
        if instead is not None:
            return f"Data: {name}: {instead} [{finding.variable}]"
        return _line(name, finding)

    def lines(self) -> tuple[str, ...]:
        """One line of each kind for whoever starts the server."""
        return tuple(self.line(name, finding) for name, _, finding in self.named())


#: how to get what is not here, for the lines and ``orss doctor``
_GET = {
    "material pack": "`orss data get` fetches the spectra",
    "leaf pack": "`orss data get` fetches it",
    "spectra": "`orss data get` fetches them",
    "models": "`orss data get models --scene FILE` fetches what a scene needs",
    "measured sun": "`orss data get solar` gets it",
    "gas table": "`orss data get gas-table` gets it",
}


def _how_to_get(name: str, finding: Finding) -> str:
    if finding.given or "extra is not installed" in finding.note:
        return ""
    return _GET[name]


def _line(name: str, finding: Finding) -> str:
    if finding.given and finding.note.startswith("set by "):
        # the user's own setting is used; "no ..." would say that there is none
        return f"Data: {name} as {finding.note.removeprefix('set by ')} says [{finding.variable}]"
    if finding.path is None:
        said = "; ".join(t for t in (_how_to_get(name, finding), finding.note) if t)
        return f"Data: no {name}{_bracket(said)} [{finding.variable}]"
    return f"Data: {name} {finding.path}{_bracket(finding.note)} [{finding.variable}]"


def _bracket(note: str) -> str:
    return f" ({note})" if note else ""


def find_data(
    environ: Mapping[str, str] | None = None,
    package_file: str | os.PathLike[str] | None = None,
    *,
    load: bool = True,
) -> Findings | None:
    """What a source checkout has beside it, or an installed ORSS in its data folder; ``None``
    if no home directory is known to hold that folder.

    Args:
        environ: the environment; default ``os.environ``. It is not changed.
        package_file: ``orss/__init__.py``; default the installed one.
        load: open what was found (the library, the sun's file, the gas table) and drop what
            does not serve, saying why. A server passes ``False`` and does that beside its
            start, which this takes a second or so of.
    """
    environ = os.environ if environ is None else environ
    root = _checkout(Path(package_file or orss.__file__).resolve())
    if root is not None:
        spectra = _spectra(root, environ)
        packs: tuple[Finding | None, Finding | None] = (None, None)
        # a checkout's own release wins over the data files; so does a variable
        lacking = spectra.path is None
        if not spectra.given and (lacking or spectra.note in (_DATA_NOTE, _INCLUDED_NOTE)):
            packs = (
                _data_pack(PACK_VARIABLE, data_dir(), environ, lacking),
                _data_pack(LEAF_VARIABLE, data_dir(), environ, lacking),
            )
        findings = Findings(
            spectra,
            _models(root, environ),
            _sun(root, environ),
            _gas(root, environ),
            *packs,
        )
    else:
        data = data_dir()
        if data is None:
            return None
        findings = _installed_data(data, environ)
    if not load:
        return findings
    return replace(
        findings,
        models=_tried(findings.models),
        sun=_tried(findings.sun),
        gas=_tried(findings.gas),
    )


def _tried(finding: Finding) -> Finding:
    """``finding``, or one that says why what was found is not used."""
    if finding.path is None:
        return finding
    problem = _problem(finding.variable, finding.path)
    if problem is not None:
        return Finding(finding.variable, note=f"{finding.path} {problem}")
    if finding.variable != GAS_VARIABLE:
        return finding
    if not GAS_BY_DEFAULT:
        unused = f"found {finding.path}; not used unless {GAS_VARIABLE} names it: slower"
        return Finding(finding.variable, note=unused)
    return replace(finding, note=_gas_note(finding.note))


def _gas_note(found: str) -> str:
    cost = f"first runs take longer; {GAS_VARIABLE}= turns gas off"
    return f"{cost}; {found}" if found else cost


def _problem(variable: str, path: Path) -> str | None:
    if variable == ASSET_VARIABLE:
        return None if library_loads(path) else "does not load"
    if variable == SUN_VARIABLE:
        return sun_problem(path)
    return gas_table_problem(path)


def sun_problem(path: Path) -> str | None:
    """Why the measured sun at ``path`` cannot be used, or ``None``."""
    from orss.atmosphere.solar_file import MissingHdf5Error, load_solar_irradiance_netcdf
    from orss.errors import AtmosphereError

    try:
        load_solar_irradiance_netcdf(path)
    except (AtmosphereError, MissingHdf5Error, OSError) as exc:
        return f"cannot be read: {exc}"
    return None


def gas_table_problem(path: Path) -> str | None:
    """Why the gas table at ``path`` should not be used unasked, or ``None``."""
    from orss.atmosphere.gas import load_gas_table
    from orss.atmosphere.gas_tables import stated_range_nm
    from orss.errors import GasError

    again = "get it again"
    try:
        table = load_gas_table(path)
    except (GasError, OSError) as exc:
        return f"cannot be read, so runs are without gas: {exc}; {again}"
    if table.water_line_wings == "unrecorded" or any(a.startswith("O3") for a in table.absent):
        return f"is an old build without ozone, so runs are without gas; {again}"
    low, high = stated_range_nm(table)
    if low > _GAS_RANGE_NM[0] or high < _GAS_RANGE_NM[1]:
        return f"covers only {low:g} to {high:g} nm, so runs are without gas; {again}"
    return None


def use_found_data(
    say: Callable[[str], None],
    environ: MutableMapping[str, str] | None = None,
    package_file: str | os.PathLike[str] | None = None,
    *,
    brief: bool = False,
) -> threading.Thread | None:
    """Put what :func:`find_data` finds into ``environ`` for a server that is starting.

    ``say`` is given one line of each kind. What has to be opened first is opened beside the
    start (the returned thread): the sun and the gas table are used only once they have been,
    and an asset library that does not load is taken out again. Jobs wait for that
    (:func:`orss.services.settling.wait_for_data`); what takes longer than they wait is not
    used until the server is started again.

    With ``brief`` (``orss studio``, read by a person) there is one line at most, naming what a
    run is without, once everything has been looked at, and none if nothing is. The kinds a
    person switched off or named are not mentioned, nor the asset library that is not there.
    """
    environ = os.environ if environ is None else environ
    environ[_FOUND_MARK] = _change_mark()
    findings = find_data(_theirs(environ), package_file, load=False)
    if findings is None:
        return None
    environ.setdefault(_FOUND, _NOTHING)
    later = [f for f in (findings.sun, findings.gas) if f.path is not None]
    lacking = _Lacking(say)
    each = (lambda _: None) if brief else say
    for name, _, finding in findings.named():
        if finding not in later:
            if finding.path is not None:
                _set(environ, finding)
            elif not finding.given and name != "models" and not findings.instead(name, finding):
                lacking.missing(name)
            each(findings.line(name, finding))
    models = findings.models.path
    if models is None and not later:
        if brief:
            lacking.say_line()
        return None
    unchecked = [name for name, _, finding in findings.named() if finding in later]
    if models is not None:
        unchecked.append("models")

    def give_up() -> None:
        # in the environment since the start, so that pages could show it
        if "models" in unchecked:
            environ.pop(ASSET_VARIABLE, None)
        lacking.said = True  # this is the line
        say(
            f"Data: {', '.join(unchecked)} not checked within {settling.LIMIT_S:.0f} s, so this "
            "server runs without; restart orss serve to try again."
        )

    look = settling.begin(give_up)

    def check() -> None:
        try:
            for name, _, finding in findings.named():
                if finding in later:
                    tried = _tried(finding)
                    if look.use(partial(_take, environ, tried, each, _line(name, tried))):
                        unchecked.remove(name)
                    if tried.path is None:
                        lacking.unusable(name)
            if models is not None:
                loads = library_loads(models)
                look.use(partial(_keep_library, environ, models, loads, each))
                if not loads:
                    lacking.unusable("3D model library")
        finally:
            look.done()
            if brief:
                lacking.say_line()

    thread = threading.Thread(target=check, name="orss-find-data", daemon=True)
    thread.start()
    return thread


class _Lacking:
    """What ``orss studio`` has to say about data, gathered into one line."""

    def __init__(self, say: Callable[[str], None]) -> None:
        self._say = say
        self._missing: list[str] = []
        self._unusable: list[str] = []
        self.said = False

    def missing(self, name: str) -> None:
        # the packs and the release are one thing to the person: the colours of the materials
        if name in ("material pack", "leaf pack", "spectra"):
            name = "material spectra"
        if name not in self._missing:
            self._missing.append(name)

    def unusable(self, name: str) -> None:
        self._unusable.append(name)

    def say_line(self) -> None:
        parts = []
        if self._missing:
            parts.append(
                f"Data not here yet: {', '.join(self._missing)}; the Studio's Get data button "
                "fetches it (`orss data list` shows more)."
            )
        if self._unusable:
            parts.append(f"Not usable: {', '.join(self._unusable)} (`orss doctor` says why).")
        if parts and not self.said:
            self.said = True
            self._say(" ".join(parts))


def _take(
    environ: MutableMapping[str, str], finding: Finding, say: Callable[[str], None], line: str
) -> None:
    if finding.path is not None:
        _set(environ, finding)
    say(line)


def _keep_library(
    environ: MutableMapping[str, str], models: Path, loads: bool, say: Callable[[str], None]
) -> None:
    if not loads:
        environ.pop(ASSET_VARIABLE, None)
        say(f"The asset library {models} does not load, so it is not used.")


def _owned(environ: Mapping[str, str]) -> set[str]:
    return set(filter(None, environ.get(_FOUND, "").split(",")))


def _theirs(environ: Mapping[str, str]) -> dict[str, str]:
    """``environ`` without what ORSS itself put there."""
    owned = _owned(environ)
    return {k: v for k, v in environ.items() if k not in owned}


def _set(environ: MutableMapping[str, str], finding: Finding, mark: bool = True) -> None:
    environ[finding.variable] = str(finding.path)
    if mark:
        environ[_FOUND] = ",".join(sorted(_owned(environ) | {finding.variable}))


def _change_mark() -> str:
    data = data_dir()
    if data is None:
        return ""
    try:
        return (data / CHANGE_MARK).read_text(encoding="ascii")[:64]
    except (OSError, UnicodeDecodeError):
        return ""


_refreshing = threading.Lock()


def refresh_data(
    environ: MutableMapping[str, str] | None = None,
    package_file: str | os.PathLike[str] | None = None,
) -> bool:
    """Look again if data was installed or removed since the last look, and put what is found
    now into ``environ``. Only where ORSS put data there before (a server, ``run``, ``check``,
    ``mcp`` and their job processes); the user's own variables are never touched.

    Returns whether it looked again.
    """
    environ = os.environ if environ is None else environ
    if _FOUND not in environ or _change_mark() == environ.get(_FOUND_MARK, ""):
        return False
    settling.wait_for_data()
    with _refreshing:
        mark = _change_mark()
        if mark == environ.get(_FOUND_MARK, ""):
            return False
        findings = find_data(_theirs(environ), package_file)
        if findings is not None:
            found = [f for *_, f in findings.named() if f.path is not None]
            for finding in found:
                environ[finding.variable] = str(finding.path)
            for variable in _owned(environ) - {f.variable for f in found}:
                environ.pop(variable, None)
            environ[_FOUND] = ",".join(sorted(f.variable for f in found)) or _NOTHING
        environ[_FOUND_MARK] = mark
    return True


def use_data(
    environ: MutableMapping[str, str] | None = None,
    package_file: str | os.PathLike[str] | None = None,
    *,
    mark: bool = False,
) -> tuple[str, ...]:
    """For ``run``, ``check`` and ``mcp``: what :func:`use_spectra` does, and the measured sun
    and the gas table that ``orss serve`` would use. The returned lines name both, or say that
    there is none.

    ``mark`` notes what was put there, for a process that goes on running and calls
    :func:`refresh_data` (the MCP server)."""
    environ = os.environ if environ is None else environ
    if mark:
        environ[_FOUND_MARK] = _change_mark()
    lines = list(use_spectra(environ, package_file, mark=mark))
    findings = find_data(_theirs(environ), package_file, load=False)
    if findings is None:
        return tuple(lines)
    if mark:
        environ.setdefault(_FOUND, _NOTHING)
    for name, finding in (("measured sun", findings.sun), ("gas table", findings.gas)):
        if finding.given:  # the environment says which: name that
            value = environ.get(finding.variable, "")
            none = value in ("", "synthetic")
            shown = f"no {name}" if none else f"{name} {value}"
            lines.append(f"Data: {shown} [{finding.variable}]")
            continue
        tried = _tried(finding)
        if tried.path is not None:
            _set(environ, tried, mark)
        lines.append(_line(name, tried))
    return tuple(lines)


#: the names of :func:`use_data`'s lines, and the one each is said by in a brief line
_BRIEF_NAMES = {
    "material pack": "spectra",
    "leaf pack": "spectra",
    "spectra": "spectra",
    "measured sun": "measured sun",
    "gas table": "gas table",
}


def data_in_brief(lines: Sequence[str]) -> str | None:
    """:func:`use_data`'s lines as one short line without folders: what there is none of,
    else what is used; ``None`` if ``lines`` is empty."""
    used: dict[str, None] = {}
    lacking: dict[str, None] = {}
    for line in lines:
        said = line.removeprefix("Data: ")
        none = said.startswith("no ")
        said = said.removeprefix("no ")
        for name, short in _BRIEF_NAMES.items():
            if said.startswith(name):
                (lacking if none else used)[short] = None
    if lacking:
        get = "`orss data get`; " if any("`orss data get" in line for line in lines) else ""
        return f"Data: {', '.join(f'no {n}' for n in lacking)} ({get}--verbose says more)"
    return f"Data: {', '.join(used)} (--verbose shows where)" if used else None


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
    """The findings as ``orss doctor`` lists them: what a run would use."""
    if findings is None:
        return ()
    listed = []
    for short, name, finding in findings.named():
        instead = findings.instead(short, finding)
        available = finding.path is not None or (
            finding.given and finding.note.startswith("set by")
        )
        if finding.given:
            detail = finding.note
        elif finding.path is not None:
            detail = f"a run uses {finding.path}{_bracket(finding.note)}"
        elif instead is not None:
            detail, available = instead, True
        elif short == "models" and (fetched := _published_fetched()):
            detail, available = f"a run uses the {fetched} published models fetched", True
        else:
            detail = f"none: {_how_to_get(short, finding) or 'not used'}{_bracket(finding.note)}"
        listed.append(ComponentStatus(name, False, available, detail))
    return tuple(listed)


def _published_fetched() -> int:
    from orss.services.models import published_state

    return published_state()[0]


def renderer_component(state: RendererState) -> ComponentStatus:
    """The renderer as ``orss doctor`` lists it, with the reason an import failed."""
    detail = "ready" if state.can_simulate else (state.message or "the import did not finish")
    if state.reason:
        repair = state.command or "install ORSS again from where you got it"
        detail = f"cannot be imported ({state.reason}); reinstall: {repair}"
    return ComponentStatus("Renderer", False, bool(state.can_simulate), detail)


def rust_component() -> ComponentStatus:
    """The compiled core as ``orss doctor`` lists it, with what its absence costs."""
    version, problem = rust_core.state()
    return ComponentStatus(
        "Rust core",
        False,
        version is not None,
        f"orss-core {problem}" if problem else "used where ported",
        version,
    )


def in_checkout(package_file: str | os.PathLike[str] | None = None) -> bool:
    """Whether ORSS runs from a source checkout."""
    return _checkout(Path(package_file or orss.__file__).resolve()) is not None


def doctor_report() -> EnvironmentReport:
    """:func:`~orss.services.environment.collect_report` with what :func:`find_data` finds."""
    report = collect_report()
    renderer = renderer_component(check_renderer())
    listed = (*report.components, renderer, rust_component(), *components(find_data()))
    return replace(report, components=listed)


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


def _installed_data(data: Path, environ: Mapping[str, str]) -> Findings:
    packs = {}
    for variable, file in ((PACK_VARIABLE, "reflectance"), (LEAF_VARIABLE, "leaves")):
        relative = f"packs/{file}.parquet"
        if variable in environ:
            packs[variable] = _switched(variable, environ)
        elif RELEASE_VARIABLE in environ:  # a variable wins over what is saved here
            packs[variable] = Finding(variable, note=f"not looked for: {RELEASE_VARIABLE} is set")
        elif (data / relative).is_file():
            packs[variable] = Finding(variable, data / relative, note=_DATA_NOTE)
        else:
            no_release = _newest_release(data / "openspeclib") is None
            found = _data_pack(variable, data, environ, no_release)
            packs[variable] = found or Finding(variable, note=f"no {data / relative}")
    spectra = _spectra_switch(environ)
    if spectra is None:
        release = _newest_release(data / "openspeclib")
        note = _DATA_NOTE if release else f"no complete release in {data / 'openspeclib'}"
        if release is None and (release := _newest_release(included_dir() / "openspeclib")):
            note = _INCLUDED_NOTE
        spectra = Finding(RELEASE_VARIABLE, release, note=note)
    library = (data / "assets").resolve()
    if ASSET_VARIABLE in environ:
        models = _switched(ASSET_VARIABLE, environ)
    elif not library.is_dir():
        models = Finding(ASSET_VARIABLE, note=f"none in {data / 'assets'}")
    elif not _os.only_this_user_writes(library):
        models = Finding(ASSET_VARIABLE, note=f"other users can write to {library}")
    else:
        models = Finding(ASSET_VARIABLE, library, note="in the data folder")
    return Findings(
        spectra,
        models,
        _sun_file(environ, lambda name: _file_in(data, name), str(data / "solar")),
        _gas_file(environ, lambda name: _file_in(data, name), str(data / "hitran")),
        packs[PACK_VARIABLE],
        packs[LEAF_VARIABLE],
    )


def _file_in(data: Path | None, relative: str) -> Finding | None:
    """``relative`` (a path below ``data/``) in the data folder (the user's own file, then the
    fetched one of this data release), else what came with ORSS."""
    name = relative.removeprefix("data/")
    included = included_dir()
    places = [(data, name, _DATA_NOTE), (data, f"{DATA_VERSION}/{name}", _DATA_NOTE)]
    places += [(included, f"{DATA_VERSION}/{name}", _INCLUDED_NOTE)]
    places += [(included, name, _INCLUDED_NOTE)]
    found = [
        Finding("", base / below, note=note)
        for base, below, note in places
        if base is not None and (base / below).is_file()
    ]
    if not found:
        return None
    if Path(name).name != GAS_FILE or len(found) == 1:
        return found[0]
    for number, finding in enumerate(found):
        if not gas_table_rejected(finding.path):
            if number:
                said = f"{finding.note}; {found[0].path} is passed over, it cannot be used"
                return replace(finding, note=said)
            return finding
    return found[0]  # none serves: the first is reported with what is wrong with it


def gas_table_rejected(path: Path | None) -> bool:
    """Whether the gas table at ``path`` would not be used unasked; judged once a version."""
    if path is None:
        return False
    try:
        found = path.stat()
    except OSError:
        return True
    return _judged(path, found.st_mtime_ns, found.st_size)


@lru_cache(maxsize=4)
def _judged(path: Path, _mtime_ns: int, _size_bytes: int) -> bool:
    return gas_table_problem(path) is not None


def _switched(variable: str, environ: Mapping[str, str]) -> Finding:
    note = "set by" if environ[variable] else "turned off by"
    return Finding(variable, given=True, note=f"{note} {variable}")


def _spectra_switch(environ: Mapping[str, str]) -> Finding | None:
    for variable in (PACK_VARIABLE, RELEASE_VARIABLE):
        if variable in environ:
            note = f"set by {variable}" if environ[variable] else f"turned off by {variable}"
            return Finding(RELEASE_VARIABLE, given=True, note=note)
    return None


def _spectra(root: Path, environ: Mapping[str, str]) -> Finding:
    switched = _spectra_switch(environ)
    if switched is not None:
        return switched
    main = _main_checkout(root)
    for checkout, note in ((root, ""), (main, _MAIN_NOTE)):
        if checkout is None:
            continue
        release = _newest_release(checkout / "data" / "openspeclib")
        if release is not None:
            return Finding(RELEASE_VARIABLE, release, note=note)
    fetched = _fetched_release()
    if fetched is not None:
        return Finding(RELEASE_VARIABLE, fetched, note=_DATA_NOTE)
    included = _newest_release(included_dir() / "openspeclib")
    if included is not None:
        return Finding(RELEASE_VARIABLE, included, note=_INCLUDED_NOTE)
    return Finding(RELEASE_VARIABLE, note="no complete release in data/openspeclib")


def _data_pack(
    variable: str, data: Path | None, environ: Mapping[str, str], included_packs: bool
) -> Finding | None:
    """The spectra (a folder of data files) or the leaf pack that ``orss data get`` fetched,
    else those that came with ORSS. ``included_packs``: also a saved pack that came with it."""
    if variable in environ:
        return None
    names = SPECTRA_FOUND if variable == PACK_VARIABLE else LEAVES_FOUND
    for base, note in ((data, _DATA_NOTE), (included_dir(), _INCLUDED_NOTE)):
        if base is None:
            continue
        folder = base / DATA_VERSION / "packs"
        if any((folder / name).is_file() for name in names):
            path = folder if variable == PACK_VARIABLE else folder / names[0]
            return Finding(variable, path, note=note)
    saved = "reflectance" if variable == PACK_VARIABLE else "leaves"
    path = included_dir() / "packs" / f"{saved}.parquet"
    if included_packs and path.is_file():
        return Finding(variable, path, note=_INCLUDED_NOTE)
    return None


def _fetched_release() -> Path | None:
    data = data_dir()
    return None if data is None else _newest_release(data / "openspeclib")


def use_spectra(
    environ: MutableMapping[str, str] | None = None,
    package_file: str | os.PathLike[str] | None = None,
    *,
    mark: bool = False,
) -> tuple[str, ...]:
    """For a command that is not the server: put into ``environ`` the spectra that ``orss
    serve`` would use (the same :func:`find_data`), and return a line for each."""
    environ = os.environ if environ is None else environ
    findings = find_data(_theirs(environ), package_file, load=False)
    if findings is None:
        return ()
    if mark:
        environ.setdefault(_FOUND, _NOTHING)
    lines = []
    for name, finding in (
        ("material pack", findings.pack),
        ("leaf pack", findings.leaves),
        ("spectra", findings.spectra),
    ):
        if finding is not None and finding.path is not None:
            _set(environ, finding, mark)
            lines.append(_line(name, finding))
    return tuple(lines)


def use_fetched_pack(
    environ: MutableMapping[str, str] | None = None,
    package_file: str | os.PathLike[str] | None = None,
) -> None:
    """For a command that only writes a scene: put into ``environ`` the material pack that
    ``orss data get`` fetched, if a run would take it, so that spectrum ids are looked up in it.
    Nothing is built."""
    environ = os.environ if environ is None else environ
    findings = find_data(_theirs(environ), package_file, load=False)
    if findings is not None and findings.pack is not None and findings.pack.path is not None:
        _set(environ, findings.pack, False)


def data_in_use(
    environ: Mapping[str, str] | None = None,
    package_file: str | os.PathLike[str] | None = None,
) -> dict[str, tuple[str, str]]:
    """``{"spectra" | "sun" | "gas": (path, why that one)}`` of what is used now: what a
    variable names, else what :func:`find_data` finds. A kind with nothing has no entry."""
    environ = _theirs(os.environ if environ is None else environ)
    findings = find_data(environ, package_file, load=False)
    if findings is None:
        return {}
    used = {}
    for kind, variables, finding in (
        ("spectra", (PACK_VARIABLE,), findings.pack),
        ("spectra", (RELEASE_VARIABLE,), findings.spectra),
        ("sun", (SUN_VARIABLE,), findings.sun),
        ("gas", (GAS_VARIABLE,), findings.gas),
    ):
        if kind in used:
            continue
        named = next((v for v in variables if environ.get(v) not in (None, "", "synthetic")), None)
        if named is not None:
            used[kind] = (environ[named], f"set by {named}")
        elif finding is not None and finding.path is not None:
            used[kind] = (str(finding.path), finding.note or "the checkout's data/")
    return used


def data_absence(
    kind: Literal["sun", "gas"],
    environ: Mapping[str, str] | None = None,
    package_file: str | os.PathLike[str] | None = None,
) -> Literal["off", "rejected", "missing"]:
    """Why a run has no measured sun or no gas table: ``off`` (the user's variable says none),
    ``rejected`` (there is one that cannot be used) or ``missing``."""
    theirs = _theirs(os.environ if environ is None else environ)
    variable = SUN_VARIABLE if kind == "sun" else GAS_VARIABLE
    if theirs.pop(variable, None) in ("", "synthetic"):
        return "off"
    findings = find_data(theirs, package_file, load=False)
    if findings is None:
        return "missing"
    found = findings.sun if kind == "sun" else findings.gas
    if found.path is None:
        return "rejected" if "extra is not installed" in found.note else "missing"
    return "missing" if _problem(variable, found.path) is None else "rejected"


def _data_file(root: Path, relative: str) -> Finding | None:
    """``relative`` in the checkout, or in the main checkout of a worktree, else as
    :func:`_file_in`."""
    for checkout, note in ((root, ""), (_main_checkout(root), _MAIN_NOTE)):
        if checkout is not None and (checkout / relative).is_file():
            return Finding("", checkout / relative, note=note)
    return _file_in(data_dir(), relative)


def _given(variable: str, environ: Mapping[str, str]) -> Finding:
    named = environ[variable] not in ("", "synthetic")
    note = "set by" if named else "not looked for:"
    return Finding(variable, given=True, note=f"{note} {variable}")


def _sun(root: Path, environ: Mapping[str, str]) -> Finding:
    return _sun_file(environ, partial(_data_file, root), "data/solar")


def _sun_file(
    environ: Mapping[str, str], look: Callable[[str], Finding | None], folder: str
) -> Finding:
    if SUN_VARIABLE in environ:
        return _given(SUN_VARIABLE, environ)
    found = look(_SUN_FILE)
    if found is None:
        return Finding(SUN_VARIABLE, note=f"none in {folder}")
    if importlib.util.find_spec("h5py") is None:
        return Finding(SUN_VARIABLE, note="the 'solar' extra is not installed")
    return replace(found, variable=SUN_VARIABLE)


def _gas(root: Path, environ: Mapping[str, str]) -> Finding:
    return _gas_file(environ, partial(_data_file, root), "data/hitran")


def _gas_file(
    environ: Mapping[str, str], look: Callable[[str], Finding | None], folder: str
) -> Finding:
    if GAS_VARIABLE in environ:
        return _given(GAS_VARIABLE, environ)
    found = look(_GAS_FILE)
    if found is None:
        return Finding(GAS_VARIABLE, note=f"none in {folder}")
    return replace(found, variable=GAS_VARIABLE)


def _models(root: Path, environ: Mapping[str, str]) -> Finding:
    if ASSET_VARIABLE in environ:
        return _switched(ASSET_VARIABLE, environ)
    repository = (root.parent / ASSET_REPOSITORY).resolve()
    library = (repository / "assets").resolve()
    if not library.is_dir():
        return Finding(ASSET_VARIABLE, note=f"no {ASSET_REPOSITORY} beside the checkout")
    if _project_name(repository) != ASSET_PACKAGE:
        return Finding(ASSET_VARIABLE, note=f"{repository} is not the {ASSET_PACKAGE} repository")
    checked = (repository, library, repository / "pyproject.toml")
    if not all(_os.only_this_user_writes(p) for p in checked):
        return Finding(ASSET_VARIABLE, note=f"other users can write to {repository}")
    return Finding(ASSET_VARIABLE, library, note="beside the checkout")
