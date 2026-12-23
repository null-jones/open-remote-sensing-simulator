"""WP-2.0h: the API and `orss doctor` say whether a simulation can start."""

import json
import threading
import tomllib
from collections.abc import Sequence
from pathlib import Path

import pytest

from orss.services import renderer_state as renderer
from orss.services.environment import CommandResult, Probes
from orss.services.find_data import renderer_component
from orss.services.renderer_state import INSTALL, check_renderer, renderer_state

_PATH = "/Users/someone/env/lib/libfoo.dylib"


@pytest.fixture(autouse=True)
def _fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(renderer, "_known", {})
    monkeypatch.setattr(renderer, "_trying", None)


class _Machine:
    """Probes for a machine with the given renderer modules; ``error`` fails their import."""

    def __init__(self, *modules: str, error: str | None = None, code: int | None = 1) -> None:
        self.modules = set(modules)
        self.error = error
        self.code = code
        self.release = threading.Event()
        self.release.set()
        self.commands: list[Sequence[str]] = []

    def run(self, command: Sequence[str], timeout_s: float) -> CommandResult:
        assert self.release.wait(60)
        self.commands.append(command)
        if self.error is None:
            return CommandResult(0, "", "")
        return CommandResult(self.code, "", f"Traceback\nImportError: {self.error}\n")

    @property
    def probes(self) -> Probes:
        return Probes(find_module=self.modules.__contains__, run=self.run)


def _finished(machine: _Machine) -> renderer.RendererState:
    renderer_state(machine.probes)
    thread = renderer._trying
    if thread is not None:
        thread.join(60)
    return renderer_state(machine.probes)


@pytest.mark.parametrize(
    ("modules", "imported"),
    [(("embreex", "mitsuba"), "embreex"), (("mitsuba",), "mitsuba"), (("embreex",), "embreex")],
)
def test_installed(modules: tuple[str, ...], imported: str) -> None:
    machine = _Machine(*modules)
    machine.release.clear()
    assert renderer_state(machine.probes).can_simulate is None  # asked without waiting
    machine.release.set()
    state = _finished(machine)
    assert (state.can_simulate, state.code, state.message) == (True, None, None)
    assert len(machine.commands) == 1  # tried once
    assert imported in machine.commands[0][-1]
    assert renderer_component(state).available


def test_missing_and_then_installed() -> None:
    machine = _Machine()
    state = renderer_state(machine.probes)
    assert (state.can_simulate, state.code, state.command) == (False, "renderer_missing", INSTALL)
    assert INSTALL in str(state.message)
    assert not machine.commands
    assert check_renderer(machine.probes) == state
    assert INSTALL in renderer_component(state).detail
    machine.modules.add("embreex")  # no restart needed
    assert _finished(machine).can_simulate


def test_broken_names_no_path_to_clients() -> None:
    machine = _Machine("embreex", error=f"cannot load {_PATH}")
    state = _finished(machine)
    assert (state.can_simulate, state.code) == (False, "renderer_broken")
    assert str(state.command).endswith("--reinstall-package embreex")
    assert _PATH not in json.dumps([state.message, state.command])
    assert check_renderer(machine.probes) == state
    assert _PATH in renderer_component(state).detail  # doctor is run on the machine itself


def test_a_trial_that_does_not_finish_is_not_called_broken() -> None:
    machine = _Machine("mitsuba", error="timed out", code=None)
    assert _finished(machine).can_simulate is None
    assert check_renderer(machine.probes).can_simulate is None
    assert not renderer_component(check_renderer(machine.probes)).available


@pytest.mark.parametrize("module", ["embreex", "mitsuba"])
def test_the_real_trial(module: str) -> None:
    """In a child interpreter; what is not installed here fails, as a broken one would."""
    state = renderer._tried(Probes(), module)
    assert state is not None
    assert state.can_simulate is Probes().find_module(module)


def test_the_commands_fit_how_orss_was_installed() -> None:
    assert renderer._install_command(True) == "mise run setup"
    assert "--extra render" in renderer._reinstall_command(True, "mitsuba")
    assert "--extra" not in renderer._reinstall_command(True, "embreex")
    assert renderer._reinstall_command(False, "mitsuba") == (
        "pip install --force-reinstall 'mitsuba==3.9.1'"
    )
    assert renderer._reinstall_command(False, "orss") is None
    assert renderer._reinstall_command(False, "orss_core") is None


def test_the_versions_named_are_those_of_pyproject() -> None:
    project = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text("utf-8"))
    named = renderer._REQUIREMENTS
    assert [named["mitsuba"]] == project["project"]["optional-dependencies"]["render"]
    declared = {entry.split(";")[0] for entry in project["project"]["dependencies"]}
    assert named["embreex"] in declared


@pytest.mark.parametrize(
    ("system", "machine", "module"),
    [
        ("linux", "x86_64", "embreex"),
        ("win32", "AMD64", "embreex"),
        ("darwin", "arm64", "embreex"),
        ("linux", "aarch64", "mitsuba"),
        ("win32", "ARM64", "mitsuba"),
    ],
)
def test_the_renderer_named_has_a_wheel_there(
    monkeypatch: pytest.MonkeyPatch, system: str, machine: str, module: str
) -> None:
    monkeypatch.setattr(renderer.sys, "platform", system)
    monkeypatch.setattr(renderer.platform, "machine", lambda: machine)
    assert renderer._install_command(False) == f"pip install '{renderer._REQUIREMENTS[module]}'"


def test_a_broken_orss_module_is_not_reinstalled_from_an_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(renderer, "_CHECKOUT", False)
    monkeypatch.setattr(renderer, "_IMPORTS", {"orss_core": "import orss_core"})
    state = renderer._tried(_Machine("orss_core", error="boom").probes, "orss_core")
    assert state is not None
    assert state.command is None
    assert "install ORSS again from where you got it" in str(state.message)
    assert "pip" not in str(state.message)
