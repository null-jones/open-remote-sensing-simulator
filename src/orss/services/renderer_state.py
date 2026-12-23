"""Whether this installation can simulate: is there a renderer that imports?

The renderer is Embree (``embreex``) if it is installed, else Mitsuba, as
``backend="auto"`` chooses (:mod:`orss.render.intersect`). Neither is imported into this
process: whether one is installed is asked with ``find_spec``, and whether it imports is
tried in a child interpreter, once. What clients read names no local path.
"""

from __future__ import annotations

import platform
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import orss
from orss.services.environment import Probes

__all__ = ["INSTALL", "RendererState", "check_renderer", "renderer_state", "start_renderer_check"]

#: ORSS depends on Embree where it has wheels, so it is missing only if it was removed, or on
#: other processors.
_CHECKOUT = Path(orss.__file__).resolve().parents[1].name == "src"


#: The third-party renderers, with the version ranges of pyproject.toml (``embreex`` among the
#: dependencies, ``mitsuba`` in the ``render`` extra).
#: No command installs ORSS itself from a package index: it is not published there, so anyone
#: could register its name.
_REQUIREMENTS = {"embreex": "embreex>=4.4.0.post1", "mitsuba": "mitsuba==3.9.1"}
_ORSS_AGAIN = "install ORSS again from where you got it"


def _has_embree_wheel() -> bool:
    """The processors pyproject.toml's marker on ``embreex`` names."""
    machine = platform.machine()
    return machine in ("x86_64", "AMD64") or (sys.platform == "darwin" and machine == "arm64")


def _install_command(checkout: bool) -> str:
    if checkout:
        return "mise run setup"
    return f"pip install '{_REQUIREMENTS['embreex' if _has_embree_wheel() else 'mitsuba']}'"


def _reinstall_command(checkout: bool, module: str) -> str | None:
    """None when no command is safe: a broken ``orss`` or ``orss_core`` outside a checkout."""
    if not checkout:
        requirement = _REQUIREMENTS.get(module)
        return None if requirement is None else f"pip install --force-reinstall '{requirement}'"
    extra = " --extra render" if module == "mitsuba" else ""
    return f"mise exec -- uv sync --locked --inexact{extra} --reinstall-package {module}"


INSTALL = _install_command(_CHECKOUT)
_TIMEOUT_S = 120.0
_IMPORTS = {
    "embreex": "import embreex.rtcore_scene, embreex.mesh_construction",
    "mitsuba": (
        "import drjit, mitsuba; from orss.render.intersect import mitsuba_variant; "
        "mitsuba.set_variant(mitsuba_variant())"
    ),
}


@dataclass(frozen=True)
class RendererState:
    """Whether a simulation can start. ``reason`` may name local paths: never send it."""

    can_simulate: bool | None
    """None while the renderer is being tried."""
    code: str | None = None
    message: str | None = None
    command: str | None = None
    reason: str = ""


_CHECKING = RendererState(None)
_MISSING = RendererState(
    False,
    "renderer_missing",
    f"No renderer is installed, so no simulation can run. Install it with: {INSTALL}",
    INSTALL,
)


def _installed(probes: Probes) -> str | None:
    """The module ``backend="auto"`` would use."""
    return next((name for name in _IMPORTS if probes.find_module(name)), None)


def _tried(probes: Probes, module: str) -> RendererState | None:
    """The state after trying to import ``module``; None if the trial did not finish."""
    result = probes.run([sys.executable, "-P", "-c", _IMPORTS[module]], _TIMEOUT_S)
    if result.returncode == 0:
        return RendererState(True)
    if result.returncode is None:
        return None
    lines = result.stderr.strip().splitlines()
    command = _reinstall_command(_CHECKOUT, module)
    repair = f"Reinstall it with: {command}" if command else f"Please {_ORSS_AGAIN}"
    return RendererState(
        False,
        "renderer_broken",
        "The renderer is installed but cannot be imported (`orss doctor` says why). "
        f"{repair}, then restart orss serve.",
        command,
        reason=lines[-1] if lines else f"exit code {result.returncode}",
    )


def check_renderer(probes: Probes | None = None) -> RendererState:
    """Look now, and wait for the answer (for ``orss doctor``)."""
    probes = probes or Probes()
    module = _installed(probes)
    if module is None:
        return _MISSING
    return _tried(probes, module) or _CHECKING


_lock = threading.Lock()
_known: dict[str, RendererState] = {}
_trying: threading.Thread | None = None


def start_renderer_check(probes: Probes | None = None) -> None:
    """Try the installed renderer in the background, if that has not been done. Returns at
    once."""
    global _trying
    probes = probes or Probes()
    module = _installed(probes)

    def work() -> None:
        state = _tried(probes, module or "")
        if state is not None:
            with _lock:
                _known[module or ""] = state

    with _lock:
        if module is None or module in _known or (_trying is not None and _trying.is_alive()):
            return
        _trying = threading.Thread(target=work, name="orss-renderer-check", daemon=True)
        _trying.start()


def renderer_state(probes: Probes | None = None) -> RendererState:
    """The answer as far as it is known, without waiting. A renderer installed while the
    server runs is noticed; a broken one needs a restart."""
    probes = probes or Probes()
    module = _installed(probes)
    if module is None:
        return _MISSING
    start_renderer_check(probes)
    with _lock:
        return _known.get(module, _CHECKING)
