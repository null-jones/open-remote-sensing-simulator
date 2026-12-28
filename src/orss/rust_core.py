"""Whether the compiled core (the package ``orss-core``, ADR-0006) is used, and calls into it.

The core is optional. Where it is installed and has exactly the version of ``orss`` and the
same :data:`INTERFACE_VERSION`, the
functions ported to it use it, the tracing loop among them for every scene it can do
(:data:`orss.render.rust_loop.LOOP_CHOICES`); otherwise ORSS runs its Python version and says so
once for a workspace (``orss doctor`` always says it). ``ORSS_NOTICES=off`` keeps no note of
what was said, so that every process says it. The environment variable ``ORSS_CORE`` overrides
this: ``python`` forces Python, ``rust`` refuses to run without the core, and ``auto`` (or
nothing) is the behaviour above.
"""

import hashlib
import importlib
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from types import ModuleType

from orss import __version__
from orss._folders import cache_dir, workspace_dir
from orss.errors import InvalidSurfaceParameterError, RenderError

__all__ = [
    "CHOICE_VARIABLE",
    "choice",
    "core_in_use",
    "module",
    "state",
    "translated_errors",
]

CHOICE_VARIABLE = "ORSS_CORE"
#: Of the functions the core exposes: raised, here and in ``rust/python/src/lib.rs``, with every
#: change of their names, arguments, rows or keys (tests/test_rust_core_interface.py).
INTERFACE_VERSION = 1
_OUTDATED = "is outdated"
_CHOICES = ("auto", "python", "rust")
_LOG = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load() -> tuple[ModuleType | None, str]:
    """``orss_core``, or ``None`` and why it cannot be used."""
    try:
        core = importlib.import_module("orss_core")
    except ModuleNotFoundError as error:
        if error.name == "orss_core":
            return None, "is not installed"
        return None, f"could not be imported ({error})"
    except ImportError as error:
        return None, f"could not be imported ({error})"
    version = getattr(core, "__version__", None)
    if version != __version__:
        return None, f"has version {version} but orss has {__version__}"
    interface = getattr(core, "INTERFACE_VERSION", None)
    if interface != INTERFACE_VERSION:
        built = "none" if interface is None else interface
        return None, f"{_OUTDATED} (interface {built}, orss needs {INTERFACE_VERSION})"
    return core, ""


def _outdated(reason: str) -> bool:
    return reason.startswith(_OUTDATED)


def _remedy() -> str:
    """What brings an outdated core up to date."""
    if _from_source():
        return (
            "`python scripts/rust.py build` builds it again (without Rust installed it skips: "
            "`mise run rust-install` first)"
        )
    return "download the current version of ORSS"


def _advice() -> str:
    """What being without the core costs (docs/development/rust.md, "Whole runs": 1.4 to 2.5
    times) and what adds it."""
    cost = "a run takes about 1.5 times as long"
    if _from_source():
        return f"{cost}. `mise run rust-install`, then `mise run setup`, adds it"
    return cost


def _from_source() -> bool:
    """Whether ORSS runs from a source checkout, where a person can build the core."""
    return (Path(__file__).resolve().parents[2] / "rust" / "Cargo.toml").is_file()


def state() -> tuple[str | None, str]:
    """``(version, "")`` of a core that can be used, else ``(None, why not and what to do)``.
    Says nothing on the log."""
    core, reason = _load()
    if core is not None:
        return str(core.__version__), ""
    return None, f"{reason}: {_remedy() if _outdated(reason) else _advice()}"


def _not_yet_said(reason: str) -> bool:
    """Whether this workspace has not been told ``reason``; notes that it now has."""
    cache = cache_dir()
    if os.environ.get("ORSS_NOTICES") == "off" or cache is None:
        return True
    workspace = os.environ.get("ORSS_WORKSPACE") or str(workspace_dir())
    name = hashlib.sha256(f"{workspace}\n{reason}".encode()).hexdigest()[:16]
    try:
        (cache / "notices").mkdir(parents=True, exist_ok=True)
        (cache / "notices" / name).touch(exist_ok=False)
    except FileExistsError:
        return False
    except OSError:
        return True
    return True


@lru_cache(maxsize=1)
def _say_once(reason: str) -> None:
    if not _not_yet_said(reason):
        return
    if _outdated(reason):
        _LOG.warning(
            "orss: the Rust core (orss-core) %s; using the Python version. %s.",
            reason,
            _remedy()[0].upper() + _remedy()[1:],
        )
    else:
        _LOG.warning(
            "orss: the Rust core (orss-core) %s; using the Python version, so %s.",
            reason,
            _advice(),
        )


def choice() -> str:
    """What ``ORSS_CORE`` asks for: ``auto`` (also when unset), ``python`` or ``rust``.

    Raises:
        RenderError: another value.
    """
    value = os.environ.get(CHOICE_VARIABLE, "") or "auto"
    if value not in _CHOICES:
        raise RenderError(f"{CHOICE_VARIABLE} must be one of {', '.join(_CHOICES)}, not {value!r}")
    return value


def module() -> ModuleType | None:
    """The compiled module if it is to be used now, else ``None``.

    Raises:
        RenderError: ``ORSS_CORE`` has an unknown value, or is ``rust`` and the core cannot be
            used.
    """
    wanted = choice()
    if wanted == "python":
        return None
    core, reason = _load()
    if core is None:
        if wanted == "rust":
            remedy = f": {_remedy()}" if _outdated(reason) else ""
            raise RenderError(
                f"{CHOICE_VARIABLE}=rust, but the Rust core (orss-core) {reason}{remedy}"
            )
        # an installed ORSS has nothing its user can do about a missing core, but about an
        # outdated one
        if _from_source() or _outdated(reason):
            _say_once(reason)
    return core


def core_in_use() -> dict[str, str]:
    """Which core computes now, for a run's provenance: ``name`` is ``rust`` or ``python``."""
    core = module()
    if core is None:
        return {"name": "python", "version": __version__}
    return {"name": "rust", "version": str(core.__version__)}


@contextmanager
def translated_errors(core: ModuleType) -> Iterator[None]:
    """Turns the errors of a call into ``core`` into exceptions of :mod:`orss.errors`.

    Raises:
        InvalidSurfaceParameterError: the core refused an argument.
        RenderError: the core failed (a panic, or no memory for its copy), or an array or a
            number passed to it has a type it does not take. Under ``ORSS_CORE=auto`` the
            message says how to do without the core.
    """
    without = f"; run again with {CHOICE_VARIABLE}=python to do without it"
    try:
        yield
    except core.CoreError as error:
        kind, parameter, detail = error.args
        if kind == "input":
            raise InvalidSurfaceParameterError(parameter, detail) from error
        advice = without if choice() == "auto" else ""
        raise RenderError(f"the Rust core failed: {detail}{advice}") from error
    except (BufferError, OverflowError) as error:
        # an array of another element type, or a negative number where there can be none
        advice = without if choice() == "auto" else ""
        raise RenderError(
            f"the Rust core does not take what it was given: {error}{advice}"
        ) from error
    except MemoryError as error:
        advice = without if choice() == "auto" else ""
        raise RenderError(f"the Rust core failed: {error}{advice}") from error
