"""Whether the compiled core (the package ``orss-core``, ADR-0006) is used, and calls into it.

The core is optional. Where it is installed and has exactly the version of ``orss``, the
functions ported to it use it (the tracing loop only under ``ORSS_CORE=rust`` for now, see
:data:`orss.render.rust_loop.LOOP_CHOICES`); otherwise ORSS runs its Python version and says so
once. The environment variable ``ORSS_CORE`` overrides this: ``python`` forces Python, ``rust``
refuses to run without the core, and ``auto`` (or nothing) is the behaviour above.
"""

import importlib
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from types import ModuleType

from orss import __version__
from orss.errors import InvalidSurfaceParameterError, RenderError

__all__ = ["CHOICE_VARIABLE", "choice", "core_in_use", "module", "translated_errors"]

CHOICE_VARIABLE = "ORSS_CORE"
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
    return core, ""


@lru_cache(maxsize=1)
def _say_once(reason: str) -> None:
    _LOG.warning(
        "orss: the Rust core (orss-core) %s; using the Python version, which is slower "
        "(docs/development/rust.md).",
        reason,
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
            raise RenderError(f"{CHOICE_VARIABLE}=rust, but the Rust core (orss-core) {reason}")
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
            number passed to it has a type it does not take.
    """
    try:
        yield
    except core.CoreError as error:
        kind, parameter, detail = error.args
        if kind == "input":
            raise InvalidSurfaceParameterError(parameter, detail) from error
        raise RenderError(f"the Rust core failed: {detail}") from error
    except (BufferError, OverflowError) as error:
        # an array of another element type, or a negative number where there can be none
        raise RenderError(f"the Rust core does not take what it was given: {error}") from error
    except MemoryError as error:
        raise RenderError(f"the Rust core failed: {error}") from error
