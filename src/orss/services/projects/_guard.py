"""The boundary every public project function passes through.

Public functions raise only :mod:`orss.errors` classes for anything a caller or the file system
can cause. This wrapper converts exactly one thing: an ``OSError`` (permission denied, disk
full, a directory where a file should be) becomes :class:`ProjectIOError`, without the server
path.

Everything else propagates unchanged. A ``TypeError``, ``ValueError``, ``RecursionError`` or
pydantic ``ValidationError`` coming out of the library's own code is a programming error, not a
client error, and an adapter maps it to an internal error; converting it here would present a
bug as bad input. Hostile input that could trigger recursion or validation (a deeply nested
document, a value that does not fit a result model) is refused where it is parsed, by explicit
checks that raise a specific :mod:`orss.errors` class.
"""

import functools
from collections.abc import Callable
from pathlib import Path

from orss.errors import ProjectIOError
from orss.services._common import DEFAULT_PAGE, MAX_PAGE, check_page_limit, escape_text

__all__ = ["DEFAULT_PAGE", "MAX_PAGE", "check_page_limit", "io_error", "public"]


def io_error(function_name: str, exc: OSError) -> ProjectIOError:
    """The :class:`ProjectIOError` for ``exc``: names the operation and the file's base name,
    never its directory."""
    where = f" ({Path(str(exc.filename)).name!r})" if exc.filename else ""
    return ProjectIOError(
        f"{function_name}: the file system refused or failed an operation{where}: "
        f"{escape_text(exc.strerror or exc, 200)}"
    )


def public[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """Decorate a public function so that a file-system failure raises
    :class:`~orss.errors.ProjectIOError` (see the module docstring for what is *not* caught)."""

    @functools.wraps(function)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return function(*args, **kwargs)
        except OSError as exc:
            raise io_error(function.__name__, exc) from exc

    return wrapper
