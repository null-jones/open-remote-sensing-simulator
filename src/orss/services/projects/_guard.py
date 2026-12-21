"""The boundary every public project function passes through.

Public functions raise only :mod:`orss.errors` classes. Most failures are raised as such where
they are found; this wrapper is the backstop for what a file system or an odd argument can still
throw: an ``OSError`` becomes :class:`ProjectIOError`, runaway recursion (a hostile, deeply nested
file) becomes :class:`InvalidProjectError`, and a pydantic ``ValidationError`` (a value that
cannot be put in a result model) becomes :class:`InvalidProjectError` naming the field.
"""

import functools
from collections.abc import Callable

from pydantic import ValidationError

from orss.errors import InvalidProjectError, OrssError, ProjectIOError

__all__ = ["DEFAULT_PAGE", "MAX_PAGE", "check_limit", "public"]

DEFAULT_PAGE = 50
"""Items returned per page when ``limit`` is not given."""
MAX_PAGE = 1000
"""Largest ``limit`` accepted."""


def check_limit(value: object, default: int = DEFAULT_PAGE) -> int:
    """``value`` as a page size (``default`` when ``None``), or :class:`InvalidProjectError`."""
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_PAGE:
        raise InvalidProjectError(f"limit must be an integer from 1 to {MAX_PAGE}; got {value!r}")
    return value


def public[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """Decorate a public function so that it raises only :class:`~orss.errors.OrssError`."""

    @functools.wraps(function)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return function(*args, **kwargs)
        except OrssError:
            raise
        except RecursionError:
            raise InvalidProjectError(
                f"{function.__name__}: the data is nested too deeply to process"
            ) from None
        except OSError as exc:
            where = f" ({exc.filename!r})" if exc.filename else ""
            raise ProjectIOError(
                f"{function.__name__}: the file system refused or failed an operation{where}: "
                f"{exc.strerror or exc}"
            ) from exc
        except ValidationError as exc:
            lines = [
                f"  - {'/'.join(str(p) for p in err['loc']) or '(value)'}: {err['msg']}"
                for err in exc.errors()[:10]
            ]
            raise InvalidProjectError(
                f"{function.__name__}: a value is not valid:\n" + "\n".join(lines)
            ) from None

    return wrapper
