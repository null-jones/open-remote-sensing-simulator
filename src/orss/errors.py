"""Exceptions raised by ORSS.

Every exception that ORSS raises on purpose derives from :class:`OrssError`, so
callers can catch the whole family with one ``except`` clause. Later work
packages add specific subclasses here.
"""

__all__ = ["OrssError"]


class OrssError(Exception):
    """Base class for all errors raised by ORSS."""
