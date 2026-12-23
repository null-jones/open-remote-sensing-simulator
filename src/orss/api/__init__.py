"""The HTTP API: a FastAPI adapter over :mod:`orss.services` for one workspace.

Nothing here holds behaviour; see ``docs/guides/http-api.md``.
"""

from orss.api.app import API_PREFIX, ServerSettings, create_app

__all__ = ["API_PREFIX", "ServerSettings", "create_app"]
