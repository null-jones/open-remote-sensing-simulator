"""The OpenAPI document, exported for the Studio's client generator."""

import json
import tempfile
from pathlib import Path

from orss.api.app import ServerSettings, create_app

__all__ = ["render_openapi"]


def render_openapi() -> str:
    """The API's OpenAPI document as text; independent of any workspace."""
    with tempfile.TemporaryDirectory() as directory:
        app = create_app(ServerSettings(workspace=Path(directory)))
        return json.dumps(app.openapi(), indent=2, sort_keys=True) + "\n"
