"""Fixtures of the API tests. ``apihelpers`` is put on ``sys.path`` here (as tests/materials
does), so test modules can import it under ``--import-mode=importlib``."""

import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

_HERE = str(Path(__file__).parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from apihelpers import Server  # noqa: E402

from orss.api import ServerSettings  # noqa: E402


@pytest.fixture
def start_server(tmp_path: Path) -> Iterator[Callable[..., Server]]:
    servers: list[Server] = []

    def start(**settings: Any) -> Server:
        settings.setdefault("workspace", tmp_path / "workspace")
        server = Server(ServerSettings(**settings))
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.stop()


@pytest.fixture
def server(start_server: Callable[..., Server]) -> Server:
    return start_server(test_operations=True)


@pytest.fixture
def client(server: Server) -> Iterator[httpx.Client]:
    with server.client(base_url=server.url + "/api/v1") as c:
        yield c


@pytest.fixture
def project(client: httpx.Client) -> str:
    response = client.post("/projects", json={"slug": "survey", "name": "Survey"})
    assert response.status_code == 201, response.text
    return "survey"
