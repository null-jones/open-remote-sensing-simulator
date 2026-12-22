"""The access token of a server that is not on the loopback interface."""

import logging
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest
from apihelpers import Server

from orss.api import ServerSettings, create_app
from orss.api import server as api_server
from orss.api.app import default_studio_dir

TOKEN = "t0ken-value-that-is-long-enough"  # noqa: S105


@pytest.fixture
def guarded(start_server: Callable[..., Server]) -> Iterator[httpx.Client]:
    server = start_server(token=TOKEN)
    with server.client() as client:
        yield client


def test_every_request_needs_the_token(guarded: httpx.Client) -> None:
    for url in ("/", "/api/v1/info", "/api/openapi.json", "/?token=wrong"):
        response = guarded.get(url)
        assert (response.status_code, response.json()["code"]) == (401, "unauthorized"), url
        assert TOKEN not in response.text
    bearer = {"Authorization": f"Bearer {TOKEN}"}
    assert guarded.get("/api/v1/info", headers=bearer).status_code == 200
    assert guarded.get("/api/v1/info", headers={"Authorization": "Bearer no"}).status_code == 401
    accented = {"Authorization": "Bearer \u00e9".encode("latin-1")}
    assert guarded.get("/api/v1/info", headers=accented).status_code == 401
    body = {"slug": "a", "name": "A"}
    assert guarded.post(f"/api/v1/projects?token={TOKEN}", json=body).status_code == 401


def test_the_token_address_sets_a_cookie(guarded: httpx.Client) -> None:
    base = str(guarded.base_url).rstrip("/")
    response = guarded.get(f"{base}//evil.example/x?keep=1&token={TOKEN}")
    assert response.status_code == 303
    assert response.headers["location"] == "/evil.example/x?keep=1"
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie
    assert "samesite=strict" in cookie
    # The client now holds the cookie.
    assert guarded.get("/api/v1/info").status_code == 200


def test_the_token_is_never_logged(
    tmp_path: Path, capfd: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    app = create_app(ServerSettings(workspace=tmp_path / "ws", token=TOKEN))
    server = api_server.Server(app, host="127.0.0.1", port=0)
    assert server.config.access_log is False
    thread = threading.Thread(target=server.run, daemon=True)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access", "orss.api"):
        logging.getLogger(name).addHandler(caplog.handler)
        logging.getLogger(name).setLevel(1)
    with caplog.at_level(logging.DEBUG):
        thread.start()
        while not server.started:
            time.sleep(0.01)
        url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
        httpx.get(f"{url}/?token={TOKEN}")
        httpx.get(f"{url}/api/v1/info?token={TOKEN}", headers={"host": "evil.example"})
        server.should_exit = True
        thread.join(20)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access", "orss.api"):
        logging.getLogger(name).removeHandler(caplog.handler)
    out = capfd.readouterr()
    # The client libraries log what they send; everything else is the server's.
    ours = [r.getMessage() for r in caplog.records if not r.name.startswith("http")]
    assert ours, "the server logged something"
    assert TOKEN not in out.out + out.err + "".join(ours)


def test_no_token_no_network(tmp_path: Path) -> None:
    app = create_app(ServerSettings(workspace=tmp_path / "ws"))
    with pytest.raises(ValueError, match="without an access token"):
        api_server.serve(app, host="0.0.0.0", port=0)  # noqa: S104


def test_html_pages_load_nothing_from_elsewhere(
    start_server: Callable[..., Server], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<p>studio</p>")
    with start_server(studio_dir=dist).client() as client:
        page = client.get("/anywhere")
        assert "default-src 'self'" in page.headers["content-security-policy"]
        assert page.headers["cache-control"] == "no-cache"
        assert client.get("/api/docs").status_code == 404
    monkeypatch.setattr("orss.api.app.default_studio_dir", lambda: None)
    with start_server().client() as client:
        assert "does not include the Web Studio" in client.get("/").text
    monkeypatch.undo()
    assert default_studio_dir() is not None
    monkeypatch.setattr("orss.__file__", str(tmp_path / "site" / "orss" / "__init__.py"))
    assert default_studio_dir() is None
