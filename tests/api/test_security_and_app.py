"""Who may talk to the server, request limits, the Studio, the OpenAPI file and the CLI."""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from apihelpers import Server
from typer.testing import CliRunner

from orss.api import server as api_server
from orss.api.openapi import render_openapi
from orss.cli.main import app as cli

COMMITTED = Path(__file__).parents[2] / "docs" / "openapi.json"


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({"host": "evil.example"}, 403),
        ({"host": "localhost.evil.example:8000"}, 403),
        ({"host": "localhost:1234"}, 200),
        ({"host": "[::1]:8000"}, 200),
        ({"origin": "http://evil.example"}, 403),
        ({"origin": "null"}, 403),
        ({"origin": "http://localhost:5173"}, 403),
        ({"sec-fetch-site": "cross-site"}, 403),
        ({"sec-fetch-site": "same-site"}, 403),
        ({"sec-fetch-site": "same-origin"}, 200),
    ],
)
def test_host_and_origin(client: httpx.Client, headers: dict[str, str], status: int) -> None:
    response = client.get("/projects", headers=headers)
    assert response.status_code == status, response.text
    assert "access-control-allow-origin" not in response.headers


def test_own_and_listed_origins(start_server: Callable[..., Server]) -> None:
    server = start_server(allowed_origins=("http://localhost:5173/",))
    with server.client() as client:
        for origin in (server.url, "http://localhost:5173"):
            body = {"slug": f"p{len(origin)}", "name": "x"}
            response = client.post("/api/v1/projects", json=body, headers={"origin": origin})
            assert response.status_code == 201, response.text
        preflight = client.options("/api/v1/projects", headers={"origin": "http://evil.example"})
        assert preflight.status_code == 403


def test_form_posts_and_oversized_bodies(start_server: Callable[..., Server]) -> None:
    server = start_server(max_body_bytes=1000)
    with server.client(base_url=server.url + "/api/v1") as client:
        form = client.post("/projects", data={"slug": "a", "name": "b"})
        assert form.status_code == 415
        text = client.post(
            "/projects", content=b'{"slug":"a","name":"b"}', headers={"content-type": "text/plain"}
        )
        assert text.status_code == 415
        headers = {"content-type": "application/json"}
        sized = client.post("/projects", content=b" " * 2000, headers=headers)
        assert sized.status_code == 413

        def chunks() -> Iterator[bytes]:
            for _ in range(20):
                yield b" " * 100

        chunked = client.post("/projects", content=chunks(), headers=headers)
        assert chunked.status_code == 413
        assert client.get("/projects").json()["total"] == 0


def test_internal_errors_say_nothing(
    client: httpx.Client, server: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: Any, **__: Any) -> None:
        raise RuntimeError(f"secret at {server.workspace}")

    monkeypatch.setattr(server.app.state.context.runner, "list_jobs", broken)
    response = client.get("/jobs")
    assert response.status_code == 500
    assert response.json()["code"] == "internal_error"
    assert "secret" not in response.text
    assert "Traceback" not in response.text


def test_studio_not_built(start_server: Callable[..., Server], tmp_path: Path) -> None:
    server = start_server(studio_dir=tmp_path / "missing")
    with server.client() as client:
        response = client.get("/")
        assert response.status_code == 404
        assert "has not been built" in response.text


def test_studio_is_served_and_confined(start_server: Callable[..., Server], tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<p>studio</p>")
    (dist / "assets" / "app.js").write_text("app()")
    (tmp_path / "secret.txt").write_text("secret")
    (dist / "link.txt").symlink_to(tmp_path / "secret.txt")
    server = start_server(studio_dir=dist)
    with server.client() as client:
        assert client.get("/").text == "<p>studio</p>"
        assert client.get("/assets/app.js").text == "app()"
        assert client.get("/projects/survey").text == "<p>studio</p>"
        for url in ("/%2e%2e/secret.txt", "/assets/%2e%2e/%2e%2e/secret.txt", "/link.txt", "/%00"):
            assert "secret" not in client.get(url).text, url
        assert client.get("/api/v1/nope").json()["code"] == "not_found"


def test_openapi_is_current_and_usable(client: httpx.Client) -> None:
    text = render_openapi()
    assert COMMITTED.read_text() == text, (
        "run: mise exec -- uv run orss openapi --out docs/openapi.json"
    )
    document = client.get(str(client.base_url).replace("/api/v1/", "/api/openapi.json")).json()
    operations = [
        operation["operationId"]
        for path in document["paths"].values()
        for operation in path.values()
    ]
    assert len(operations) == len(set(operations))
    assert all(name.isalnum() for name in operations)
    assert "HTTPValidationError" not in text


def test_cli_serve_and_openapi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    served: list[Any] = []

    def fake_serve(app: Any, **kwargs: Any) -> None:
        served.append(app)
        calls.append(kwargs)

    monkeypatch.setattr(api_server, "serve", fake_serve)
    # no server is started, so another program's hold on the default port is nothing to this test
    monkeypatch.setattr("orss.services.studio.port_in_use", lambda host, port: False)
    runner = CliRunner()
    workspace = str(tmp_path / "ws")
    # port 0, so that nothing that runs on this computer can be in the way
    free = ["serve", "--workspace", workspace, "--port", "0"]
    assert runner.invoke(cli, free).exit_code == 0
    assert (calls[-1]["host"], calls[-1]["port"]) == ("127.0.0.1", 0)
    exposed = runner.invoke(cli, [*free, "--host", "0.0.0.0"])  # noqa: S104
    token = served[-1].state.context.token
    assert token
    assert f"?token={token}" in exposed.output
    assert served[0].state.context.token is None
    (tmp_path / "file").write_text("")
    bad = runner.invoke(cli, ["serve", "--workspace", str(tmp_path / "file")])
    assert bad.exit_code == 2, bad.output
    out = tmp_path / "openapi.json"
    assert runner.invoke(cli, ["openapi", "--out", str(out)]).exit_code == 0
    assert out.read_text() == runner.invoke(cli, ["openapi"]).output


def test_shutdown_ends_event_streams(server: Server, client: httpx.Client, project: str) -> None:
    job = client.post(
        "/projects/survey/jobs",
        json={"operation": "test.sleep_count", "parameters": {"steps": 100}},
    ).json()["job_id"]
    stopping = api_server.Server(server.app, host="127.0.0.1", port=0)
    with client.stream("GET", f"/jobs/{job}/events") as response:
        lines = response.iter_lines()
        next(lines)
        stopping.handle_exit(2, None)
        list(lines)  # the stream ends although the job is still running
    assert stopping.should_exit
    assert client.get(f"/jobs/{job}").json()["state"] == "running"
    server.app.state.context.closing = False
    client.post(f"/jobs/{job}/cancel")
    server.app.state.context.runner.wait(job, 30)


def test_serve_runs_until_told_to_exit(server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[str] = []
    monkeypatch.setattr(api_server.Server, "run", lambda self: ran.append(self.config.host))
    api_server.serve(server.app, host="127.0.0.1", port=0)
    assert ran == ["127.0.0.1"]
