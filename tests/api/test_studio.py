"""``orss studio``: what a page of its server may do, and the command from start to quit."""

import os
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from apihelpers import Server

from orss.services.jobs import JobRunner
from orss.services.projects import Workspace
from orss.services.studio import Record, StudioSession, listening_socket, opening_url

TOKEN = "t0ken-value-that-is-long-enough"  # noqa: S105
ORSS = Path(sys.executable).with_name("orss")


def studio_server(start_server: Callable[..., Server], **settings: Any) -> tuple[Server, list[int]]:
    session = StudioSession(Record(8000, TOKEN))
    quits: list[int] = []
    session.on_quit = lambda: quits.append(1)
    return start_server(studio=session, **settings), quits


def bearer(server: Server) -> httpx.Client:
    return server.client(headers={"Authorization": f"Bearer {TOKEN}"})


def test_quitting_needs_the_token_and_a_page_of_this_server(
    start_server: Callable[..., Server],
) -> None:
    server, quits = studio_server(start_server)
    url = "/api/v1/studio/quit"
    with server.client() as client:
        assert client.post(url, json={}).status_code == 401
    with bearer(server) as client:
        foreign = client.post(url, json={}, headers={"Origin": "http://evil.example"})
        assert foreign.status_code == 403
        other_port = client.post(url, json={}, headers={"Origin": "http://127.0.0.1:1"})
        assert other_port.status_code == 403
        for site in ("cross-site", "same-site"):
            assert client.post(url, json={}, headers={"Sec-Fetch-Site": site}).status_code == 403
        form = client.post(url, content="x", headers={"Content-Type": "text/plain"})
        assert form.status_code == 415
        assert client.post(url).status_code == 422
        assert client.get(url).status_code == 404  # no quit by a GET
        assert not quits
        reply = client.post(url, json={}, headers={"Origin": server.url})
    assert reply.json() == {"quit": True, "running_jobs": 0}
    assert quits == [1]


def test_orss_serve_cannot_be_quit(start_server: Callable[..., Server]) -> None:
    server = start_server()
    with server.client() as client:
        assert client.get("/api/v1/info").json()["can_quit"] is False
        assert client.post("/api/v1/studio/quit", json={}).status_code == 404
        assert client.get("/api/v1/studio/hello?nonce=" + "0" * 32).status_code == 404


def test_hello_is_the_only_thing_served_without_the_token(
    start_server: Callable[..., Server],
) -> None:
    server, _ = studio_server(start_server)
    with server.client() as client:
        reply = client.get("/api/v1/studio/hello?nonce=" + "a" * 32)
        assert reply.json() == {"proof": StudioSession(Record(8000, TOKEN)).proof("a" * 32)}
        assert client.get("/api/v1/studio/hello?nonce=ticket").status_code == 422
        assert client.get("/api/v1/info").status_code == 401
        foreign = client.get(
            "/api/v1/studio/hello?nonce=" + "a" * 32, headers={"Origin": "http://evil.example"}
        )
        assert foreign.status_code == 403


def test_a_ticket_signs_a_browser_in_once(start_server: Callable[..., Server]) -> None:
    server, _ = studio_server(start_server)
    path = "/?" + opening_url(Record(8000, TOKEN)).partition("?")[2]
    with server.client() as client:
        first = client.get(path)
        assert first.status_code == 303
        assert f"orss_token_8000={TOKEN}" in first.headers["set-cookie"]
        assert "samesite=strict" in first.headers["set-cookie"].lower()
        assert client.get("/api/v1/info").json()["can_quit"] is True
    with server.client() as other:
        assert other.get(path).status_code == 401


# The command, as separate programs.


class Home:
    """A home directory of its own, and a browser that only writes down what it was given."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.workspace = path / "ORSS"
        self.opened = path / "opened"
        self.started: list[subprocess.Popen[str]] = []
        self.clients: list[httpx.Client] = []
        kept = {k: v for k, v in os.environ.items() if not k.startswith(("XDG_", "ORSS_"))}
        script = 'printf "%s\\n" "$0" >> ' + shlex.quote(str(self.opened))
        self.env = kept | {
            "HOME": str(path),
            "BROWSER": f"sh -c {shlex.quote(script)} %s",
            "ORSS_TABLE_CACHE": "off",
            "ORSS_PACK_CACHE": str(path / "packs"),
            "ORSS_MATERIAL_PACK": "",
            "ORSS_OPENSPECLIB_DIR": "",
            "ORSS_LEAF_PACK": "",
            "ORSS_ASSET_LIBRARY": "",
            "ORSS_SOLAR_SPECTRUM": "synthetic",
            "ORSS_GAS_TABLE": "",
        }

    def command(self, *options: str) -> list[str]:
        return [str(ORSS), "studio", "--test-operations", *options]

    def start(self, *options: str) -> subprocess.Popen[str]:
        """Start it and wait until it opens or prints an address."""
        process = subprocess.Popen(
            self.command(*options),
            env=self.env,
            stderr=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            text=True,
        )
        self.started.append(process)
        assert process.stderr is not None
        lines = []
        for line in process.stderr:
            lines.append(line)
            if "?token=" in line or "open in your browser" in line:
                process.said = "".join(lines)  # type: ignore[attr-defined]
                return process
        pytest.fail("orss studio did not start:\n" + "".join(lines))

    def again(self, *options: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            self.command(*options), env=self.env, capture_output=True, text=True, timeout=60
        )

    def urls(self, count: int) -> list[str]:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            found = self.opened.read_text().split() if self.opened.is_file() else []
            if len(found) >= count:
                return found
            time.sleep(0.05)
        pytest.fail(f"the browser was not opened {count} times")

    def signed_in(self, url: str) -> httpx.Client:
        client = httpx.Client(base_url=url.partition("/?")[0], trust_env=False, timeout=60)
        self.clients.append(client)
        assert client.get(url).status_code == 303
        return client


@pytest.fixture
def home(tmp_path: Path) -> Iterator[Home]:
    home = Home(tmp_path)
    yield home
    for client in home.clients:
        client.close()
    for process in home.started:
        if process.poll() is None:
            process.kill()
        process.wait(30)
        if process.stderr is not None:
            process.stderr.close()


def quit_studio(client: httpx.Client, jobs: str | None = None) -> dict[str, Any]:
    reply = client.post("/api/v1/studio/quit", json={} if jobs is None else {"jobs": jobs})
    assert reply.status_code == 200, reply.text
    body: dict[str, Any] = reply.json()
    return body


@pytest.mark.skipif(os.name != "posix", reason="the test browser is a shell script")
def test_a_second_start_opens_the_running_one(home: Home) -> None:
    first = home.start("--port", "0")
    client = home.signed_in(home.urls(1)[0])
    port = client.base_url.port
    second = home.again("--port", "0")
    assert second.returncode == 0, second.stderr
    assert f"http://127.0.0.1:{port}/" in second.stderr
    other = home.signed_in(home.urls(2)[1])
    assert other.base_url.port == port
    assert quit_studio(other)["quit"] is True
    assert first.wait(30) == 0
    # Nothing is left that a later start would trust, and the log never held the token.
    state = [p for p in home.path.rglob("studio/*") if p.suffix == ".json"]
    assert state == []
    log = next(home.path.rglob("studio.log")).read_text()
    assert "token" not in log
    # And the next start serves again.
    third = home.start("--port", "0")
    assert quit_studio(home.signed_in(home.urls(3)[2]))["quit"] is True
    assert third.wait(30) == 0


def test_without_a_browser_it_prints_the_address_and_a_taken_port_gives_another(
    home: Home,
) -> None:
    with listening_socket(0) as taken:
        port = taken.getsockname()[1]
        process = home.start("--no-browser", "--port", str(port))
        url = process.said.split()[-1]  # type: ignore[attr-defined]
        client = home.signed_in(url)
        assert client.base_url.port not in (None, port)
        second = home.again("--no-browser")
    assert f"http://127.0.0.1:{client.base_url.port}/?token=" in second.stderr
    assert not home.opened.exists()
    assert quit_studio(client)["quit"] is True
    assert process.wait(30) == 0


def test_a_start_that_fails_gives_the_reason_and_the_log(home: Home) -> None:
    home.workspace.write_text("a file, not a directory")
    done = home.again("--no-browser", "--port", "0")
    assert done.returncode == 1
    assert "ORSS Studio did not start:" in done.stderr
    log = next(home.path.rglob("studio.log"))
    assert f"The log is {log}" in done.stderr
    assert "Traceback" in log.read_text()


def test_interrupting_it_leaves_no_record(home: Home) -> None:
    process = home.start("--no-browser", "--port", "0")
    process.send_signal(signal.SIGINT)
    process.wait(30)
    assert [p for p in home.path.rglob("studio/*") if p.suffix == ".json"] == []


@pytest.mark.parametrize(("choice", "state"), [("stop", "cancelled"), ("keep", "succeeded")])
def test_quitting_with_a_job_running_stops_it_or_lets_it_finish(
    home: Home, choice: str, state: str
) -> None:
    process = home.start("--no-browser", "--port", "0")
    client = home.signed_in(process.said.split()[-1])  # type: ignore[attr-defined]
    assert client.post("/api/v1/projects", json={"slug": "a", "name": "A"}).status_code == 201
    parameters = {"steps": 60 if choice == "keep" else 2000, "step_interval_s": 0.1}
    job = client.post(
        "/api/v1/projects/a/jobs", json={"operation": "test.sleep_count", "parameters": parameters}
    ).json()
    assert quit_studio(client) == {"quit": False, "running_jobs": 1}
    assert process.poll() is None
    assert quit_studio(client, choice) == {"quit": True, "running_jobs": 1}
    assert process.wait(30) == 0
    runner = JobRunner.for_workspace(Workspace(home.workspace))
    assert runner.wait(job["job_id"], timeout_s=60).status.state == state
    if choice == "keep":
        # The job's process holds nothing that would stop a new start.
        again = home.start("--no-browser", "--port", "0")
        assert quit_studio(home.signed_in(again.said.split()[-1]))["quit"]  # type: ignore[attr-defined]
