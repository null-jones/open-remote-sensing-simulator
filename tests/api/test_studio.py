"""``orss studio``: what a page of its server may do, and the command from start to quit."""

import base64
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import webbrowser
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from urllib.request import url2pathname

import httpx
import pytest
from apihelpers import Server

import orss
from orss.api import studio as launcher
from orss.errors import JobStorageError
from orss.services.jobs import JobRunner
from orss.services.projects import Workspace
from orss.services.studio import (
    Claim,
    Instance,
    Record,
    StudioSession,
    listening_socket,
    opening_url,
    running_jobs_of,
)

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


def test_the_jobs_of_a_running_studio_are_counted_over_its_api(
    start_server: Callable[..., Server],
) -> None:
    server, _ = studio_server(start_server, test_operations=True)
    record = Record(int(server.url.rsplit(":", 1)[1]), TOKEN)
    assert running_jobs_of(record) == 0
    with bearer(server) as client:
        body = {"operation": "test.sleep_count", "parameters": {"steps": 100}}
        assert client.post("/api/v1/projects", json={"slug": "a", "name": "A"}).status_code == 201
        made = client.post("/api/v1/projects/a/jobs", json=body)
        assert made.status_code in (200, 201, 202), made.text
        try:
            assert running_jobs_of(record) == 1
        finally:
            client.post(f"/api/v1/jobs/{made.json()['job_id']}/cancel")
    assert running_jobs_of(Record(record.port, "another token" * 3)) is None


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


def test_a_ticket_signs_a_browser_in_once_with_a_page_that_replaces_its_address(
    start_server: Callable[..., Server],
) -> None:
    server, _ = studio_server(start_server)
    path = "/?" + opening_url(Record(8000, TOKEN)).partition("?")[2]
    with server.client() as client:
        first = client.get(path)
        assert first.status_code == 200
        assert 'location.replace("/")' in first.text
        assert TOKEN not in first.text
        assert f"orss_token_8000={TOKEN}" in first.headers["set-cookie"]
        assert "samesite=strict" in first.headers["set-cookie"].lower()
        assert first.headers["cache-control"] == "no-store"
        assert first.headers["referrer-policy"] == "no-referrer"
        script = re.search(r"<script>(.*)</script>", first.text)
        assert script is not None
        digest = base64.b64encode(hashlib.sha256(script[1].encode()).digest()).decode()
        assert f"script-src 'sha256-{digest}'" in first.headers["content-security-policy"]
        assert client.get("/api/v1/info").json()["can_quit"] is True
    with server.client() as other:
        again = other.get(path)
        assert again.status_code == 401
        assert "run `orss studio` again" in again.json()["message"].lower()


@pytest.mark.parametrize("choice", ["keep", "stop"])
def test_quitting_does_not_depend_on_reading_the_jobs(
    start_server: Callable[..., Server], monkeypatch: pytest.MonkeyPatch, choice: str
) -> None:
    server, quits = studio_server(start_server)

    def broken(*args: object, **kwargs: object) -> None:
        raise JobStorageError("cannot use the jobs directory")

    monkeypatch.setattr(JobRunner, "list_jobs", broken)
    with bearer(server) as client:
        asked = client.post("/api/v1/studio/quit", json={})
        assert asked.json() == {"quit": False, "running_jobs": None}
        assert not quits
        done = client.post("/api/v1/studio/quit", json={"jobs": choice})
    assert done.json() == {"quit": True, "running_jobs": None}
    assert quits == [1]


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs file permissions")
@pytest.mark.parametrize("damage", ["read-only", "gone"])
def test_quitting_with_a_damaged_workspace(
    start_server: Callable[..., Server], damage: str
) -> None:
    server, quits = studio_server(start_server)
    jobs = server.workspace / ".orss-jobs"
    if damage == "gone":
        shutil.rmtree(server.workspace)
    else:
        for path in [*jobs.rglob("*"), jobs]:
            path.chmod(0o500 if path.is_dir() else 0o400)
    try:
        with bearer(server) as client:
            reply = client.post("/api/v1/studio/quit", json={"jobs": "keep"})
        assert (reply.status_code, reply.json()["quit"], quits) == (200, True, [1])
    finally:
        if damage == "read-only":
            jobs.chmod(0o700)
            for path in jobs.rglob("*"):
                path.chmod(0o700 if path.is_dir() else 0o600)


# What a browser is given.


class MacOSXOSAScript:
    """Stands in for the standard library's browser of that name, which hands the address to
    macOS on standard input."""

    name = "default"
    opens = True

    def __init__(self) -> None:
        self.given: list[str] = []

    def open(self, url: str) -> bool:
        self.given.append(url)
        return self.opens


class BackgroundBrowser(MacOSXOSAScript):
    """One that runs a program with the address as its argument."""


@pytest.fixture
def instance(tmp_path: Path) -> Instance:
    instance = Instance(tmp_path / "ws", folder=tmp_path / "state")
    claim = instance.claim()
    assert isinstance(claim, Claim)
    claim.release()
    return instance


def test_only_a_private_route_is_given_the_ticket_and_no_route_the_token(
    instance: Instance, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = Record(8000, TOKEN)
    lines: list[str] = []
    for kind in (MacOSXOSAScript, BackgroundBrowser):
        browser = kind()
        monkeypatch.setattr(webbrowser, "get", lambda browser=browser: browser)
        assert launcher._open(instance, record, lines.append)
        given = browser.given[0]
        assert TOKEN not in given
        if kind is MacOSXOSAScript:
            assert given.startswith("http://127.0.0.1:8000/?token=")
        else:
            assert given.startswith("file:")
            assert "token" not in given
            page = Path(url2pathname(urlsplit(given).path))
            assert page.parent == instance.folder
            assert "http://127.0.0.1:8000/?token=" in page.read_text()
    assert TOKEN not in "".join(lines)
    assert sum("--print-address" in line for line in lines) == 1


def test_a_browser_that_fails_leaves_no_page(
    instance: Instance, monkeypatch: pytest.MonkeyPatch
) -> None:
    browser = BackgroundBrowser()
    browser.opens = False
    monkeypatch.setattr(webbrowser, "get", lambda: browser)
    assert not launcher._open(instance, Record(8000, TOKEN), lambda line: None)
    assert list(instance.folder.glob("*.html")) == []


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
        # The test's browser is a program that keeps every argument it is started with. (A
        # shell one-liner would not do: ``BROWSER`` has each "%s" in it replaced.)
        browser = path / "browser.py"
        browser.write_text(
            "import sys\n"
            f"with open({str(self.opened)!r}, 'a') as out:\n"
            "    out.write(''.join(f'{argument}\\n' for argument in sys.argv[1:]))\n"
        )
        self.env = kept | {
            "HOME": str(path),
            # Windows reads the home and the data folders from these.
            "USERPROFILE": str(path),
            "LOCALAPPDATA": str(path / "AppData" / "Local"),
            "BROWSER": f"{shlex.quote(sys.executable)} {shlex.quote(str(browser))} %s",
            "ORSS_TABLE_CACHE": "off",
            "ORSS_PACK_CACHE": str(path / "packs"),
            "ORSS_MATERIAL_PACK": "",
            "ORSS_OPENSPECLIB_DIR": "",
            "ORSS_LEAF_PACK": "",
            "ORSS_ASSET_LIBRARY": "",
            "ORSS_SOLAR_SPECTRUM": "synthetic",
            "ORSS_GAS_TABLE": "",
            "ORSS_TIMINGS": "off",
            "ORSS_DOWNLOADS_LOCAL_ONLY": "1",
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
            self.command(*options),
            env=self.env,
            stdin=subprocess.DEVNULL,  # as a service starts it: nobody to ask
            capture_output=True,
            text=True,
            timeout=60,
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
        """Do what a browser does with ``url``: an address, or the file that forwards to one."""
        page = None
        if url.startswith("file:"):
            page = Path(url2pathname(urlsplit(url).path))
            found = re.search(r'href="([^"]+)"', page.read_text())
            assert found is not None
            url = found[1]
        client = httpx.Client(base_url=url.partition("/?")[0], trust_env=False, timeout=60)
        self.clients.append(client)
        assert client.get(url).status_code == 200
        if page is not None:
            assert not page.exists(), "a used ticket's page stays"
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
    # Nothing the browser was started with holds a ticket or the token.
    secret = json.loads(next(home.path.rglob("studio/*.json")).read_text())["token"]
    given = home.opened.read_text()
    assert len(given.split()) == 2
    assert secret not in given
    assert "token" not in given
    assert quit_studio(other)["quit"] is True
    assert first.wait(30) == 0
    # Nothing is left that a later start would trust, and the log never held the token.
    assert list(home.path.rglob("studio/*.json")) == []
    assert list(home.path.rglob("studio/*.html")) == []
    assert secret not in next(home.path.rglob("studio.log")).read_text()
    # And the next start serves again.
    third = home.start("--port", "0")
    assert quit_studio(home.signed_in(home.urls(3)[2]))["quit"] is True
    assert third.wait(30) == 0


def test_print_address_gives_a_fresh_one_and_starts_nothing(home: Home) -> None:
    nothing = home.again("--print-address")
    assert nothing.returncode == 0, nothing.stderr
    assert "not running" in nothing.stderr
    assert "token" not in nothing.stderr
    process = home.start("--no-browser", "--port", "0")
    printed = home.again("--print-address")
    assert not home.opened.exists()
    assert quit_studio(home.signed_in(printed.stderr.split()[-1]))["quit"]
    assert process.wait(30) == 0


def test_two_first_starts_at_once_make_one_server(home: Home) -> None:
    both = [
        subprocess.Popen(
            home.command("--port", "0"), env=home.env, stderr=subprocess.DEVNULL, text=True
        )
        for _ in range(2)
    ]
    home.started.extend(both)
    clients = [home.signed_in(url) for url in home.urls(2)]
    assert clients[0].base_url == clients[1].base_url
    deadline = time.monotonic() + 60
    while all(process.poll() is None for process in both) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert [p.returncode for p in both if p.poll() is not None] == [0]
    assert quit_studio(clients[0])["quit"]
    assert [process.wait(30) for process in both] == [0, 0]


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs file permissions")
@pytest.mark.parametrize("obstacle", ["read-only file", "folder"])
def test_a_log_that_cannot_be_written_does_not_stop_it(home: Home, obstacle: str) -> None:
    logs = home.path / ("Library/Logs/ORSS" if sys.platform == "darwin" else ".local/state/orss")
    logs.mkdir(parents=True)
    if obstacle == "folder":
        (logs / "studio.log").mkdir()
    else:
        (logs / "studio.log").touch()
        (logs / "studio.log").chmod(0o400)
    process = home.start("--no-browser", "--port", "0")
    assert quit_studio(home.signed_in(process.said.split()[-1]))["quit"]  # type: ignore[attr-defined]
    assert process.wait(30) == 0
    # A start that fails still says why.
    shutil.rmtree(home.workspace)
    home.workspace.write_text("a file")
    failed = home.again("--no-browser")
    assert failed.returncode == 1
    assert "ORSS Studio did not start:" in failed.stderr
    assert "Traceback" not in failed.stderr


def test_a_workspace_that_cannot_be_made_is_reported(home: Home) -> None:
    (home.path / "file").write_text("")
    done = home.again("--no-browser", "--workspace", str(home.path / "file" / "inside"))
    assert done.returncode == 1
    assert "ORSS Studio did not start:" in done.stderr


def test_wp24g3_h1_studio_offers_the_dataset_operations(home: Home) -> None:
    home.command = lambda *o: [str(ORSS), "studio", *o]  # type: ignore[method-assign]
    process = home.start("--no-browser", "--port", "0")
    said: str = process.said  # type: ignore[attr-defined]
    client = home.signed_in(re.search(r"http://\S+\?token=\S+", said)[0])  # type: ignore[index]
    api = "/api/v1/projects"
    assert client.post(api, json={"slug": "p", "name": "P"}).status_code == 201
    made = client.post(f"{api}/p/datasets", json={"kind": "car-parks", "name": "cars"})
    assert made.status_code == 201, made.text
    for operation in ("dataset.preview", "dataset.build"):
        accepted = client.post(
            f"{api}/p/jobs", json={"operation": operation, "parameters": {"dataset": "cars"}}
        )
        assert accepted.status_code == 202, accepted.text
        client.post(f"/api/v1/jobs/{accepted.json()['job_id']}/cancel")
    quit_studio(client, "stop")
    process.wait(60)


def test_a_newer_orss_offers_to_quit_an_older_one(home: Home) -> None:
    process = home.start("--no-browser", "--port", "0")
    record = next(home.path.rglob("studio/*.json"))
    data = json.loads(record.read_text())
    assert data["version"] == orss.__version__
    record.write_text(json.dumps(data | {"version": "0.0.1"}))
    # With nobody to ask it says so and opens the older one.
    second = home.again("--no-browser")
    assert "ORSS 0.0.1 is still running" in second.stderr
    assert "quit that one under About" in second.stderr
    assert "?token=" in second.stderr
    assert process.poll() is None

    instance = Instance(home.workspace, folder=record.parent)
    old = instance.read()
    assert old is not None
    lines: list[str] = []
    assert launcher._replace(instance, old, say=lines.append, ask=lambda question: False) == old
    assert process.poll() is None
    claim = launcher._replace(instance, old, say=lines.append, ask=lambda question: True)
    assert isinstance(claim, Claim), lines
    claim.release()
    assert process.wait(30) == 0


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


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="one process cannot send Ctrl+C to another on Windows; what it does in the server "
    "is tried by test_an_interrupted_server_leaves_no_record",
)
def test_interrupting_it_leaves_no_record(home: Home) -> None:
    process = home.start("--no-browser", "--port", "0")
    process.send_signal(signal.SIGINT)
    process.wait(30)
    assert [p for p in home.path.rglob("studio/*") if p.suffix == ".json"] == []


def test_an_interrupted_server_leaves_no_record(
    instance: Instance, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl+C raises KeyboardInterrupt out of the server's run, on every system."""

    def interrupted(*_: object, **__: object) -> None:
        assert instance.read() is not None
        raise KeyboardInterrupt

    monkeypatch.setattr(launcher.server.Server, "run", interrupted)
    for name in ("use_found_data", "warm_material_library", "start_renderer_check"):
        monkeypatch.setattr(launcher, name, lambda *_, **__: None)
    with listening_socket(0) as sock, pytest.raises(KeyboardInterrupt):
        launcher._serve(
            instance,
            tmp_path / "workspace",
            sock,
            studio_dir=None,
            test_operations=False,
            browse=False,
            log=None,
            say=lambda line: None,
        )
    assert instance.read() is None


def test_folders_without_a_file_number_are_still_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A FAT drive or a share may number every file 0: two workspaces must not share a record."""
    real = Path.stat

    def numberless(self: Path, **kwargs: Any) -> os.stat_result:
        found = real(self, **kwargs)
        return os.stat_result((found.st_mode, 0, found.st_dev, *found[3:10]))

    monkeypatch.setattr(Path, "stat", numberless)
    one, two = (Instance(tmp_path / name, folder=tmp_path / "state") for name in ("a", "b"))
    assert one.record_path != two.record_path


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
