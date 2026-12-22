"""Contract tests over the real transports, plus resources, prompts, images and the command."""

import base64
import json
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp.shared.exceptions import MCPError
from mcp_types import Implementation
from PIL import Image
from typer.testing import CliRunner

from mcp import Client, StdioServerParameters
from orss.cli.main import app
from orss.mcp import content, results, server, tools
from orss.services.jobs import JobRunner, OperationRegistry
from orss.services.projects import Workspace

WAIT_S = 60.0


async def _session(target: Any) -> None:
    """The same short piece of work over any transport."""
    async with Client(target) as client:
        assert "get_guide" in (client.instructions or "")
        listed = (await client.list_tools()).tools
        # a served process can render, so it offers the run and job tools too
        offered = [t.name for t in tools.TOOLS]
        assert [t.name for t in listed] == offered
        assert "start_run" in offered
        made = await client.call_tool("create_project", {"project": "p", "name": "P"})
        assert not made.is_error
        saved = await client.call_tool(
            "write_document",
            {
                "project": "p",
                "kind": "scene",
                "name": "main",
                "content": content.example("scene", "full"),
            },
        )
        assert json.loads(saved.content[0].text)["saved"]  # type: ignore[union-attr]
        read = await client.read_resource("orss://examples/scene/minimal")
        assert read.contents[0].text == content.example("scene", "minimal")  # type: ignore[union-attr]


def test_stdio_contract(tmp_path: Path) -> None:
    target = StdioServerParameters(
        command=sys.executable,
        args=["-m", "orss", "mcp", "--workspace", str(tmp_path / "ws"), "--create"],
    )

    async def go() -> None:
        with anyio.fail_after(WAIT_S):
            await _session(target)

    anyio.run(go)


@pytest.fixture
def http_url(tmp_path: Path) -> Iterator[str]:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [sys.executable, "-m", "orss", "mcp", "--http", "--create"]
    command += ["--workspace", str(tmp_path / "ws"), "--port", str(port)]
    with (tmp_path / "server.log").open("wb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + WAIT_S
            while True:
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=1).close()
                    break
                except OSError:
                    assert process.poll() is None, (tmp_path / "server.log").read_text()
                    assert time.monotonic() < deadline, "the server did not start"
                    time.sleep(0.05)
            yield f"http://127.0.0.1:{port}/mcp"
        finally:
            process.terminate()
            process.wait(WAIT_S)


def test_http_contract(http_url: str) -> None:
    async def go() -> None:
        with anyio.fail_after(WAIT_S):
            await _session(http_url)

    anyio.run(go)


def test_http_refuses_a_foreign_host_header(http_url: str) -> None:
    """DNS rebinding: a web page resolving its own name to localhost sends its own Host."""
    port = int(http_url.split(":")[2].split("/")[0])
    request = (
        b"POST /mcp HTTP/1.1\r\nHost: attacker.example\r\nContent-Type: application/json\r\n"
        b"Content-Length: 2\r\nConnection: close\r\n\r\n{}"
    )
    with socket.create_connection(("127.0.0.1", port), timeout=WAIT_S) as connection:
        connection.sendall(request)
        status = connection.recv(100).split(b"\r\n")[0]
    assert b" 421 " in status


def test_resources_and_prompts(tmp_path: Path) -> None:
    built = server.build_server(Workspace(tmp_path / "ws", create=True))

    async def go() -> None:
        async with Client(built) as client:
            uris = [str(r.uri) for r in (await client.list_resources()).resources]
            assert "orss://presets/sensor/sentinel2a_msi" in uris
            for uri in uris:
                read = await client.read_resource(uri)
                assert read.contents[0].text  # type: ignore[union-attr]
            for bad in ("orss://examples/../../etc/passwd", "file:///etc/passwd"):
                with pytest.raises(MCPError):
                    await client.read_resource(bad)
            prompts = (await client.list_prompts()).prompts
            assert [p.name for p in prompts] == ["build_scene", "check_project"]
            got = await client.get_prompt("build_scene", {"description": "a car park"})
            assert "a car park" in got.messages[0].content.text  # type: ignore[union-attr]
            with pytest.raises(MCPError):
                await client.get_prompt("build_scene", {})
            with pytest.raises(MCPError):
                await client.get_prompt("nope", {})

    anyio.run(go)


def test_png_becomes_image_content() -> None:
    buffer = BytesIO()
    Image.new("RGB", (3, 2), (10, 20, 30)).save(buffer, "PNG")
    image = results.png_image(buffer.getvalue())
    assert image.mime_type == "image/png"
    assert base64.b64decode(image.data) == buffer.getvalue()
    shown = results.result({"ok": True}, images=[image])
    assert [block.type for block in shown.content] == ["text", "image"]
    with pytest.raises(ValueError, match="PNG bytes"):
        results.png_image(b"GIF89a")
    with pytest.raises(ValueError, match="limit"):
        results.png_image(b"\x89PNG\r\n\x1a\n" + bytes(results.MAX_IMAGE_BYTES))


@pytest.mark.parametrize(
    ("host", "loopback"),
    [("127.0.0.1", True), ("::1", True), ("localhost", True), ("0.0.0.0", False), ("a.b", False)],  # noqa: S104 - a string, nothing is bound
)
def test_loopback(host: str, loopback: bool) -> None:
    assert server.is_loopback(host) is loopback


def test_a_remote_host_has_host_checks(tmp_path: Path) -> None:
    built = server.http_app(Workspace(tmp_path / "ws", create=True), host="192.0.2.1")
    assert [route.path for route in built.routes] == ["/mcp"]  # type: ignore[attr-defined]


def test_waiting_calls_do_not_block_other_calls(tmp_path: Path) -> None:
    """More waits than there are worker threads, then an ordinary call must still answer."""
    workspace = Workspace(tmp_path / "ws", create=True)
    workspace.create("p", "P")
    runner = JobRunner.for_workspace(workspace, registry=OperationRegistry.with_builtins())
    job = runner.submit("test.sleep_count", {"steps": 100_000}, project="p")
    built = server.build_server(workspace, runner)

    async def go() -> None:
        async with Client(built) as client:

            async def wait() -> None:
                await client.call_tool("watch_job", {"job_id": job.job_id, "wait_s": 30})

            async with anyio.create_task_group() as group:
                for _ in range(60):
                    group.start_soon(wait)
                await anyio.sleep(0.5)
                with anyio.fail_after(10):
                    reply = await client.call_tool("open_project", {})
                assert not reply.is_error
                group.cancel_scope.cancel()

    try:
        anyio.run(go)
    finally:
        runner.cancel(job.job_id)
        runner.wait(job.job_id, 60)


def test_the_client_name_is_the_author(tmp_path: Path) -> None:
    built = server.build_server(Workspace(tmp_path / "ws", create=True))

    async def go() -> str:
        info = Implementation(name="claude-code\u202e\n", version="1")
        async with Client(built, client_info=info, mode="legacy") as client:
            await client.call_tool("create_project", {"project": "p", "name": "P"})
            scene = {"project": "p", "kind": "scene", "name": "main"}
            await client.call_tool(
                "write_document", {**scene, "content": content.example("scene", "minimal")}
            )
            history = await client.call_tool("get_history", scene)
            return str(json.loads(history.content[0].text)["revisions"][0]["author"])  # type: ignore[union-attr]

    assert anyio.run(go) == "mcp:claude-code"
    assert server.author_name(None) == "mcp"
    assert server.author_name("x" * 500) == "mcp:" + "x" * 80


def test_allowed_addresses() -> None:
    with pytest.raises(ValueError, match="--allowed-host"):
        server.allowed_addresses("0.0.0.0", 8765, [])  # noqa: S104 - a string, nothing is bound
    with pytest.raises(ValueError, match="--allowed-host"):
        server.allowed_addresses("::", 8765, [])
    with pytest.raises(ValueError, match="without a scheme"):
        server.allowed_addresses("0.0.0.0", 8765, ["http://x"])  # noqa: S104
    assert server.allowed_addresses("0.0.0.0", 9, ["sim.lan"]) == ["sim.lan:9"]  # noqa: S104
    assert server.allowed_addresses("fd00::2", 9, []) == ["[fd00::2]:9"]
    assert server.allowed_addresses("::", 9, ["::1", "[fd00::2]"]) == ["[::1]:9", "[fd00::2]:9"]


def test_the_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    served: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(server, "run_stdio", lambda ws: served.append(("stdio", {})))
    monkeypatch.setattr(server, "run_http", lambda ws, **kw: served.append(("http", kw)))
    cli = CliRunner()
    workspace = str(tmp_path / "ws")
    missing = cli.invoke(app, ["mcp", "--workspace", workspace])
    assert missing.exit_code == 2
    assert cli.invoke(app, ["mcp", "--workspace", workspace, "--create"]).exit_code == 0
    exposed = ["mcp", "--workspace", workspace, "--http", "--host", "0.0.0.0"]  # noqa: S104 - a string, nothing is bound
    refused = cli.invoke(app, exposed)
    assert refused.exit_code == 2
    assert "no authentication" in refused.output
    wildcard = cli.invoke(app, [*exposed, "--allow-remote"])
    assert wildcard.exit_code == 2
    assert "--allowed-host" in wildcard.output
    named = [*exposed, "--allow-remote", "--allowed-host", "sim.lan"]
    assert cli.invoke(app, named).exit_code == 0
    by_env = cli.invoke(app, ["mcp"], env={"ORSS_WORKSPACE": workspace})
    assert by_env.exit_code == 0
    assert served == [
        ("stdio", {}),
        ("http", {"host": "0.0.0.0", "port": 8765, "allowed_hosts": ("sim.lan",)}),  # noqa: S104
        ("stdio", {}),
    ]
