"""Fixtures for the MCP server tests: a scratch workspace and a real in-process client."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp_types import CallToolResult

from mcp import Client
from orss.mcp.server import build_server
from orss.services.jobs import JobRunner, OperationRegistry
from orss.services.projects import Workspace


class Reply:
    """A tool result as a model reads it."""

    def __init__(self, result: CallToolResult) -> None:
        self.is_error = bool(result.is_error)
        texts = [block.text for block in result.content if block.type == "text"]
        self.data: dict[str, Any] = json.loads(texts[0])
        self.labels: list[str] = [t for t in texts[1:] if t.startswith("The next block is ")]
        self.blocks: list[str] = [t for t in texts[1:] if t not in self.labels]


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    return Workspace(tmp_path / "ws", create=True)


@pytest.fixture
def runner(workspace: Workspace) -> JobRunner:
    return JobRunner.for_workspace(workspace, registry=OperationRegistry.with_builtins())


@pytest.fixture
def call(workspace: Workspace, runner: JobRunner) -> Callable[..., Reply]:
    server = build_server(workspace, runner)

    def run(tool: str, **arguments: Any) -> Reply:
        async def go() -> CallToolResult:
            async with Client(server) as client:
                return await client.call_tool(tool, arguments)

        return Reply(anyio.run(go))

    return run
