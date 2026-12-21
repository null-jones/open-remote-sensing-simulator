"""The MCP server: protocol wiring and the stdio and streamable HTTP transports.

A server is given one workspace when it starts; clients name projects by slug and never give a
path. Everything a client sends is untrusted: arguments are bounded and validated against each
tool's model before any service is called.
"""

import ipaddress
import json
import logging
import os
from functools import partial

import anyio
import mcp_types as types
from mcp.server.context import ServerRequestContext
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import ValidationError
from starlette.applications import Starlette

from orss import __version__
from orss.errors import OrssError
from orss.mcp import content, results
from orss.mcp.tools import TOOLS, Context
from orss.services.jobs import JobRunner
from orss.services.projects import Workspace

__all__ = [
    "MAX_REQUEST_BYTES",
    "build_server",
    "call_tool",
    "http_app",
    "is_loopback",
    "run_http",
    "run_stdio",
]

MAX_REQUEST_BYTES = 8 * 1024 * 1024
"""Largest tool arguments (and HTTP request body) accepted: a document is at most 4 MiB."""

_LOG = logging.getLogger(__name__)


def call_tool(context: Context, name: str, arguments: dict[str, object]) -> types.CallToolResult:
    """Run one tool. Every failure comes back as a result, never as an exception."""
    spec = next((t for t in TOOLS if t.name == name), None)
    if spec is None:
        return results.failure(
            "unknown_tool", f"there is no tool {name[:80]!r}", valid=[t.name for t in TOOLS]
        )
    try:
        if len(json.dumps(arguments)) > MAX_REQUEST_BYTES:
            return results.failure(
                "too_large", f"the arguments are over {MAX_REQUEST_BYTES} bytes; nothing was done"
            )
        try:
            parsed = spec.arguments.model_validate(arguments)
        except ValidationError as exc:
            return results.invalid_arguments(name, exc, list(spec.arguments.model_fields))
        try:
            return spec.handler(context, parsed)
        except OrssError as exc:
            return results.service_error(exc)
    except Exception:  # a bug: log it, and do not blame the caller
        _LOG.exception("internal error in tool %s", name)
        return results.internal_error()


def build_server(workspace: Workspace, runner: JobRunner | None = None) -> Server:
    """An MCP server over ``workspace``. ``runner`` is for tests and later operations."""
    context = Context(workspace, runner or JobRunner.for_workspace(workspace))

    async def on_list_tools(
        _: ServerRequestContext, __: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[t.definition() for t in TOOLS])

    async def on_call_tool(
        _: ServerRequestContext, params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        work = partial(call_tool, context, params.name, params.arguments or {})
        return await anyio.to_thread.run_sync(work)

    async def on_list_resources(
        _: ServerRequestContext, __: types.PaginatedRequestParams | None
    ) -> types.ListResourcesResult:
        return types.ListResourcesResult(resources=content.list_resources())

    async def on_read_resource(
        _: ServerRequestContext, params: types.ReadResourceRequestParams
    ) -> types.ReadResourceResult:
        return content.read_resource(str(params.uri))

    async def on_list_prompts(
        _: ServerRequestContext, __: types.PaginatedRequestParams | None
    ) -> types.ListPromptsResult:
        return types.ListPromptsResult(prompts=content.list_prompts())

    async def on_get_prompt(
        _: ServerRequestContext, params: types.GetPromptRequestParams
    ) -> types.GetPromptResult:
        return content.get_prompt(params.name, params.arguments)

    return Server(
        "orss",
        version=__version__,
        instructions=content.INSTRUCTIONS,
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
        on_list_resources=on_list_resources,
        on_read_resource=on_read_resource,
        on_list_prompts=on_list_prompts,
        on_get_prompt=on_get_prompt,
    )


def run_stdio(workspace: Workspace) -> None:
    """Serve one client over standard input and output until it closes. Logs go to stderr."""
    server = build_server(workspace)

    async def serve() -> None:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(serve)


def is_loopback(host: str) -> bool:
    """Whether ``host`` only reaches this machine."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def http_app(workspace: Workspace, *, host: str = "127.0.0.1", port: int = 8765) -> Starlette:
    """The streamable HTTP application (at ``/mcp``).

    On a loopback host the SDK's Host and Origin checks stop web pages from reaching the server
    by DNS rebinding. On any other host they are limited to that address. There is **no
    authentication**.
    """
    security = None
    if not is_loopback(host):
        security = TransportSecuritySettings(
            allowed_hosts=[f"{host}:{port}"], allowed_origins=[f"http://{host}:{port}"]
        )
    return build_server(workspace).streamable_http_app(
        host=host, transport_security=security, max_request_body_size=MAX_REQUEST_BYTES
    )


def run_http(
    workspace: Workspace, *, host: str = "127.0.0.1", port: int = 8765
) -> None:  # pragma: no cover - blocks; exercised by the subprocess contract test
    """Serve streamable HTTP until interrupted."""
    import uvicorn

    uvicorn.run(http_app(workspace, host=host, port=port), host=host, port=port, log_level="info")


def log_to_stderr() -> None:
    """Send log records to stderr (stdout carries the protocol on stdio)."""
    logging.basicConfig(level=os.environ.get("ORSS_LOG_LEVEL", "WARNING"))
