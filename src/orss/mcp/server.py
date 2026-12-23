"""The MCP server: protocol wiring and the stdio and streamable HTTP transports.

A server is given one workspace when it starts; clients name projects by slug and never give a
path. Everything a client sends is untrusted: arguments are bounded and validated against each
tool's model before any service is called.
"""

import ipaddress
import json
import logging
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import replace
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
from orss.errors import InvalidCursorError, OrssError
from orss.mcp import content, results
from orss.mcp.tools import DEFAULT_AUTHOR, TOOLS, Context, ToolSpec
from orss.services.dataset_jobs import register_dataset_operation
from orss.services.drafts import DraftStore
from orss.services.find_data import refresh_data
from orss.services.jobs import JobRunner
from orss.services.model_jobs import register_models_operation
from orss.services.preload import load_all
from orss.services.projects import Workspace
from orss.services.run.job import register_run_operation

__all__ = [
    "MAX_REQUEST_BYTES",
    "allowed_addresses",
    "author_name",
    "available_tools",
    "build_server",
    "call_tool",
    "http_app",
    "is_loopback",
    "is_wildcard",
    "run_http",
    "run_stdio",
]

MAX_REQUEST_BYTES = 8 * 1024 * 1024
"""Largest tool arguments (and HTTP request body) accepted: a document is at most 4 MiB."""

_LOG = logging.getLogger(__name__)


def available_tools(context: Context) -> tuple[ToolSpec, ...]:
    """The tools a client is offered: job tools only when a job can exist."""
    names = {o.name for o in context.runner.operations()}
    return tuple(
        t
        for t in TOOLS
        if (names or not t.needs_operations) and (t.operation is None or t.operation in names)
    )


def author_name(client_name: str | None) -> str:
    """The revision author for a client that calls itself ``client_name`` (untrusted)."""
    kept = "".join(c for c in (client_name or "") if c.isascii() and c.isprintable()).strip()
    return f"mcp:{kept[:80]}" if kept else DEFAULT_AUTHOR


def _find(context: Context, name: str) -> ToolSpec | None:
    return next((t for t in available_tools(context) if t.name == name), None)


def _guarded(name: str, work: Callable[[], types.CallToolResult]) -> types.CallToolResult:
    """Every failure as a result, never as an exception."""
    try:
        try:
            return work()
        except OrssError as exc:
            return results.service_error(exc)
    except Exception:  # a bug: log it, and do not blame the caller
        _LOG.exception("internal error in tool %s", name)
        return results.internal_error()


async def call_tool(
    context: Context, name: str, arguments: dict[str, object]
) -> types.CallToolResult:
    """Run one tool: bound and validate the arguments, wait if the tool waits, then call the
    handler in a worker thread."""
    spec = _find(context, name)
    if spec is None:
        return results.failure(
            "unknown_tool",
            f"there is no tool {name[:80]!r}",
            valid=[t.name for t in available_tools(context)],
        )
    if len(json.dumps(arguments)) > MAX_REQUEST_BYTES:
        return results.failure(
            "too_large", f"the arguments are over {MAX_REQUEST_BYTES} bytes; nothing was done"
        )
    try:
        parsed = spec.arguments.model_validate(arguments)
    except ValidationError as exc:
        # too long a cursor is a bad cursor like any other, not a mistake in the arguments
        if all(e["loc"] == ("cursor",) and e["type"] == "string_too_long" for e in exc.errors()):
            return results.service_error(
                InvalidCursorError(
                    "cursor is too long; pass back the next_cursor of a previous page unchanged"
                )
            )
        return results.invalid_arguments(name, exc, list(spec.arguments.model_fields))
    if spec.waiter is not None:
        try:
            await spec.waiter(context, parsed)
        except OrssError as exc:
            return results.service_error(exc)
        except Exception:
            _LOG.exception("internal error in tool %s", name)
            return results.internal_error()
    await anyio.to_thread.run_sync(refresh_data)  # data fetched since the server started
    return await anyio.to_thread.run_sync(_guarded, name, partial(spec.handler, context, parsed))


def build_server(workspace: Workspace, runner: JobRunner | None = None) -> Server:
    """An MCP server over ``workspace``. ``runner`` is for tests and later operations."""
    load_all()
    base = Context(workspace, runner or JobRunner.for_workspace(workspace), DraftStore())

    async def on_list_tools(
        _: ServerRequestContext, __: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[t.definition() for t in available_tools(base)])

    async def on_call_tool(
        ctx: ServerRequestContext, params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        client = ctx.session.client_params
        name = None if client is None else client.client_info.name
        context = replace(base, author=author_name(name))
        return await call_tool(context, params.name, params.arguments or {})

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
    register_run_operation()
    register_dataset_operation()
    register_models_operation()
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


_HOST_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]{0,252}|\[?[0-9A-Fa-f:.]{2,45}\]?")


def is_wildcard(host: str) -> bool:
    """Whether ``host`` means "every address of this machine"."""
    bare = host.strip("[]")
    if not bare:
        return True
    try:
        return ipaddress.ip_address(bare).is_unspecified
    except ValueError:
        return False


def _bracketed(host: str) -> str:
    bare = host.strip("[]")
    return f"[{bare}]" if ":" in bare else bare


def allowed_addresses(host: str, port: int, allowed_hosts: Sequence[str]) -> list[str]:
    """The ``Host`` header values accepted: the bound address, then ``allowed_hosts``.

    Raises:
        ValueError: a wildcard ``host`` without ``allowed_hosts`` (no client could be
            accepted), or an entry that is not a plain host name or address.
    """
    bad = [h for h in allowed_hosts if not _HOST_NAME.fullmatch(h) or is_wildcard(h)]
    if bad:
        raise ValueError(
            f"--allowed-host takes the name or address clients use, without a scheme or port; "
            f"got {bad[0]!r}"
        )
    if is_wildcard(host):
        if not allowed_hosts:
            raise ValueError(
                f"--host {host} listens on every address, so say which name or address clients "
                "will use with --allowed-host (repeatable)"
            )
        names = list(allowed_hosts)
    else:
        names = [host, *allowed_hosts]
    return [f"{_bracketed(name)}:{port}" for name in names]


def http_app(
    workspace: Workspace,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    allowed_hosts: Sequence[str] = (),
) -> Starlette:
    """The streamable HTTP application (at ``/mcp``).

    The ``Host`` and ``Origin`` headers are checked, which stops web pages from reaching the
    server by DNS rebinding: on a loopback host they must name this machine, otherwise the
    bound address or one of ``allowed_hosts``. There is **no authentication**.
    """
    security = None
    if not is_loopback(host.strip("[]")) or allowed_hosts:
        addresses = allowed_addresses(host, port, allowed_hosts)
        if is_loopback(host.strip("[]")):
            addresses += [f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"]
        security = TransportSecuritySettings(
            allowed_hosts=addresses, allowed_origins=[f"http://{a}" for a in addresses]
        )
    return build_server(workspace).streamable_http_app(
        host=host.strip("[]"),
        transport_security=security,
        max_request_body_size=MAX_REQUEST_BYTES,
    )


def run_http(
    workspace: Workspace,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    allowed_hosts: Sequence[str] = (),
) -> None:  # pragma: no cover - blocks; exercised by the subprocess contract test
    """Serve streamable HTTP until interrupted."""
    import uvicorn

    register_run_operation()
    register_dataset_operation()
    register_models_operation()
    app = http_app(workspace, host=host, port=port, allowed_hosts=allowed_hosts)
    uvicorn.run(app, host=host.strip("[]"), port=port, log_level="info")


def log_to_stderr() -> None:
    """Send log records to stderr (stdout carries the protocol on stdio)."""
    logging.basicConfig(level=os.environ.get("ORSS_LOG_LEVEL", "WARNING"))
