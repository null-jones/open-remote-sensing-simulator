"""Building the application: routes, errors, security and the built Studio."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, Response

import orss
from orss.api import (
    routes_catalog,
    routes_checks,
    routes_data,
    routes_datasets,
    routes_disk,
    routes_documents,
    routes_export,
    routes_jobs,
    routes_models,
    routes_place,
    routes_products,
    routes_scene3d,
    routes_studio,
)
from orss.api.context import Context
from orss.api.errors import ApiError, install_error_handlers
from orss.api.security import MAX_BODY_BYTES, SecurityMiddleware
from orss.services.data_jobs import register_data_operation
from orss.services.dataset_data import register_get_data_operation
from orss.services.errors_info import ServiceErrorInfo
from orss.services.export_job import register_export_operation
from orss.services.jobs import DEFAULT_REGISTRY, JobRunner, OperationRegistry
from orss.services.model_jobs import register_models_operation
from orss.services.preload import load_all
from orss.services.projects import Workspace
from orss.services.studio import HELLO_PATH, StudioSession

__all__ = [
    "API_PREFIX",
    "STUDIO_BUILD_COMMANDS",
    "ServerSettings",
    "create_app",
    "default_studio_dir",
]

API_PREFIX = "/api/v1"

STUDIO_BUILD_COMMANDS = "mise run studio-setup && mise run studio-build"
_NOT_BUILT = """<!doctype html><title>ORSS</title>
<h1>The Web Studio has not been built</h1>
<p>In the ORSS checkout run <code>mise run studio-setup &amp;&amp; mise run studio-build</code>,
then reload this page (the server need not be restarted). Or start the server with
<code>--studio DIR</code> pointing at a built Studio.</p>
<p>The API is running: <a href="/api/openapi.json">/api/openapi.json</a>.</p>
"""
_NOT_INCLUDED = """<!doctype html><title>ORSS</title>
<h1>This installation does not include the Web Studio</h1>
<p>Start the server with <code>--studio DIR</code> pointing at a built Studio.</p>
<p>The API is running: <a href="/api/openapi.json">/api/openapi.json</a>.</p>
"""


@dataclass(frozen=True)
class ServerSettings:
    workspace: Path
    allowed_hosts: tuple[str, ...] = ()
    """Host names accepted besides the loopback ones."""
    allowed_origins: tuple[str, ...] = ()
    """Web origins accepted besides the server's own, for example a development server's."""
    studio_dir: Path | None = None
    token: str | None = None
    """Required of every request when set (see :mod:`orss.api.security`)."""
    test_operations: bool = False
    """Offer the job runner's ``test.*`` operations, for trying out an interface."""
    max_concurrent_jobs: int | None = None
    max_body_bytes: int = field(default=MAX_BODY_BYTES)
    studio: StudioSession | None = None
    """The run of ``orss studio``: its token and port replace :attr:`token`."""


def default_studio_dir() -> Path | None:
    """``studio/dist`` of a source checkout, else the pages in the installed package;
    ``None`` for a package built without them."""
    package = Path(orss.__file__).parent
    root = package.parents[1]
    if (root / "pyproject.toml").is_file():
        return root / "studio" / "dist"
    pages = package / "studio_dist"
    return pages if (pages / "index.html").is_file() else None


def _serve_studio(app: FastAPI, directory: Path | None) -> None:
    @app.get("/{path:path}", include_in_schema=False)
    def studio(path: str) -> Response:
        if path == "api" or path.startswith("api/"):
            raise ApiError(404, "not_found", "No such API route; see /api/openapi.json.")
        if directory is None:
            return HTMLResponse(_NOT_INCLUDED, status_code=404)
        index = directory / "index.html"
        if not index.is_file():
            return HTMLResponse(_NOT_BUILT, status_code=404)
        root = directory.resolve()
        try:
            target = (root / path).resolve()
            found = target.is_relative_to(root) and target.is_file()
        except (OSError, ValueError):  # a NUL byte, a name that is too long
            found = False
        # Any other path is a client-side route of the single-page application.
        chosen = target if found else index
        # index.html names the current build's files, so it must be revalidated.
        headers = {"Cache-Control": "no-cache"} if chosen.name == "index.html" else None
        return FileResponse(chosen, headers=headers)


def create_app(settings: ServerSettings) -> FastAPI:
    """The application for one workspace (created if it does not exist)."""
    load_all()
    workspace = Workspace(settings.workspace, create=True)
    options: dict[str, Any] = {}
    if settings.test_operations:
        options["registry"] = OperationRegistry.with_builtins()
    register_data_operation(options.get("registry", DEFAULT_REGISTRY))
    register_models_operation(options.get("registry", DEFAULT_REGISTRY))
    register_get_data_operation(options.get("registry", DEFAULT_REGISTRY))
    register_export_operation(options.get("registry", DEFAULT_REGISTRY))
    runner = JobRunner.for_workspace(
        workspace, max_concurrent=settings.max_concurrent_jobs, **options
    )
    app = FastAPI(
        title="ORSS",
        version=routes_catalog.API_VERSION,
        description="Projects, documents, jobs and products of one ORSS workspace.",
        openapi_url="/api/openapi.json",
        docs_url=None,  # the bundled pages load scripts from a public CDN
        redoc_url=None,
        responses={
            "4XX": {"model": ServiceErrorInfo, "description": "The request was refused."},
            "5XX": {"model": ServiceErrorInfo, "description": "The server failed."},
        },
    )
    session = settings.studio
    token = settings.token if session is None else session.record.token
    app.state.context = Context(workspace, runner, token=token, studio=session)
    for module, tag in (
        (routes_catalog, "catalog"),
        (routes_documents, "projects"),
        (routes_jobs, "jobs"),
        (routes_datasets, "datasets"),
        (routes_disk, "disk"),
        (routes_products, "products"),
        (routes_export, "products"),
        (routes_checks, "checks"),
        (routes_data, "data"),
        (routes_models, "models"),
        (routes_scene3d, "view3d"),
        (routes_studio, "studio"),
        (routes_place, "place"),
    ):
        app.include_router(module.router, prefix=API_PREFIX, tags=[tag])
    _serve_studio(app, settings.studio_dir or default_studio_dir())
    install_error_handlers(app, workspace.root)
    app.add_middleware(
        SecurityMiddleware,
        allowed_hosts=settings.allowed_hosts,
        allowed_origins=settings.allowed_origins,
        max_body_bytes=settings.max_body_bytes,
        token=token,
        # Cookies ignore the port: without it in the name, two Studios would sign each other out.
        cookie_name="orss_token" if session is None else f"orss_token_{session.record.port}",
        redeem=None if session is None else session.redeem,
        open_paths=() if session is None else (HELLO_PATH,),
        **(
            {}
            if session is None
            else {"unauthorized": "Run `orss studio` again to open a signed-in page."}
        ),
    )
    return app
