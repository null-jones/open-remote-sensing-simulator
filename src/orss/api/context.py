"""What every route needs: the workspace, the job runner and a bound on heavy work."""

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

from fastapi import Depends, Request

from orss.services.jobs import JobRunner
from orss.services.projects import Workspace

__all__ = ["Context", "ContextDep"]


@dataclass
class Context:
    workspace: Workspace
    runner: JobRunner
    heavy: threading.BoundedSemaphore = field(default_factory=lambda: threading.BoundedSemaphore(2))
    """At most this many whole-layer reads (images, region statistics) at once: they use
    memory and every core."""
    event_streams: int = 0
    closing: bool = False
    """The server is shutting down: event streams end."""

    def project(self, slug: str) -> Path:
        return self.workspace.path(slug)


def _context(request: Request) -> Context:
    context: Context = request.app.state.context
    return context


ContextDep = Annotated[Context, Depends(_context)]
