"""What every route needs: the workspace, the job runner and the bounds on heavy work."""

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

from fastapi import Depends, Request

from orss.api.gate import Gate
from orss.services.jobs import JobRunner
from orss.services.products import LayerImage
from orss.services.projects import Workspace

__all__ = ["Context", "ContextDep", "ImageCache"]


class ImageCache:
    """The most recently rendered images by ETag, bounded by their size. Used from the event
    loop only."""

    def __init__(self, max_bytes: int = 64 << 20) -> None:
        self.max_bytes = max_bytes
        self._entries: OrderedDict[str, LayerImage] = OrderedDict()
        self._size = 0

    def get(self, key: str) -> LayerImage | None:
        image = self._entries.get(key)
        if image is not None:
            self._entries.move_to_end(key)
        return image

    def put(self, key: str, image: LayerImage) -> None:
        if key not in self._entries:
            self._entries[key] = image
            self._size += len(image.png)
        while self._size > self.max_bytes:
            _, old = self._entries.popitem(last=False)
            self._size -= len(old.png)


@dataclass
class Context:
    workspace: Workspace
    runner: JobRunner
    heavy: Gate = field(default_factory=Gate)
    """Whole-layer reads (images, region statistics) use memory and every core."""
    images: ImageCache = field(default_factory=ImageCache)
    event_streams: int = 0
    closing: bool = False
    """The server is shutting down: event streams end."""
    token: str | None = None
    """The access token every request must present, or ``None`` on a loopback server."""

    def project(self, slug: str) -> Path:
        return self.workspace.path(slug)


def _context(request: Request) -> Context:
    context: Context = request.app.state.context
    return context


ContextDep = Annotated[Context, Depends(_context)]
