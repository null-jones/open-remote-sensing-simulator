"""What every route needs: the workspace, the job runner and the bounds on heavy work."""

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Protocol

from fastapi import Depends, Request

from orss.api.gate import Gate
from orss.services.find_data import refresh_data
from orss.services.jobs import JobRunner
from orss.services.material_library import warm_material_library
from orss.services.place_plan import MapReader
from orss.services.place_upload import MapUploads
from orss.services.projects import Workspace
from orss.services.scene3d import SceneView
from orss.services.studio import StudioSession

__all__ = ["Context", "ContextDep", "ImageCache", "ViewCache"]


class ViewCache:
    """The most recently built 3D views by revision key, bounded by their GLB size. Used from
    the event loop only."""

    def __init__(self, max_bytes: int = 128 << 20) -> None:
        self.max_bytes = max_bytes
        self._entries: OrderedDict[str, SceneView] = OrderedDict()
        self._size = 0

    def get(self, key: str) -> SceneView | None:
        view = self._entries.get(key)
        if view is not None:
            self._entries.move_to_end(key)
        return view

    def put(self, key: str, view: SceneView) -> None:
        if key not in self._entries:
            self._entries[key] = view
            self._size += len(view.glb)
        while self._size > self.max_bytes and len(self._entries) > 1:
            _, old = self._entries.popitem(last=False)
            self._size -= len(old.glb)


class _Picture(Protocol):
    @property
    def png(self) -> bytes: ...


class ImageCache:
    """The most recently rendered images by ETag, bounded by their size. Used from the event
    loop only."""

    def __init__(self, max_bytes: int = 64 << 20) -> None:
        self.max_bytes = max_bytes
        self._entries: OrderedDict[str, _Picture] = OrderedDict()
        self._size = 0

    def get(self, key: str) -> Any:
        image = self._entries.get(key)
        if image is not None:
            self._entries.move_to_end(key)
        return image

    def put(self, key: str, image: _Picture) -> None:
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
    maps: Gate = field(default_factory=lambda: Gate(slots=1))
    """Map files are large to read: one at a time."""
    uploads: MapUploads = field(default_factory=MapUploads)
    places: MapReader = field(default_factory=MapReader)
    images: ImageCache = field(default_factory=ImageCache)
    views: ViewCache = field(default_factory=ViewCache)
    event_streams: int = 0
    closing: bool = False
    """The server is shutting down: event streams end."""
    token: str | None = None
    """The access token every request must present, or ``None`` on a loopback server."""
    studio: StudioSession | None = None
    """Set when ``orss studio`` started the server, which may then be told to quit."""

    def project(self, slug: str) -> Path:
        return self.workspace.path(slug)


def _context(request: Request) -> Context:
    if refresh_data():  # data was installed: this request and the next run use it
        warm_material_library()
    context: Context = request.app.state.context
    return context


ContextDep = Annotated[Context, Depends(_context)]
