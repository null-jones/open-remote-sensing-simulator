"""A real server (uvicorn on a real loopback socket) and product makers for the API tests."""

import threading
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import uvicorn

from orss.api import ServerSettings, create_app
from orss.io import BandTable, Layer, LayerKind, Product, Provenance, write_zarr

EXAMPLES = Path(__file__).parents[2] / "examples"


class Server:
    def __init__(self, settings: ServerSettings) -> None:
        self.app = create_app(settings)
        config = uvicorn.Config(
            self.app,
            host="127.0.0.1",
            port=0,
            ws="none",
            log_level="critical",
            timeout_graceful_shutdown=1,
        )
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 30
        while not self.server.started:
            assert time.monotonic() < deadline, "the server did not start"
            time.sleep(0.01)
        port = self.server.servers[0].sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.workspace: Path = self.app.state.context.workspace.root

    def client(self, **kwargs: Any) -> httpx.Client:
        return httpx.Client(**{"base_url": self.url, "timeout": 60} | kwargs)

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(20)


PROVENANCE = Provenance(
    renderer_name="analytic",
    renderer_version="0.1",
    input_documents_hash="sha256:" + "ab" * 32,
    seed=7,
    extra={"spp": 4, "note": ["a", {"b": 1}]},
)


def write_product(directory: Path, name: str, *layers: Layer, **kwargs: Any) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    return write_zarr(Product(layers, PROVENANCE, **kwargs), directory, name)


def cube_layer(data: np.ndarray[Any, Any], name: str = "radiance") -> Layer:
    n = data.shape[2]
    bands = BandTable(tuple(np.linspace(400.0, 1000.0, n)), (5.0,) * n)
    return Layer(name, data, LayerKind.RADIANCE, "W m-2 sr-1 nm-1", bands, copy=False)


def mask_layer(data: np.ndarray[Any, Any], nodata: int | None = -1) -> Layer:
    return Layer("class_mask", data, LayerKind.MASK, "1", nodata=nodata)
