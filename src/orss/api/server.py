"""Running the application with uvicorn."""

from types import FrameType

import uvicorn
from fastapi import FastAPI

__all__ = ["Server", "serve"]


class Server(uvicorn.Server):
    """Ends the event streams first on shutdown, so an open one does not hold up Ctrl-C."""

    def __init__(self, app: FastAPI, *, host: str, port: int) -> None:
        super().__init__(
            uvicorn.Config(app, host=host, port=port, ws="none", timeout_graceful_shutdown=2)
        )
        self.app = app

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        self.app.state.context.closing = True
        super().handle_exit(sig, frame)


def serve(app: FastAPI, *, host: str, port: int) -> None:
    """Serve until interrupted."""
    Server(app, host=host, port=port).run()
