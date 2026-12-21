"""Running the application with uvicorn."""

from types import FrameType

import uvicorn
from fastapi import FastAPI

from orss.api.security import LOOPBACK_HOSTS

__all__ = ["Server", "serve"]


class Server(uvicorn.Server):
    """Ends the event streams first on shutdown, so an open one does not hold up Ctrl-C."""

    def __init__(self, app: FastAPI, *, host: str, port: int) -> None:
        # With a token, no access log: it records query strings.
        config = uvicorn.Config(
            app,
            host=host,
            port=port,
            ws="none",
            log_level="info",  # "trace" would log raw query strings, tokens included
            timeout_graceful_shutdown=2,
            access_log=app.state.context.token is None,
        )
        super().__init__(config)
        self.app = app

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        self.app.state.context.closing = True
        super().handle_exit(sig, frame)


def serve(app: FastAPI, *, host: str, port: int) -> None:
    """Serve until interrupted.

    Raises:
        ValueError: a host other than loopback for an application without a token.
    """
    if host not in LOOPBACK_HOSTS and app.state.context.token is None:
        raise ValueError(f"refusing to listen on {host!r} without an access token")
    Server(app, host=host, port=port).run()
