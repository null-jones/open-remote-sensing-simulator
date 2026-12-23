"""Starting ``orss studio``, or opening the one that runs: the server around
:mod:`orss.services.studio`."""

import logging
import secrets
import socket
import threading
import time
import traceback
import webbrowser
from collections.abc import Callable
from pathlib import Path

from orss._folders import log_dir
from orss.api import server
from orss.api.app import ServerSettings, create_app
from orss.services.find_data import use_found_data
from orss.services.material_library import warm_material_library
from orss.services.renderer_state import start_renderer_check
from orss.services.run.job import register_run_operation
from orss.services.studio import (
    HOST,
    PREFERRED_PORT,
    PRINTED_TICKET_S,
    Claim,
    Instance,
    Record,
    StudioError,
    StudioSession,
    answers,
    listening_socket,
    opening_url,
)

__all__ = ["open_browser", "run_studio"]

_TEXT_BROWSERS = frozenset({"elinks", "links", "lynx", "w3m", "www-browser"})
"""They would take over the terminal the server logs to."""
_MAX_LOG_BYTES = 1 << 20

Say = Callable[[str], None]


def open_browser(url: str) -> bool:
    """Open ``url`` in the person's browser; False if there is none to open it in."""
    try:
        controller = webbrowser.get()
        if getattr(controller, "name", "") in _TEXT_BROWSERS:
            return False
        return controller.open(url)
    except webbrowser.Error:
        return False


def _show(record: Record, browse: bool, say: Say) -> None:
    if browse and open_browser(opening_url(record)):
        say(f"ORSS Studio is open in your browser, at http://{HOST}:{record.port}/")
        return
    say(f"Open ORSS Studio at\n  {opening_url(record, good_for_s=PRINTED_TICKET_S)}")


def _log_file() -> Path | None:
    directory = log_dir()
    if directory is None:
        return None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "studio.log"
        if path.is_file() and path.stat().st_size > _MAX_LOG_BYTES:
            path.replace(path.with_suffix(".log.old"))
        path.touch(mode=0o600)
    except OSError:
        return None
    return path


def _log_to(path: Path | None) -> logging.Handler | None:
    """Also write the server's messages to the log (call after uvicorn is configured)."""
    if path is None:
        return None
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    for name in ("uvicorn", "orss"):
        logging.getLogger(name).addHandler(handler)
    return handler


def _serve(
    instance: Instance,
    workspace: Path,
    sock: socket.socket,
    *,
    studio_dir: Path | None,
    test_operations: bool,
    browse: bool,
    log: Path | None,
    say: Say,
) -> None:
    record = Record(sock.getsockname()[1], secrets.token_urlsafe(32))
    session = StudioSession(record)
    register_run_operation()
    use_found_data(say)
    application = create_app(
        ServerSettings(
            workspace=workspace,
            studio_dir=studio_dir,
            test_operations=test_operations,
            studio=session,
        )
    )
    runner = server.Server(application, host=HOST, port=record.port)
    handler = _log_to(log)

    def quit_server() -> None:
        application.state.context.closing = True
        runner.should_exit = True

    def show_when_up() -> None:
        while not runner.should_exit:
            if answers(record):
                _show(record, browse, say)
                return
            time.sleep(0.1)

    session.on_quit = quit_server
    warm_material_library()
    start_renderer_check()
    instance.write(record)
    logging.getLogger("orss").warning("ORSS Studio starts on port %d", record.port)
    threading.Thread(target=show_when_up, daemon=True).start()
    try:
        runner.run(sockets=[sock])
    finally:
        instance.forget()
        if handler is not None:
            for name in ("uvicorn", "orss"):
                logging.getLogger(name).removeHandler(handler)
            handler.close()


def run_studio(
    workspace: Path,
    *,
    say: Say,
    port: int = PREFERRED_PORT,
    browse: bool = True,
    studio_dir: Path | None = None,
    test_operations: bool = False,
) -> None:
    """Open the Studio that runs for ``workspace``, or serve it until it is told to quit.

    Raises:
        StudioError: neither could be done; the message gives the reason and the log's path.
    """
    log = _log_file()
    try:
        instance = Instance(workspace)
        found = instance.claim()
        if not isinstance(found, Claim):
            _show(found, browse, say)
            return
        try:
            with listening_socket(port) as sock:
                _serve(
                    instance,
                    workspace,
                    sock,
                    studio_dir=studio_dir,
                    test_operations=test_operations,
                    browse=browse,
                    log=log,
                    say=say,
                )
        finally:
            found.release()
    except Exception as error:
        where = ""
        if log is not None:
            with log.open("a", encoding="utf-8") as stream:
                traceback.print_exc(file=stream)
            where = f"\nThe log is {log}"
        raise StudioError(f"ORSS Studio did not start: {error}{where}") from error
