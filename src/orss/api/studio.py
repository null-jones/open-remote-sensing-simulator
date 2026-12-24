"""Starting ``orss studio``, or opening the one that runs: the server around
:mod:`orss.services.studio`."""

import contextlib
import logging
import secrets
import socket
import threading
import time
import traceback
import webbrowser
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import orss
from orss._folders import log_dir
from orss.api import server
from orss.api.app import ServerSettings, create_app
from orss.services.find_data import use_found_data
from orss.services.material_library import warm_material_library
from orss.services.operations import register_user_operations
from orss.services.renderer_state import start_renderer_check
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
    quit_running,
    running_jobs_of,
)

__all__ = ["run_studio"]

_TEXT_BROWSERS = frozenset({"elinks", "links", "lynx", "w3m", "www-browser"})
"""They would take over the terminal the server logs to."""
_PRIVATE_CONTROLLERS = frozenset({"MacOSXOSAScript", "WindowsDefault"})
"""They do not put the address in a command line: macOS is told it on standard input, and on
Windows other users cannot read command lines. Every other one gets a forwarding page."""
_MAX_LOG_BYTES = 1 << 20
_QUIT_S = 30.0

Say = Callable[[str], None]
Ask = Callable[[str], bool]


def _browser() -> webbrowser.BaseBrowser | None:
    """The person's browser; ``None`` if there is none that leaves the terminal alone."""
    try:
        controller = webbrowser.get()
    except webbrowser.Error:
        return None
    return None if getattr(controller, "name", "") in _TEXT_BROWSERS else controller


def _open(instance: Instance, record: Record, say: Say) -> bool:
    """Open the Studio of ``record`` in a browser; False if it cannot be done."""
    controller = _browser()
    if controller is None:
        return False
    url = opening_url(record)
    private = type(controller).__name__ in _PRIVATE_CONTROLLERS
    page = None
    try:
        if not private:
            page = instance.forwarding_page(url)
            # Said first: some browsers are waited for until they are closed.
            say("If the browser cannot open ORSS, run `orss studio --print-address`.")
        opened = controller.open(url if page is None else page.as_uri())
    except (OSError, webbrowser.Error):
        opened = False
    if not opened:
        if page is not None:
            page.unlink(missing_ok=True)
        return False
    say(f"ORSS Studio is open in your browser, at http://{HOST}:{record.port}/")
    return True


def _print_address(record: Record, say: Say) -> None:
    say(f"Open ORSS Studio at\n  {opening_url(record, good_for_s=PRINTED_TICKET_S)}")


def _show(instance: Instance, record: Record, browse: bool, say: Say) -> None:
    if not (browse and _open(instance, record, say)):
        _print_address(record, say)


def _log_file() -> Path | None:
    """The log, or ``None`` if none can be written."""
    directory = log_dir()
    if directory is None:
        return None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "studio.log"
        if path.is_file() and path.stat().st_size > _MAX_LOG_BYTES:
            with contextlib.suppress(OSError):  # held by another ORSS on Windows
                path.replace(path.with_suffix(".log.old"))
        path.touch(mode=0o600)
        with path.open("a", encoding="utf-8"):
            pass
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
    record = Record(sock.getsockname()[1], secrets.token_urlsafe(32), orss.__version__)
    session = StudioSession(record)
    session.on_redeemed = lambda nonce: instance.sweep(used=nonce)
    register_user_operations()
    use_found_data(say, brief=True)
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
        shown = False
        while not runner.should_exit:
            if not shown and answers(record):
                # Apart: opening may last as long as the browser does.
                show = (instance, record, browse, say)
                threading.Thread(target=_show, args=show, daemon=True).start()
                shown = True
            instance.sweep()  # forwarding pages whose tickets expired unused
            time.sleep(1.0 if shown else 0.1)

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
        instance.sweep(every=True)
        if handler is not None:
            for name in ("uvicorn", "orss"):
                logging.getLogger(name).removeHandler(handler)
            handler.close()


def _replacement_question(record: Record, jobs: int | None) -> str:
    """What the application asks when a Studio of another version runs."""
    sentence = (
        f"ORSS {record.version or 'of an older version'} is still running; you opened ORSS "
        f"{orss.__version__}. To use this one, the running one has to quit."
    )
    if jobs is None:
        return f"{sentence} Any work still running in it will stop."
    if jobs:
        counted = "1 job" if jobs == 1 else f"{jobs} jobs"
        return f"{sentence} Work is running in it ({counted}) and will stop."
    return sentence


def _take_over(
    instance: Instance, record: Record, jobs: Literal["stop", "keep"], say: Say
) -> Claim | Record:
    """Quit the Studio of ``record`` and claim its place; its record if it did not quit."""
    # One that cannot be told to quit may have ended meanwhile: look once, then give up.
    wait_s = _QUIT_S if quit_running(record, jobs=jobs) else 0.0
    deadline = time.monotonic() + wait_s
    while True:
        # It still answers for a moment while it shuts down.
        found = instance.claim(waiting=say)
        if found != record or time.monotonic() >= deadline:
            return found
        time.sleep(0.2)


def _replace(
    instance: Instance, record: Record, *, say: Say, ask: Ask | None, confirm: Ask | None = None
) -> Claim | Record | None:
    """For a running Studio of another version: say so, offer to quit it and then take its
    place. Returns the claim if it quit, else its record.

    With ``confirm`` (the application) the question is one sentence and there is no third way:
    yes stops its jobs and takes its place, no returns ``None`` and nothing is opened.

    Raises:
        StudioError: it was to quit for ``confirm`` and did not.
    """
    if record.version == orss.__version__:
        return record
    old = record.version or "of an older version"
    if confirm is not None:
        if not confirm(_replacement_question(record, running_jobs_of(record))):
            return None
        found = _take_over(instance, record, "stop", say)
        if found == record:
            raise StudioError(
                f"ORSS {old} did not quit. Quit it under About in the Studio and open ORSS again."
            )
        return found
    say(f"ORSS {old} is still running; this is {orss.__version__}.")
    if ask is None:
        say("To use this one, quit that one under About in the Studio and start ORSS again.")
        return record
    if not ask("Quit it and start this one? Its running jobs go on."):
        return record
    found = _take_over(instance, record, "keep", say)
    if found == record:
        say("It did not quit.")
    return found


def run_studio(
    workspace: Path,
    *,
    say: Say,
    ask: Ask | None = None,
    confirm_replace: Ask | None = None,
    port: int = PREFERRED_PORT,
    browse: bool = True,
    print_address: bool = False,
    studio_dir: Path | None = None,
    test_operations: bool = False,
) -> None:
    """Open the Studio that runs for ``workspace``, or serve it until it is told to quit.

    Args:
        workspace: the workspace.
        say: tells the person a line, on their terminal.
        ask: asks them a yes-or-no question; ``None`` if nobody can answer.
        confirm_replace: for the application, which has no terminal: asked with one sentence
            whether to quit a running Studio of another version and take its place.
        port: the preferred port.
        browse: open a browser, else print the address.
        print_address: only print a fresh one-time address of the Studio that runs.
        studio_dir: the built Web Studio; found by itself if ``None``.
        test_operations: offer the ``test.*`` job operations.

    Raises:
        StudioError: neither could be done; the message gives the reason and the log's path.
    """
    log = _log_file()
    try:
        instance = Instance(workspace)
        found = instance.claim(waiting=say)
        if print_address:
            if isinstance(found, Claim):
                found.release()
                say("ORSS is not running. Start it with `orss studio`.")
            else:
                _print_address(found, say)
            return
        if isinstance(found, Record):
            replaced = _replace(instance, found, say=say, ask=ask, confirm=confirm_replace)
            if replaced is None:
                return
            found = replaced
        if isinstance(found, Record):
            _show(instance, found, browse, say)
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
            with contextlib.suppress(OSError):
                with log.open("a", encoding="utf-8") as stream:
                    traceback.print_exc(file=stream)
                where = f"\nThe log is {log}"
        raise StudioError(f"ORSS Studio did not start: {error}{where}") from error
