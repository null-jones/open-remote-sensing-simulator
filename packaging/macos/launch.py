"""What a double-click on ORSS.app does (run by the stub with the application's Python).

It starts ``orss studio`` in a process of its own, waits until the browser was opened, and ends.
The Studio goes on until Quit in the Studio; a second double-click runs this again, and
``orss studio`` then opens the running one. So the application never sits in the Dock. A start
that fails is told in a dialog, with the path of its log. When a Studio of another version is
running, ``orss studio`` asks what to do with it and a dialog puts the question.

Each start writes a log of its own, so that two starts never read each other's lines.

Test hooks: ``ORSS_APP_DIALOG_FILE`` writes dialogs to that file instead of showing them,
``ORSS_APP_ANSWER`` is then the button chosen where there are two, ``ORSS_APP_NO_BROWSER`` opens
no browser.

Only the standard library.
"""

from __future__ import annotations

import contextlib
import os
import re
import signal
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Mapping
from pathlib import Path

#: The same start as the launchers of the folder.
CODE = "import sys; sys.argv[0] = 'orss'; from orss.cli.main import main; main()"
OPENED = "ORSS Studio is open in your browser"
ADDRESS = "Open ORSS Studio at"
#: The line ``orss studio`` writes to ask about a running Studio of another version; the
#: sentence for the user follows it. The answer is read from its standard input.
QUESTION = "ORSS asks: "
#: The answer on standard input that replaces the running one.
YES = "yes"
QUIT_OLD = "Quit the old one"
#: The stub shows no dialog of its own after this status.
TOLD = 3
#: A first start on a slow machine takes under a minute. The time an open question waits for
#: its answer does not count.
LIMIT_S = 180.0
#: The logs of the last starts that are kept.
KEPT_LOGS = 10
#: Studios left running: held, so that Python does not warn of them while it ends.
_LEFT: list[subprocess.Popen[bytes]] = []
_DIALOG = (
    "on run argv",
    'display dialog (item 1 of argv) with title "ORSS" buttons {"OK"} '
    "default button 1 with icon caution",
    "end run",
)
_CHOICE = (
    "on run argv",
    'set answer to display dialog (item 1 of argv) with title "ORSS" '
    f'buttons {{"Cancel", "{QUIT_OLD}"}} default button "Cancel" cancel button "Cancel" '
    "with icon caution",
    "return button returned of answer",
    "end run",
)
MOVE = (
    "Move ORSS to your Applications folder first, then open it there. It cannot run from a "
    "disk image or from the folder a download is opened in: its jobs need a place that stays. "
    "If it is already there, move it to the Desktop and back with Finder, then open it again."
)


def show(sentence: str, environ: Mapping[str, str] = os.environ) -> None:
    if file := environ.get("ORSS_APP_DIALOG_FILE"):
        with Path(file).open("a", encoding="utf-8") as out:
            out.write(sentence + "\n")
        return
    words = [word for line in _DIALOG for word in ("-e", line)]
    subprocess.run(["/usr/bin/osascript", *words, sentence], check=False)  # noqa: S603


def choose(sentence: str, environ: Mapping[str, str] = os.environ) -> bool:
    """Put ``sentence`` with the buttons Cancel and "Quit the old one"; True for the second.
    Cancel, the Escape key and a dialog that cannot be shown are all False."""
    if file := environ.get("ORSS_APP_DIALOG_FILE"):
        with Path(file).open("a", encoding="utf-8") as out:
            out.write(sentence + "\n")
        return environ.get("ORSS_APP_ANSWER") == QUIT_OLD
    words = [word for line in _CHOICE for word in ("-e", line)]
    done = subprocess.run(  # noqa: S603 - our own words
        ["/usr/bin/osascript", *words, sentence], check=False, capture_output=True, text=True
    )
    return done.returncode == 0 and done.stdout.strip() == QUIT_OLD


def must_move(app: Path, statvfs: Callable[[Path], os.statvfs_result] = os.statvfs) -> bool:
    """Whether the application runs from where it cannot stay: macOS's "translocated" copy of a
    quarantined download, or a read-only volume such as the disk image."""
    if "/AppTranslocation/" in app.as_posix():
        return True
    return bool(statvfs(app).f_flag & os.ST_RDONLY)


def clean_environment(environ: Mapping[str, str]) -> dict[str, str]:
    """``environ`` without what would change which Python code runs."""
    drop = {
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONPLATLIBDIR",
        "PYTHONUSERBASE",
        "PYTHONEXECUTABLE",
        "PYTHONSTARTUP",
        "PYTHONPYCACHEPREFIX",
        "PYTHONWARNINGS",
        "PYTHONBREAKPOINT",
    }
    kept = {name: value for name, value in environ.items() if name not in drop}
    return {**kept, "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def log_folder(home: Path) -> Path:
    return home / "Library" / "Logs" / "ORSS"


def open_log(home: Path) -> tuple[Path, int]:
    """A new log for one start, and its descriptor, open for appending. Those beyond the last
    :data:`KEPT_LOGS` are removed. The names sort by the time of the start."""
    folder = log_folder(home)
    folder.mkdir(parents=True, exist_ok=True)
    now = time.time_ns()
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now // 1_000_000_000))
    log = folder / f"app-{stamp}-{now % 1_000_000_000:09d}-{os.getpid()}.log"
    descriptor = os.open(log, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_EXCL, 0o600)
    for old in sorted(folder.glob("app-*.log"))[:-KEPT_LOGS]:
        with contextlib.suppress(OSError):
            old.unlink()
    return log, descriptor


def _said(log: Path) -> str:
    try:
        return log.read_bytes().decode("utf-8", "replace")
    except OSError:  # removed by many later starts
        return ""


def _end(child: subprocess.Popen[bytes]) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(child.pid, signal.SIGKILL)
    child.wait(timeout=30)


def start(
    command: list[str],
    environ: Mapping[str, str],
    home: Path,
    tell: Callable[[str], None],
    ask: Callable[[str], bool] = lambda sentence: False,
    *,
    limit_s: float = LIMIT_S,
) -> int:
    """Run ``command`` (``orss studio``) and wait for it to open the browser. A question it
    writes (:data:`QUESTION`) is put with ``ask`` and answered on its standard input. The exit
    status of the application: 0, or :data:`TOLD` after a dialog."""
    try:
        log, descriptor = open_log(home)
    except OSError as error:
        tell(f"ORSS cannot start: it cannot write its log in Library/Logs/ORSS ({error}).")
        return TOLD
    try:
        child = subprocess.Popen(  # noqa: S603 - our own Python
            command,
            env=clean_environment(environ),
            cwd=home,
            stdin=subprocess.PIPE,
            stdout=descriptor,
            stderr=descriptor,
            start_new_session=True,
        )
    finally:
        os.close(descriptor)
    try:
        return _wait(child, log, environ, tell, ask, limit_s)
    finally:
        _close_input(child)


def _close_input(child: subprocess.Popen[bytes]) -> None:
    if child.stdin is not None:
        with contextlib.suppress(OSError):
            child.stdin.close()


def _answer(child: subprocess.Popen[bytes], yes: bool) -> None:
    if child.stdin is not None:
        with contextlib.suppress(OSError):  # it may have ended while the dialog was open
            child.stdin.write(f"{YES if yes else 'no'}\n".encode())
            child.stdin.flush()
    _close_input(child)


def _wait(
    child: subprocess.Popen[bytes],
    log: Path,
    environ: Mapping[str, str],
    tell: Callable[[str], None],
    ask: Callable[[str], bool],
    limit_s: float,
) -> int:
    end = time.monotonic() + limit_s
    asked = False
    while True:
        ended = child.poll()
        said = _said(log)
        # whole lines only: a line may be read while it is being written
        question = re.search(f"^{re.escape(QUESTION)}(.*)\n", said, re.MULTILINE)
        if question and not asked:
            asked = True
            _answer(child, ask(question.group(1)))
            end = time.monotonic() + limit_s
            continue
        address = re.search(re.escape(ADDRESS) + r"\s+(\S+)[ \t]*\r?\n", said)
        if ended is None and (OPENED in said or address):
            _LEFT.append(child)
        if OPENED in said:
            return 0
        if address:
            if not environ.get("ORSS_APP_NO_BROWSER"):
                tell(
                    "ORSS is running but no browser could be opened. Open this address: "
                    f"{address.group(1)}"
                )
                return TOLD
            return 0
        if ended is not None:
            if ended == 0:
                return 0
            errors = [line for line in said.splitlines() if line.startswith("error:")]
            why = f"\n\n{errors[-1].removeprefix('error:').strip()}" if errors else ""
            tell(f"ORSS could not start.{why}\n\nThe details are in the log: {log}")
            return TOLD
        if time.monotonic() > end:
            _end(child)
            tell(f"ORSS did not start within {limit_s:.0f} seconds. The log is {log}")
            return TOLD
        time.sleep(0.2)


def report(error: BaseException, home: Path) -> None:
    """Keep the traceback of a fault of this script where the stub's sentence points."""
    with contextlib.suppress(OSError):
        folder = log_folder(home)
        folder.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(folder / "error.log", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(descriptor, "a", encoding="utf-8") as stream:
            traceback.print_exception(error, file=stream)


def main(argv: list[str] | None = None) -> int:
    resources = Path(__file__).resolve().parent
    home = Path.home()
    if must_move(resources.parents[1]):
        show(MOVE)
        return TOLD
    python = resources / "orss" / "python" / "bin" / "python3"
    words = list(sys.argv[1:] if argv is None else argv)
    if os.environ.get("ORSS_APP_NO_BROWSER"):
        words.append("--no-browser")
    command = [str(python), "-I", "-B", "-u", "-c", CODE, "studio", "--replace-question", *words]
    return start(command, os.environ, home, show, choose)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        report(error, Path.home())
        raise
