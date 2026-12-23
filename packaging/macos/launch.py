"""What a double-click on ORSS.app does (run by the stub with the application's Python).

It starts ``orss studio`` in a process of its own, waits until the browser was opened, and ends.
The Studio goes on until Quit in the Studio; a second double-click runs this again, and
``orss studio`` then opens the running one. So the application never sits in the Dock. A start
that fails is told in a dialog, with the path of the log.

Test hooks: ``ORSS_APP_DIALOG_FILE`` writes dialogs to that file instead of showing them,
``ORSS_APP_NO_BROWSER`` opens no browser.

Only the standard library.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path

#: The same start as the launchers of the folder.
CODE = "import sys; sys.argv[0] = 'orss'; from orss.cli.main import main; main()"
OPENED = "ORSS Studio is open in your browser"
ADDRESS = "Open ORSS Studio at"
#: The stub shows no dialog of its own after this status.
TOLD = 3
#: A first start on a slow machine takes under a minute.
LIMIT_S = 180.0
_MAX_LOG_BYTES = 1 << 20
#: Studios left running: held, so that Python does not warn of them while it ends.
_LEFT: list[subprocess.Popen[bytes]] = []
_DIALOG = (
    "on run argv",
    'display dialog (item 1 of argv) with title "ORSS" buttons {"OK"} '
    "default button 1 with icon caution",
    "end run",
)
MOVE = (
    "Move ORSS to your Applications folder first, then open it there. It cannot run from a "
    "disk image or from the folder a download is opened in: its jobs need a place that stays."
)


def show(sentence: str, environ: Mapping[str, str] = os.environ) -> None:
    if file := environ.get("ORSS_APP_DIALOG_FILE"):
        with Path(file).open("a", encoding="utf-8") as out:
            out.write(sentence + "\n")
        return
    words = [word for line in _DIALOG for word in ("-e", line)]
    subprocess.run(["/usr/bin/osascript", *words, sentence], check=False)  # noqa: S603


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


def open_log(home: Path) -> Path:
    log = home / "Library" / "Logs" / "ORSS" / "app.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    if log.is_file() and log.stat().st_size > _MAX_LOG_BYTES:
        log.replace(log.with_suffix(".log.old"))
    log.touch(mode=0o600)
    return log


def _new_lines(log: Path, offset: int) -> str:
    with log.open("rb") as stream:
        stream.seek(offset)
        return stream.read().decode("utf-8", "replace")


def _end(child: subprocess.Popen[bytes]) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(child.pid, signal.SIGKILL)
    child.wait(timeout=30)


def start(
    command: list[str],
    environ: Mapping[str, str],
    home: Path,
    tell: Callable[[str], None],
    *,
    limit_s: float = LIMIT_S,
) -> int:
    """Run ``command`` (``orss studio``) and wait for it to open the browser. The exit status
    of the application: 0, or :data:`TOLD` after a dialog."""
    try:
        log = open_log(home)
        offset = log.stat().st_size
        out = log.open("ab")
    except OSError as error:
        tell(f"ORSS cannot start: it cannot write its log in Library/Logs/ORSS ({error}).")
        return TOLD
    with out:
        child = subprocess.Popen(  # noqa: S603 - our own Python
            command,
            env=clean_environment(environ),
            cwd=home,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=out,
            start_new_session=True,
        )
    end = time.monotonic() + limit_s
    while True:
        ended = child.poll()
        said = _new_lines(log, offset)
        if ended is None and (OPENED in said or ADDRESS in said):
            _LEFT.append(child)
        if OPENED in said:
            return 0
        if ADDRESS in said and (at := said.partition(ADDRESS)[2].split()):
            if not environ.get("ORSS_APP_NO_BROWSER"):
                tell(f"ORSS is running but no browser could be opened. Open this address: {at[0]}")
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
    command = [str(python), "-I", "-B", "-u", "-c", CODE, "studio", *words]
    return start(command, os.environ, home, show)


if __name__ == "__main__":
    sys.exit(main())
