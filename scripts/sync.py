"""`mise run setup`: sync the locked environment with a renderer and the measured-sun reader.

`uv sync` is exact: it removes what it was not asked for. So the extras asked for are
``render`` and ``solar``, and any other extra that is already installed (somebody ran
``uv sync --extra gas-table``), which keeps them and brings them to the locked versions.
``core`` is left to scripts/rust.py. On a platform for which the lock file has no wheel of a
renderer package, that package is left out and said so, and setup goes on.

`mise run setup-slim` is the base environment alone. Only the standard library is used.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from collections.abc import Callable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALWAYS = ("render", "solar")
#: left out where they have no wheel; drjit is Mitsuba's, and Mitsuba is no use without it
RENDERERS = {"embreex": ("embreex",), "mitsuba": ("mitsuba",), "drjit": ("mitsuba", "drjit")}
_NO_WHEEL = re.compile(
    r"Distribution `([A-Za-z0-9_.-]+)==[^`]*`\s+can't be installed because it doesn't have "
    r"a source distribution or wheel"
)

Run = Callable[[Sequence[str], bool], "subprocess.CompletedProcess[str]"]


def _name(requirement: str) -> str:
    found = re.match(r"[A-Za-z0-9_.-]+", requirement)
    return (found.group() if found else requirement).lower().replace("_", "-")


def installed(environment: Path) -> set[str]:
    """The names of the distributions installed in the virtual environment ``environment``."""
    folders = [*environment.glob("lib/python*/site-packages"), environment / "Lib/site-packages"]
    return {
        _name(info.name.split("-")[0]) for folder in folders for info in folder.glob("*.dist-info")
    }


def wanted_extras(root: Path) -> list[str]:
    """:data:`ALWAYS`, and each other extra with a package of its own already installed."""
    project = tomllib.loads((root / "pyproject.toml").read_text("utf-8"))["project"]
    have = installed(root / ".venv")
    kept = [
        extra
        for extra, requirements in project.get("optional-dependencies", {}).items()
        if extra not in (*ALWAYS, "core") and have & {_name(r) for r in requirements}
    ]
    return [*ALWAYS, *kept]


def _run(command: Sequence[str], capture: bool) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - uv with arguments from the project's own files
        list(command), cwd=ROOT, capture_output=capture, text=True, check=False
    )


def _say(text: str) -> None:
    sys.stdout.write(f"setup: {text}\n")
    sys.stdout.flush()


def sync(root: Path = ROOT, run: Run = _run) -> int:
    """Sync the environment of ``root``; returns uv's exit code."""
    command = ["uv", "sync", "--locked"]
    for extra in wanted_extras(root):
        command += ["--extra", extra]
    left_out: list[str] = []
    while True:
        # a dry run first: it names a package without a wheel before anything is changed
        tried = run([*command, "--dry-run"], True)
        found = _NO_WHEEL.search(tried.stderr) if tried.returncode else None
        missing = RENDERERS.get(_name(found.group(1))) if found else None
        if missing is None or set(missing) <= set(left_out):
            break
        for package in missing:
            if package not in left_out:
                left_out.append(package)
                command += ["--no-install-package", package]
    done = run(command, False)
    if done.returncode:
        return done.returncode
    if {"embreex", "mitsuba"} <= set(left_out):
        _say(
            "no renderer: neither Embree nor Mitsuba has a wheel for this platform, so ORSS "
            "cannot simulate here; everything else works"
        )
    elif left_out:
        other = "Mitsuba" if "embreex" in left_out else "Embree"
        _say(f"{left_out[0]} has no wheel for this platform; the renderer is {other}")
    return 0


if __name__ == "__main__":
    raise SystemExit(sync())
