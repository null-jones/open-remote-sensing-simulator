"""``python -m validation.report``: run the L1 validation tests and write a report.

Exit code 0 if every test that was run passed, 1 if any failed or could not run, 2 for a
wrong command line.
"""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import orss
from validation.l1 import cases
from validation.l1.checks import RenderFunction
from validation.l1.path_histories import VERTICES, PathHistoryRenderer
from validation.report.entries import ALL, QUICK, Entry
from validation.report.model import Level, Report, Row
from validation.report.render import write
from validation.report.run import RENDERS, REPO, run_entries

DEFAULT_SEED = 1
_OUTPUTS = ("report.md", "report.html", "report.json")


def verdict(rows: Sequence[Row], total: int) -> str:
    """One sentence with the number of tests passed and failed."""
    failed = [r.id for r in rows if r.status != "pass"]
    passed = len(rows) - len(failed)
    start = f"Partial run ({len(rows)} of {total} tests): " if len(rows) < total else ""
    if failed:
        return (
            f"{start}FAILED: {len(failed)} of {len(rows)} tests failed ({', '.join(failed)}) "
            f"and {passed} passed."
        )
    return f"{start}PASSED: all {passed} tests run agree with their expected values, 0 failed."


def select(names: Sequence[str], quick: bool) -> list[Entry]:
    """The tests to run, in their fixed order. A name is a test id or a case name."""
    if quick:
        return [e for e in ALL if e.id in QUICK]
    if not names:
        return list(ALL)
    chosen: set[str] = set()
    for name in names:
        found = [e for e in ALL if name == e.id or (e.check is None and e.build().name == name)]
        if not found:
            raise ValueError(f"unknown case {name!r}; use one of: " + ", ".join(e.id for e in ALL))
        chosen.update(e.id for e in found)
    return [e for e in ALL if e.id in chosen]


def _git() -> tuple[str, bool | None]:
    git = shutil.which("git")
    if git is None:
        return "unknown", None

    def run(*args: str) -> str:
        return subprocess.run(  # noqa: S603 - fixed arguments, no shell
            [git, *args], cwd=REPO, capture_output=True, text=True, check=True, timeout=60
        ).stdout.strip()

    try:
        return run("rev-parse", "HEAD"), bool(run("status", "--porcelain"))
    except (OSError, subprocess.SubprocessError):
        return "unknown", None


def _platform() -> dict[str, str]:
    facts = {
        "system": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "python": platform.python_version(),
    }
    for package in ("numpy", "scipy", "embreex"):
        try:
            facts[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            facts[package] = "not installed"
    return facts


def _settings(renderer: RenderFunction) -> dict[str, str]:
    more = [f"{e.id} {e.renders}" for e in ALL if e.check and e.renders != RENDERS]
    more += [
        f"{e.id} {e.build().renders}" for e in ALL if not e.check and e.build().renders != RENDERS
    ]
    renders = {"independent renders per test": f"{RENDERS} (except {', '.join(more)})"}
    if not isinstance(renderer, PathHistoryRenderer):
        return {"renderer": f"replaced by {type(renderer).__name__}", **renders}
    facts = {
        "renderer": "orss path histories",
        "samples per pixel": str(renderer.samples),
        **renders,
        "most reflections per path": str(VERTICES),
        "stratified pixel positions": "yes" if renderer.stratify_pixels else "no",
    }
    try:
        # a case with objects: without any there is nothing to cast rays at
        built = renderer.renderer(cases.tilted_plate().with_vertices(VERTICES), 0)
        facts["ray caster"] = built.intersector.name
        facts["roulette"] = (
            f"from reflection {built.settings.roulette_from}, "
            f"survival {built.settings.roulette_survival:g}"
        )
    except Exception as error:  # the tests report the same failure one by one
        facts["ray caster"] = f"unavailable ({type(error).__name__})"
    return facts


def build(
    entries: Sequence[Entry],
    renderer: RenderFunction,
    root_seed: int,
    directory: Path,
    command: str,
) -> Report:
    """Run the tests and put the report together (figures are written into ``directory``)."""
    figures_dir = directory / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    # nothing from an earlier run may survive to be read as this one's
    for name in _OUTPUTS:
        (directory / name).unlink(missing_ok=True)
    for entry in ALL:
        for name in (f"{entry.id}.png", f"{entry.id}_sky.png"):
            (figures_dir / name).unlink(missing_ok=True)
    commit, dirty = _git()
    date = datetime.now(UTC).isoformat(timespec="seconds")
    started = time.perf_counter()
    rows = run_entries(entries, renderer, root_seed, figures_dir)
    failed = sum(r.status != "pass" for r in rows)
    ran = {e.id for e in entries}
    return Report(
        date=date,
        orss_version=orss.__version__,
        git_commit=commit,
        git_dirty=dirty,
        platform=_platform(),
        settings=_settings(renderer),
        root_seed=root_seed,
        command=command,
        partial=len(rows) < len(ALL),
        tests_total=len(ALL),
        tests_run=len(rows),
        passed=len(rows) - failed,
        failed=failed,
        not_run=[e.id for e in ALL if e.id not in ran],
        verdict=verdict(rows, len(ALL)),
        levels=[Level(level="L1", title="closed-form radiometry and consistency", rows=rows)],
        seconds=round(time.perf_counter() - started, 1),
    )


def main(argv: Sequence[str] | None = None, renderer: RenderFunction | None = None) -> int:
    """Run the command; ``renderer`` replaces the real one (for tests)."""
    parser = argparse.ArgumentParser(prog="python -m validation.report", description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO / "out" / "validation", help="directory")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--quick", action="store_true", help="a few cheap tests only")
    which.add_argument("--case", action="append", default=[], metavar="NAME", help="repeatable")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="root seed")
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be 0 or more")
    try:
        entries = select(args.case, args.quick)
    except ValueError as error:
        parser.error(str(error))
    options = ["--quick"] if args.quick else [f"--case {name}" for name in args.case]
    if args.seed != DEFAULT_SEED:
        options.append(f"--seed {args.seed}")
    command = "mise run validate" + (" -- " + " ".join(options) if options else "")
    report = build(entries, renderer or PathHistoryRenderer(), args.seed, args.out, command)
    write(report, args.out)
    sys.stdout.write(f"{report.verdict}\nReport: {args.out / 'report.html'}\n")
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
