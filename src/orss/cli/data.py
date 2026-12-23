"""``orss data``: the command line of :mod:`orss.services.data`."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from orss.cli.progress import ProgressLine

if TYPE_CHECKING:
    from orss.services.data import Catalogue, DataProgress, DataStatus

__all__ = ["add_data_commands"]

_STATE = {
    "installed": "there",
    "partial": "partly there",
    "missing": "missing",
    "included": "included with ORSS",
    "elsewhere": "in use from elsewhere",
}
_HEADINGS = {
    "fetch": "Fetched by `orss data get`",
    "build": "Comes with ORSS; `orss data get NAME --build` builds it with your own HITRAN key",
    "manual": "Fetch these yourself",
}
_JSON = typer.Option("--json", help="Print the result as JSON for machines.")
_YES = typer.Option("--yes", "-y", help="Do not ask first.")
_NAME = typer.Argument(help="A name from `orss data list`.")
_SOME_NAME = typer.Argument(help="A name from `orss data list`; without one, all that is missing.")


_BUILD = typer.Option(
    "--build", help="Build the gas table here with your own HITRAN key (about 30 minutes)."
)


_LONG = typer.Option("--long", "-l", help="Also folders, licences, notices and what is in use.")


_IMPORT_HINT = "Or fetch the files on another computer and use `orss data import`."


def _mb(size: int) -> str:
    return f"{size / 1e6:.1f} MB"


def _as_dict(status: DataStatus) -> dict[str, object]:
    found = {f.name: getattr(status, f.name) for f in dataclasses.fields(status)}
    found["files"] = [f.model_dump() for f in status.files]
    return found


def _status(catalogue: Catalogue | None, name: str) -> DataStatus:
    from orss.services.data import list_data, load_catalogue

    (catalogue or load_catalogue()).get(name)  # says what is wrong with an unknown name
    return next(s for s in list_data(catalogue) if s.name == name)


def _state(status: DataStatus) -> str:
    """The state in words; what was installed and is taken from there reads "in use"."""
    if status.kind == "manual" and status.in_use is not None:
        return "in use from elsewhere"
    taken = status.state == "installed" and status.path is not None and status.in_use is not None
    if taken and Path(str(status.in_use)).is_relative_to(str(status.path)):
        return "in use"
    return _STATE[status.state]


def _short_lines(found: tuple[DataStatus, ...]) -> list[str]:
    """One line per entry: name, state, size and what it is for."""
    lines = []
    for s in found:
        size = "" if s.bytes is None else _mb(s.bytes)
        optional = " (optional)" if s.optional else ""
        lines.append(f"{s.name:<12}  {_state(s):<21}  {size:>8}  {s.purpose}{optional}")
    return [*lines, "`orss data list --long` shows folders, licences and what is in use."]


def _long_lines(found: tuple[DataStatus, ...]) -> list[str]:
    lines = []
    for kind in ("fetch", "build", "manual"):
        of_kind = [s for s in found if s.kind == kind]
        if not of_kind:
            continue
        lines.append(_HEADINGS[kind])
        for status in of_kind:
            size = "" if status.bytes is None else f"  {_mb(status.bytes)}"
            state = _state(status)
            lines.append(f"  {status.name}  {state}{size}  {status.title}")
            lines.append(f"      for: {status.purpose}")
            if status.optional:
                lines.append(
                    "      optional: no normal run needs it, and `get` without a name skips it"
                )
            if status.in_use is not None:
                lines.append(f"      in use: {status.in_use} ({status.in_use_from})")
            if kind != "manual":
                lines.append(f"      licence: {status.licence}")
                if status.notice:
                    lines.append(f"      notice: {status.notice}")
                lines.append(f"      data folder: {status.path}")
            else:
                lines.append(f"      from: {status.page}")
                lines.append(f"      terms: {status.licence}")
                if status.path is not None:
                    lines.append(f"      put it at: {status.path}")
    return lines


def _confirm(question: str, nothing: str) -> None:
    """Ask; exit 1 saying ``nothing`` unless the answer is yes."""
    try:
        yes = typer.confirm(question, err=True)
    except typer.Abort:
        typer.echo(f"\nno answer (not a terminal?); {nothing}. Add --yes to go on", err=True)
        raise typer.Exit(code=1) from None
    if not yes:
        typer.echo(nothing, err=True)
        raise typer.Exit(code=1)


def _run(work: Callable[[], None]) -> None:
    """Exit 1 for a name that is wrong, 2 for a failure, 130 when stopped with Ctrl+C."""
    from orss.errors import DataError, UnknownDataError

    try:
        work()
    except UnknownDataError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    except (DataError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        if getattr(exc, "reason", "") == "unreachable":
            typer.echo(_IMPORT_HINT, err=True)
        raise typer.Exit(code=2) from None
    except KeyboardInterrupt:
        typer.echo("\ninterrupted; what was downloaded is kept, run again to go on", err=True)
        raise typer.Exit(code=130) from None


def _progress() -> tuple[Callable[[DataProgress], None], ProgressLine]:
    console_line = ProgressLine(
        lambda text: typer.echo(text, nl=False, err=True),
        terminal=typer.get_text_stream("stderr").isatty(),
    )

    def show(progress: DataProgress) -> None:
        # one stage for each file, so that a log has a few lines
        share = progress.done_bytes / progress.total_bytes
        console_line(share, progress.file)

    return show, console_line


def _finish(status: DataStatus, as_json: bool, *, installed: bool) -> None:
    if as_json:
        typer.echo(json.dumps(_as_dict(status), indent=2))
    else:
        where = f"in {status.path}"
        said = f"Installed {status.name}" if installed else f"{status.name} is already"
        typer.echo(f"{said} {where}")
        typer.echo("`orss run` and `orss serve` find it without a setting; a running server too.")


def _get_many(
    catalogue: Catalogue | None, name: str | None, *, yes: bool, as_json: bool, build: bool
) -> None:
    """Everything missing, or one thing that is built here. Exit 2 if anything failed."""
    from orss.services.data_setup import (
        SetupProgress,
        data_listing,
        fetch_data,
        plan_setup,
    )

    names = None if name is None else [name]
    plan = plan_setup(names, catalogue, build=build)
    # a gas table that is not here is not built unasked
    lacking = [
        s
        for s in data_listing(catalogue)
        if s.kind == "build" and s.state in ("missing", "partial")
    ]
    for status in plan:
        typer.echo(f"{status.name}: {status.title}", err=True)
        typer.echo(f"  from: {status.page}", err=True)
        typer.echo(f"  terms: {status.licence}", err=True)
        size = (
            f"about {_mb(status.bytes or 0)}" if status.kind == "build" else _mb(status.bytes or 0)
        )
        time = f", about {status.minutes} minutes to build" if status.kind == "build" else ""
        typer.echo(f"  size: {size}{time}", err=True)
    if plan:
        total = sum((s.bytes or 0) - (s.present_bytes if s.kind == "fetch" else 0) for s in plan)
        typer.echo(f"total to fetch: {_mb(max(total, 0))}", err=True)
        if not yes:
            _confirm("Get them?" if len(plan) > 1 else "Get it?", "nothing was fetched")
    elif not as_json:
        typer.echo("Everything ORSS can fetch is here.")
    show = ProgressLine(
        lambda text: typer.echo(text, nl=False, err=True),
        terminal=typer.get_text_stream("stderr").isatty(),
    )

    def progress(p: SetupProgress) -> None:
        show(p.fraction, p.text)

    try:
        done = fetch_data(names, catalogue, progress=progress, build=build)
    finally:
        show.clear()
    if as_json:
        typer.echo(json.dumps([dataclasses.asdict(i) for i in done.items], indent=2))
    else:
        for item in done.items:
            said = {"fetched": "installed", "present": "already here"}.get(
                item.outcome, item.outcome
            )
            typer.echo(f"{item.name}: {said}")
            if item.detail:
                typer.echo(f"  {item.detail}")
        if name is None and lacking:
            typer.echo(
                f"Not included, and not fetched: {', '.join(s.title for s in lacking)}. "
                f"`orss data get {lacking[0].name} --build` builds it."
            )
        if done.items and done.ok:
            typer.echo(
                "`orss run` and `orss serve` find it without a setting; a running server too."
            )
    if any(i.reason == "unreachable" for i in done.items):
        typer.echo(_IMPORT_HINT, err=True)
    if not done.ok:
        typer.echo("Run the same command again to go on with what failed.", err=True)
        raise typer.Exit(code=2)


def add_data_commands(data_app: typer.Typer, catalogue: Catalogue | None) -> None:
    """Add ``list``, ``get``, ``import`` and ``remove``."""

    @data_app.command("list")
    def list_command(
        as_json: Annotated[bool, _JSON] = False, long: Annotated[bool, _LONG] = False
    ) -> None:
        """What ORSS can use, what is there, its size and licence."""

        def work() -> None:
            from orss.services.data import list_data

            found = list_data(catalogue)
            if as_json:
                typer.echo(json.dumps([_as_dict(s) for s in found], indent=2))
            else:
                for line in (_long_lines if long else _short_lines)(found):
                    typer.echo(line)

        _run(work)

    @data_app.command("get")
    def get_command(
        name: Annotated[str | None, _SOME_NAME] = None,
        yes: Annotated[bool, _YES] = False,
        as_json: Annotated[bool, _JSON] = False,
        build: Annotated[bool, _BUILD] = False,
    ) -> None:
        """Get data, after saying what, from where, how much and under what terms."""

        def work() -> None:
            from orss.errors import UnknownDataError
            from orss.services.data import get_data, load_catalogue, plan_install

            entries = (catalogue or load_catalogue()).built
            if build and name not in {b.name for b in entries}:
                raise UnknownDataError("--build needs the name of data ORSS can build: gas-table")
            if name is None or build or name in {b.name for b in entries if b.ready is None}:
                _get_many(catalogue, name, yes=yes, as_json=as_json, build=build)
                return
            status = _status(catalogue, name)
            # by checksum, not by size: nothing is downloaded that was not asked about
            plan = plan_install(name, catalogue)
            if plan.needed:
                typer.echo(f"{status.title}: {status.purpose}", err=True)
                typer.echo(f"from: {status.page}", err=True)
                for file in status.files:
                    typer.echo(f"  {file.file}: {file.licence}", err=True)
                typer.echo("citations: orss data list --json", err=True)
                if plan.replaces:
                    typer.echo(f"replaces: {', '.join(plan.replaces)}", err=True)
                typer.echo(f"size: {_mb(status.bytes or 0)}, {_mb(plan.fetch_bytes)} to fetch",
                           err=True)  # fmt: skip
                typer.echo(f"goes to: {plan.path}", err=True)
                if not yes:
                    _confirm("Download?", "nothing was downloaded")
            show, line = _progress()
            try:
                done = get_data(name, catalogue, progress=show)
            finally:
                line.clear()
            _finish(done, as_json, installed=plan.needed)

        _run(work)

    @data_app.command("import")
    def import_command(
        name: Annotated[str, _NAME],
        path: Annotated[Path, typer.Argument(help="The folder holding the set's files.")],
        yes: Annotated[bool, _YES] = False,
        as_json: Annotated[bool, _JSON] = False,
    ) -> None:
        """Install a data set from files fetched on another computer, with the same checks."""

        def work() -> None:
            from orss.services.data import import_data, plan_install

            plan = plan_install(name, catalogue)
            if plan.replaces:
                typer.echo(f"replaces: {', '.join(plan.replaces)}", err=True)
                typer.echo(f"in: {plan.path}", err=True)
                if not yes:
                    _confirm("Replace?", "nothing was installed")
            show, line = _progress()
            try:
                done = import_data(name, path, catalogue, progress=show)
            finally:
                line.clear()
            _finish(done, as_json, installed=plan.needed)

        _run(work)

    @data_app.command("remove")
    def remove_command(
        name: Annotated[str, _NAME],
        yes: Annotated[bool, _YES] = False,
        as_json: Annotated[bool, _JSON] = False,
    ) -> None:
        """Delete what was fetched or imported of a data set; other files are kept."""

        def work() -> None:
            from orss.services.data import plan_removal, remove_data

            plan = plan_removal(name, catalogue)
            if plan.removed and not yes:
                _confirm(f"Delete {name} from {plan.path}?", "nothing was deleted")
            done = remove_data(name, catalogue) if plan.removed else plan
            removed = done.removed if plan.removed else ()
            if as_json:
                found = {"name": name, "removed": list(removed), "kept": list(done.kept)}
                typer.echo(json.dumps(found, indent=2))
                return
            typer.echo(
                f"deleted {len(removed)} file(s) of {name}"
                if removed
                else f"nothing of {name} is installed in {plan.path}"
            )
            if done.kept:
                typer.echo(f"kept in {plan.path}, not installed by ORSS: {', '.join(done.kept)}")

        _run(work)
