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
    "build": "Comes with ORSS; `orss data get NAME` builds it here with your own HITRAN key",
    "manual": "Fetch these yourself",
}
_JSON = typer.Option("--json", help="Print the result as JSON for machines.")
_YES = typer.Option("--yes", "-y", help="Do not ask first.")
_NAME = typer.Argument(help="A name from `orss data list`.")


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


def _lines(found: tuple[DataStatus, ...]) -> list[str]:
    lines = []
    for kind in ("fetch", "build", "manual"):
        of_kind = [s for s in found if s.kind == kind]
        if not of_kind:
            continue
        lines.append(_HEADINGS[kind])
        for status in of_kind:
            size = "" if status.bytes is None else f"  {_mb(status.bytes)}"
            state = _STATE[status.state]
            if status.kind == "manual" and status.in_use is not None:
                state = "in use from elsewhere"
            lines.append(f"  {status.name}  {state}{size}  {status.title}")
            lines.append(f"      for: {status.purpose}")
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
        typer.echo(
            "`orss run` and `orss serve` find it without a setting; restart a server that is "
            "running."
        )


def add_data_commands(data_app: typer.Typer, catalogue: Catalogue | None) -> None:
    """Add ``list``, ``get``, ``import`` and ``remove``."""

    @data_app.command("list")
    def list_command(as_json: Annotated[bool, _JSON] = False) -> None:
        """What ORSS can use, what is there, its size and licence."""

        def work() -> None:
            from orss.services.data import list_data

            found = list_data(catalogue)
            if as_json:
                typer.echo(json.dumps([_as_dict(s) for s in found], indent=2))
            else:
                for line in _lines(found):
                    typer.echo(line)

        _run(work)

    @data_app.command("get")
    def get_command(
        name: Annotated[str, _NAME],
        yes: Annotated[bool, _YES] = False,
        as_json: Annotated[bool, _JSON] = False,
    ) -> None:
        """Download a data set, after saying from where, how much and under what licence."""

        def work() -> None:
            from orss.services.data import get_data, plan_install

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
