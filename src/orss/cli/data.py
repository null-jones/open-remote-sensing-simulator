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

_STATE = {"installed": "there", "partial": "partly there", "missing": "missing"}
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
    for kind, heading in (("fetch", "Fetched by `orss data get NAME`"), ("manual", "")):
        lines.append(heading or "Fetch these yourself")
        for status in (s for s in found if s.kind == kind):
            size = "" if status.bytes is None else f"  {_mb(status.bytes)}"
            lines.append(f"  {status.name}  {_STATE[status.state]}{size}  {status.title}")
            lines.append(f"      for: {status.purpose}")
            if kind == "fetch":
                lines.append(f"      licence: {status.licence}")
                lines.append(f"      in: {status.path}")
            else:
                lines.append(f"      from: {status.page}")
                lines.append(f"      terms: {status.licence}")
    return lines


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


def _finish(status: DataStatus, as_json: bool, verb: str) -> None:
    if as_json:
        typer.echo(json.dumps(_as_dict(status), indent=2))
    else:
        typer.echo(f"{verb} {status.name} in {status.path}")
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
            from orss.services.data import bytes_to_fetch, get_data

            status = _status(catalogue, name)
            # by checksum, not by size: nothing is downloaded that was not asked about
            missing = bytes_to_fetch(name, catalogue)
            if missing:
                typer.echo(f"{status.title}: {status.purpose}", err=True)
                typer.echo(f"from: {status.page}", err=True)
                typer.echo(f"size: {_mb(status.bytes or 0)}, {_mb(missing)} to fetch", err=True)
                typer.echo(f"goes to: {status.path}", err=True)
                typer.echo("licence and citation of each file:", err=True)
                for file in status.files:
                    typer.echo(f"  {file.file}: {file.licence}", err=True)
                    typer.echo(f"    cite: {file.citation}", err=True)
                if not yes and not typer.confirm("Download?", err=True):
                    typer.echo("nothing was downloaded", err=True)
                    raise typer.Exit(code=1)
            show, line = _progress()
            try:
                done = get_data(name, catalogue, progress=show)
            finally:
                line.clear()
            _finish(done, as_json, "Installed" if missing else "Already")

        _run(work)

    @data_app.command("import")
    def import_command(
        name: Annotated[str, _NAME],
        path: Annotated[Path, typer.Argument(help="The folder holding the set's files.")],
        as_json: Annotated[bool, _JSON] = False,
    ) -> None:
        """Install a data set from files fetched on another computer, with the same checks."""

        def work() -> None:
            from orss.services.data import import_data

            show, line = _progress()
            try:
                done = import_data(name, path, catalogue, progress=show)
            finally:
                line.clear()
            _finish(done, as_json, "Installed")

        _run(work)

    @data_app.command("remove")
    def remove_command(
        name: Annotated[str, _NAME],
        yes: Annotated[bool, _YES] = False,
        as_json: Annotated[bool, _JSON] = False,
    ) -> None:
        """Delete a data set that was fetched or imported."""

        def work() -> None:
            from orss.services.data import remove_data

            status = _status(catalogue, name)
            if not yes and not typer.confirm(f"Delete {name} from {status.path}?", err=True):
                typer.echo("nothing was deleted", err=True)
                raise typer.Exit(code=1)
            removed = remove_data(name, catalogue)
            if as_json:
                typer.echo(json.dumps({"name": name, "removed": list(removed)}, indent=2))
            else:
                typer.echo(f"deleted {len(removed)} file(s) of {name}")

        _run(work)
