"""``orss disk``: what the runs, exports and data sets take, and removing one.

A thin adapter over :mod:`orss.services.disk_use`.
"""

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from orss._folders import workspace_dir

if TYPE_CHECKING:
    from orss.services.jobs import JobRunner
    from orss.services.projects import Workspace

__all__ = ["add_disk_commands"]

_WORKSPACE = typer.Option(help="Directory that holds the projects; ~/ORSS without it.")


def _opened(given: Path | None) -> "tuple[Workspace, JobRunner]":
    from orss.services.jobs import JobRunner
    from orss.services.projects import Workspace

    folder = given or (Path(env) if (env := os.environ.get("ORSS_WORKSPACE")) else workspace_dir())
    if folder is None or not folder.is_dir():
        raise typer.BadParameter("there is no workspace folder; give --workspace")
    workspace = Workspace(folder)
    return workspace, JobRunner.for_workspace(workspace)


def _size(count: int) -> str:
    return f"{count / 1e9:.1f} GB" if count >= 1e9 else f"{max(1, round(count / 1e6))} MB"


def _run(work: Callable[[], None]) -> None:
    from orss.errors import OrssError

    try:
        work()
    except OrssError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None


def add_disk_commands(app: typer.Typer) -> None:
    """Add ``list`` and ``delete``."""

    @app.command("list")
    def list_command(
        workspace: Annotated[Path | None, _WORKSPACE] = None,
        as_json: Annotated[bool, typer.Option("--json", help="As JSON, for machines.")] = False,
    ) -> None:
        """Runs, exports and data sets with their sizes, largest first."""

        def work() -> None:
            from orss.services.disk_use import disk_use

            found = disk_use(*_opened(workspace))
            if as_json:
                typer.echo(json.dumps(found.model_dump(mode="json"), indent=2))
                return
            for item in found.items:
                busy = "  (in use)" if item.busy else ""
                typer.echo(
                    f"{_size(item.bytes):>8}  {item.project} {item.kind} {item.name}  "
                    f"{item.title}{busy}"
                )
            if found.more:
                typer.echo(f"and {found.more} smaller")
            typer.echo(f"{_size(found.total_bytes)} in all, {_size(found.free_bytes)} free")

        _run(work)

    @app.command("delete")
    def delete_command(
        project: str,
        kind: Annotated[str, typer.Argument(help="run, export, dataset or cache")],
        name: str,
        workspace: Annotated[Path | None, _WORKSPACE] = None,
        yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask first.")] = False,
    ) -> None:
        """Remove one line of `orss disk list`, after saying what goes and how much."""

        def work() -> None:
            from orss.services.disk_use import delete_disk_item, disk_use

            opened, runner = _opened(workspace)
            item = next(
                (
                    i
                    for i in disk_use(opened, runner).items
                    if (i.project, i.kind, i.name) == (project, kind, name)
                ),
                None,
            )
            said = f"{item.holds}, {_size(item.bytes)}" if item else f"{kind} {name}"
            if not yes and not typer.confirm(f"Delete for good: {said}?", err=True):
                typer.echo("nothing was deleted", err=True)
                raise typer.Exit(code=1)
            freed = delete_disk_item(opened, runner, project, kind, name).freed_bytes
            typer.echo(f"deleted, {_size(freed)} freed")

        _run(work)
