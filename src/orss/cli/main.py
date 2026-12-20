"""The ``orss`` command: a thin Typer adapter over :mod:`orss.services`.

Commands only parse arguments, call a service function and format its result.
"""

import json
from collections.abc import Callable
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from orss import __version__
from orss.services.environment import EnvironmentReport, collect_report

__all__ = ["app", "build_app", "main", "render_report"]

type ReportCollector = Callable[[], EnvironmentReport]


def _print_plain(console: Console, text: str) -> None:
    """Print host-derived text literally: no markup parsing, highlighting or hard wrapping."""
    console.print(text, markup=False, highlight=False, soft_wrap=True)


def render_report(report: EnvironmentReport, console: Console) -> None:
    """Print ``report`` as a human-readable table followed by a one-line verdict."""
    host = report.host
    _print_plain(console, f"orss {report.orss_version}")
    _print_plain(console, f"Platform: {host.platform} ({host.machine})")
    _print_plain(console, f"Python executable: {host.python_executable}")

    table = Table(title="Components")
    table.add_column("Component")
    table.add_column("Required")
    table.add_column("Status")
    table.add_column("Version")
    table.add_column("Detail", overflow="fold")
    for component in report.components:
        if component.available:
            status = Text("available", style="green")
        elif component.required:
            status = Text("MISSING", style="bold red")
        else:
            status = Text("not found", style="yellow")
        table.add_row(
            Text(component.name),
            "yes" if component.required else "no",
            status,
            Text(component.version or "-"),
            Text(component.detail),
        )
    console.print(table)

    if report.ok:
        _print_plain(console, "All required components are present.")
    else:
        _print_plain(console, f"Missing required components: {', '.join(report.missing_required)}")


def _print_version(value: bool) -> None:
    if value:
        typer.echo(f"orss {__version__}")
        raise typer.Exit


def build_app(collect: ReportCollector = collect_report) -> typer.Typer:
    """Build the ``orss`` Typer application.

    ``collect`` produces the environment report for ``orss doctor``; tests pass
    a fake so results do not depend on the host.
    """
    app = typer.Typer(
        name="orss",
        help="Open Remote Sensing Simulator.",
        no_args_is_help=True,
        add_completion=False,
        pretty_exceptions_enable=False,
    )

    @app.callback()
    def root(
        version: Annotated[
            bool,
            typer.Option(
                "--version",
                callback=_print_version,
                is_eager=True,
                help="Print the ORSS version and exit.",
            ),
        ] = False,
    ) -> None:
        """Open Remote Sensing Simulator."""

    @app.command()
    def doctor(
        as_json: Annotated[
            bool, typer.Option("--json", help="Print the report as JSON for machines.")
        ] = False,
    ) -> None:
        """Report the Python version, platform and optional components.

        Exits 0 when every required component is present and 1 otherwise.
        Missing optional components (Mitsuba, libRadtran, a CUDA device) do not
        change the exit code.
        """
        report = collect()
        if as_json:
            typer.echo(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        else:
            render_report(report, Console())
        if not report.ok:
            raise typer.Exit(code=1)

    return app


app = build_app()


def main() -> None:
    """Console-script entry point."""
    app()
