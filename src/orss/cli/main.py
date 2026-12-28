"""The ``orss`` command: a thin Typer adapter over :mod:`orss.services`.

Commands only parse arguments, call a service function and format its result.
"""

import json
import os
import secrets
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from orss import __version__, _os
from orss._folders import workspace_dir
from orss._site import doc_url
from orss.cli.data import add_data_commands
from orss.cli.disk import add_disk_commands
from orss.cli.progress import ProgressLine
from orss.services.environment import EnvironmentReport
from orss.services.find_data import (
    data_absence,
    data_in_brief,
    doctor_report,
    in_checkout,
    use_data,
    use_fetched_pack,
    use_found_data,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from orss.services.data import Catalogue
    from orss.services.models import SceneModels
    from orss.services.run.estimate import RunEstimate

__all__ = ["app", "build_app", "main", "render_report"]

type ReportCollector = Callable[[], EnvironmentReport]


def _encodable(console: Console, text: str) -> str:
    """Replace characters the console's encoding cannot represent (for example on ASCII stdout)."""
    try:
        return text.encode(console.encoding, errors="replace").decode(console.encoding)
    except LookupError:
        return text.encode("ascii", errors="replace").decode("ascii")


def _print_plain(console: Console, text: str) -> None:
    """Print host-derived text literally: no markup, highlighting, hard wrapping or bad bytes."""
    console.print(_encodable(console, text), markup=False, highlight=False, soft_wrap=True)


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
            Text(_encodable(console, component.name)),
            "yes" if component.required else "no",
            status,
            Text(_encodable(console, component.version or "-")),
            Text(_encodable(console, component.detail)),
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


def default_workspace() -> Path | None:
    """The workspace of ``orss serve`` without ``--workspace``: for an installed ORSS
    ``$ORSS_WORKSPACE``, else ``~/ORSS``; none in a source checkout."""
    if in_checkout():
        return None
    given = os.environ.get("ORSS_WORKSPACE")
    return Path(given) if given else workspace_dir()


def _take_data(
    run_path: Path | None = None,
    *,
    say_spectra: bool = True,
    say: bool = True,
    verbose: bool = True,
) -> None:
    """Use the data ``orss serve`` would (:func:`use_data`) and say which sun and gas table, and
    which spectra if the run at ``run_path`` takes any; in one short line unless ``verbose``."""
    lines = use_data()
    if not say:
        return
    gas_refused = any(line.startswith("Data: no gas table") for line in lines) and (
        data_absence("gas") == "rejected"
    )
    spectra = say_spectra
    if spectra and run_path is not None:
        from orss.services.run.plan import run_needs_spectra

        spectra = run_needs_spectra(run_path)
    of_run = ("Data: measured sun", "Data: no measured sun", "Data: gas table", "Data: no gas")
    said = [line for line in lines if spectra or line.startswith(of_run)]
    if not verbose and (brief := data_in_brief(said)) is not None:
        said = [brief]
    for line in said:
        typer.echo(line, err=True)
    if gas_refused:
        typer.echo(_data_hint("gas", "rejected"), err=True)


def _data_hint(kind: str, state: str) -> str:
    """How this command line gets a measured sun or a gas table that a run is without."""
    if state == "off":
        variable = "ORSS_SOLAR_SPECTRUM" if kind == "sun" else "ORSS_GAS_TABLE"
        return f"it is switched off by {variable}; unset that to use it"
    name = "solar" if kind == "sun" else "gas-table"
    again = " again" if state == "rejected" else ""
    return f"`orss data get {name}` gets it{again}"


def _spectra_hint(exc: Exception) -> None:
    """How this command line gets what the service says is missing."""
    from orss.specs.codes import IssueCode

    if any(i.code is IssueCode.MISSING_SPECTRA for i in getattr(exc, "issues", ())):
        typer.echo(
            "`orss data get` fetches the spectra; or give packs with --pack and "
            "--leaf-pack (ORSS_MATERIAL_PACK, ORSS_LEAF_PACK, ORSS_OPENSPECLIB_DIR)",
            err=True,
        )


def _run_models_hint(exc: Exception, run_path: Path) -> None:
    """How this command line gets the published models the run's scene is without."""
    from orss.services.models import scene_of_run, written_by_orss
    from orss.specs.codes import IssueCode

    lacking = [i for i in getattr(exc, "issues", ()) if i.code is IssueCode.MISSING_MODELS]
    if not lacking:
        return
    if (scene := scene_of_run(run_path)) is not None:
        fetched = not any(i.value for i in lacking)  # the value is what is left to download
        typer.echo(_get_models_clause(scene, fetched), err=True)
        if not fetched and written_by_orss(scene):
            typer.echo(_NO_NETWORK_SCENE, err=True)


def _get_models_clause(scene: Path, fetched: bool) -> str:
    """The command that puts a scene's models beside it, and what it does."""
    command = f"`orss data get models --scene {_os.command_line([str(scene)])}`"
    if fetched:
        return f"{command} copies them beside it; nothing is downloaded"
    return f"{command} gets them"


def _models_command(ids: "Sequence[str]", fine: bool) -> str:
    return f"orss data get models {' '.join(ids)}" + (" --fine" if fine else "")


_NO_NETWORK_SCENE = (
    "without a network: ORSS_PUBLISHED_MODELS=off uses simple shapes; write the scene again with it"
)
_NO_NETWORK = (
    "without a network: ORSS_PUBLISHED_MODELS=off uses simple shapes; write the scene or build "
    "the dataset again with it"
)


def _missing_models_line(found: "SceneModels", scene: Path) -> str:
    """One line: what a written scene lacks, how large, and the command that gets it."""
    from orss.services.models import missing_sentence

    return f"note: {missing_sentence(found)}; {_get_models_clause(scene, not found.total_bytes)}"


def _models_hint(exc: Exception) -> None:
    """How this command line gets the published models something is without."""
    from orss.errors import ModelsMissingError

    if isinstance(exc, ModelsMissingError):
        typer.echo(f"`{_models_command(exc.models, exc.fine)}` fetches them", err=True)
        typer.echo(_NO_NETWORK, err=True)


def build_app(
    collect: ReportCollector = doctor_report, catalogue: "Catalogue | None" = None
) -> typer.Typer:
    """Build the ``orss`` Typer application.

    ``collect`` produces the environment report for ``orss doctor``; tests pass
    a fake so results do not depend on the host. ``catalogue`` replaces the data sets of
    ``orss data``; only code can give one.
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

    @app.command()
    def presets(
        as_json: Annotated[
            bool, typer.Option("--json", help="Print the list as JSON for machines.")
        ] = False,
    ) -> None:
        """List the sensor and atmosphere presets, for `{preset: <id>}` in a run."""
        from orss.services.catalog import list_all_presets

        found = list_all_presets()
        if as_json:
            typer.echo(json.dumps([{"kind": p.kind, "id": p.id} for p in found], indent=2))
        else:
            for preset in found:
                typer.echo(f"{preset.kind}  {preset.id}")

    @app.command()
    def check(
        run: Annotated[Path, typer.Argument(help="The run document (run.yaml).")],
        plan: Annotated[
            Path | None, typer.Option("--plan", help="Write a top-down plan PNG to this file.")
        ] = None,
        pack: Annotated[
            Path | None, typer.Option("--pack", help="Material pack; default as for orss run.")
        ] = None,
        as_json: Annotated[
            bool, typer.Option("--json", help="Print the result as JSON for machines.")
        ] = False,
        verbose: Annotated[
            bool, typer.Option("--verbose", "-v", help="Also what is behind the figures.")
        ] = False,
    ) -> None:
        """Say what a run will see and warn about layout mistakes, without rendering.

        Exits 0 whether or not there are geometry warnings, 1 when the documents are not valid
        and 2 when the pack cannot be read or the plan cannot be written.
        """
        from orss.errors import OrssError, SpecError
        from orss.services.geometry import check_run_file, render_check

        _take_data(run, say_spectra=pack is None, verbose=verbose)
        try:
            result = check_run_file(run, pack)
        except SpecError as exc:
            typer.echo(f"error: {exc}", err=True)
            _spectra_hint(exc)
            _run_models_hint(exc, run)
            raise typer.Exit(code=1) from None
        except (OrssError, OSError) as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=2) from None
        console = Console()
        if as_json:
            typer.echo(json.dumps(result.to_dict(), indent=2))
        else:
            _print_plain(console, render_check(result, verbose=verbose))
        if plan is not None:
            try:
                plan.write_bytes(result.plan_png())
            except OSError as exc:
                typer.echo(f"error: cannot write {plan}: {exc.strerror}", err=True)
                raise typer.Exit(code=2) from None
            typer.echo(f"wrote {plan}", err=True)

    @app.command()
    def run(
        run_file_path: Annotated[
            Path, typer.Argument(metavar="RUN", help="The run document (run.yaml).")
        ],
        output: Annotated[
            Path | None,
            typer.Option(
                "--output", "-o", help="Directory for the results; default outputs/<run name>."
            ),
        ] = None,
        preview: Annotated[
            bool,
            typer.Option(
                "--preview",
                help="Quick low-quality version: at most 320 pixels a side over the same ground.",
            ),
        ] = False,
        overwrite: Annotated[
            bool, typer.Option("--overwrite", help="Replace an earlier run in --output.")
        ] = False,
        pack: Annotated[
            Path | None,
            typer.Option(
                "--pack",
                help="Material pack or data folder; default $ORSS_MATERIAL_PACK, else built from "
                "$ORSS_OPENSPECLIB_DIR.",
            ),
        ] = None,
        leaf_pack: Annotated[
            Path | None,
            typer.Option(
                "--leaf-pack",
                help="Leaf transmittance pack; default $ORSS_LEAF_PACK, or built from "
                "$ORSS_OPENSPECLIB_DIR.",
            ),
        ] = None,
        quiet: Annotated[bool, typer.Option("--quiet", "-q", help="No progress lines.")] = False,
        verbose: Annotated[
            bool,
            typer.Option(
                "--verbose",
                "-v",
                help="Also print every warning with its source and the notes in full.",
            ),
        ] = False,
    ) -> None:
        """Simulate a run: a spectral image (Zarr), a true-colour picture and labels.

        Exits 0 on success, 1 when the documents ask for something that cannot be done (every
        problem is listed, and nothing has been rendered), 2 for other failures.
        """
        from orss.errors import OrssError, RunResourceError, SpecError
        from orss.services.run import run_file
        from orss.services.run.output import Terminated, stop_on_sigterm

        console = Console(stderr=True)
        line = ProgressLine(
            lambda text: typer.echo(_encodable(console, text), nl=False, err=True),
            terminal=console.is_terminal,
        )

        def progress(fraction: float, stage: str) -> None:
            if not quiet:
                line(fraction, stage)

        def estimated(estimate: "RunEstimate") -> None:
            line.clear()
            if estimate.thrifty:
                _os.restart_thrifty()  # nothing has been written yet
            _print_plain(console, f"Expect: {estimate.describe()}")

        _take_data(run_file_path, say_spectra=pack is None, say=not quiet, verbose=verbose)
        try:
            with stop_on_sigterm():
                report = run_file(
                    run_file_path,
                    output,
                    materials=pack,
                    leaves=leaf_pack,
                    preview=preview,
                    overwrite=overwrite,
                    progress=progress,
                    on_estimate=estimated,
                )
        except SpecError as exc:
            line.clear()
            typer.echo(f"error: {exc}", err=True)
            _spectra_hint(exc)
            _run_models_hint(exc, run_file_path)
            raise typer.Exit(code=1) from None
        except RunResourceError as exc:
            line.clear()
            advice = "a smaller camera, fewer outputs or a coarser transfer_step_nm"
            if not preview:
                advice = f"--preview, {advice}"
            typer.echo(f"error: {exc}; try {advice}", err=True)
            raise typer.Exit(code=2) from None
        except (OrssError, OSError, MemoryError) as exc:
            line.clear()
            typer.echo(f"error: {exc or type(exc).__name__}", err=True)
            raise typer.Exit(code=2) from None
        except KeyboardInterrupt as exc:
            line.clear()
            typer.echo("interrupted; no output was written", err=True)
            raise typer.Exit(code=143 if isinstance(exc, Terminated) else 130) from None
        line.clear()
        out = Console()
        for text in report.lines(verbose=verbose):
            _print_plain(out, text)

    @app.command()
    def geotiff(
        output_dir: Annotated[
            Path, typer.Argument(metavar="OUTPUT", help="The directory a run wrote.")
        ],
        layer: Annotated[str, typer.Argument(help="A layer of the product, such as radiance.")],
        to: Annotated[
            Path | None, typer.Option("--to", help="The file; default OUTPUT_<layer>.tif.")
        ] = None,
        overwrite: Annotated[bool, typer.Option("--overwrite", help="Replace --to.")] = False,
    ) -> None:
        """Write one layer of a run as a GeoTIFF with its place on the map, for QGIS.

        Needs a run of a scene with an ``origin``. Exits 2 if it cannot.
        """
        from orss.errors import OrssError
        from orss.services.geotiff import export_geotiff

        try:
            written = export_geotiff(output_dir, layer, to, overwrite=overwrite)
        except (OrssError, OSError, MemoryError) as exc:
            typer.echo(f"error: {exc or type(exc).__name__}", err=True)
            raise typer.Exit(code=2) from None
        _print_plain(Console(), f"wrote {written}")

    @app.command("export")
    def export_files(
        output_dir: Annotated[
            Path, typer.Argument(metavar="OUTPUT", help="The folder a run wrote.")
        ],
        format_: Annotated[str, typer.Option("--format", help="geotiff or envi.")] = "geotiff",
        layer: Annotated[
            str, typer.Option("--layer", help="The layer with bands, such as radiance or dn.")
        ] = "radiance",
        interleave: Annotated[
            str, typer.Option("--interleave", help="bil or bsq, of an ENVI file.")
        ] = "bil",
        labels: Annotated[
            bool, typer.Option("--labels", help="Also the label layers, as GeoTIFFs.")
        ] = False,
        picture: Annotated[bool, typer.Option("--picture", help="Also the picture (PNG).")] = False,
        also: Annotated[
            list[str] | None,
            typer.Option(
                "--also", help="Another layer, such as abundance or height, as a GeoTIFF; repeat."
            ),
        ] = None,
        no_cube: Annotated[
            bool, typer.Option("--no-cube", help="Only the labels or the picture.")
        ] = False,
        to: Annotated[
            Path | None,
            typer.Option("--to", help="Where to make the new folder; default: beside OUTPUT."),
        ] = None,
    ) -> None:
        """Write a run as GeoTIFF or ENVI files into a new folder.

        Nothing is ever written over. A run of a scene with an ``origin`` gives files placed on
        the map; any other gives files with no position. Exits 2 if it cannot.
        """
        from pydantic import ValidationError

        from orss.errors import OrssError
        from orss.services.export import ExportRequest, export_run

        try:
            request = ExportRequest.model_validate(
                {
                    "format": format_,
                    "layer": None if no_cube else layer,
                    "interleave": interleave,
                    "labels": labels,
                    "picture": picture,
                    "other_layers": also or [],
                }
            )
        except ValidationError as exc:
            where = ".".join(str(part) for part in exc.errors()[0]["loc"])
            typer.echo(f"error: --{where}: {exc.errors()[0]['msg']}", err=True)
            raise typer.Exit(code=2) from None
        line = ProgressLine(
            lambda text: typer.echo(text, err=True, nl=False), terminal=sys.stderr.isatty()
        )
        try:
            folder, result = export_run(
                output_dir, request, to, progress=lambda done: line(done, "writing")
            )
        except (OrssError, OSError, MemoryError) as exc:
            line.clear()
            typer.echo(f"error: {exc or type(exc).__name__}", err=True)
            raise typer.Exit(code=2) from None
        except KeyboardInterrupt:
            line.clear()
            typer.echo("interrupted; nothing was written", err=True)
            raise typer.Exit(code=130) from None
        line.clear()
        out = Console()
        _print_plain(out, f"wrote {folder}")
        for file in result.files:
            _print_plain(out, f"  {file.name}  {file.bytes / 1e6:.1f} MB")
        for note in result.notes:
            _print_plain(out, note)

    @app.command()
    def outlines(
        output_dir: Annotated[
            Path, typer.Argument(metavar="OUTPUT", help="The directory a run wrote.")
        ],
        to: Annotated[
            Path | None,
            typer.Option("--to", help="The file; default OUTPUT_outlines.geojson."),
        ] = None,
        overwrite: Annotated[bool, typer.Option("--overwrite", help="Replace --to.")] = False,
    ) -> None:
        """Write the outlines of what a run shows as GeoJSON, in latitude and longitude.

        Needs a run of a scene with an ``origin``, straight down, with instance_mask among its
        outputs. Exits 2 if it cannot.
        """
        from orss.errors import OrssError
        from orss.services.outlines import export_outlines

        try:
            written = export_outlines(output_dir, to, overwrite=overwrite)
        except (OrssError, OSError, MemoryError) as exc:
            typer.echo(f"error: {exc or type(exc).__name__}", err=True)
            raise typer.Exit(code=2) from None
        _print_plain(Console(), f"wrote {written}")

    scene_app = typer.Typer(
        name="scene",
        help="Scene documents.",
        no_args_is_help=True,
        add_completion=False,
        pretty_exceptions_enable=False,
    )
    app.add_typer(scene_app)
    new_app = typer.Typer(
        name="new",
        help=(
            "Write a new scene: a car park, a lawn, a container terminal, a pool, a place from "
            "OpenStreetMap or terrain."
        ),
        no_args_is_help=True,
        add_completion=False,
        pretty_exceptions_enable=False,
    )
    scene_app.add_typer(new_app)
    _add_recipe_commands(new_app)
    _add_osm_command(new_app)
    _add_terrain_command(new_app)

    @scene_app.command("import-table")
    def import_table_command(
        table: Annotated[Path, typer.Argument(help="CSV: id,choice,x_m,y_m,heading_deg.")],
        beside: Annotated[
            Path,
            typer.Option(help="The scene document, or its folder, that will name the table."),
        ],
    ) -> None:
        """Copy a table of places beside a scene and print the layout that names it."""
        from orss.errors import OrssError, SpecError
        from orss.services.specs.tables import import_table

        folder = beside if beside.is_dir() else beside.parent
        try:
            found = import_table(table, folder)
        except SpecError as exc:
            for issue in exc.issues:
                typer.echo(f"error: {issue.message}", err=True)
            raise typer.Exit(code=1) from None
        except (OrssError, OSError) as exc:
            typer.echo(f"error: {exc or type(exc).__name__}", err=True)
            raise typer.Exit(code=2) from None
        typer.echo(f"wrote {found.path}: {found.rows} places; choices: {', '.join(found.choices)}")
        typer.echo(f"layout: {{type: table, path: {found.path}, sha256: {found.sha256}}}")

    dataset_app = typer.Typer(
        name="dataset",
        help="Datasets of labelled chips: plan, build, check.\n\n" + doc_url("guides/datasets.md"),
        no_args_is_help=True,
        add_completion=False,
        pretty_exceptions_enable=False,
    )
    app.add_typer(dataset_app)
    _add_dataset_commands(dataset_app)

    schema_app = typer.Typer(
        name="schema",
        help="JSON Schemas of the spec documents.",
        no_args_is_help=True,
        add_completion=False,
        pretty_exceptions_enable=False,
    )
    app.add_typer(schema_app)

    @schema_app.command("export")
    def schema_export(
        out: Annotated[
            Path, typer.Option("--out", help="Directory to write the schema files into.")
        ] = Path("schemas"),
        check: Annotated[
            bool,
            typer.Option(
                "--check", help="Write nothing; exit 1 if any file in --out is missing or stale."
            ),
        ] = False,
    ) -> None:
        """Write one JSON Schema file per spec document (scene, sensor, atmosphere, run) and one for
        the material-pack build request."""
        # Imported here so that commands such as `orss doctor` do not load the models.
        from orss.errors import SchemaExportError
        from orss.services.specs.schema_export import check_json_schemas, export_json_schemas

        try:
            if check:
                result = check_json_schemas(out)
                if result.stale:
                    typer.echo(f"Stale or missing in {out}: {', '.join(result.stale)}", err=True)
                if result.extra:
                    typer.echo(
                        f"Not produced by any document in {out}: {', '.join(result.extra)}",
                        err=True,
                    )
                if not result.ok:
                    typer.echo("Run `orss schema export` to update them.", err=True)
                    raise typer.Exit(code=1)
                typer.echo(f"Schemas in {out} are up to date.")
                return
            for path in export_json_schemas(out):
                typer.echo(f"wrote {path}")
        except SchemaExportError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=2) from None

    @app.command()
    def serve(
        workspace: Annotated[
            Path | None,
            typer.Option(
                "--workspace",
                help="Directory that holds the projects; an installed ORSS uses ~/ORSS without it.",
            ),
        ] = None,
        host: Annotated[str, typer.Option(help="Interface to listen on.")] = "127.0.0.1",
        port: Annotated[int, typer.Option(min=0, max=65535)] = 8000,
        allow_host: Annotated[
            list[str] | None, typer.Option(help="Another Host name to accept (repeatable).")
        ] = None,
        allow_origin: Annotated[
            list[str] | None,
            typer.Option(help="Another web origin to accept, e.g. a development server."),
        ] = None,
        studio: Annotated[
            Path | None, typer.Option(help="Directory of the built Web Studio.")
        ] = None,
        test_operations: Annotated[
            bool, typer.Option("--test-operations", help="Offer the test.* job operations.")
        ] = False,
        replace_question: Annotated[
            bool,
            typer.Option(
                "--replace-question",
                hidden=True,
                help="For the macOS application: ask it about another running version.",
            ),
        ] = False,
    ) -> None:
        """Serve the HTTP API and the Web Studio for one workspace."""
        if workspace is None:
            workspace = default_workspace()
            if workspace is None:
                raise typer.BadParameter("this option is required", param_hint="'--workspace'")
        # Imported here so that other commands do not load the web framework.
        from orss.api import server
        from orss.api.app import (
            STUDIO_BUILD_COMMANDS,
            ServerSettings,
            create_app,
            default_studio_dir,
        )
        from orss.api.security import LOOPBACK_HOSTS
        from orss.errors import OrssError
        from orss.services.material_library import warm_material_library
        from orss.services.operations import register_user_operations
        from orss.services.renderer_state import start_renderer_check
        from orss.services.studio import port_in_use

        if port_in_use(host, port):
            typer.echo(
                f"error: port {port} on {host} is already in use, perhaps by an ORSS that is "
                "still running; stop that program, or give another port with --port",
                err=True,
            )
            raise typer.Exit(code=2)
        token = None
        if host not in LOOPBACK_HOSTS:
            token = secrets.token_urlsafe(32)
            names = [n for n in (allow_host or ()) if n] or [host]
            typer.echo(
                f"Listening on {host}, so every request needs a token. Open\n"
                f"  http://{names[0]}:{port}/?token={token}\n"
                "or send 'Authorization: Bearer <token>'. The connection is not encrypted.",
                err=True,
            )
        settings = ServerSettings(
            workspace=workspace,
            allowed_hosts=(host, *(allow_host or ())),
            allowed_origins=tuple(allow_origin or ()),
            studio_dir=studio,
            test_operations=test_operations,
            token=token,
        )
        register_user_operations()
        # Only here: what a source checkout has beside it, unless the environment says.
        use_found_data(lambda line: typer.echo(line, err=True))
        try:
            application = create_app(settings)
        except OrssError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=2) from None
        directory = studio or default_studio_dir()
        if directory is None or not (directory / "index.html").is_file():
            typer.echo(
                "The Web Studio has not been built, so only the API is served. To build it, in "
                f"the ORSS checkout run:\n  {STUDIO_BUILD_COMMANDS}\n"
                "or pass --studio DIR.",
                err=True,
            )
        else:
            typer.echo(f"Web Studio: http://{host}:{port}/", err=True)
        warm_material_library()
        start_renderer_check()
        server.serve(application, host=host, port=port)

    @app.command()
    def studio(
        workspace: Annotated[
            Path | None,
            typer.Option(help="Directory that holds the projects; ~/ORSS without it."),
        ] = None,
        port: Annotated[
            int, typer.Option(min=0, max=65535, help="Port to prefer; a taken one gives another.")
        ] = 8000,
        browser: Annotated[
            bool, typer.Option(help="Open the browser; otherwise print the address.")
        ] = True,
        print_address: Annotated[
            bool,
            typer.Option(
                "--print-address",
                help="Only print a fresh one-time address of the running ORSS.",
            ),
        ] = False,
        studio_dir: Annotated[
            Path | None, typer.Option("--studio", help="Directory of the built Web Studio.")
        ] = None,
        test_operations: Annotated[
            bool, typer.Option("--test-operations", help="Offer the test.* job operations.")
        ] = False,
        replace_question: Annotated[
            bool,
            typer.Option(
                "--replace-question",
                hidden=True,
                help="For the macOS application: ask it about another running version.",
            ),
        ] = False,
    ) -> None:
        """Open the Web Studio, starting ORSS on this machine if it is not running."""
        if workspace is None:
            given = os.environ.get("ORSS_WORKSPACE")
            workspace = Path(given) if given else workspace_dir()
            if workspace is None:
                raise typer.BadParameter("this option is required", param_hint="'--workspace'")
        # Imported here so that other commands do not load the web framework.
        from orss.api.studio import run_studio
        from orss.services.studio import StudioError

        try:
            run_studio(
                workspace,
                say=lambda line: typer.echo(line, err=True),
                ask=_ask if _os.person_to_ask() else None,
                confirm_replace=_ask_the_application if replace_question else None,
                port=port,
                browse=browser,
                print_address=print_address,
                studio_dir=studio_dir,
                test_operations=test_operations,
            )
        except StudioError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=1) from None
        except KeyboardInterrupt:
            pass

    @app.command()
    def openapi(
        out: Annotated[Path | None, typer.Option(help="File to write; default stdout.")] = None,
    ) -> None:
        """Print the OpenAPI document of the HTTP API."""
        from orss.api.openapi import render_openapi

        if out is None:
            typer.echo(render_openapi(), nl=False)
        else:
            out.write_text(render_openapi(), encoding="utf-8", newline="\n")

    @app.command()
    def mcp(
        workspace: Annotated[
            Path,
            typer.Option(
                "--workspace",
                envvar="ORSS_WORKSPACE",
                help="Directory holding the projects; clients can reach nothing outside it.",
            ),
        ],
        create: Annotated[
            bool, typer.Option("--create", help="Make the workspace directory if missing.")
        ] = False,
        http: Annotated[
            bool, typer.Option("--http", help="Serve streamable HTTP instead of stdio.")
        ] = False,
        host: Annotated[str, typer.Option(help="With --http: address to listen on.")] = "127.0.0.1",
        port: Annotated[int, typer.Option(help="With --http: port.", min=1, max=65535)] = 8765,
        allowed_host: Annotated[
            list[str] | None,
            typer.Option(
                "--allowed-host",
                help="With --http: a name or address clients use (repeatable); needed with "
                "--host 0.0.0.0 or ::.",
            ),
        ] = None,
        allow_remote: Annotated[
            bool,
            typer.Option(
                "--allow-remote",
                help="Allow a --host other machines can reach. There is no authentication.",
            ),
        ] = False,
    ) -> None:
        """Run the MCP server, so that a language model can build and check simulations."""
        # Imported here so that other commands do not load the server.
        from orss.errors import OrssError
        from orss.mcp import server
        from orss.services.projects import Workspace

        hosts = tuple(allowed_host or ())
        if http and not server.is_loopback(host.strip("[]")) and not allow_remote:
            typer.echo(
                f"error: --host {host} is reachable by other machines and the server has no "
                "authentication; add --allow-remote if you mean it",
                err=True,
            )
            raise typer.Exit(code=2)
        if http:
            try:
                server.allowed_addresses(host, port, hosts)
            except ValueError as exc:
                typer.echo(f"error: {exc}", err=True)
                raise typer.Exit(code=2) from None
        try:
            opened = Workspace(workspace, create=create)
        except OrssError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=2) from None
        for line in use_data(mark=True):  # stdout may carry the protocol
            typer.echo(line, err=True)
        server.log_to_stderr()
        if http:
            server.run_http(opened, host=host, port=port, allowed_hosts=hosts)
        else:
            server.run_stdio(opened)

    data_app = typer.Typer(
        name="data",
        help="Data ORSS can use: see what is there and fetch it.\n\n" + doc_url("guides/data.md"),
        no_args_is_help=True,
        add_completion=False,
        pretty_exceptions_enable=False,
    )
    app.add_typer(data_app)
    add_data_commands(data_app, catalogue)

    disk_app = typer.Typer(
        name="disk",
        help="What runs, exports and data sets take on disk, and removing them.",
        no_args_is_help=True,
        add_completion=False,
        pretty_exceptions_enable=False,
    )
    app.add_typer(disk_app)
    add_disk_commands(disk_app)

    return app


_CONDITION = typer.Option("--condition", help="From 0 (new) to 1 (neglected); default 0.5.")
_SEED = typer.Option("--seed", help="Seed of everything random; default 0.")
_SPECTRA = typer.Option("--spectra", help="natural (default), illustrative or measured.")
_SET = typer.Option(
    "--set", metavar="NAME=VALUE", help="Any other parameter, for example oil_bay_share=0.5."
)
_OUT = typer.Option("--out", help="Write to this file instead of standard output.")
_ASSETS = typer.Option(
    "--assets",
    help="Asset library directory (repeatable); default $ORSS_ASSET_LIBRARY. Real vehicles and "
    "plants replace the simple shapes, and their files are copied beside the scene.",
)
_PROJECT = typer.Option("--project", help="Save into this project directory instead.")
_NAME = typer.Option("--name", help="With --project: the scene's name.")
_BASE = typer.Option("--base-revision", help="With --project: the revision being replaced.")


def _dataset_errors(work: Callable[[], bool]) -> None:
    """Run a dataset command: exit 0 if ``work`` says all is well, 1 for a document, a folder or
    a dataset that is wrong, 2 for other failures, 130 or 143 when stopped."""
    from orss.errors import OrssError
    from orss.services.run.output import Terminated, stop_on_sigterm

    try:
        with stop_on_sigterm():
            fine = work()
    except OrssError as exc:
        typer.echo(f"error: {exc}", err=True)
        _spectra_hint(exc)
        _models_hint(exc)
        raise typer.Exit(code=1) from None
    except (OSError, MemoryError) as exc:
        typer.echo(f"error: {exc or type(exc).__name__}", err=True)
        raise typer.Exit(code=2) from None
    except KeyboardInterrupt as exc:
        typer.echo("interrupted; the chips that are finished are kept", err=True)
        raise typer.Exit(code=143 if isinstance(exc, Terminated) else 130) from None
    if not fine:
        raise typer.Exit(code=1)


_BUILDING = "ORSS_DATASET_BUILD_PROCESS"
_CHILD = "from orss.cli.main import app; app()"


def _supervise(command: list[str], again: list[str]) -> int:
    """Run the build in its own process, so that a crash of the renderer (or the system
    killing it for memory) still ends in a line that says what happened and how to go on.

    On macOS and Linux the child has a process group of its own and is sent this process's
    SIGHUP, SIGINT and SIGTERM; see :func:`orss._os.run_apart`.
    """
    code = _os.run_apart(command, {**os.environ, _BUILDING: "1"})
    name = _os.ended_by(code)
    if name is None:
        return code
    typer.echo(
        f"error: the build process was ended by {name} (a crash in the renderer, too little "
        "memory, or a kill); the finished chips are kept. Resume with:\n  orss "
        + _os.command_line(again),
        err=True,
    )
    return 2


_DOCUMENT = typer.Argument(help="The dataset document (dataset.yaml).")
_ASSETS = typer.Option(
    "--assets", help="Asset library folder (repeatable); default $ORSS_ASSET_LIBRARY."
)
_PACK = typer.Option("--pack", help="Material pack; default as for orss run.")


def _add_dataset_commands(dataset_app: typer.Typer) -> None:
    @dataset_app.command("plan")
    def plan(
        document: Annotated[Path, _DOCUMENT],
        assets: Annotated[list[Path] | None, _ASSETS] = None,
        verbose: Annotated[
            bool, typer.Option("--verbose", "-v", help="Also the names of the missing models.")
        ] = False,
    ) -> None:
        """Say what a build would make, without rendering."""

        def work() -> bool:
            from orss.services.dataset_jobs import describe_build_time, forecast_build
            from orss.services.datasets import input_gaps, load_dataset, plan_dataset
            from orss.services.recipes import asset_library

            _take_data(say_spectra=False)  # as build does, so that both say the same
            spec = load_dataset(document.read_bytes(), document.parent)
            library = asset_library(assets)
            found = plan_dataset(spec, library, folder=document.parent)
            typer.echo(f"{found.count} chips, about {found.bytes / 1e9:.2f} GB on disk")
            forecast = forecast_build(spec, library, document.parent)
            typer.echo(describe_build_time(*forecast, spec.count))
            typer.echo("splits: " + ", ".join(f"{k} {v}" for k, v in found.splits.items()))
            typer.echo("recipes: " + ", ".join(f"{k} {v}" for k, v in found.recipes.items()))
            if spec.recipe != "site":
                typer.echo("held out: " + ", ".join(found.held_out_assets))
            for line in found.site:
                typer.echo(line)
            for warning in found.site_warnings:
                typer.echo(f"warning: {warning}", err=True)
            typer.echo("as much again is needed for the cache (less with --link)")
            for line in found.noise:
                typer.echo(line)
            if found.missing_models:
                total = sum(m.download_bytes for m in found.missing_models)
                command = _os.command_line([str(document)])
                number = len(found.missing_models)
                what = "models" if number > 1 else "model"
                typer.echo(
                    f"{number} {what} to fetch before the build ({total / 1e6:.1f} MB): "
                    f"`orss data get models --dataset {command}` fetches them"
                )
                if verbose:
                    for m in found.missing_models:
                        typer.echo(f"  {m.id}  {m.download_bytes / 1e6:.1f} MB")
                typer.echo(_NO_NETWORK)
                if found.scenes_looked_at < found.count:
                    typer.echo(f"(from {found.scenes_looked_at} scenes; later ones may need more)")
            for kind, state, warning in input_gaps():
                typer.echo(f"warning: {warning}; {_data_hint(kind, state)}", err=True)
            return True

        _dataset_errors(work)

    @dataset_app.command("build")
    def build(
        document: Annotated[Path, _DOCUMENT],
        out: Annotated[Path, typer.Option("--out", help="The dataset's folder; new or empty.")],
        assets: Annotated[list[Path] | None, _ASSETS] = None,
        pack: Annotated[Path | None, _PACK] = None,
        cache: Annotated[
            Path | None,
            typer.Option(
                "--cache",
                help="Where finished chips are kept, so that a build resumes; default "
                "$ORSS_DATASET_CACHE, or the user's cache directory.",
            ),
        ] = None,
        link: Annotated[
            bool,
            typer.Option(
                "--link",
                help="Hard-link the chips to the cache instead of copying them; do not edit "
                "them then.",
            ),
        ] = False,
        quiet: Annotated[bool, typer.Option("--quiet", "-q", help="No progress lines.")] = False,
    ) -> None:
        """Render the chips one at a time and write the dataset.

        Exits 0 when the set is complete and passes its checks, 1 when it does not or something
        is wrong, 2 for other failures.
        """

        if not os.environ.get(_BUILDING):
            again = ["dataset", "build", str(document), "--out", str(out)]
            for folder in assets or []:
                again += ["--assets", str(folder)]
            for flag, value in (("--pack", pack), ("--cache", cache)):
                if value is not None:
                    again += [flag, str(value)]
            again += ["--link"] * link + ["--quiet"] * quiet
            # -P: the current folder is not for importing from
            command = [sys.executable, "-P", "-c", _CHILD, *again]
            raise typer.Exit(code=_supervise(command, again))

        def work() -> bool:
            from orss.services.datasets import build_dataset, load_dataset
            from orss.services.recipes import asset_library
            from orss.services.run import open_materials

            def progress(_: float, message: str) -> None:
                if not quiet:
                    typer.echo(message, err=True)

            _take_data(say_spectra=pack is None)
            spec = load_dataset(document.read_bytes(), document.parent)
            report = build_dataset(
                spec,
                out,
                library=asset_library(assets),
                pack=open_materials(pack),
                cache=cache,
                link=link,
                progress=progress,
                folder=document.parent,
            )
            typer.echo(
                f"{report.chips} chips in {report.out} ({report.reused} from the cache, "
                f"{report.failed} failed)"
            )
            for text in report.fails[:20]:
                typer.echo(f"failed check: {text}", err=True)
            if quiet:  # else said at the start
                for warning in report.warnings:
                    typer.echo(f"warning: {warning}", err=True)
            if report.held_back:
                typer.echo(f"not for release: {report.held_back} (check.json)", err=True)
            if report.warnings:
                typer.echo("not for release: the inputs of every chip are limited", err=True)
                from orss.services.datasets import input_gaps

                for kind, state, _ in input_gaps():
                    typer.echo(_data_hint(kind, state), err=True)
            if report.stopped:
                typer.echo(f"the build stopped: {report.stopped}", err=True)
            if not report.complete:
                typer.echo("the set is not complete (failures.jsonl)", err=True)
            return report.ok

        _dataset_errors(work)

    @dataset_app.command("check")
    def check(
        folder: Annotated[Path, typer.Argument(help="A built dataset.")],
        as_json: Annotated[
            bool, typer.Option("--json", help="Print the report as JSON for machines.")
        ] = False,
    ) -> None:
        """Check a built dataset again. Exits 1 if it is incomplete or fails a check."""

        def work() -> bool:
            from orss.factory.assemble import noise_summary
            from orss.services.datasets import check_dataset

            report = check_dataset(folder)
            if as_json:
                typer.echo(json.dumps(report, indent=2))
            else:
                typer.echo(
                    f"{report['chips']} chips, {len(report['fails'])} failed checks, "
                    f"{'complete' if report['complete'] else 'not complete'}"
                )
                if held_back := noise_summary(report):
                    typer.echo(f"not for release: {held_back}")
                if report["warnings"]:
                    typer.echo("not for release: the inputs of every chip are limited")
                if "fill_warning" in report:
                    typer.echo(f"warning: {report['fill_warning']}")
                if report["stopped"]:
                    typer.echo(f"the build stopped: {report['stopped']}")
                both = list(report.get("objects_in_two_splits", {}).items())
                for name, splits in both[:20]:
                    typer.echo(f"{name} is seen in {' and '.join(splits)}")
                if len(both) > 20:
                    typer.echo(f"and {len(both) - 20} more objects (check.json)")
                for text in report["fails"][:20]:
                    typer.echo(f"failed check: {text}", err=True)
            return bool(report["complete"]) and not report["fails"]

        _dataset_errors(work)

    @dataset_app.command("chip")
    def chip(
        document: Annotated[Path, _DOCUMENT],
        index: Annotated[int, typer.Option("--index", help="The scene's number, from 0.")],
        out: Annotated[Path, typer.Option("--out", help="The chip's folder; must not exist.")],
        assets: Annotated[list[Path] | None, _ASSETS] = None,
        pack: Annotated[Path | None, _PACK] = None,
    ) -> None:
        """Render one chip of the dataset alone: the same as that chip of a build."""

        def work() -> bool:
            from orss.services.datasets import dataset_chip, load_dataset
            from orss.services.recipes import asset_library
            from orss.services.run import open_materials

            _take_data(say_spectra=pack is None)
            written = dataset_chip(
                load_dataset(document.read_bytes(), document.parent),
                index,
                out,
                library=asset_library(assets),
                pack=open_materials(pack),
                folder=document.parent,
            )
            typer.echo(f"wrote {written}")
            return True

        _dataset_errors(work)


def _add_osm_command(new_app: typer.Typer) -> None:
    @new_app.command("osm")
    def osm_command(
        extract: Annotated[
            Path, typer.Argument(help="An extract you saved: .osm, .osm.pbf or Overpass .json.")
        ],
        bbox: Annotated[
            str,
            typer.Option("--bbox", help="The box: south,west,north,east in degrees."),
        ],
        out: Annotated[
            Path, typer.Option("--out", "-o", help="The scene to write: .yaml or .json.")
        ],
        seed: Annotated[int, typer.Option("--seed", help="Same seed, same scene.")] = 0,
        overwrite: Annotated[
            bool, typer.Option("--overwrite", help="Replace --out if it exists.")
        ] = False,
        allow_empty: Annotated[
            bool,
            typer.Option("--allow-empty", help="Write bare ground where nothing is mapped."),
        ] = False,
        verbose: Annotated[
            bool,
            typer.Option("--verbose", "-v", help="Every line of what was assumed and left out."),
        ] = False,
        buildings: Annotated[
            str,
            typer.Option(
                "--buildings",
                help="detailed: houses with pitched roofs, windows, doors and chimneys. plain: "
                "flat or gabled boxes.",
            ),
        ] = "detailed",
        glass_windows: Annotated[
            bool,
            typer.Option(
                "--glass-windows",
                help="Panes of glass that mirror sun and sky: needs more samples (rare bright "
                "specks at 64) and renders in Python, which is slower.",
            ),
        ] = False,
        month: Annotated[
            int | None,
            typer.Option(
                "--month",
                help="1 to 12, for the grass and the leaves at the place's latitude; unset is "
                "early summer, in leaf.",
            ),
        ] = None,
        climate: Annotated[
            str,
            typer.Option(
                "--climate",
                help="forest, grassland or desert: the natural cover of the region.",
            ),
        ] = "forest",
        grass: Annotated[
            str,
            typer.Option(
                "--grass",
                help="green, mixed or dry grass everywhere; auto draws each mapped area by "
                "place and month.",
            ),
        ] = "auto",
        assets: Annotated[list[Path] | None, _ASSETS] = None,
    ) -> None:
        """A place from OpenStreetMap: ground, roads and buildings. ORSS downloads nothing.

        Prints what was assumed. Exits 0 on success, 1 for a box, seed, extract or output that
        is not usable, and 2 when a file cannot be read or written.
        """
        from orss.errors import InvalidGeoValueError, OrssError, OsmFileError
        from orss.services.osm_file import write_osm_scene
        from orss.services.recipes import asset_library

        try:
            parts = bbox.split(",")
            try:
                south, west, north, east = (float(part) for part in parts)
            except ValueError:
                raise InvalidGeoValueError(
                    "bbox",
                    "takes four numbers, south,west,north,east, in degrees, separated by "
                    f"commas; got {bbox[:80]!r}",
                ) from None
            made = write_osm_scene(
                extract,
                (south, west, north, east),
                seed,
                out,
                overwrite=overwrite,
                allow_empty=allow_empty,
                library=asset_library(assets),
                buildings=buildings,
                glass_windows=glass_windows,
                month=month,
                climate=climate,
                grass=grass,
            )
        except OsmFileError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=2) from None
        except OrssError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=1) from None
        except OSError as exc:
            typer.echo(f"error: cannot write {out}: {exc.strerror}", err=True)
            raise typer.Exit(code=2) from None
        console = Console()
        _print_plain(console, f"{made.objects} objects from {made.ways} ways")
        for line in made.report if verbose else made.brief:
            _print_plain(console, line)
        if not verbose and made.brief != made.report:
            _print_plain(console, f"-v lists all {len(made.report)} lines")
        _print_plain(console, made.credit)
        if made.unfetched.models:
            _print_plain(console, _missing_models_line(made.unfetched, made.path))
        typer.echo(f"wrote {made.path}", err=True)


def _numbers(text: str, field: str, counts: tuple[int, ...], words: str) -> list[float]:
    from orss.errors import InvalidArgumentError

    try:
        found = [float(part) for part in text.replace("x", ",").split(",")]
        if len(found) not in counts:
            raise ValueError
    except ValueError:
        raise InvalidArgumentError(f"{field}: takes {words}; got {text[:60]!r}") from None
    return found


#: the flags and argument of ``orss scene new terrain`` that set each field of its request
_TERRAIN_FLAGS = {
    "source": "ELEVATION",
    "centre": "--centre",
    "size_m": "--size-m",
    "box": "--box",
    "unit": "--unit",
    "vertical_datum": "--vertical-datum",
    "nodata": "--nodata",
    "fill_holes_m": "--fill-holes-m",
    "margin_m": "--margin-m",
    "credit": "--credit",
    "ground_class": "--ground-class",
    "overwrite": "--overwrite",
    "out": "-o",
    "into": "--into",
}


def _terrain_flag(field: str, value: str | None = None) -> str:
    flag = _TERRAIN_FLAGS.get(field, field)
    return flag if value is None else f"{flag} {value}"


def _add_terrain_command(new_app: typer.Typer) -> None:
    @new_app.command("terrain")
    def terrain_command(
        elevation: Annotated[
            Path, typer.Argument(help="An elevation GeoTIFF you have. Nothing is downloaded.")
        ],
        centre: Annotated[
            str | None,
            typer.Option("--centre", help="Middle of the ground: latitude,longitude in degrees."),
        ] = None,
        size_m: Annotated[
            str | None,
            typer.Option("--size-m", help="Metres: 2000, or 2000x1500 (east-west by north-south)."),
        ] = None,
        box: Annotated[
            str | None,
            typer.Option("--box", help="Instead of both: south,west,north,east in degrees."),
        ] = None,
        out: Annotated[
            Path | None, typer.Option("--out", "-o", help="The new scene: .yaml or .json.")
        ] = None,
        into: Annotated[
            Path | None,
            typer.Option("--into", help="Instead of -o: a scene to add the terrain to."),
        ] = None,
        unit: Annotated[
            str | None, typer.Option(help="m, for a file that does not name its height unit.")
        ] = None,
        vertical_datum: Annotated[
            str | None,
            typer.Option(help="What heights are from, if the file does not say: NAVD88, EGM2008."),
        ] = None,
        nodata: Annotated[
            float | None, typer.Option(help="Value of missing posts, if the file declares none.")
        ] = None,
        fill_holes_m: Annotated[
            float | None, typer.Option(help="Fill holes of missing posts up to this width, m.")
        ] = None,
        margin_m: Annotated[
            float | None,
            typer.Option(help="Ground kept beyond the area for views and shadows; default 500."),
        ] = None,
        credit: Annotated[
            str | None,
            typer.Option(help="copernicus-glo-30, usgs-3dep, or the words to show."),
        ] = None,
        ground_class: Annotated[
            str | None,
            typer.Option(help="Material class of a new ground, e.g. surface.lawn (needs spectra)."),
        ] = None,
        overwrite: Annotated[
            bool, typer.Option("--overwrite", help="Replace --out if it exists.")
        ] = False,
    ) -> None:
        """Real terrain from an elevation file: writes a terrain file and a scene that uses it.

        Heights are metres above the file's vertical datum; the scene's x is east, y north.
        Exits 0 on success, 1 when something asked for or the file is not usable, and 2 when
        a file cannot be read or written.
        """
        from orss.errors import OrssError, SpecValidationError
        from orss.services.terrain_import import request_from, write_terrain_scene

        try:
            values: dict[str, object] = {}
            if centre is not None:
                values["centre"] = _numbers(centre, "--centre", (2,), "latitude,longitude")
            if size_m is not None:
                sides = _numbers(size_m, "--size-m", (1, 2), "metres: 2000 or 2000x1500")
                values["size_m"] = (sides[0], sides[-1])
            if box is not None:
                values["box"] = _numbers(box, "--box", (4,), "south,west,north,east")
            given = {
                "unit": unit,
                "vertical_datum": vertical_datum,
                "nodata": nodata,
                "fill_holes_m": fill_holes_m,
                "margin_m": margin_m,
                "credit": credit,
            }
            values |= {key: value for key, value in given.items() if value is not None}
            request = request_from(values, _terrain_flag, elevation)
            report = write_terrain_scene(
                elevation,
                request,
                out=out,
                into=into,
                ground_class=ground_class,
                overwrite=overwrite,
                say=_terrain_flag,
            )
        except SpecValidationError as exc:
            for found in exc.issues:
                typer.echo(f"error: {found}", err=True)
            raise typer.Exit(code=1) from None
        except OrssError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=1) from None
        except OSError as exc:
            typer.echo(f"error: cannot write {out or into}: {exc.strerror}", err=True)
            raise typer.Exit(code=2) from None
        console = Console()
        for line in report.lines():
            _print_plain(console, line)


def _add_recipe_commands(new_app: typer.Typer) -> None:
    @new_app.command("car-park")
    def car_park_command(
        bays: Annotated[int | None, typer.Option(help="Parking bays; default 60.")] = None,
        rows: Annotated[int | None, typer.Option(help="Rows of bays; default by size.")] = None,
        occupancy: Annotated[
            float | None, typer.Option(help="Share of bays with a car; default 0.7.")
        ] = None,
        standard: Annotated[str | None, typer.Option(help="uk (default) or us.")] = None,
        condition: Annotated[float | None, _CONDITION] = None,
        seed: Annotated[int | None, _SEED] = None,
        spectra: Annotated[str | None, _SPECTRA] = None,
        settings: Annotated[list[str] | None, _SET] = None,
        out: Annotated[Path | None, _OUT] = None,
        project: Annotated[Path | None, _PROJECT] = None,
        name: Annotated[str, _NAME] = "main",
        base_revision: Annotated[int | None, _BASE] = None,
        assets: Annotated[list[Path] | None, _ASSETS] = None,
    ) -> None:
        """A car park: bays, aisles, markings, cars, a kerb, islands and wear."""
        values = {"bays": bays, "rows": rows, "occupancy": occupancy, "standard": standard,
                  "condition": condition, "seed": seed, "spectra": spectra}  # fmt: skip
        _new_scene("car_park", values, settings, out, project, name, base_revision, assets)

    @new_app.command("container-terminal")
    def container_terminal_command(
        fill: Annotated[
            float | None, typer.Option(help="Share of yard bays used; default 0.8.")
        ] = None,
        max_tiers: Annotated[int | None, typer.Option(help="Stack height, 1 to 4.")] = None,
        traffic: Annotated[float | None, typer.Option(help="Vehicles, 0 to 2; default 1.")] = None,
        condition: Annotated[float | None, _CONDITION] = None,
        seed: Annotated[int | None, _SEED] = None,
        spectra: Annotated[str | None, _SPECTRA] = None,
        settings: Annotated[list[str] | None, _SET] = None,
        out: Annotated[Path | None, _OUT] = None,
        project: Annotated[Path | None, _PROJECT] = None,
        name: Annotated[str, _NAME] = "main",
        base_revision: Annotated[int | None, _BASE] = None,
        assets: Annotated[list[Path] | None, _ASSETS] = None,
    ) -> None:
        """A container terminal: quay, cranes, stacks, lanes, gate and depot."""
        values = {"fill": fill, "max_tiers": max_tiers, "traffic": traffic,
                  "condition": condition, "seed": seed, "spectra": spectra}  # fmt: skip
        _new_scene(
            "container_terminal", values, settings, out, project, name, base_revision, assets
        )

    @new_app.command("pool")
    def pool_command(
        deep_m: Annotated[
            float | None, typer.Option(help="Depth of the deepest third, m; default 10.")
        ] = None,
        deck_m: Annotated[float | None, typer.Option(help="Deck width, m; default 2.")] = None,
        seed: Annotated[int | None, _SEED] = None,
        settings: Annotated[list[str] | None, _SET] = None,
        out: Annotated[Path | None, _OUT] = None,
        project: Annotated[Path | None, _PROJECT] = None,
        name: Annotated[str, _NAME] = "main",
        base_revision: Annotated[int | None, _BASE] = None,
    ) -> None:
        """A pool over sand, 1, 3 and 10 m deep, with a deck. Pure water; --set water=green_lake."""
        values = {"deep_m": deep_m, "deck_m": deck_m, "seed": seed}
        _new_scene("pool", values, settings, out, project, name, base_revision, None)

    @new_app.command("lawn")
    def lawn_command(
        width_m: Annotated[float | None, typer.Option(help="East to west; default 40.")] = None,
        depth_m: Annotated[float | None, typer.Option(help="South to north; default 30.")] = None,
        condition: Annotated[float | None, _CONDITION] = None,
        seed: Annotated[int | None, _SEED] = None,
        spectra: Annotated[str | None, _SPECTRA] = None,
        settings: Annotated[list[str] | None, _SET] = None,
        out: Annotated[Path | None, _OUT] = None,
        project: Annotated[Path | None, _PROJECT] = None,
        name: Annotated[str, _NAME] = "main",
        base_revision: Annotated[int | None, _BASE] = None,
        assets: Annotated[list[Path] | None, _ASSETS] = None,
    ) -> None:
        """A lawn: turf, walks, desire lines and damage."""
        values = {"width_m": width_m, "depth_m": depth_m, "condition": condition, "seed": seed,
                  "spectra": spectra}  # fmt: skip
        _new_scene("lawn", values, settings, out, project, name, base_revision, assets)


def _new_scene(
    recipe: str,
    values: Mapping[str, object],
    settings: list[str] | None,
    out: Path | None,
    project: Path | None,
    name: str,
    base_revision: int | None,
    assets: list[Path] | None,
) -> None:
    """Exit 0 on success, 1 for a parameter or document that is wrong, 2 for other failures."""
    import yaml

    from orss.errors import InvalidRecipeParameterError, OrssError
    from orss.scene.recipes.assets import install_assets
    from orss.services.models import missing_in_scene, missing_sentence, unfetched
    from orss.services.recipes import (
        SPECTRA_NOTE,
        asset_library,
        recipe_document,
        save_recipe,
    )
    from orss.specs.codes import IssueCode

    parameters = {key: value for key, value in values.items() if value is not None}
    try:
        for setting in settings or []:
            key, equals, text = setting.partition("=")
            if not equals or not key or len(text) > 1000:
                raise InvalidRecipeParameterError("set", "takes NAME=VALUE")
            try:
                parameters[key] = yaml.safe_load(text)
            except yaml.YAMLError:
                raise InvalidRecipeParameterError(key[:40], "is not a YAML value") from None
        library = asset_library(assets)
        use_fetched_pack()  # spectrum ids are looked up in it, as a run would
        if project is not None:
            if out is not None:
                raise InvalidRecipeParameterError("out", "cannot be used with --project")
            saved = save_recipe(
                project,
                name,
                recipe,
                parameters,
                base_revision=base_revision,
                author="cli",
                library=library,
            )
            for issue in saved.issues or saved.warnings:
                if issue.code == IssueCode.MISSING_MODELS.value:
                    continue  # said below, with the size and the command
                typer.echo(f"{issue.path}: {issue.message}", err=True)
            if not saved.valid:
                raise typer.Exit(code=1)
            number = "" if saved.revision is None else f" revision {saved.revision.number}"
            typer.echo(f"saved scene {name}{number}")
            if SPECTRA_NOTE in saved.message:
                typer.echo(f"note: {SPECTRA_NOTE}", err=True)
            if (found := missing_in_scene(project, name)).models:
                scene = project / "documents" / "scenes" / f"{name}.yaml"
                typer.echo(_missing_models_line(found, scene), err=True)
            return
        built = recipe_document(recipe, parameters, library)
        for issue in built.issues:
            typer.echo(f"{issue.path}: {issue.message}", err=True)
        for note in built.notes:
            typer.echo(f"note: {note}", err=True)
        if any(issue.severity == "error" for issue in built.issues):
            typer.echo("error: the recipe's scene is not valid; nothing was written", err=True)
            raise typer.Exit(code=1)
        if out is None:
            typer.echo(built.text, nl=False)
            if library is not None:
                typer.echo("note: mesh files are copied only with --out or --project", err=True)
            absent = unfetched(built.document, library, Path(os.devnull))
            if absent.models:
                typer.echo(
                    f"note: {missing_sentence(absent)}; write it with --out FILE, then "
                    "`orss data get models --scene FILE` gets them",
                    err=True,
                )
            return
        taken = f"error: {out} exists; choose another --out"
        if out.exists():
            typer.echo(taken, err=True)
            raise typer.Exit(code=1)
        out.parent.mkdir(parents=True, exist_ok=True)
        if library is not None:
            install_assets(built.document, library, out.parent, skip_missing=True)
        try:
            with out.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(built.text)
        except FileExistsError:  # made since it was looked for
            typer.echo(taken, err=True)
            raise typer.Exit(code=1) from None
        typer.echo(f"wrote {out}", err=True)
        absent = unfetched(built.document, library, out.parent)
        if absent.models:
            typer.echo(_missing_models_line(absent, out), err=True)
    except InvalidRecipeParameterError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    except (OrssError, OSError) as exc:
        typer.echo(f"error: {exc or type(exc).__name__}", err=True)
        raise typer.Exit(code=2) from None


app = build_app()


#: The same as ``QUESTION`` of packaging/macos/launch.py (a test holds the two together).
_APPLICATION_QUESTION = "ORSS asks: "


def _ask_the_application(sentence: str) -> bool:
    """Ask the macOS application (packaging/macos/launch.py): one line out, the answer in."""
    typer.echo(f"{_APPLICATION_QUESTION}{sentence}", err=True)
    return sys.stdin.readline().strip() == "yes"


def _ask(question: str) -> bool:
    """Ask a yes-or-no question. The end of the input is a "no"; Ctrl+C still stops."""
    try:
        return typer.confirm(question, err=True)
    except typer.Abort as exc:  # raised for both: the cause tells them apart
        if isinstance(exc.__context__, KeyboardInterrupt):
            raise exc.__context__ from None
        typer.echo("", err=True)
        return False


def _open_standard_streams() -> None:
    """Give a process started without standard input or output (``pythonw``, a service,
    ``>&-``) the null device: writing to none would fail, and a file opened next would be
    given the free descriptor and receive what is meant for the terminal."""
    for descriptor in (0, 1, 2):
        try:
            os.fstat(descriptor)
        except OSError:
            os.open(os.devnull, os.O_RDWR)  # takes the lowest free descriptor: this one
    for name, mode in (("stdin", "r"), ("stdout", "w"), ("stderr", "w")):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, mode, encoding="utf-8"))  # noqa: PTH123, SIM115


def main() -> None:
    """Console-script entry point."""
    if not getattr(sys, "frozen", False):
        _os.allow_restart()  # a run that needs less memory starts the program again
    _open_standard_streams()
    _os.utf8_output()
    app()
