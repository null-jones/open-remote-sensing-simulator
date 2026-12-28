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
_SOME_NAME = typer.Argument(
    help="A name from `orss data list`, or `models`; without one, all that is missing."
)
_MODEL_IDS = typer.Argument(help="With `models`: ids of published models.")
_SCENE = typer.Option("--scene", help="With `models`: fetch what this scene file needs.")
_DATASET = typer.Option("--dataset", help="With `models`: fetch what this dataset file needs.")
_FINE = typer.Option("--fine", help="With `models` and ids: their finer level too.")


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
    lines.append(_models_line())
    return [*lines, "`orss data list --long` shows folders, licences and what is in use."]


def _models_line() -> str:
    """The published 3D models, which are fetched one by one (`orss data get models`)."""
    from orss.services.models import published_state

    fetched, published, size = published_state()
    state = f"{fetched} of {published} here"
    how = "3D models, fetched as scenes need them"
    return f"{'models':<12}  {state:<21}  {_mb(size):>8}  {how}"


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
    return [*lines, "Fetched as scenes need them", f"  {_models_line()}"]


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


_SHAPES_HINT = (
    "Without a network: ORSS_PUBLISHED_MODELS=off uses simple shapes; write the scene or build "
    "the dataset again with it."
)


def _run(work: Callable[[], None], unreachable: str = _IMPORT_HINT) -> None:
    """Exit 1 for a name that is wrong, 2 for a failure, 130 when stopped with Ctrl+C."""
    from orss.errors import DataError, OrssError, UnknownDataError, UnknownModelError

    try:
        work()
    except (UnknownDataError, UnknownModelError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    except (DataError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        if unreachable and getattr(exc, "reason", "") == "unreachable":
            typer.echo(unreachable, err=True)
        raise typer.Exit(code=2) from None
    except OrssError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None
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


#: two lines, for a gas table that cannot be built without a key
KEY_HELP = (
    "No HITRAN key: register (free) at https://hitran.org and copy the key from your profile page."
    "\nSave it in ~/.config/orss/hitran_api_key and run: chmod 600 ~/.config/orss/hitran_api_key"
)


def _finish(status: DataStatus, as_json: bool, *, installed: bool) -> None:
    if as_json:
        typer.echo(json.dumps(_as_dict(status), indent=2))
    else:
        where = f"in {status.path}"
        said = f"Installed {status.name}" if installed else f"{status.name} is already"
        typer.echo(f"{said} {where}")
        typer.echo("`orss run` and `orss serve` find it without a setting; a running server too.")


def _describe(status: DataStatus, replaces: tuple[str, ...]) -> None:
    """What, from where, under what terms, how much and where to, before it is asked."""
    typer.echo(f"{status.name}: {status.title}. {status.purpose}", err=True)
    typer.echo(f"  from: {status.page}", err=True)
    typer.echo(f"  terms: {status.licence}", err=True)
    for file in status.files:
        typer.echo(f"  {file.file}: {file.licence}", err=True)
    if replaces:
        typer.echo(f"  replaces: {', '.join(replaces)}", err=True)
    if status.kind == "build":
        size = f"about {_mb(status.bytes or 0)}, about {status.minutes} minutes to build"
    else:
        size = (
            f"{_mb(status.bytes or 0)}, {_mb((status.bytes or 0) - status.present_bytes)} to fetch"
        )
    typer.echo(f"  size: {size}", err=True)
    typer.echo(f"  goes to: {status.path}", err=True)


def _get(
    catalogue: Catalogue | None, name: str | None, *, yes: bool, as_json: bool, build: bool
) -> None:
    """Everything missing, or one data set. Exit 2 if anything failed."""
    from orss.errors import UnknownDataError
    from orss.services.data import load_catalogue, plan_install
    from orss.services.data_setup import (
        SetupProgress,
        building_catalogue,
        data_listing,
        fetch_data,
        hitran_key_problem,
        is_built,
        plan_setup,
    )

    catalogue = catalogue or load_catalogue()
    if build:
        if name not in {b.name for b in catalogue.built}:
            raise UnknownDataError("--build needs the name of data ORSS can build: gas-table")
        catalogue = building_catalogue(catalogue, [name])
    names = None if name is None else [name]
    builds = {b.name for b in catalogue.built if b.ready is None}
    plan = plan_setup(names, catalogue, build=build)
    listed = data_listing(catalogue)
    # a gas table that is not here is not built unasked
    absent = ("missing", "partial")
    lacking = [s for s in listed if s.name in builds and s.state in absent]
    todo = []
    for status in plan:
        replaces: tuple[str, ...] = ()
        if status.name in builds:
            if is_built(status.name, catalogue):
                continue
        else:
            found = plan_install(status.name, catalogue)
            if not found.needed:
                continue  # by checksum: nothing to ask about
            replaces = found.replaces
            status = dataclasses.replace(
                status, present_bytes=(status.bytes or 0) - found.fetch_bytes
            )
        todo.append((status, replaces))
    for status, replaces in todo:
        _describe(status, replaces)
    if todo:
        typer.echo("citations: orss data list --json", err=True)
        total = sum((s.bytes or 0) - (0 if s.kind == "build" else s.present_bytes) for s, _ in todo)
        typer.echo(f"total to fetch: {_mb(max(total, 0))}", err=True)
        if not yes:
            _confirm("Download?", "nothing was downloaded")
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
    asked = {s.name for s, _ in todo}
    now = {s.name: s for s in data_listing(catalogue)}
    if as_json and name is not None and done.ok:
        typer.echo(json.dumps(_as_dict(now[name]), indent=2))
    elif as_json:
        typer.echo(json.dumps([dataclasses.asdict(i) for i in done.items], indent=2))
    else:
        for item in done.items:
            if item.outcome == "failed":
                typer.echo(f"{item.name}: failed", err=True)
                typer.echo(f"error: {item.detail}", err=True)
            elif item.name in asked:
                typer.echo(f"Installed {item.name} in {now[item.name].path}")
            elif name is not None:
                typer.echo(f"{item.name} is already in {now[item.name].path}")
        if name is None and not todo:
            typer.echo("Everything ORSS can fetch is here.")
        if name is None and lacking:
            typer.echo(
                f"Not included, and not fetched: {', '.join(s.title for s in lacking)}. "
                f"`orss data get {lacking[0].name} --build` builds it."
            )
        if done.items and done.ok:
            typer.echo(
                "`orss run` and `orss serve` find it without a setting; a running server too."
            )
    failed = [i for i in done.items if i.outcome == "failed"]
    if any(i.reason == "unreachable" for i in failed):
        typer.echo(_IMPORT_HINT, err=True)
    if any(i.name in builds for i in failed) and (problem := hitran_key_problem()):
        typer.echo(f"{problem}\n{KEY_HELP}", err=True)
    if failed:
        typer.echo("Run the same command again to go on with what failed.", err=True)
        raise typer.Exit(code=2)


def _get_models(
    ids: list[str],
    scene: Path | None,
    dataset: Path | None,
    *,
    fine: bool,
    yes: bool,
    as_json: bool,
) -> None:
    """Published models by id, or those a scene or dataset file names and lacks."""
    from orss.errors import UnknownModelError
    from orss.services import models

    if sum((bool(ids), scene is not None, dataset is not None)) != 1:
        typer.echo("error: give model ids, or --scene FILE, or --dataset FILE", err=True)
        raise typer.Exit(code=1)
    library = None
    if dataset is not None:
        from orss.services.datasets import load_dataset

        spec = load_dataset(dataset.read_bytes(), dataset.parent)
        requests = models.dataset_requests(spec, models.library_with_published())
    elif scene is None:
        index = models.shipped_index()
        for model_id in ids:
            if index.get(model_id) is None:
                raise UnknownModelError(f"no published model {model_id!r}")
        requests = dict.fromkeys(ids, fine)
    else:
        library = models.library_with_published()
        requests = models.file_requests(scene, library)
        for path in models.unknown_in_file(scene, library):
            typer.echo(f"warning: no model ORSS knows has {path}; it cannot be fetched", err=True)
    needed = models.needed_models(requests)
    todo = [m for m in needed.models if m.download_bytes]
    for model in todo:
        typer.echo(
            f"{model.id}: {model.name}, by {model.author}, {model.licence}, "
            f"{_mb(model.download_bytes)}, {model.source_url}",
            err=True,
        )
    if todo:
        typer.echo(f"total to fetch: {_mb(needed.total_bytes)}", err=True)
        if not yes:
            _confirm("Download?", "nothing was downloaded")
    console_line = ProgressLine(
        lambda text: typer.echo(text, nl=False, err=True),
        terminal=typer.get_text_stream("stderr").isatty(),
    )

    def show(p: DataProgress) -> None:
        console_line(p.done_bytes / p.total_bytes, p.name)

    try:
        fetched = models.fetch_models(requests, progress=show)
    finally:
        console_line.clear()
    installed = [] if scene is None or library is None else models.install_beside(scene, library)
    if as_json:
        typer.echo(json.dumps({"fetched": list(fetched), "files_installed": len(installed)}))
        return
    for name in fetched:
        typer.echo(f"Fetched {name}")
    if installed:
        typer.echo(f"Copied {len(installed)} files beside {scene}")
    elif not fetched:
        typer.echo("Nothing to fetch: the models are here.")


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
        ids: Annotated[list[str] | None, _MODEL_IDS] = None,
        yes: Annotated[bool, _YES] = False,
        as_json: Annotated[bool, _JSON] = False,
        build: Annotated[bool, _BUILD] = False,
        scene: Annotated[Path | None, _SCENE] = None,
        dataset: Annotated[Path | None, _DATASET] = None,
        fine: Annotated[bool, _FINE] = False,
    ) -> None:
        """Get data, after saying what, from where, how much and under what terms.

        `orss data get models ID...`, `--scene FILE` or `--dataset FILE` gets 3D models.
        """
        if name == "models":
            if build:
                raise typer.BadParameter("--build is for the gas table")
            from orss.services.models import written_by_orss

            # simple shapes come with writing a scene, which a hand-written one has no way to do
            _run(
                lambda: _get_models(ids or [], scene, dataset, fine=fine, yes=yes, as_json=as_json),
                _SHAPES_HINT if scene is None or written_by_orss(scene) else "",
            )
            return
        if ids or scene is not None or dataset is not None or fine:
            raise typer.BadParameter(
                "model ids, --scene, --dataset and --fine go with `get models`"
            )
        _run(lambda: _get(catalogue, name, yes=yes, as_json=as_json, build=build))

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
