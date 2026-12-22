"""The public functions: run a loaded bundle, or a run file."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

from orss.materials.pack import MaterialPack
from orss.services.run.pipeline import Progress, RunReport, TileOrder, execute_run
from orss.services.run.plan import load_run, plan_run
from orss.services.run.renderer import RenderBackend
from orss.services.specs.crosscheck import RunBundle

__all__ = ["default_output_dir", "run_file", "run_simulation"]


def default_output_dir(run_path: str | os.PathLike[str], preview: bool = False) -> Path:
    """``outputs/<run name>`` under the working directory (``-preview`` added for a preview)."""
    name = Path(run_path).name
    for suffix in (".yaml", ".yml", ".json", ".run"):
        name = name.removesuffix(suffix)
    return Path("outputs") / (f"{name}-preview" if preview else name)


def run_simulation(
    bundle: RunBundle,
    base_dir: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    pack: MaterialPack | None = None,
    preview: bool = False,
    overwrite: bool = False,
    into_existing: bool = False,
    backend: RenderBackend | None = None,
    progress: Progress | None = None,
    check_cancelled: Callable[[], None] | None = None,
    tile_order: TileOrder | None = None,
) -> RunReport:
    """Simulate a loaded run and write its products into ``output_dir``.

    Everything that can be refused is refused before rendering. See
    :func:`~orss.services.run.plan.plan_run` and
    :func:`~orss.services.run.pipeline.execute_run` for the arguments.

    Raises:
        SpecValidationError: the run asks for something that cannot be done.
        RunOutputError: the output directory cannot be used.
    """
    plan = plan_run(bundle, base_dir, pack=pack, preview=preview, backend=backend)
    return execute_run(
        plan,
        output_dir,
        overwrite=overwrite,
        into_existing=into_existing,
        progress=progress,
        check_cancelled=check_cancelled,
        tile_order=tile_order,
    )


def run_file(
    run_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str] | None = None,
    *,
    materials: MaterialPack | str | os.PathLike[str] | None = None,
    preview: bool = False,
    overwrite: bool = False,
    into_existing: bool = False,
    backend: RenderBackend | None = None,
    progress: Progress | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> RunReport:
    """Load a run file (and its material pack if the scene needs one) and simulate it."""
    if progress:
        progress(0.0, "reading the documents")
    bundle, pack = load_run(run_path, materials)
    return run_simulation(
        bundle,
        Path(run_path).parent,
        default_output_dir(run_path, preview) if output_dir is None else output_dir,
        pack=pack,
        preview=preview,
        overwrite=overwrite,
        into_existing=into_existing,
        backend=backend,
        progress=progress,
        check_cancelled=check_cancelled,
    )
