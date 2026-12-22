"""The public functions: run a loaded bundle, or a run file."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from orss.materials.pack import MaterialPack
from orss.services.run.estimate import RunEstimate, estimate_run, mesh_memory_bytes
from orss.services.run.live import PreviewSink
from orss.services.run.output import check_output
from orss.services.run.pipeline import (
    Progress,
    RunReport,
    TileOrder,
    check_resources,
    execute_run,
)
from orss.services.run.plan import load_run, plan_run
from orss.services.run.product import require_product
from orss.services.run.renderer import RenderBackend
from orss.services.specs.crosscheck import RunBundle, load_run_bundle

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
    leaves: MaterialPack | str | os.PathLike[str] | None = None,
    preview: bool = False,
    overwrite: bool = False,
    into_existing: bool = False,
    backend: RenderBackend | None = None,
    progress: Progress | None = None,
    check_cancelled: Callable[[], None] | None = None,
    tile_order: TileOrder | None = None,
    live: PreviewSink | None = None,
) -> RunReport:
    """Simulate a loaded run and write its products into ``output_dir``.

    Everything that can be refused is refused before rendering. See
    :func:`~orss.services.run.plan.plan_run` and
    :func:`~orss.services.run.pipeline.execute_run` for the arguments.

    Raises:
        SpecValidationError: the run asks for something that cannot be done.
        RunOutputError: the output directory cannot be used.
    """
    plan = plan_run(bundle, base_dir, pack=pack, leaves=leaves, preview=preview, backend=backend)
    return execute_run(
        plan,
        output_dir,
        overwrite=overwrite,
        into_existing=into_existing,
        progress=progress,
        check_cancelled=check_cancelled,
        tile_order=tile_order,
        live=live,
    )


def run_file(
    run_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str] | None = None,
    *,
    materials: MaterialPack | str | os.PathLike[str] | None = None,
    leaves: MaterialPack | str | os.PathLike[str] | None = None,
    preview: bool = False,
    overwrite: bool = False,
    into_existing: bool = False,
    backend: RenderBackend | None = None,
    progress: Progress | None = None,
    check_cancelled: Callable[[], None] | None = None,
    on_estimate: Callable[[RunEstimate], None] | None = None,
) -> RunReport:
    """Load a run file (and its material pack if the scene needs one) and simulate it.

    What can be refused from the documents and the output directory alone is refused before the
    pack is loaded, which can take minutes. ``on_estimate`` is told what the run will need.
    """
    if output_dir is None:
        output_dir = default_output_dir(run_path, preview)
    if not into_existing:
        check_output(Path(output_dir).resolve(), overwrite)
    if progress:
        progress(0.0, "reading the documents")
    documents = load_run_bundle(Path(run_path))
    require_product(documents, preview=preview)
    estimate = estimate_run(documents, preview=preview)
    scene_dir = Path(run_path).parent / documents.run.scene.path.rpartition("/")[0]
    estimate = replace(
        estimate, memory_bytes=estimate.memory_bytes + mesh_memory_bytes(documents, scene_dir)
    )
    check_resources(estimate, Path(output_dir).resolve())
    if on_estimate:
        on_estimate(estimate)
    bundle, pack = load_run(run_path, materials)
    return run_simulation(
        bundle,
        Path(run_path).parent,
        output_dir,
        pack=pack,
        leaves=leaves,
        preview=preview,
        overwrite=overwrite,
        into_existing=into_existing,
        backend=backend,
        progress=progress,
        check_cancelled=check_cancelled,
    )
