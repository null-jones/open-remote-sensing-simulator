"""Run a plan into its output directory, the whole image held or written as its tiles come."""

from __future__ import annotations

import os
import secrets
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from orss import _os
from orss.errors import RunOutputError
from orss.services.run import pipeline as run_pipeline
from orss.services.run.credits import ATTRIBUTION_NAME
from orss.services.run.live import PreviewSink, live_preview
from orss.services.run.output import (
    PICTURE_GEOTIFF_NAME,
    PRODUCT_NAME,
    QUICKLOOK_NAME,
    SUMMARY_NAME,
    check_output,
    move_results,
    recover_output,
    replace_output,
    staging_directory,
    sweep_dead_runs,
)
from orss.services.run.plan import RunPlan
from orss.services.run.streamed import execute_streamed

__all__ = ["execute_run"]


def execute_run(
    plan: RunPlan,
    output_dir: str | os.PathLike[str],
    *,
    overwrite: bool = False,
    into_existing: bool = False,
    progress: run_pipeline.Progress | None = None,
    check_cancelled: Callable[[], None] | None = None,
    tile_order: run_pipeline.TileOrder | None = None,
    live: PreviewSink | None = None,
) -> run_pipeline.RunReport:
    """Run a plan and write its products.

    Args:
        plan: from :func:`~orss.services.run.plan.plan_run`.
        output_dir: a new or empty directory, or with ``overwrite`` an earlier run's.
        into_existing: keep ``output_dir`` itself (a job's directory) and move the results into
            it, the summary last, instead of renaming a finished directory into place.
        progress: called with a fraction in [0, 1] and what is happening.
        check_cancelled: called at least every few tenths of a second between tiles, strips and
            while the atmosphere is computed; raises to stop the run.
        tile_order: reorders the render tiles (the result does not depend on it).
        live: where to send pictures of the run while it works (see
            :mod:`orss.services.run.live`); None: none are made.
            The products are the same bytes with or without.

    Raises:
        RunOutputError: the output directory is in use, or there is not enough disk or memory.
    """
    output = Path(output_dir).resolve()
    recovered: list[str] = []
    if not into_existing:
        recovered = recover_output(output)
        try:
            check_output(output, overwrite)
        except RunOutputError as exc:
            if not recovered:
                raise
            raise RunOutputError(f"{exc} ({'; '.join(recovered)})") from exc
        sweep_dead_runs(output.parent, output.name)
    run_pipeline.check_resources(plan.estimate, output)
    output.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(4)
    place = output if into_existing else output.parent
    stem = "" if into_existing else f".{output.name}"
    with staging_directory(place / f"{stem}.partial-{token}") as staging:
        report = _execute(plan, staging, output, progress, check_cancelled, tile_order, live)
        late = list(recovered)
        if into_existing:
            names = (
                PRODUCT_NAME,
                QUICKLOOK_NAME,
                PICTURE_GEOTIFF_NAME,
                ATTRIBUTION_NAME,
                SUMMARY_NAME,
            )
            move_results(staging, output, token, names)
        elif kept := replace_output(staging, output, token, overwrite):
            late.append(kept)
        if late:
            report = replace(
                report,
                warnings=(*report.warnings, *late),
                late_warnings=(*report.late_warnings, *late),
            )
    if progress:
        progress(1.0, "done")
    return report


def _execute(
    plan: RunPlan,
    staging: Path,
    output: Path,
    progress: run_pipeline.Progress | None,
    check_cancelled: Callable[[], None] | None,
    tile_order: run_pipeline.TileOrder | None,
    sink: PreviewSink | None,
) -> run_pipeline.RunReport:
    clock = run_pipeline._Clock()

    def tell(fraction: float, stage: str) -> None:
        if check_cancelled:
            check_cancelled()
        if progress:
            progress(fraction, stage)

    if plan.estimate.streamed:
        return execute_streamed(
            plan, staging, output, clock, tell, check_cancelled, tile_order, sink
        )
    scratch = staging / "scratch"
    scratch.mkdir()
    with live_preview(plan, sink, check_cancelled) as live:
        made = run_pipeline._simulate(plan, scratch, clock, tell, check_cancelled, tile_order, live)
        tell(0.95, "writing")
        report = run_pipeline._write(plan, made, staging, output, clock)
    del made  # its arrays are mapped from the scratch files
    _os.remove_tree(scratch)
    return report
