"""The surroundings of a streamed run that states none: a first pass, and how far off it can be.

A small run lights each pixel's surroundings with the mean transfer ``<K>`` of its own image,
known once every tile is traced. A streamed run assembles tiles as they come, so it takes
``<K>`` from a render made beforehand (:func:`~orss.services.run.estimate.first_pass_size`:
coarser pixels, or for a scene with glass or metal the full frame at few samples), with seeds
of its own.

The full-size tiles are still accumulated, so at the end the true ``<K>`` is known and the
error is measured rather than guessed (:func:`error_bound`). Radiance is
``L = L(K_iso = 0) + K_iso (L(K_iso = 1) - L(K_iso = 0))`` in every term that depends on the
surroundings, so the difference made by two environments is, for any pixel with
``0 <= K_iso <= k``, at most its larger value at the two ends.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.model import AtmosphereTables
from orss.render.assembly import Environment, EnvironmentAccumulator, MeanTransfer
from orss.render.transfer import TransferBlock
from orss.render.view_assembly import ViewAssembler
from orss.services.run import pipeline as run_pipeline
from orss.services.run.estimate import first_pass_size
from orss.services.run.plan import RunPlan
from orss.services.run.renderer import RenderTile, Window
from orss.services.run.tiles import trace_tiles

__all__ = ["FirstPass", "Means", "error_bound", "run_first_pass"]

#: Tag of the first pass's seed (``SeedSequence([run seed, tag])``).
SEED_TAG = 0x4650


@dataclass(frozen=True)
class Means:
    """The means of the whole frame that assembly needs, by name (ADR-0007)."""

    transfer: MeanTransfer


@dataclass(frozen=True)
class FirstPass:
    """What the first pass gives: its means, the environment made of them, and its size."""

    means: Means
    environment: Environment
    rows: int
    columns: int
    samples_per_pixel: int


def run_first_pass(
    plan: RunPlan,
    made: run_pipeline._Prepared,
    check_cancelled: Callable[[], None] | None,
    tell: Callable[[int, int], None] | None = None,
) -> FirstPass:
    """Render the frame small and take its mean transfer as the surroundings. ``tell`` is given
    the number of tiles done and of all of them, before each group of tiles."""
    frame = (plan.camera.rows, plan.camera.columns)
    rows, columns, spp = first_pass_size(
        *frame, plan.samples_per_pixel, plan.diffuse_limit is not None
    )
    camera = replace(
        plan.camera,
        rows=rows,
        columns=columns,
        nadir_gsd_m=plan.camera.nadir_gsd_m * plan.camera.columns / columns,
    )
    seed = np.random.SeedSequence([plan.bundle.run.seed, SEED_TAG]).generate_state(1, np.uint64)
    renderer = made.renderer.variant(camera, spp, int(seed[0]), plan.transfer_nm)
    accumulator = EnvironmentAccumulator((rows, columns), diffuse_limit=plan.diffuse_limit)
    windows = renderer.windows()
    workers = made.renderer.workers

    def take(window: Window, tile: RenderTile) -> None:
        accumulator.add(tile.transfer)

    def before(done: int) -> None:
        if tell is not None:
            tell(done, len(windows))

    trace_tiles(renderer.render, windows, workers, check_cancelled, take, before)
    # as the environment of a small run, from these means
    environment = accumulator.finalize(
        made.tables,
        image_extent_m=plan.image_extent_m,
        warnings=tuple(w for w in plan.warnings if w not in plan.blur_warnings),
    )
    described = f"image mean, from a first pass of {rows} x {columns} pixels at {spp} samples"
    environment = replace(
        environment,
        image_shape=frame,
        provenance=replace(environment.provenance, environment=described),
    )
    return FirstPass(Means(accumulator.mean_transfer()), environment, rows, columns, spp)


def error_bound(
    plan: RunPlan,
    tables: AtmosphereTables,
    used: tuple[Environment, ViewAssembler | None],
    true: tuple[Environment, ViewAssembler | None],
    k_iso_max: float,
) -> NDArray[np.float64]:
    """Most that the radiance of each band differs between the environment ``used`` and the
    ``true`` one, W m^-2 sr^-1 nm^-1, for pixels with ``0 <= K_bounce <= k_iso_max``.

    With per-pixel views the two are compared at the corners and the centre of the traced
    image. A blur's weights are positive and sum to one, so the bound holds after it too.
    """
    rows, columns = used[0].image_shape
    nodes = plan.transfer_nm.size
    bases = len(tables.sky_bases)
    places = [(0, 0)]
    if used[1] is not None:
        right = max(columns - 2, 0)
        places += [(0, right), (rows - 1, 0), (rows - 1, right), (rows // 2, columns // 2)]
    worst: NDArray[np.float64] = np.zeros(plan.grid.size)
    for row, column in places:
        k_sky = np.zeros((bases, 1, 2, nodes))
        # the sun shapes' share is the same in both, so this makes K_bounce k_iso_max
        k_sky[:, 0, 1] = k_iso_max
        probe = TransferBlock(
            wavelength_nm=plan.transfer_nm,
            k_dir=np.zeros((1, 2, nodes)),
            k_sky=k_sky,
            row_offset=row,
            col_offset=min(column, max(columns - 2, 0)),
        )
        first = run_pipeline._radiance(probe, tables, used[0], used[1])
        second = run_pipeline._radiance(probe, tables, true[0], true[1])
        worst = np.maximum(worst, np.abs(first - second).max(axis=(0, 1)))
    return np.asarray(run_pipeline._band_mean(worst[None, None], plan)[0, 0], np.float64)
