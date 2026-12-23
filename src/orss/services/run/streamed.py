"""A large run assembled and written as its tiles come, with no scratch file for the image.

For a run whose scratch files would pass
:data:`~orss.services.run.estimate.STREAM_ABOVE_BYTES`. The light of the surroundings is
known before the first tile is traced, so nothing waits for the whole image: it is stated in
the run, or taken from a first pass (:mod:`~orss.services.run.first_pass`). Tiles are
gathered into
blocks of a tile's rows and one column group of the detector (256 columns, so that its noise
is drawn as for the whole image), assembled with the same functions as a small run's strips
and given to :func:`~orss.io.open_zarr_writer`. The picture and the noise summary are then
read back a few rows at a time.

What is still held for every pixel: two masks of the accumulator, which pixels are in shadow
and the 8-bit picture.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.instrument.streams import COLUMN_GROUP_WIDTH
from orss.io import Layer, Provenance, ZarrWriter, open_zarr_writer
from orss.render.assembly import Environment, EnvironmentAccumulator
from orss.render.renderer import NoiseSamples, relative_standard_error
from orss.render.transfer import TransferBlock
from orss.render.view_assembly import ViewAssembler
from orss.services.run import pipeline as run_pipeline
from orss.services.run.accuracy import SHADOWED, SUNLIT, assembly_factors, noise_layer_name
from orss.services.run.by_rows import noise_summary_by_rows, picture_by_rows
from orss.services.run.colour import irradiance_factor, quicklook_bands
from orss.services.run.estimate import STRIP_BYTES, VIEW_LAYERS
from orss.services.run.first_pass import FirstPass, error_bound, run_first_pass
from orss.services.run.live import PreviewSink, live_preview
from orss.services.run.plan import RunPlan
from orss.services.run.renderer import RenderTile, Window
from orss.services.run.streamed_blur import BlurredRows

__all__ = ["execute_streamed"]


@dataclass
class _Block:
    """The transfer and truth of one block, filled tile by tile."""

    transfer: NDArray[np.float32]  # (rows, cols, 1 + bases, nodes)
    truth: dict[str, NDArray[Any]]
    noise: NDArray[np.float32] | None  # (rows, cols, groups, 1 + bases, K)
    missing: int


def _truth_key(name: str) -> str:
    """The renderer's name of a truth array."""
    return name if name == "surface_reflectance" else run_pipeline._TRUTH_LAYERS[name][0]


class _Run:
    """What every block is made with."""

    def __init__(
        self,
        plan: RunPlan,
        made: run_pipeline._Prepared,
        environment: Environment,
        height: int,
    ) -> None:
        self.plan, self.made, self.environment = plan, made, environment
        self.rows, self.columns = plan.camera.rows, plan.camera.columns
        #: rows of a block: a tile's
        self.height = height
        self.assembler = None
        if made.views is not None:
            views = made.views
            self.assembler = ViewAssembler(
                made.nodes,
                made.tables,
                environment,
                views.u,
                views.v,
                views.zenith_deg,
                views.azimuth_deg,
            )
        self.factor = irradiance_factor(plan, made.tables)
        self.dn_seed = np.random.SeedSequence([plan.bundle.run.seed, 0x444E])
        self.noise_factors = None
        if made.noise_nm:
            self.noise_factors = assembly_factors(
                made.tables, environment, plan.transfer_nm, made.noise_nm
            )
        #: largest isotropic-sky transfer of any pixel, at least 1
        self.k_iso_max = 1.0
        #: bit 0 set where a pixel is sunlit, bit 1 where it is shadowed
        self.category = np.zeros((self.rows, self.columns), np.uint8)
        self.views_wanted = [name for name in VIEW_LAYERS if name in made.outputs]
        needed = set(made.outputs)
        if self.views_wanted:
            needed |= {"height"} if plan.ground is None else {"height", "ground_elevation"}
        self.truth_names = sorted(needed & set(run_pipeline._TRUTH_LAYERS))
        if "surface_reflectance" in made.outputs:
            self.truth_names.append("surface_reflectance")

    def layers(self) -> tuple[Layer, ...]:
        """The product's layers in the order a small run writes them, without their data."""
        plan, made = self.plan, self.made
        frame = (self.rows, self.columns)

        def empty(shape: tuple[int, ...], dtype: Any) -> NDArray[Any]:
            return np.broadcast_to(np.zeros((), dtype), shape)

        cube = (*frame, plan.band_set.n_bands)
        cubes = {
            name: empty(cube, np.float32)
            for name in ("radiance", "toa_reflectance", "surface_reflectance")
        }
        if plan.detector is not None:
            cubes["dn"] = empty(cube, run_pipeline._dn_type(plan.detector))
            cubes["saturated"] = empty(cube, np.bool_)
        truth = {}
        materials = len(plan.scene.labels.materials)
        for name in self.truth_names:
            if name in run_pipeline._TRUTH_LAYERS:
                shape = (*frame, materials) if name == "abundance" else frame
                truth[name] = empty(shape, run_pipeline._TRUTH_LAYERS[name][1])
        layers = run_pipeline._layers(plan, cubes, truth, made.outputs)
        if made.noise_nm:
            layers += run_pipeline._noise_layers(
                empty((*frame, len(made.noise_nm)), np.float32),
                made.noise_nm,
                plan.bundle.run.noise_independent,
            )
        views = {name: empty(frame, np.float32) for name in self.views_wanted}
        return layers + run_pipeline._view_layer_list(views)

    def new_block(self, at: Window, tile: RenderTile) -> _Block:
        """An empty block, its arrays shaped after those of a tile."""
        shape = (at.rows, at.columns)
        channels = 1 + len(self.made.tables.sky_bases)
        truth: dict[str, NDArray[Any]] = {}
        for name in self.truth_names:
            dtype = (
                np.float32 if name == "surface_reflectance" else run_pipeline._TRUTH_LAYERS[name][1]
            )
            truth[name] = np.empty((*shape, *tile.truth[_truth_key(name)].shape[2:]), dtype)
        noise = None
        if tile.noise is not None:
            groups, k = len(tile.noise.k_dir), tile.noise.k_dir.shape[-1]
            noise = np.empty((*shape, groups, channels, k), np.float32)
        transfer = np.empty((*shape, channels, self.plan.transfer_nm.size), np.float32)
        return _Block(transfer, truth, noise, at.rows * at.columns)

    def put(self, block: _Block, at: Window, window: Window, tile: RenderTile) -> None:
        """Copy the part of ``tile``, traced at ``window``, that lies in the block at ``at``."""
        top, left = max(at.row, window.row), max(at.column, window.column)
        bottom = min(at.row + at.rows, window.row + window.rows)
        right = min(at.column + at.columns, window.column + window.columns)
        into = (slice(top - at.row, bottom - at.row), slice(left - at.column, right - at.column))
        of = (
            slice(top - window.row, bottom - window.row),
            slice(left - window.column, right - window.column),
        )
        rendered = tile.transfer
        block.transfer[(*into, 0)] = rendered.k_dir[of]
        for j, k_sky in enumerate(rendered.k_sky):
            block.transfer[(*into, 1 + j)] = k_sky[of]
        if block.noise is not None:
            assert tile.noise is not None  # noqa: S101 - every tile of a run has it
            block.noise[(*into, slice(None), 0)] = np.moveaxis(tile.noise.k_dir, 0, 2)[of]
            block.noise[(*into, slice(None), slice(1, None))] = np.moveaxis(
                tile.noise.k_sky, (0, 1), (2, 3)
            )[of]
            self.note_shadows(
                (slice(top, bottom), slice(left, right)), tile.truth["shadow_fraction"][of]
            )
        for name, array in block.truth.items():
            array[into] = tile.truth[_truth_key(name)][of]
        block.missing -= (bottom - top) * (right - left)

    def note_shadows(self, where: tuple[slice, slice], shadow_fraction: NDArray[Any]) -> None:
        shadow = np.asarray(shadow_fraction, np.float32)
        self.category[where] = (shadow <= SUNLIT) * 1 + (shadow >= SHADOWED) * 2

    def noise_values(self, noise: NDArray[np.float32]) -> dict[str, NDArray[np.float32]]:
        """The noise layers from estimates ``(rows, cols, groups, 1 + bases, K)``."""
        assert self.noise_factors is not None  # noqa: S101 - made with noise_nm
        sun, sky, offset = self.noise_factors
        moved = np.moveaxis(noise, (2, 3), (0, 1))
        estimates = NoiseSamples(np.asarray(self.made.noise_nm), moved[:, 0], moved[:, 1:])
        error = relative_standard_error(estimates, sun=sun, sky=sky, offset=offset)
        return {
            noise_layer_name(wavelength): np.asarray(error[:, :, i], np.float32)
            for i, wavelength in enumerate(self.made.noise_nm)
        }

    def view_values(
        self, where: tuple[slice, slice], truth: Mapping[str, NDArray[Any]]
    ) -> dict[str, NDArray[Any]]:
        """The per-pixel geometry layers of the frame pixels ``where``."""
        if not self.views_wanted:
            return {}
        return run_pipeline._view_values(
            self.plan,
            self.views_wanted,
            *where,
            truth["height"],
            truth.get("ground_elevation"),
        )

    def write(self, writer: ZarrWriter, at: Window, block: _Block, names: set[str]) -> None:
        """Assemble a full block and give every layer its pixels, a few rows at a time: the
        spectra of a whole block in float64 would take gigabytes."""
        step = max(1, STRIP_BYTES // (at.columns * self.plan.grid.size * 8 * 4))
        for start in range(0, at.rows, step):
            rows = slice(start, min(start + step, at.rows))
            strip = Window(at.row + start, at.column, rows.stop - start, at.columns)
            part = _Block(
                block.transfer[rows],
                {name: array[rows] for name, array in block.truth.items()},
                None if block.noise is None else block.noise[rows],
                0,
            )
            self._write_strip(writer, strip, part, names)

    def _write_strip(self, writer: ZarrWriter, at: Window, block: _Block, names: set[str]) -> None:
        plan = self.plan
        where = (slice(at.row, at.row + at.rows), slice(at.column, at.column + at.columns))
        part = np.asarray(block.transfer, dtype=np.float64)
        transfer = TransferBlock(
            wavelength_nm=plan.transfer_nm,
            k_dir=part[:, :, 0],
            k_sky=np.moveaxis(part[:, :, 1:], 2, 0),
            row_offset=at.row,
            col_offset=at.column,
        )
        cubes = run_pipeline._strip_cubes(
            plan,
            transfer,
            self.made.tables,
            self.environment,
            self.assembler,
            block.truth.get("surface_reflectance"),
            self.factor,
            names,
            self.dn_seed,
        )
        values: dict[str, NDArray[Any]] = {**block.truth, **cubes}
        if block.noise is not None:
            values.update(self.noise_values(block.noise))
        values.update(self.view_values(where, block.truth))
        for name in names:
            writer.write(name, *where, values[name])


def _render(
    run: _Run,
    render: Callable[[Window], RenderTile],
    take: Callable[[Window, RenderTile], None],
    tell: run_pipeline.Progress,
    check_cancelled: Callable[[], None] | None,
    tile_order: run_pipeline.TileOrder | None,
) -> None:
    """Every tile traced and handed to ``take``."""
    renderer = run.made.renderer
    tiles = renderer.windows()
    order = tiles if tile_order is None else list(tile_order(tiles))
    workers = renderer.workers
    pool = ThreadPoolExecutor(workers)
    try:
        for start in range(0, len(order), workers):
            tell(
                0.1 + 0.85 * start / len(order),
                f"rendering and writing tile {start + 1} of {len(order)}",
            )
            group = order[start : start + workers]
            pending = [pool.submit(render, window) for window in group]
            while check_cancelled and wait(pending, timeout=0.2).not_done:
                check_cancelled()
            for window, future in zip(group, pending, strict=True):
                tile = future.result()
                largest = np.fmax.reduce(tile.transfer.k_sky[0], axis=None, initial=1.0)
                run.k_iso_max = max(run.k_iso_max, float(largest))
                take(window, tile)
    finally:
        pool.shutdown(cancel_futures=True)


class _Columns:
    """Tiles gathered into blocks of a tile's rows and a column group, each assembled and
    written as soon as it is full."""

    def __init__(
        self,
        run: _Run,
        writer: ZarrWriter,
        names: set[str],
        accumulator: EnvironmentAccumulator,
    ) -> None:
        self.run, self.writer, self.names = run, writer, names
        self.accumulator = accumulator
        self.blocks: dict[tuple[int, int], _Block] = {}

    def take(self, window: Window, tile: RenderTile) -> None:
        run = self.run
        self.accumulator.add(tile.transfer)
        height, width = run.height, COLUMN_GROUP_WIDTH
        last_row = window.row + window.rows - 1
        last_column = window.column + window.columns - 1
        for i in range(window.row // height, last_row // height + 1):
            for j in range(window.column // width, last_column // width + 1):
                at = Window(
                    i * height,
                    j * width,
                    min(height, run.rows - i * height),
                    min(width, run.columns - j * width),
                )
                if (i, j) not in self.blocks:
                    self.blocks[i, j] = run.new_block(at, tile)
                run.put(self.blocks[i, j], at, window, tile)
                if self.blocks[i, j].missing == 0:
                    run.write(self.writer, at, self.blocks.pop((i, j)), self.names)


def execute_streamed(
    plan: RunPlan,
    staging: Path,
    output: Path,
    clock: run_pipeline._Clock,
    tell: run_pipeline.Progress,
    check_cancelled: Callable[[], None] | None,
    tile_order: run_pipeline.TileOrder | None,
    sink: PreviewSink | None,
) -> run_pipeline.RunReport:
    """The whole of a streamed run, into ``staging``."""
    with live_preview(plan, sink, check_cancelled) as live:
        made = run_pipeline._prepare(plan, clock, tell, check_cancelled)
        renderer = made.renderer
        accumulator = EnvironmentAccumulator(
            (plan.camera.rows, plan.camera.columns), diffuse_limit=plan.diffuse_limit
        )
        first = None
        if plan.surroundings is None:
            tell(0.08, "first pass: the light of the surroundings")
            first = run_first_pass(plan, made, check_cancelled)
            environment = first.environment
        else:  # stated: nothing is taken from the accumulator
            environment = run_pipeline._environment(plan, made.tables, accumulator)
        if plan.blur is not None:  # pixels are assembled where they were traced, margin too
            traced = plan.traced_camera
            environment = replace(environment, image_shape=(traced.rows, traced.columns))
        run = _Run(plan, made, environment, max(w.rows for w in renderer.windows()))
        layers = run.layers()
        names = tuple(layer.name for layer in layers)
        # closed by hand once the product is finished: the summary lists the files under
        # their final names, so it is written after the store is in place
        with contextlib.ExitStack() as store:
            writer = store.enter_context(
                open_zarr_writer(staging, run_pipeline.PRODUCT_NAME, layers)
            )
            started = None if live is None else live.started(renderer, made.tables)
            render = renderer.render if started is None else started.watch(renderer.render)
            gathered: _Columns | BlurredRows
            if plan.blur is None:
                gathered = _Columns(run, writer, set(names), accumulator)
            else:
                gathered = BlurredRows(run, writer, set(names), accumulator, plan.blur)
            _render(run, render, gathered.take, tell, check_cancelled, tile_order)
            clock.lap("render")
            if live is not None:
                live.stage("finishing")
            tell(0.95, "writing")

            def commit(provenance: Provenance, georeference: dict[str, Any] | None) -> None:
                writer.finish(provenance, georeference)
                store.close()

            report = _finish(run, writer, staging, output, clock, names, accumulator, first, commit)
    return report


#: Above this share of a band's mean radiance the first pass's error is said as a warning.
_SURROUNDINGS_WARNING = 1e-3


def _first_pass_record(
    run: _Run,
    writer: ZarrWriter,
    accumulator: EnvironmentAccumulator,
    first: FirstPass,
    step: int,
) -> tuple[dict[str, Any], str | None]:
    """What the first pass was and how far off it can have left the radiance, and the warning
    if that is much."""
    plan, made = run.plan, run.made
    true = accumulator.finalize(made.tables, image_extent_m=plan.image_extent_m)
    assembler = None
    if made.views is not None:
        views = made.views
        assembler = ViewAssembler(
            made.nodes,
            made.tables,
            true,
            views.u,
            views.v,
            views.zenith_deg,
            views.azimuth_deg,
        )
    bound = error_bound(
        plan,
        made.tables,
        (run.environment, run.assembler),
        (replace(true, image_shape=run.environment.image_shape), assembler),
        run.k_iso_max,
    )
    total = np.zeros(plan.band_set.n_bands)
    for start in range(0, run.rows, step):
        found = writer.read_block("radiance", slice(start, start + step))
        total += found.sum(axis=(0, 1), dtype=np.float64)
    mean = total / (run.rows * run.columns)
    share = bound / np.where(mean > 0, mean, np.inf)
    largest = float(share.max())
    record = {
        "rows": first.rows,
        "columns": first.columns,
        "samples_per_pixel": first.samples_per_pixel,
        "radiance_error_bound_w_m2_sr_nm": [float(v) for v in bound],
        "of_band_mean_radiance": [float(v) for v in share],
        "largest_of_band_mean_radiance": largest,
    }
    note = None
    if largest > _SURROUNDINGS_WARNING:
        note = (
            "Surroundings: this large picture was lit by the mean of a smaller first pass; "
            f"its radiance may be off by up to {largest:.2%} of a band's mean, the same way "
            "everywhere. State `surroundings` in the run to avoid it."
        )
    return record, note


def _finish(
    run: _Run,
    writer: ZarrWriter,
    staging: Path,
    output: Path,
    clock: run_pipeline._Clock,
    names: tuple[str, ...],
    accumulator: EnvironmentAccumulator,
    first: FirstPass | None,
    commit: Callable[[Provenance, dict[str, Any] | None], None],
) -> run_pipeline.RunReport:
    """What needs the whole image, read back from the store a few rows at a time."""
    plan, made = run.plan, run.made
    rows, columns = run.rows, run.columns
    clipped = accumulator.clipped()
    step = max(1, STRIP_BYTES // (columns * plan.band_set.n_bands * 4))
    chosen = quicklook_bands(plan)
    factor = run.factor[chosen]

    def reflectance(strip: slice) -> NDArray[np.float64]:
        found = writer.read_block("radiance", strip, bands=chosen)
        return np.asarray(found, dtype=np.float64) * factor

    glinting = None if clipped is None else clipped.glinting
    # the pixels that set the stretch: all of them if every one glints
    left_out = None if glinting is None or glinting.all() or not glinting.any() else glinting
    white, quicklook = picture_by_rows(reflectance, (rows, columns), left_out, step)
    stretch = run_pipeline._stretch(plan, chosen, factor, white, left_out is not None)

    saturated = None
    if glinting is not None and "saturated" in names:
        saturated = 0
        for start in range(0, rows, step):
            strip = slice(start, start + step)
            mask = writer.read_block("saturated", strip)
            saturated += int((mask.any(axis=-1) & glinting[strip]).sum())
    split = None
    if made.noise_nm:

        def layer(name: str) -> Callable[[slice], NDArray[Any]]:
            return lambda strip: writer.read_block(name, strip)

        split = noise_summary_by_rows(
            [layer(noise_layer_name(w)) for w in made.noise_nm],
            run.category,
            ("sunlit", "shadowed"),
            step,
        )
    described = run_pipeline._Simulated(
        made.tables,
        made.views,
        made.one_view_reason,
        run.environment,
        {},
        {},
        made.renderer,
        made.view_angle,
        None,
        made.noise_nm,
        None,
        clipped,
    )
    record = None if first is None else _first_pass_record(run, writer, accumulator, first, step)
    return run_pipeline._describe(
        plan,
        described,
        staging,
        output,
        clock,
        stretch,
        quicklook,
        names,
        saturated,
        split,
        commit,
        record,
    )
