"""A large run assembled and written as its tiles come, with no scratch file for the image.

For a run whose scratch files would pass
:data:`~orss.services.run.estimate.STREAM_ABOVE_BYTES`. The light of the surroundings is
known before the first tile is traced, so nothing waits for the whole image: it is stated in
the run, or taken from a first pass (:mod:`~orss.services.run.first_pass`). Tiles are
gathered into
blocks of a tile's rows and one column group of the detector (256 columns, so that its noise
is drawn as for the whole image), assembled with the same functions as a small run's strips
and given to :func:`~orss.io.open_zarr_writer`. The picture, the noise summary and the first
pass's error are then read back a row of chunks at a time.

What is still held for every pixel: two masks of the accumulator, which pixels are in shadow
and the 8-bit picture.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.errors import RenderError
from orss.instrument.streams import COLUMN_GROUP_WIDTH
from orss.io import Layer, Provenance, ZarrWriter, open_zarr_writer
from orss.render.assembly import Environment, EnvironmentAccumulator
from orss.services.run import pipeline as run_pipeline
from orss.services.run.accuracy import SHADOWED, SUNLIT, assembly_factors, noise_layer_name
from orss.services.run.by_rows import noise_summary_by_rows, picture_by_rows
from orss.services.run.colour import irradiance_factor, quicklook_bands
from orss.services.run.estimate import (
    DARK_SAMPLE_PIXELS,
    STRIP_BYTES,
    VIEW_LAYERS,
    first_pass_size,
)
from orss.services.run.first_pass import FirstPass, error_bound, run_first_pass
from orss.services.run.live import PreviewSink, live_preview
from orss.services.run.plan import RunPlan
from orss.services.run.renderer import RenderTile, Window
from orss.services.run.streamed_blur import BlurredRows
from orss.services.run.tiles import (
    TRUTH_LAYERS,
    put_noise,
    put_transfer,
    relative_noise,
    trace_tiles,
    transfer_block,
    truth_key,
    view_assembler,
)

__all__ = ["execute_streamed"]


@dataclass
class _Block:
    """The transfer and truth of one block, filled tile by tile."""

    transfer: NDArray[np.float32]  # (rows, cols, 1 + bases, nodes)
    truth: dict[str, NDArray[Any]]
    noise: NDArray[np.float32] | None  # (rows, cols, groups, 1 + bases, K)
    missing: int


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
        self.assembler = view_assembler(made.nodes, made.tables, made.views, environment)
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
        self.truth_names = sorted(needed & set(TRUTH_LAYERS))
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
        if plan.detector is not None or plan.ratio is not None:
            cubes["dn"] = empty(cube, run_pipeline._dn_type(plan))
            cubes["saturated"] = empty(cube, np.bool_)
        truth = {}
        materials = len(plan.scene.labels.materials)
        for name in self.truth_names:
            if name in TRUTH_LAYERS:
                shape = (*frame, materials) if name == "abundance" else frame
                truth[name] = empty(shape, TRUTH_LAYERS[name][1])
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
            dtype = np.float32 if name == "surface_reflectance" else TRUTH_LAYERS[name][1]
            truth[name] = np.empty((*shape, *tile.truth[truth_key(name)].shape[2:]), dtype)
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
        put_transfer(block.transfer, tile.transfer, into, of)
        if block.noise is not None:
            assert tile.noise is not None  # noqa: S101 - every tile of a run has it
            put_noise(block.noise, tile.noise, into, of)
            self.note_shadows(
                (slice(top, bottom), slice(left, right)), tile.truth["shadow_fraction"][of]
            )
        for name, array in block.truth.items():
            array[into] = tile.truth[truth_key(name)][of]
        block.missing -= (bottom - top) * (right - left)

    def note_shadows(self, where: tuple[slice, slice], shadow_fraction: NDArray[Any]) -> None:
        shadow = np.asarray(shadow_fraction, np.float32)
        self.category[where] = (shadow <= SUNLIT) * 1 + (shadow >= SHADOWED) * 2

    def noise_values(self, noise: NDArray[np.float32]) -> dict[str, NDArray[np.float32]]:
        """The noise layers from estimates ``(rows, cols, groups, 1 + bases, K)``."""
        assert self.noise_factors is not None  # noqa: S101 - made with noise_nm
        error = relative_noise(noise, self.noise_factors, self.made.noise_nm)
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
        transfer = transfer_block(block.transfer, plan.transfer_nm, at.row, at.column)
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
    begin: float,
) -> None:
    """Every tile traced and handed to ``take``; progress runs from ``begin`` to 0.95."""
    renderer = run.made.renderer
    tiles = renderer.windows()
    order = tiles if tile_order is None else list(tile_order(tiles))

    def measured(window: Window, tile: RenderTile) -> None:
        largest = np.fmax.reduce(tile.transfer.k_sky[0], axis=None, initial=1.0)
        run.k_iso_max = max(run.k_iso_max, float(largest))
        take(window, tile)

    def before(done: int) -> None:
        tell(
            begin + (0.95 - begin) * done / len(order),
            f"rendering and writing tile {done + 1} of {len(order)}",
        )

    trace_tiles(render, order, renderer.workers, check_cancelled, measured, before)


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


def _require_streamable(plan: RunPlan) -> None:
    """Refuse a run without a radiance layer: the picture, the noise figures and the first
    pass's error are read back from it."""
    if "radiance" not in run_pipeline._outputs(plan):
        raise RenderError(
            "this run cannot be assembled as its tiles come: it does not write radiance, which "
            "its picture is made from. This is a fault in the simulator."
        )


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
    """The whole of a streamed run, into ``staging``.

    Raises:
        RenderError: a plan that cannot be assembled tile by tile.
    """
    _require_streamable(plan)
    with live_preview(plan, sink, check_cancelled) as live:
        made = run_pipeline._prepare(plan, clock, tell, check_cancelled)
        renderer = made.renderer
        accumulator = EnvironmentAccumulator(
            (plan.camera.rows, plan.camera.columns), diffuse_limit=plan.diffuse_limit
        )
        first = None
        #: where the progress of the run's own tiles begins
        begin = 0.1
        if plan.surroundings is None:
            small = first_pass_size(
                plan.camera.rows,
                plan.camera.columns,
                plan.samples_per_pixel,
                plan.diffuse_limit is not None,
            )
            traced_camera = plan.traced_camera
            samples = traced_camera.rows * traced_camera.columns * plan.samples_per_pixel
            share = math.prod(small) / (math.prod(small) + samples)
            begin = 0.1 + 0.85 * share

            def first_tile(done: int, total: int) -> None:
                tell(
                    0.1 + (begin - 0.1) * done / total,
                    f"first pass, the light of the surroundings: tile {done + 1} of {total}",
                )

            first = run_first_pass(plan, made, check_cancelled, first_tile)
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
            _render(run, render, gathered.take, tell, check_cancelled, tile_order, begin)
            clock.lap("render")
            if live is not None:
                live.stage("finishing")
            tell(0.95, "writing")

            def commit(provenance: Provenance, georeference: dict[str, Any] | None) -> None:
                writer.finish(provenance, georeference)
                store.close()

            report = _finish(run, writer, staging, output, clock, names, accumulator, first, commit)
    return report


#: Above this share of a dark pixel's radiance the first pass's error is said as a warning.
_SURROUNDINGS_WARNING = 1e-3
#: A dark pixel of a band: this percentile of its radiance.
_DARK_PERCENTILE = 1.0


def _chunk_windows(writer: ZarrWriter, name: str, run: _Run) -> Iterator[tuple[slice, slice]]:
    """The layer's chunks, row by row: reading by them decodes each once."""
    height, width = writer.chunks(name)[:2]
    for top in range(0, run.rows, height):
        for left in range(0, run.columns, width):
            yield (
                slice(top, min(run.rows, top + height)),
                slice(left, min(run.columns, left + width)),
            )


def _mean_and_dark_radiance(
    run: _Run, writer: ZarrWriter
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """Of the written radiance, per band: the mean and the dark percentile, and the step of the
    pixels the latter was taken from."""
    every = max(1, math.ceil(math.sqrt(run.rows * run.columns / DARK_SAMPLE_PIXELS)))
    bands = run.plan.band_set.n_bands
    total = np.zeros(bands)
    sample = np.empty(
        (len(range(0, run.rows, every)), len(range(0, run.columns, every)), bands), np.float32
    )
    for rows, cols in _chunk_windows(writer, "radiance", run):
        found = writer.read_block("radiance", rows, cols)
        total += found.sum(axis=(0, 1), dtype=np.float64)
        taken = found[-rows.start % every :: every, -cols.start % every :: every]
        top, left = -(-rows.start // every), -(-cols.start // every)
        sample[top : top + taken.shape[0], left : left + taken.shape[1]] = taken
    dark = np.percentile(sample.reshape(-1, bands), _DARK_PERCENTILE, axis=0)
    return total / (run.rows * run.columns), np.asarray(dark, np.float64), every


def _shares(bound: NDArray[np.float64], of: NDArray[np.float64]) -> NDArray[np.float64]:
    """``bound / of``; 0 where there is nothing to be off by (also where ``of`` is zero)."""
    return np.where(bound > 0, bound / np.where(of > 0, of, np.finfo(np.float64).tiny), 0.0)


def _first_pass_record(
    run: _Run,
    writer: ZarrWriter,
    accumulator: EnvironmentAccumulator,
    first: FirstPass,
    names: tuple[str, ...],
) -> tuple[dict[str, Any], str | None]:
    """What the first pass was and how far off it can have left the radiance, and the warning
    if that is much."""
    plan, made = run.plan, run.made
    true = accumulator.finalize(made.tables, image_extent_m=plan.image_extent_m)
    assembler = view_assembler(made.nodes, made.tables, made.views, true)
    bound = error_bound(
        plan,
        made.tables,
        (run.environment, run.assembler),
        (replace(true, image_shape=run.environment.image_shape), assembler),
        run.k_iso_max,
    )
    mean, dark, every = _mean_and_dark_radiance(run, writer)
    share, dark_share = _shares(bound, mean), _shares(bound, dark)
    largest, largest_dark = float(share.max()), float(dark_share.max())
    record = {
        "rows": first.rows,
        "columns": first.columns,
        "samples_per_pixel": first.samples_per_pixel,
        "radiance_error_bound_w_m2_sr_nm": [float(v) for v in bound],
        "of_band_mean_radiance": [float(v) for v in share],
        "largest_of_band_mean_radiance": largest,
        "dark_pixel_radiance_w_m2_sr_nm": [float(v) for v in dark],
        "of_dark_pixel_radiance": [float(v) for v in dark_share],
        "largest_of_dark_pixel_radiance": largest_dark,
        "dark_pixel": f"the 1st percentile of the band, over every pixel step of {every} each way",
    }
    if "dn" in names:
        record["digital_numbers"] = (
            "where the radiance differs at all from that of the whole image held at once, the "
            "noise is drawn anew: the same statistics, not the same numbers"
        )
    note = None
    if largest_dark > _SURROUNDINGS_WARNING:
        note = (
            "Surroundings: this large picture was lit by the mean of a smaller first pass; the "
            f"radiance of a dark pixel (dark water, say) may be off by up to {largest_dark:.2%} "
            f"of its own value ({largest:.2%} of a band's mean). State `surroundings` in the "
            "run to avoid it."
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
    """What needs the whole image, read back from the store a row of chunks at a time."""
    plan, made = run.plan, run.made
    rows, columns = run.rows, run.columns
    clipped = accumulator.clipped()
    chosen = quicklook_bands(plan)
    factor = run.factor[chosen]

    def reflectance(strip: slice) -> NDArray[np.float64]:
        found = writer.read_block("radiance", strip, bands=chosen)
        return np.asarray(found, dtype=np.float64) * factor

    glinting = None if clipped is None else clipped.glinting
    # the pixels that set the stretch: all of them if every one glints
    left_out = None if glinting is None or glinting.all() or not glinting.any() else glinting
    white, quicklook = picture_by_rows(
        reflectance, (rows, columns), left_out, writer.chunks("radiance")[0]
    )
    stretch = run_pipeline._stretch(plan, chosen, factor, white, left_out is not None)

    saturated = None
    if glinting is not None and "saturated" in names:
        saturated = 0
        for where in _chunk_windows(writer, "saturated", run):
            mask = writer.read_block("saturated", *where)
            saturated += int((mask.any(axis=-1) & glinting[where]).sum())
    split = None
    if made.noise_nm:

        def layer(name: str) -> Callable[[slice], NDArray[Any]]:
            return lambda strip: writer.read_block(name, strip)

        layers = [noise_layer_name(w) for w in made.noise_nm]
        split = noise_summary_by_rows(
            [layer(name) for name in layers],
            run.category,
            ("sunlit", "shadowed"),
            writer.chunks(layers[0])[0],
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
    record = None if first is None else _first_pass_record(run, writer, accumulator, first, names)
    seen: set[int] = set()
    if plan.bundle.scene.scatter and "instance_mask" in names:
        for where in _chunk_windows(writer, "instance_mask", run):
            seen.update(np.unique(writer.read_block("instance_mask", *where)).tolist())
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
        streamed=True,
        seen_instances=seen,
    )
