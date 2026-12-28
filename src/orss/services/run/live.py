"""Pictures of a run while it works.

The picture is made beside the run and never feeds back into it: the run's tiles, their order
and their random numbers are untouched, and a fault here stops the pictures with one note.

* **Coarse pass.** Before the first tile, the whole frame is traced at most
  :data:`COARSE_SIDE_PX` pixels a side with :data:`SAMPLES` samples through a variant of the
  run's renderer (its own seeds). While the first tiles are traced it is refined: more samples,
  then :data:`FINE_SIDE_PX` pixels, within :data:`EXTRA_SHARE` of the run's samples.
* **Partial radiance.** For given surroundings the assembled band radiance of a pixel is linear
  in its transfer, so three weight matrices are read off
  :func:`~orss.render.assembly.assemble_block` once. The surroundings are the run's own if it
  gives them, else the coarse pass's mean over the frame. The atmosphere is that of the view at
  the frame's centre, also where the run gives each pixel its own (ADR-0005), so the edges of a
  wide frame differ from the product.
* **Colours.** The rule of the quicklook (:mod:`orss.services.run.colour`); the white level is
  estimated from single pixels of the finished tiles and the coarse picture elsewhere.

Pictures are composed and encoded on a thread of their own.
"""

from __future__ import annotations

import contextlib
import io
import math
import queue
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from PIL import Image, PngImagePlugin

from orss.atmosphere.model import AtmosphereTables
from orss.errors import JobCancelledError
from orss.instrument import band_radiance
from orss.render.assembly import (
    Environment,
    EnvironmentAccumulator,
    MeanTransfer,
    ReflectanceBackground,
    assemble_block,
    environment_from,
)
from orss.render.renderer import relative_standard_error
from orss.render.transfer import TransferBlock
from orss.services.geometry.camera import Camera
from orss.services.run.accuracy import assembly_factors, noise_wavelengths
from orss.services.run.colour import irradiance_factor, quicklook_bands
from orss.services.run.live_canvas import Canvas, Level
from orss.services.run.picture import VERSION_KEY, reduced_size
from orss.services.run.plan import RunPlan
from orss.services.run.preview import LiveState, NoiseEstimate, TileState
from orss.services.run.renderer import Renderer, RenderTile, Window
from orss.services.run.spatial import Frame

__all__ = ["LivePreview", "PreviewSink", "band_weights", "live_preview"]

FloatArray = NDArray[np.float64]

#: Longest side of the first coarse pass and of its refinement, pixels.
COARSE_SIDE_PX = 256
FINE_SIDE_PX = 512
#: Samples per pixel of one coarse pass, at most; never more than the run's.
SAMPLES = 4
#: The first pass may cost at most this share of the run's camera samples; a smaller run is
#: over before a picture would help and gets none.
COARSE_SHARE = 0.1
#: A quick run is small: its one coarse pass is shrunk to cost at most this share of its camera
#: samples, at :data:`QUICK_SAMPLES` a pixel; there is no refinement.
QUICK_SHARE = 0.03
QUICK_SAMPLES = 2
#: A coarse picture with a shorter longest side than this would show nothing.
_QUICK_SIDE_MIN_PX = 32
#: Camera samples of all coarse passes, as a share of the run's (more only if the first pass
#: alone needs more).
EXTRA_SHARE = 0.01
#: Passes at the coarse size before the finer one.
_COARSE_PASSES = 2
#: The refinement is spread over at least this long, so that the picture keeps changing.
_REFINE_OVER_S = 30.0
#: Least time between two pictures, s, and as a multiple of what the last one cost.
MIN_INTERVAL_S = 2.0
_COST_MULTIPLE = 30.0
#: A picture that nobody has asked for in this long is nobody's: pictures then come no oftener than
#: :data:`IDLE_INTERVAL_S`, and the coarse picture is not refined.
WATCHED_S = 10.0
IDLE_INTERVAL_S = 20.0
#: Points (pixel x spectral sample) a second of what follows the last tile: assembly, blur, noise
#: estimate and writing together (the car park demo: 1.2 million pixels x 471 in about 110 s).
FINISH_POINTS_PER_S = 5e6
_SEED_TAG = 0x5056
_CHUNK_ROWS = 32


class PreviewSink(Protocol):
    """Where the pictures go (a job's progress reporter)."""

    def publish_preview(self, image: bytes, state: str) -> None: ...

    def withdraw_preview(self) -> None: ...

    def preview_asked_age_s(self) -> float | None: ...

    def log(self, message: str) -> None: ...


def band_weights(
    tables: AtmosphereTables,
    environment: Environment,
    wavelength_nm: FloatArray,
    bands: list[int],
    plan: RunPlan,
) -> tuple[FloatArray, FloatArray]:
    """``(W, offset)``, ``(3, channels, n)`` and ``(3,)``, such that the band radiance of a pixel
    with transfer ``k`` ``(channels, n)`` (``k_dir`` first) at ``wavelength_nm`` is
    ``einsum("bcn,cn->b", W, k) + offset``. Read off :func:`assemble_block` itself, so that
    the two cannot drift apart. W m^-2 sr^-1 nm^-1; valid for this environment only.
    """
    channels, n = 1 + len(tables.sky_bases), wavelength_nm.size
    unit = np.eye(channels * n, dtype=np.float64).reshape(channels, n, channels, n)
    values = np.zeros((len(bands), channels, n))
    zero = np.zeros((1, 1, n))
    offset = _bands(
        TransferBlock(
            wavelength_nm=wavelength_nm,
            k_dir=zero,
            k_sky=np.zeros((channels - 1, 1, 1, n)),
        ),
        tables,
        environment,
        bands,
        plan,
    )[0, 0]
    for c in range(channels):
        # one channel at a time: pixel m is a one at node m of channel c
        k = unit[c].transpose(1, 0, 2)[:, None, :, :]  # (channels, 1, pixels, n)
        block = TransferBlock(wavelength_nm=wavelength_nm, k_dir=k[0], k_sky=k[1:])
        values[:, c] = (_bands(block, tables, environment, bands, plan)[0] - offset).T
    return values, offset


def _bands(
    block: TransferBlock,
    tables: AtmosphereTables,
    environment: Environment,
    bands: list[int],
    plan: RunPlan,
) -> FloatArray:
    shape = block.shape
    environment = replace(environment, image_shape=shape)
    radiance = assemble_block(block, tables, environment).radiance_w_m2_sr_nm
    # a transfer in one channel alone is no real pixel: the ground-lit skies, whose shapes are
    # added with weights of either sign, can give it a negative radiance, which a band refuses.
    # A band is linear, so it takes the two signs one at a time.
    means = [
        band_radiance(part, plan.grid, plan.band_set).mean_radiance_w_m2_sr_nm
        for part in (np.maximum(radiance, 0.0), np.maximum(-radiance, 0.0))
    ]
    return (means[0] - means[1])[..., bands]


def _needed_nodes(plan: RunPlan, bands: list[int], extra_nm: tuple[float, ...]) -> NDArray[np.intp]:
    """Transfer nodes the three bands (and ``extra_nm``) need, and the two ends of the grid."""
    transfer, grid = plan.transfer_nm, plan.grid.wavelength_nm
    unit = np.eye(grid.size)
    weight = np.abs(band_radiance(unit, plan.grid, plan.band_set).mean_radiance_w_m2_sr_nm)
    wanted = grid[(weight[:, bands] > 0).any(axis=1)]
    wanted = np.concatenate([wanted, np.asarray(extra_nm, dtype=np.float64)])
    above = np.clip(np.searchsorted(transfer, wanted), 1, transfer.size - 1)
    return np.unique(np.concatenate([above, above - 1, [0, transfer.size - 1]]))


def _scaled(camera: Camera, side: int) -> Camera:
    """The same ground with at most ``side`` pixels a side."""
    rows, columns = reduced_size(camera.rows, camera.columns, side)
    return replace(
        camera,
        rows=rows,
        columns=columns,
        nadir_gsd_m=camera.nadir_gsd_m * camera.columns / columns,
    )


@dataclass(frozen=True)
class _Tile:
    window: Window
    reflectance: NDArray[np.float32]
    noise: float | None


@dataclass
class _Shading:
    """What turns transfer at the preview's wavelengths into apparent reflectance."""

    nodes: NDArray[np.intp]
    weights: FloatArray
    offset: FloatArray
    factor: FloatArray

    def reflectance(
        self, block: TransferBlock, nodes: NDArray[np.intp] | None
    ) -> NDArray[np.float32]:
        rows, columns = block.shape
        out = np.empty((rows, columns, 3), dtype=np.float32)
        # nodes without weight would only spread their missing values
        used = np.flatnonzero((self.weights != 0).any(axis=(0, 1)))
        at = used if nodes is None else nodes[used]
        weights = self.weights[:, :, used].astype(np.float32)
        for top in range(0, rows, _CHUNK_ROWS):
            part = slice(top, top + _CHUNK_ROWS)
            total = np.zeros((*block.k_dir[part].shape[:2], 3), dtype=np.float32)
            for channel in range(weights.shape[1]):
                k = block.k_dir[part] if channel == 0 else block.k_sky[channel - 1, part]
                total += k[..., at].astype(np.float32) @ weights[:, channel].T
            radiance = total + self.offset.astype(np.float32)
            out[part] = np.where(radiance < 0.0, 0.0, radiance) * self.factor.astype(np.float32)
        return out


class LivePreview:
    """The pictures of one run. Every public method is safe to call whatever has failed."""

    def __init__(
        self, plan: RunPlan, sink: PreviewSink, check_cancelled: Callable[[], None] | None
    ) -> None:
        self.plan, self.sink, self._check = plan, sink, check_cancelled
        self.failed = False
        # the renderer traces a margin beyond the frame for the sensor's blur; pictures are of
        # the frame alone, and are not blurred
        self._frame = Frame(plan.camera.rows, plan.camera.columns, plan.margin_px)
        self._raised: BaseException | None = None
        self._queue: queue.Queue[_Tile | str | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._abort = threading.Event()
        self._stage = "coarse"

    # -- the run's side -----------------------------------------------------------------------

    def started(self, renderer: Renderer, tables: AtmosphereTables) -> LivePreview | None:
        """Trace the coarse picture and start the thread; None if there will be no pictures."""
        try:
            if not self._prepare(renderer, tables):
                return None
        except JobCancelledError:
            raise
        except Exception as exc:  # the run goes on without pictures
            if exc is self._raised:  # whatever the run's own check raises is for the run
                raise
            self._fail(exc)
            return None
        return self

    def watch(self, render: Callable[[Window], RenderTile]) -> Callable[[Window], RenderTile]:
        """``render``, also showing each tile. Called on the run's worker threads."""

        def rendered(window: Window) -> RenderTile:
            tile = render(window)
            if not self.failed:
                try:
                    inside = self._frame.crop(window, tile)
                    if inside is not None:  # not a tile of the margin alone
                        self._queue.put(self._tile(*inside))
                except Exception as exc:
                    self._fail(exc)
            return tile

        return rendered

    def stage(self, name: str) -> None:
        self._queue.put(name)

    def close(self, *, abort: bool) -> None:
        """Stop the thread; unless ``abort``, show what is still queued first."""
        if self._thread is None:
            return
        if abort:
            self._abort.set()
        self._queue.put(None)
        self._thread.join(timeout=30.0)

    # -- preparing ----------------------------------------------------------------------------

    def _checked(self) -> None:
        """The run's cancellation check, remembering what it raised."""
        if self._check:
            try:
                self._check()
            except BaseException as exc:
                self._raised = exc
                raise

    def _fail(self, exc: BaseException) -> None:
        if self.failed:
            return
        self.failed = True
        with contextlib.suppress(Exception):
            self.sink.withdraw_preview()
        with contextlib.suppress(Exception):
            self.sink.log(
                f"the live preview stopped ({type(exc).__name__}: {exc}); the run is not affected"
            )

    def _prepare(self, renderer: Renderer, tables: AtmosphereTables) -> bool:
        plan = self.plan
        self._renderer, self._tables = renderer, tables
        self._started = time.monotonic()
        self._bands = quicklook_bands(plan)
        noise_nm = self._noise_wavelengths()
        nodes = _needed_nodes(plan, self._bands, noise_nm)
        wavelength = plan.transfer_nm[nodes]

        total = plan.camera.rows * plan.camera.columns * plan.samples_per_pixel
        if plan.preview:
            self._samples = min(QUICK_SAMPLES, plan.samples_per_pixel)
            longest = max(plan.camera.rows, plan.camera.columns)
            shrink = math.sqrt(QUICK_SHARE * plan.samples_per_pixel / self._samples)
            first = _scaled(plan.camera, max(1, min(COARSE_SIDE_PX, int(longest * shrink))))
            share = QUICK_SHARE
            if max(first.rows, first.columns) < _QUICK_SIDE_MIN_PX:
                return False
        else:
            self._samples = min(SAMPLES, plan.samples_per_pixel)
            first = _scaled(plan.camera, COARSE_SIDE_PX)
            share = COARSE_SHARE
        if first.rows * first.columns * self._samples > share * total:
            return False
        coarse = renderer.variant(first, self._samples, self._seed(0), wavelength)
        windows = coarse.windows()
        tiles: list[RenderTile] = []
        pool = ThreadPoolExecutor(coarse.workers)
        try:
            pending = [pool.submit(coarse.render, window) for window in windows]
            while wait(pending, timeout=0.2).not_done:
                self._checked()
            tiles = [future.result() for future in pending]
        finally:
            pool.shutdown(cancel_futures=True)
        self._checked()

        if plan.surroundings is None:
            accumulator = EnvironmentAccumulator(
                (first.rows, first.columns), diffuse_limit=plan.diffuse_limit
            )
            for tile in tiles:
                accumulator.add(tile.transfer)
            source: MeanTransfer | ReflectanceBackground = accumulator.mean_transfer()
        else:
            source = ReflectanceBackground(
                name="surroundings of the run",
                wavelength_nm=plan.transfer_nm,
                reflectance=plan.surroundings,
            )
        environment = environment_from(tables, source, image_shape=(1, 1))
        weights, offset = band_weights(tables, environment, wavelength, self._bands, plan)
        factor = irradiance_factor(plan, tables)[self._bands]
        self._shading = _Shading(nodes, weights, offset, factor)
        self._noise_factors = None
        if noise_nm:
            sun, sky, at_sensor = assembly_factors(tables, environment, wavelength, noise_nm)
            self._noise_factors = (noise_nm[0], sun, sky, at_sensor)

        self._canvas = Canvas((plan.camera.rows, plan.camera.columns))
        self._levels = {COARSE_SIDE_PX: Level.empty(first)}
        for window, tile in zip(windows, tiles, strict=True):
            self._add_coarse(self._levels[COARSE_SIDE_PX], window, tile)

        parts = (self._frame.part(window) for window in renderer.windows())
        main = [part[0] for part in parts if part is not None]
        self._tile_px = max(max(w.rows, w.columns) for w in main)
        self._tile_columns = sum(1 for w in main if w.row == 0)
        self._tile_rows = len(main) // self._tile_columns
        self._tiles: list[TileState] = ["coarse"] * len(main)
        self._index = {(w.row, w.column): i for i, w in enumerate(main)}
        self._pixels_done = 0
        self._noise_sum = self._noise_pixels = 0.0
        self._extra = first.rows * first.columns * self._samples
        self._extra_budget = EXTRA_SHARE * total - self._extra
        # with one window at a time the renderer must not be shared with the run's threads
        refine = renderer.workers > 1 and not plan.preview
        # refining traces tiles beside the run's, which a tight memory limit has no room for
        refine = refine and not plan.estimate.tiles_in_flight
        self._refinement = self._refine_steps(wavelength) if refine else iter(())
        self._version = 0
        self._thread = threading.Thread(target=self._loop, name="live-preview", daemon=True)
        self._thread.start()
        return True

    def _noise_wavelengths(self) -> tuple[float, ...]:
        plan = self.plan
        if not plan.bundle.run.noise_estimate:
            return ()
        found = noise_wavelengths(plan.grid.wavelength_nm, plan.samples_per_pixel)
        return (min(found, key=lambda w: abs(w - 550.0)),) if found else ()

    def _seed(self, number: int) -> int:
        sequence = np.random.SeedSequence([self.plan.bundle.run.seed, _SEED_TAG, number])
        return int(sequence.generate_state(1, np.uint64)[0])

    def _add_coarse(self, level: Level, window: Window, tile: RenderTile) -> None:
        reflectance = self._shading.reflectance(tile.transfer, None)
        where = (
            slice(window.row, window.row + window.rows),
            slice(window.column, window.column + window.columns),
        )
        good = np.isfinite(reflectance).all(axis=-1)
        level.total[where] += np.where(good[..., None], reflectance, 0.0) * self._samples
        level.samples[where] += np.where(good, self._samples, 0.0)
        self._canvas.coarse(level, window)

    def _tile(self, window: Window, tile: RenderTile) -> _Tile:
        noise = None
        if tile.noise is not None and self._noise_factors is not None:
            wavelength, sun, sky, offset = self._noise_factors
            at = int(np.argmin(np.abs(tile.noise.wavelength_nm - wavelength)))
            few = replace(
                tile.noise,
                wavelength_nm=tile.noise.wavelength_nm[at : at + 1],
                # every fourth pixel each way is plenty for a figure over the tile
                k_dir=tile.noise.k_dir[:, ::4, ::4, at : at + 1],
                k_sky=tile.noise.k_sky[:, :, ::4, ::4, at : at + 1],
            )
            error = relative_standard_error(few, sun=sun, sky=sky, offset=offset)
            if np.isfinite(error).any():
                noise = float(np.sqrt(np.mean(error[np.isfinite(error)] ** 2)))
        reflectance = self._shading.reflectance(tile.transfer, self._shading.nodes)
        return _Tile(window, reflectance, noise)

    # -- the thread ---------------------------------------------------------------------------

    def _refine_steps(self, wavelength: FloatArray) -> Iterator[None]:
        """Trace one more coarse window at each step, until the extra samples are spent."""
        plan, number = self.plan, 1
        fine = _scaled(plan.camera, FINE_SIDE_PX)
        coarse = _scaled(plan.camera, COARSE_SIDE_PX)
        while True:
            side, camera = COARSE_SIDE_PX, coarse
            if number >= _COARSE_PASSES and fine != coarse:
                side, camera = FINE_SIDE_PX, fine
            renderer = self._renderer.variant(camera, self._samples, self._seed(number), wavelength)
            level = self._levels.setdefault(side, Level.empty(camera))
            traced = False
            # from the bottom up: the finished tiles come from the top down
            for window in reversed(renderer.windows()):
                if self._covered(camera, window):
                    continue
                cost = window.rows * window.columns * self._samples
                if cost > self._extra_budget:
                    return
                self._extra_budget -= cost
                self._extra += cost
                tile = renderer.render(window)
                self._add_coarse(level, window, tile)
                traced = True
                yield None
            if not traced:
                return
            number += 1

    def _covered(self, camera: Camera, window: Window) -> bool:
        """Whether finished tiles already cover all of ``window`` of a coarse camera."""
        canvas = self._canvas
        ys = slice(
            window.row * canvas.rows // camera.rows,
            math.ceil((window.row + window.rows) * canvas.rows / camera.rows),
        )
        xs = slice(
            window.column * canvas.columns // camera.columns,
            math.ceil((window.column + window.columns) * canvas.columns / camera.columns),
        )
        return bool((canvas.done[ys, xs] >= canvas.full[ys, xs]).all())

    def _loop(self) -> None:
        try:
            self._work()
        except JobCancelledError:
            return  # the run is stopping; that is no fault of the pictures
        except Exception as exc:  # pictures stop; the run does not
            if not self._abort.is_set():
                self._fail(exc)

    def _work(self) -> None:
        dirty, urgent, refining = True, True, True
        last = 0.0
        wait_s = MIN_INTERVAL_S
        spent_at_start = self._extra_budget
        while not self._abort.is_set() and not self.failed:
            now = time.monotonic()
            # spread the refinement over the first half minute
            due = spent_at_start * min(1.0, (now - self._started) / _REFINE_OVER_S)
            age = self.sink.preview_asked_age_s()
            watched = age is not None and age <= WATCHED_S
            refine = watched and refining and spent_at_start - self._extra_budget <= due
            if dirty and (urgent or now - last >= (wait_s if watched else IDLE_INTERVAL_S)):
                cost = self._publish()
                last, dirty, urgent = time.monotonic(), False, False
                wait_s = max(MIN_INTERVAL_S, _COST_MULTIPLE * cost)
            try:
                item = self._queue.get_nowait() if refine else self._queue.get(timeout=0.1)
            except queue.Empty:
                if refine:
                    try:
                        next(self._refinement)
                        dirty = True
                    except StopIteration:
                        refining = False
                continue
            if item is None:
                if dirty and not self._abort.is_set():
                    self._publish()
                return
            if isinstance(item, str):
                self._stage, refining = item, False
                urgent = True
            else:
                self._add(item)
                urgent = len(self._tiles) == self._tiles.count("finished")
            dirty = True

    def _add(self, tile: _Tile) -> None:
        window = tile.window
        self._canvas.finished(window, tile.reflectance)
        self._tiles[self._index[(window.row, window.column)]] = "finished"
        pixels = window.rows * window.columns
        self._pixels_done += pixels
        if tile.noise is not None:
            self._noise_sum += tile.noise * pixels
            self._noise_pixels += pixels
        if self._stage == "coarse":
            self._stage = "rendering"

    def _publish(self) -> float:
        """Compose, encode and hand over one picture; returns the CPU seconds it took."""
        start = time.thread_time()
        plan, canvas = self.plan, self._canvas
        pixels, white = canvas.picture()
        total = plan.camera.rows * plan.camera.columns
        done = self._tiles.count("finished")
        left = None
        # an estimate from the first tile or two would be far off, and the finishing is unknown
        if self._stage == "rendering" and done * 10 >= len(self._tiles) and self._pixels_done:
            elapsed = time.monotonic() - self._started
            finishing = total * plan.grid.size / FINISH_POINTS_PER_S
            left = elapsed * (total - self._pixels_done) / self._pixels_done + finishing
        self._version += 1
        # the number travels in the picture, so that the two files cannot be mismatched
        info = PngImagePlugin.PngInfo()
        info.add_text(VERSION_KEY, str(self._version))
        buffer = io.BytesIO()
        Image.fromarray(pixels, "RGB").save(buffer, "PNG", compress_level=1, pnginfo=info)
        noise = None
        if self._noise_pixels:
            assert self._noise_factors is not None  # noqa: S101 - set when there is noise
            noise = NoiseEstimate(
                wavelength_nm=self._noise_factors[0],
                relative_standard_error=self._noise_sum / self._noise_pixels,
            )
        state = LiveState(
            quick=plan.preview,
            version=self._version,
            stage=self._stage,  # type: ignore[arg-type]
            width=canvas.columns,
            height=canvas.rows,
            image_width=plan.camera.columns,
            image_height=plan.camera.rows,
            tile_px=self._tile_px,
            tile_columns=self._tile_columns,
            tile_rows=self._tile_rows,
            tiles=tuple(self._tiles),
            tiles_done=done,
            tiles_total=len(self._tiles),
            samples_per_pixel=plan.samples_per_pixel,
            samples_done=self._pixels_done * plan.samples_per_pixel,
            samples_total=total * plan.samples_per_pixel,
            preview_samples=self._extra,
            noise=noise,
            seconds_left=None if left is None else round(left, 1),
            white=round(white, 6),
            without_blur=plan.blur is not None,
            updated_utc=datetime.now(UTC),
        )
        self.sink.publish_preview(buffer.getvalue(), state.model_dump_json())
        return time.thread_time() - start


@contextlib.contextmanager
def live_preview(
    plan: RunPlan, sink: PreviewSink | None, check_cancelled: Callable[[], None] | None
) -> Iterator[LivePreview | None]:
    """The pictures of a run for the block, or None: no sink."""
    if sink is None:
        yield None
        return
    live = LivePreview(plan, sink, check_cancelled)
    abort = True
    try:
        yield live
        abort = False
    finally:
        live.close(abort=abort)
