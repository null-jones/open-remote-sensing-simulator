"""A large run with sensor blur, assembled and written as its tiles come.

The blur takes a pixel's neighbours, so tiles are not assembled where they end. Each traced
tile (frame and margin) is assembled into band radiance and photon radiance as soon as it
arrives, and kept in rows of tiles. Frame rows are blurred, detected and written as soon as
every traced row they are made from is there; the rows no longer needed are dropped. The
convolution is a direct sum (:func:`~orss.instrument.apply_blur`), so the values are those of
the whole image, bit for bit.

Held at a time: a tile's rows and the margin, at the full width, for each band.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from orss.instrument import (
    SensorBlur,
    apply_blur,
    band_photon_radiance,
    band_responsivity_electrons,
    block_mean,
    block_repeat,
    detect_block,
    detector_pattern,
    simulate_ratio_dn,
)
from orss.io import ZarrWriter
from orss.render.assembly import EnvironmentAccumulator
from orss.render.transfer import TransferBlock
from orss.services.run import pipeline as run_pipeline
from orss.services.run.estimate import STRIP_BYTES
from orss.services.run.renderer import RenderTile, Window
from orss.services.run.spatial import Frame
from orss.services.run.tiles import TRUTH_LAYERS, put_noise, truth_key

if TYPE_CHECKING:
    from orss.services.run.streamed import _Run

__all__ = ["BlurredRows", "blur_rows"]


def blur_rows(
    blur: SensorBlur,
    held: NDArray[Any],
    bands: Sequence[int],
    rows: int,
    columns: int,
    margin: int,
) -> NDArray[np.float64]:
    """``rows`` frame rows as the sensor's pixels record them, ``(rows, columns, n)``.

    ``held`` ``(h, columns + 2 margin, n)`` begins ``half_width`` traced rows above the first
    of them; ``bands`` names the band of each of its images. The first row must be a multiple
    of every band's pixel size, so that its pixels fall where the whole image's do.
    """
    half = blur.half_width
    out = np.empty((rows, columns, len(bands)))
    for index, band in enumerate(bands):
        block = blur.blocks[band]
        tall, wide = rows + (-rows % block), columns + (-columns % block)
        window = np.asarray(
            held[: tall + 2 * half, margin - half : margin + wide + half, index : index + 1],
            np.float64,
        )
        image = apply_blur(window, blur.kernels[band : band + 1])[:, :, 0]
        if block > 1:
            image = block_repeat(block_mean(image, block), block, rows, columns)
        out[:, :, index] = image
    return out


@dataclass
class _Row:
    """One row of tiles of the traced image."""

    sharp: NDArray[np.float32]  # (rows, traced columns, bands)
    photons: NDArray[np.float32] | None
    noise: NDArray[np.float32] | None  # (rows, traced columns, groups, 1 + bases, K)
    missing: int


class BlurredRows:
    """Takes the traced tiles of a blurred run and writes the frame as it becomes whole."""

    def __init__(
        self,
        run: _Run,
        writer: ZarrWriter,
        names: set[str],
        accumulator: EnvironmentAccumulator,
        blur: SensorBlur,
    ) -> None:
        self.run, self.writer, self.names, self.blur = run, writer, names, blur
        self.accumulator = accumulator
        plan = run.plan
        self.frame = Frame(run.rows, run.columns, plan.margin_px)
        self.traced = (plan.traced_camera.rows, plan.traced_camera.columns)
        self.bands = plan.band_set.n_bands
        #: rows of a traced tile
        self.height = run.height
        #: frame rows are written in runs that start on every band's pixel
        self.align = math.lcm(*blur.blocks)
        self.rows: dict[int, _Row] = {}
        #: traced rows whole from the top, frame rows written
        self.ready, self.done = 0, 0
        centres = np.array([b.center_nm for b in plan.bundle.sensor.band_table()])
        #: each noise wavelength is blurred as the band nearest to it
        self.noise_bands = [int(np.argmin(np.abs(centres - w))) for w in run.made.noise_nm]

    def take(self, window: Window, tile: RenderTile) -> None:
        cropped = self.frame.crop(window, tile)
        if cropped is not None:
            self._take_frame(*cropped)
        self._take_traced(window, tile)
        self._write_ready()

    def _take_frame(self, window: Window, tile: RenderTile) -> None:
        """What the frame's own pixels say: the mean, the truth and where the shadows are."""
        run, plan = self.run, self.run.plan
        where = (
            slice(window.row, window.row + window.rows),
            slice(window.column, window.column + window.columns),
        )
        self.accumulator.add(tile.transfer)
        truth: dict[str, NDArray[Any]] = {}
        for name in run.truth_names:
            if name == "surface_reflectance":
                truth[name] = np.asarray(tile.truth[name], np.float32)
            else:
                truth[name] = np.asarray(tile.truth[truth_key(name)]).astype(TRUTH_LAYERS[name][1])
        if run.made.noise_nm:
            run.note_shadows(where, tile.truth["shadow_fraction"])
        values = {**truth, **run.view_values(where, truth)}
        if "surface_reflectance" in truth:
            # truth: what is in the pixel, not what the sensor makes of it
            step = max(1, STRIP_BYTES // (window.columns * plan.grid.size * 8 * 4))
            seen = np.empty((window.rows, window.columns, self.bands), np.float32)
            for start in range(0, window.rows, step):
                part = slice(start, start + step)
                spectrum = run_pipeline._to_grid(truth["surface_reflectance"][part], plan)
                seen[part] = run_pipeline._band_mean(spectrum, plan)
            run_pipeline._require_finite(plan, "surface_reflectance", seen, window.row)
            values["surface_reflectance"] = seen
        for name, array in values.items():
            if name in self.names:
                self.writer.write(name, *where, array)

    def _new_row(self, index: int, tile: RenderTile) -> _Row:
        rows = min(self.height, self.traced[0] - index * self.height)
        shape = (rows, self.traced[1])
        photons = None
        if self.run.plan.detector is not None:
            photons = np.empty((*shape, self.bands), np.float32)
        noise = None
        if tile.noise is not None:
            groups, channels = tile.noise.k_dir.shape[0], 1 + len(self.run.made.tables.sky_bases)
            noise = np.empty((*shape, groups, channels, tile.noise.k_dir.shape[-1]), np.float32)
        return _Row(np.empty((*shape, self.bands), np.float32), photons, noise, rows * shape[1])

    def _take_traced(self, window: Window, tile: RenderTile) -> None:
        """Assemble a traced tile into its row of tiles."""
        run, plan = self.run, self.run.plan
        index = window.row // self.height
        if index not in self.rows:
            self.rows[index] = self._new_row(index, tile)
        row = self.rows[index]
        columns = slice(window.column, window.column + window.columns)
        step = max(1, STRIP_BYTES // (window.columns * plan.grid.size * 8 * 4))
        rendered = tile.transfer
        for start in range(0, window.rows, step):
            part = slice(start, min(window.rows, start + step))
            block = TransferBlock(
                wavelength_nm=plan.transfer_nm,
                k_dir=np.asarray(rendered.k_dir[part], np.float32),
                k_sky=np.asarray(rendered.k_sky[:, part], np.float32),
                row_offset=window.row + start,
                col_offset=window.column,
            )
            radiance = run_pipeline._radiance(
                block, run.made.tables, run.environment, run.assembler
            )
            radiance = np.where(radiance < 0.0, 0.0, radiance)
            row.sharp[part, columns] = run_pipeline._band_mean(radiance, plan)
            if row.photons is not None:
                row.photons[part, columns] = band_photon_radiance(
                    radiance, plan.grid, plan.band_set
                )
            run_pipeline._require_finite(
                plan, "radiance", row.sharp[part, columns], block.row_offset
            )
        if row.noise is not None:
            assert tile.noise is not None  # noqa: S101 - every tile of a run has it
            put_noise(row.noise, tile.noise, (slice(None), columns))
        row.missing -= window.rows * window.columns

    def _write_ready(self) -> None:
        """Write every frame row whose traced rows are all there."""
        traced_rows = self.traced[0]
        while self.ready < traced_rows:
            row = self.rows.get(self.ready // self.height)
            if row is None or row.missing:
                break
            self.ready += row.sharp.shape[0]
        if self.ready == traced_rows:
            end = self.frame.rows
        else:
            end = min(self.frame.rows, self.ready - self.frame.margin - self.blur.half_width)
            end = max(0, end - end % self.align)
        if end <= self.done:
            return
        plan = self.run.plan
        step = STRIP_BYTES // (self.frame.columns * plan.grid.size * 8 * 4)
        step = max(self.align, step - step % self.align)
        for start in range(self.done, end, step):
            self._write(start, min(end, start + step))
        self.done = end
        # rows of tiles above what the next frame row reaches are not needed again
        needed = (self.frame.margin + self.done - self.blur.half_width) // self.height
        for index in [i for i in self.rows if i < needed]:
            del self.rows[index]

    def _held(self, top: int, bottom: int, what: str) -> NDArray[np.float32]:
        """Traced rows ``top`` to ``bottom`` of one of the rows' arrays."""
        parts = []
        for index in range(top // self.height, (bottom - 1) // self.height + 1):
            array = getattr(self.rows[index], what)
            first = index * self.height
            parts.append(array[max(top - first, 0) : bottom - first])
        return np.concatenate(parts)

    def _write(self, start: int, stop: int) -> None:
        """Blur, detect and write the frame rows ``start`` to ``stop``."""
        run, plan, blur = self.run, self.run.plan, self.blur
        margin, half = self.frame.margin, blur.half_width
        rows, columns = stop - start, self.frame.columns
        tall = max(rows + (-rows % b) for b in blur.blocks)
        top, bottom = margin + start - half, margin + start + tall + half
        every = list(range(self.bands))
        where = (slice(start, stop), slice(0, columns))
        radiance = np.asarray(
            blur_rows(blur, self._held(top, bottom, "sharp"), every, rows, columns, margin),
            np.float32,
        )
        values: dict[str, NDArray[Any]] = {"radiance": radiance}
        if "toa_reflectance" in self.names:
            values["toa_reflectance"] = np.asarray(radiance * run.factor, np.float32)
        if plan.detector is not None:
            light = np.asarray(
                blur_rows(blur, self._held(top, bottom, "photons"), every, rows, columns, margin),
                np.float32,
            )
            values["dn"], values["saturated"] = self._detect(light, start)
        if plan.ratio is not None:
            values["dn"], values["saturated"] = self._detect_ratio(radiance, start)
        if run.made.noise_nm:
            noise = self._held(top, bottom, "noise")
            blurred = np.empty((rows, columns, *noise.shape[2:]), np.float32)
            for k, band in enumerate(self.noise_bands):
                for group in range(noise.shape[2]):
                    images = noise[:, :, group, :, k]
                    blurred[:, :, group, :, k] = blur_rows(
                        blur, images, [band] * images.shape[2], rows, columns, margin
                    )
            values.update(run.noise_values(blurred))
        for name, array in values.items():
            if name in self.names:
                self.writer.write(name, *where, array)

    def _detect_ratio(
        self, radiance: NDArray[np.float32], start: int
    ) -> tuple[NDArray[Any], NDArray[np.bool_]]:
        """:meth:`_detect` with noise by ratio, from blurred radiance."""
        plan, blur = self.run.plan, self.blur
        assert plan.ratio is not None  # noqa: S101 - the caller looked
        rows, columns = radiance.shape[:2]
        per_radiance = run_pipeline.reflectance_per_radiance(plan, self.run.made.tables)
        dn = np.empty(radiance.shape, run_pipeline._dn_type(plan))
        saturated = np.empty(radiance.shape, np.bool_)
        for block in sorted(set(blur.blocks)):
            bands = [i for i, b in enumerate(blur.blocks) if b == block]
            key = [plan.bundle.run.seed, 0x444E, *([] if block == 1 else [block])]
            found, full = simulate_ratio_dn(
                radiance[::block, ::block][:, :, bands],
                plan.ratio.select(bands),
                per_radiance[bands],
                np.random.SeedSequence(key),
                row_start=start // block,
            )
            dn[:, :, bands] = block_repeat(found, block, rows, columns)
            saturated[:, :, bands] = block_repeat(full, block, rows, columns)
        return dn, saturated

    def _detect(
        self, light: NDArray[np.float32], start: int
    ) -> tuple[NDArray[Any], NDArray[np.bool_]]:
        """Digital numbers of blurred photon radiance from frame row ``start``, drawn as
        :func:`~orss.services.run.spatial.detect_blurred` draws them for the whole frame."""
        plan, blur = self.run.plan, self.blur
        assert plan.detector is not None  # noqa: S101 - the caller looked
        rows, columns = light.shape[:2]
        responsivity = band_responsivity_electrons(plan.band_set, plan.detector)
        dn = np.empty(light.shape, run_pipeline._dn_type(plan))
        saturated = np.empty(light.shape, np.bool_)
        dn_seed = [plan.bundle.run.seed, 0x444E]
        for block in sorted(set(blur.blocks)):
            bands = [i for i, b in enumerate(blur.blocks) if b == block]
            key = dn_seed if block == 1 else [*dn_seed, block]
            values = np.asarray(light[::block, ::block], np.float64)
            electrons = values[:, :, bands] * (responsivity[bands] * block**2)
            result = detect_block(
                electrons,
                plan.detector,
                np.random.SeedSequence(key),
                row_start=start // block,
                **detector_pattern(
                    plan.detector,
                    values.shape[1],
                    plan.band_set.n_bands,
                    row_start=start // block,
                    n_rows=values.shape[0],
                    bands=bands,
                ),
            )
            dn[:, :, bands] = block_repeat(result.dn, block, rows, columns)
            saturated[:, :, bands] = block_repeat(result.saturated, block, rows, columns)
        return dn, saturated
