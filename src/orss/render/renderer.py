"""The renderer: tiles of a scene traced once, shaded at any wavelengths.

    scene = compile_scene(document, seed=run.seed, assets_dir=directory)
    renderer = Renderer(scene, camera, sun_zenith_deg, sun_azimuth_deg, sky_bases, settings)
    for tile in renderer.tiles():
        block = tile.transfer(wavelength_nm)      # a TransferBlock for radiance assembly
        truth = tile.truth                        # labels from the same camera samples

Each tile's random numbers come from (seed, first row, first column), so results do not depend
on the order or number of workers. Tile size, samples per batch and buffer limit change the
noise; together with :class:`RenderSettings` they are recorded by :meth:`Renderer.provenance`.
A tile keeps its histories, so new spectra need only shading.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.atmosphere.model import IsotropicSky, SkyBasis
from orss.core import SpectralGrid
from orss.errors import RenderError
from orss.render.camera import Camera, direction_vector
from orss.render.histories import Histories
from orss.render.intersect import make_intersector
from orss.render.scene import RenderScene, SceneLabels
from orss.render.tracer import TraceScene, TraceSettings, trace_block
from orss.render.transfer import TransferBlock

__all__ = ["RenderSettings", "Renderer", "Tile", "TruthBlock", "transfer_grid"]

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, kw_only=True)
class RenderSettings:
    """How to render.

    Attributes:
        samples_per_pixel: camera paths per pixel.
        seed: all randomness of the tracing follows from it.
        tile_size: pixels along the side of a tile.
        max_depth: most surface reflections in a path; the share of paths cut off is reported.
            Dense leaf canopies need about 60 for 0.1% in the near infrared.
        roulette_from, roulette_survival: from this bounce a path goes on with this probability
            (and is reweighted, which is unbiased); ``roulette_survival = 1`` turns it off.
        stratify_pixels: place each pixel's samples on a scrambled net (less noise at edges).
            Off: independent uniform positions, so that the error of a sliver of a pixel is
            binomial, which some statistical tests assume.
        sky_sampling: next-event estimation towards the bright parts of the sky, weighted
            against surface sampling; one more ray per vertex. ``None``: on when the sky has
            more than the isotropic basis.
        samples_per_batch: samples traced at once (memory).
        buffer_limit: history records held before merging (memory).
        backend: ``"auto"``, ``"embree"`` or ``"mitsuba"``.
        workers: tiles traced at the same time (threads; only with the embree backend). 0 (the
            default): one per processor, at most 8. Results do not depend on it.
    """

    samples_per_pixel: int = 64
    seed: int = 0
    tile_size: int = 128
    max_depth: int = 24
    roulette_from: int = 5
    roulette_survival: float = 0.8
    stratify_pixels: bool = True
    sky_sampling: bool | None = None
    samples_per_batch: int = 16
    buffer_limit: int = 2_000_000
    backend: str = "auto"
    workers: int = 0

    def __post_init__(self) -> None:
        for name in (
            "samples_per_pixel",
            "tile_size",
            "max_depth",
            "samples_per_batch",
            "buffer_limit",
        ):
            if getattr(self, name) < 1:
                raise RenderError(f"{name} must be at least 1, got {getattr(self, name)}")
        if min(self.seed, self.roulette_from, self.workers) < 0:
            raise RenderError("seed, roulette_from and workers must not be negative")
        if not 0 < self.roulette_survival <= 1:
            raise RenderError(f"roulette_survival must be in (0, 1]: {self.roulette_survival}")


def transfer_grid(start_nm: float, stop_nm: float, step_nm: float = 5.0) -> NDArray[np.float64]:
    """A transfer grid from ``start_nm`` to exactly ``stop_nm`` at most ``step_nm`` apart.

    Pass the first and last wavelength of the atmosphere tables' grid: assembly never
    extrapolates.
    """
    if not (stop_nm > start_nm > 0 and step_nm > 0):
        raise RenderError("need 0 < start_nm < stop_nm and step_nm > 0")
    count = int(np.ceil((stop_nm - start_nm) / step_nm - 1e-9)) + 1
    return np.linspace(start_nm, stop_nm, count)


@dataclass(frozen=True, eq=False)
class TruthBlock:
    """Labels of a tile from its camera samples (first hit of each), all ``(rows, cols[, n])``.

    ``material_id`` and ``class_id`` are the most abundant; ``instance_id`` the most frequent
    (0 ground); all -1 where nothing was seen. ``shadow_fraction`` is the share of the visible
    surface that the sun does not light, ``height_m`` the mean height above the ground plane
    (NaN where nothing was seen).
    """

    row_offset: int
    col_offset: int
    material_abundance: NDArray[np.float32]
    class_abundance: NDArray[np.float32]
    material_id: NDArray[np.int32]
    class_id: NDArray[np.int32]
    instance_id: NDArray[np.int32]
    shadow_fraction: NDArray[np.float32]
    height_m: NDArray[np.float32]


@dataclass(frozen=True, eq=False)
class Tile:
    """One traced tile: histories and truth."""

    renderer: Renderer
    row_offset: int
    col_offset: int
    histories: Histories
    missed: NDArray[np.bool_]  # (rows, cols)
    truth: TruthBlock
    truncated_fraction: float
    vertices_per_path: float

    def transfer(self, wavelength_nm: ArrayLike, spectra: ArrayLike | None = None) -> TransferBlock:
        """The tile's transfer at ``wavelength_nm``.

        ``spectra`` replaces the scene's, ``(symbols, n)`` in the order of
        ``renderer.labels.spectra``: new spectra need no new trace. Pixels with a camera sample
        that saw nothing are NaN, as are those whose paths met a spectrum where it is missing.
        """
        wavelength = SpectralGrid(wavelength_nm).wavelength_nm
        if spectra is None:
            table = self.renderer.scene.materials.spectra(wavelength)
            self.renderer._check_missing(wavelength, table)
        else:
            table = np.asarray(spectra, np.float64)
            if table.ndim != 2 or table.shape[1] != wavelength.size:
                raise RenderError("spectra must be (symbols, wavelengths)")
            self.renderer.scene.materials.check_spectra(table)
        rows, cols = self.missed.shape
        cube = self.histories.expand(table).astype(np.float64)
        cube = cube.reshape(self.histories.n_channels, rows, cols, wavelength.size)
        cube[:, self.missed] = np.nan
        return TransferBlock(
            wavelength_nm=wavelength,
            k_dir=cube[0],
            k_sky=cube[1:],
            row_offset=self.row_offset,
            col_offset=self.col_offset,
        )


class Renderer:
    """A scene, a camera, a sun and the sky bases, ready to be traced tile by tile.

    Args:
        scene: from :func:`~orss.render.scene.compile_scene`.
        camera: see :func:`~orss.render.camera.camera_from_sensor`.
        sun_zenith_deg, sun_azimuth_deg: towards the sun; azimuth clockwise from north.
        sky_bases: the atmosphere tables' ``sky_bases``, isotropic first; default isotropic
            only. Their ``evaluate(zenith_deg, azimuth_deg)`` is all that is used.
        settings: see :class:`RenderSettings`.
        required_nm: the range over which every spectrum must be known. A transfer that
            needs a missing value inside it is an error; missing values outside it give NaN
            and an entry in :attr:`issues`. Default: every wavelength asked for.
    """

    def __init__(
        self,
        scene: RenderScene,
        camera: Camera,
        sun_zenith_deg: float,
        sun_azimuth_deg: float,
        sky_bases: Sequence[SkyBasis] | None = None,
        settings: RenderSettings | None = None,
        *,
        required_nm: tuple[float, float] | None = None,
    ) -> None:
        if not 0 <= sun_zenith_deg < 90:
            raise RenderError(f"sun_zenith_deg must be in [0, 90), got {sun_zenith_deg}")
        self.scene, self.camera = scene, camera
        self.required_nm = required_nm
        #: what the user should know about the result (also in :meth:`provenance`)
        self.issues: list[str] = list(scene.issues)
        self.sun_zenith_deg, self.sun_azimuth_deg = sun_zenith_deg, sun_azimuth_deg
        self.sun = direction_vector(sun_zenith_deg, sun_azimuth_deg)
        self.sky_bases = tuple(sky_bases) if sky_bases is not None else (IsotropicSky(),)
        if not self.sky_bases or self.sky_bases[0].name != "isotropic":
            raise RenderError("sky_bases must start with the isotropic basis")
        self.settings = settings or RenderSettings()
        # work relative to the point the camera looks at, for single-precision rays
        origin = np.array([camera.target_m[0], camera.target_m[1], 0.0])
        geometry = scene.geometry(origin)
        self.intersector = make_intersector(geometry, self.settings.backend)
        self._trace_scene = TraceScene(
            geometry,
            self.intersector,
            scene.materials,
            scene.ground_material,
            scene.ground_class,
            scene.material_name,
            scene.second_name,
            len(scene.labels.materials),
            len(scene.labels.classes),
            float(geometry.bounds()[1][2]),
        )

    @property
    def files(self) -> Mapping[str, str]:
        """``{path: SHA-256}`` of the files the scene was compiled from."""
        return self.scene.files

    @property
    def labels(self) -> SceneLabels:
        """Names behind the numbers of the truth layers and the spectra rows."""
        return self.scene.labels

    @property
    def image_shape(self) -> tuple[int, int]:
        """(rows, cols)."""
        return self.camera.rows, self.camera.cols

    def blocks(self) -> list[tuple[int, int, int, int]]:
        """(row, col, rows, cols) of the tiles, row by row."""
        size = self.settings.tile_size
        return [
            (r, c, min(size, self.camera.rows - r), min(size, self.camera.cols - c))
            for r in range(0, self.camera.rows, size)
            for c in range(0, self.camera.cols, size)
        ]

    def trace_tile(self, block: tuple[int, int, int, int]) -> Tile:
        """Trace one block."""
        row, col, rows, cols = block
        s = self.settings
        rng = np.random.default_rng(np.random.SeedSequence([s.seed, row, col]))
        trace_settings = TraceSettings(
            samples_per_pixel=s.samples_per_pixel,
            max_depth=s.max_depth,
            roulette_from=s.roulette_from if s.roulette_survival < 1 else s.max_depth + 1,
            roulette_survival=s.roulette_survival,
            stratify_pixels=s.stratify_pixels,
            sky_sampling=len(self.sky_bases) > 1 if s.sky_sampling is None else s.sky_sampling,
            samples_per_batch=s.samples_per_batch,
            buffer_limit=s.buffer_limit,
        )
        result = trace_block(
            self._trace_scene, self.camera, self.sun, self.sky_bases, trace_settings, rng, block
        )
        shape = (rows, cols)
        material = result.material_abundance.reshape(*shape, -1).astype(np.float32)
        classes = result.class_abundance.reshape(*shape, -1).astype(np.float32)

        def largest(abundance: np.ndarray) -> NDArray[np.int32]:
            seen = abundance.sum(axis=-1) > 0
            return np.where(seen, abundance.argmax(axis=-1), -1).astype(np.int32)

        truth = TruthBlock(
            row,
            col,
            material,
            classes,
            largest(material),
            largest(classes),
            result.instance_id.reshape(shape).astype(np.int32),
            result.shadow_fraction.reshape(shape).astype(np.float32),
            result.height_m.reshape(shape).astype(np.float32),
        )
        return Tile(
            self,
            row,
            col,
            result.histories,
            result.missed.reshape(shape),
            truth,
            result.truncated_fraction,
            result.vertices_per_path,
        )

    def tiles(self) -> Iterator[Tile]:
        """Trace the image tile by tile, in row order, holding few tiles at a time."""
        blocks = self.blocks()
        workers = self.settings.workers or min(os.cpu_count() or 1, 8)
        if not self.intersector.thread_safe:
            workers = 1
        if workers == 1:
            for block in blocks:
                yield self.trace_tile(block)
            return
        with ThreadPoolExecutor(workers) as pool:
            for start in range(0, len(blocks), workers):
                yield from pool.map(self.trace_tile, blocks[start : start + workers])

    def transfer_blocks(self, wavelength_nm: ArrayLike) -> Iterator[TransferBlock]:
        """Transfer of every tile at ``wavelength_nm``."""
        for tile in self.tiles():
            yield tile.transfer(wavelength_nm)

    def _check_missing(self, wavelength_nm: np.ndarray, table: np.ndarray) -> None:
        for name, values in zip(self.labels.spectra, table, strict=True):
            missing = wavelength_nm[np.isnan(values)]
            if not missing.size:
                continue
            low, high = self.required_nm or (wavelength_nm[0], wavelength_nm[-1])
            inside = missing[(missing >= low) & (missing <= high)]
            if inside.size:
                raise RenderError(
                    f"spectrum {name!r} has no value from {inside[0]:g} to {inside[-1]:g} nm, "
                    f"which the run needs; use a spectrum measured there, or a material pack "
                    "view with an explicit fill"
                )
            note = (
                f"spectrum {name!r} has no value from {missing[0]:g} to {missing[-1]:g} nm "
                "(outside what the sensor's bands need); the transfer is NaN there"
            )
            if note not in self.issues:
                self.issues.append(note)

    def provenance(self) -> dict[str, Any]:
        """What the image depends on besides the documents: JSON serialisable."""
        return {
            "renderer": "orss-path-histories",
            "settings": asdict(self.settings),
            "intersector": self.intersector.name,
            "image_shape": list(self.image_shape),
            "sun_zenith_deg": self.sun_zenith_deg,
            "sun_azimuth_deg": self.sun_azimuth_deg,
            "camera": asdict(self.camera),
            "sky": [{"name": b.name, "spec": b.to_spec()} for b in self.sky_bases],
            "spectra": list(self.labels.spectra),
            "files": dict(self.files),
            "issues": list(self.issues),
        }
