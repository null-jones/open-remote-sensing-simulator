"""The one interface between a run and a renderer.

A backend compiles the scene document (materials drawn through the run's resolver), then traces
it window by window. :func:`default_backend` is the only place that names the implementation.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.model import SkyBasis
from orss.geo import TerrainSurface
from orss.render.camera import Camera as RenderCamera
from orss.render.glint import sun_angular_radius_deg
from orss.render.materials import Curve
from orss.render.renderer import NoiseSamples, RenderSettings, TileFigures, estimate_render
from orss.render.renderer import Renderer as PathRenderer
from orss.render.scene import RenderScene, SpectrumResolver, compile_scene
from orss.render.transfer import TransferBlock
from orss.render.water_truth import water_depths
from orss.scene.spec import SceneSpec
from orss.services.geometry.camera import Camera

__all__ = [
    "PathHistoryBackend",
    "RenderBackend",
    "RenderRequest",
    "RenderTile",
    "Renderer",
    "Window",
    "default_backend",
    "render_camera",
]

FloatArray = NDArray[np.float64]

#: Side of a render tile, pixels. A tile's random numbers depend on its position, so changing
#: this changes the noise of a run.
TILE_PX = 128
#: Pixel samples of a tile at most, so that a tile takes about a second whatever the samples
#: per pixel and a run can be stopped between tiles (128 x 128 pixels at 64 samples).
_TILE_SAMPLES = 128 * 128 * 64
#: Side of the tiles of a :meth:`_PathHistories.variant`, pixels: small, so that the preview
#: changes often.
_VARIANT_TILE_PX = 64


@dataclass(frozen=True)
class Window:
    """A block of pixels: first row and column, and size."""

    row: int
    column: int
    rows: int
    columns: int


@dataclass(frozen=True)
class RenderTile:
    """Transfer and truth of one window; truth arrays are ``(rows, columns[, k])``.

    Truth keys: ``instance_id``, ``class_index``, ``material_index`` (int, -1 for nothing seen),
    ``abundance`` (per material name), ``shadow_fraction`` (over water, of the water's surface,
    not the bottom), ``height_m`` (above the ground,
    NaN where nothing is seen), on terrain ``ground_elevation_m``, and, if asked for,
    ``surface_reflectance`` on the transfer grid.
    """

    transfer: TransferBlock
    truth: Mapping[str, NDArray[np.generic]]
    #: independent estimates at the request's noise wavelengths, None where none were asked for
    noise: NoiseSamples | None


@dataclass(frozen=True)
class RenderRequest:
    """What a compiled scene is traced with."""

    camera: Camera
    solar_zenith_deg: float
    solar_azimuth_deg: float
    sky_bases: tuple[SkyBasis, ...]
    wavelength_nm: FloatArray
    samples_per_pixel: int
    seed: int
    surface_reflectance: bool
    #: wavelengths to estimate the sampling noise at, nm; empty: none
    noise_wavelength_nm: tuple[float, ...]
    #: for the size of the sun's disc, which glass and bare metal see
    earth_sun_distance_au: float = 1.0
    #: no ground beyond the terrain can shade the image at this sun
    shadows_covered: bool = False
    #: called while tiles are traced, from the tracing threads; raising stops them
    check_cancelled: Callable[[], None] | None = None
    #: how many ways a camera hit without direct sun is followed (render settings)
    shadow_splits: int = 4
    #: the noise groups are independent renders (run document ``noise_independent``)
    noise_independent: bool = False
    #: the depth of the water under each pixel is wanted (scenes with water)
    water_depth: bool = False
    #: tiles traced at once and what their histories may take together, bytes, where a memory
    #: limit asks for less than the machine would; 0: the renderer's own. Not in the image
    workers: int = 0
    history_budget_bytes: int = 0


class RunResolver(SpectrumResolver, Protocol):
    """What a run gives a renderer. The renderer treats these as optional; a run does not: without
    ``transmittance`` every leaf would be opaque, and without ``issues`` changes to spectra would
    go unsaid."""

    issues: dict[str, str]

    def transmittance(self, reflectance: Curve) -> Curve | None: ...


class Renderer(Protocol):
    """A scene ready to be traced."""

    #: windows that may be rendered at the same time from threads
    workers: int

    def windows(self) -> list[Window]:
        """The tiles of the image, row-major."""
        ...

    def render(self, window: Window) -> RenderTile:
        """Transfer and truth of ``window``; depends only on the request and the window."""
        ...

    def variant(
        self, camera: Camera, samples_per_pixel: int, seed: int, wavelength_nm: FloatArray
    ) -> Renderer:
        """The same scene through another camera over the same target, with its own seed: for
        a live preview. Nothing it renders may change what this renderer renders or reports."""
        ...

    def provenance(self) -> dict[str, Any]:
        """JSON-serialisable settings the image depends on."""
        ...


class RenderBackend(Protocol):
    """A renderer implementation."""

    name: str
    version: str

    def compile(
        self,
        scene: SceneSpec,
        resolver: RunResolver,
        seed: int,
        assets_dir: Path,
        gsd_m: float,
        terrain: TerrainSurface | None = None,
    ) -> RenderScene:
        """Read meshes and draw materials; everything that can be refused is refused here."""
        ...

    def prepare(self, scene: RenderScene, request: RenderRequest) -> Renderer:
        """Ready to trace."""
        ...

    def memory_bytes(
        self,
        scene: RenderScene,
        camera: Camera,
        samples_per_pixel: int,
        n_sky_bases: int,
        n_wavelengths: int,
        noise_wavelength_nm: tuple[float, ...],
        shadow_splits: int = 4,
    ) -> tuple[int, TileFigures]:
        """Peak bytes of tracing, without what the caller keeps of finished tiles, and the
        tiles in flight counted in it (with what comes on top where freed blocks are kept)."""
        ...


def tile_px(samples_per_pixel: int) -> int:
    """Side of a tile; it depends on the run alone, never on the machine."""
    return max(16, min(TILE_PX, math.isqrt(_TILE_SAMPLES // samples_per_pixel)))


class PathHistoryBackend:
    """:mod:`orss.render.renderer`, the path-history renderer."""

    name = "orss-path-histories"
    version = "2"

    def compile(
        self,
        scene: SceneSpec,
        resolver: RunResolver,
        seed: int,
        assets_dir: Path,
        gsd_m: float,
        terrain: TerrainSurface | None = None,
    ) -> RenderScene:
        return compile_scene(
            scene,
            seed=seed,
            resolver=resolver,
            assets_dir=assets_dir,
            gsd_m=gsd_m,
            terrain=terrain,
        )

    def memory_bytes(
        self,
        scene: RenderScene,
        camera: Camera,
        samples_per_pixel: int,
        n_sky_bases: int,
        n_wavelengths: int,
        noise_wavelength_nm: tuple[float, ...],
        shadow_splits: int = 4,
    ) -> tuple[int, TileFigures]:
        found = estimate_render(
            scene,
            render_camera(camera),
            _settings(samples_per_pixel, 0, noise_wavelength_nm, shadow_splits=shadow_splits),
            n_sky_bases,
            n_wavelengths,
        )
        assert found.figures is not None  # noqa: S101 - estimate_render gives them
        return found.peak_bytes - found.kept_bytes, found.figures

    def prepare(self, scene: RenderScene, request: RenderRequest) -> Renderer:
        return _PathHistories(scene, request)


def render_camera(camera: Camera) -> RenderCamera:
    """The renderer's camera; on terrain its target is on the ground there."""
    height = 0.0 if camera.terrain is None else float(camera.terrain.height(*camera.target_m))
    return RenderCamera(
        camera.rows,
        camera.columns,
        camera.nadir_gsd_m,
        camera.altitude_m,
        camera.view_zenith_deg,
        camera.view_azimuth_deg,
        heading_deg=camera.image_top_azimuth_deg,
        target_m=(camera.target_m[0], camera.target_m[1], height),
        projection="perspective",
        level=camera.level,
    )


def _settings(
    samples_per_pixel: int,
    seed: int,
    noise_wavelength_nm: tuple[float, ...],
    surface_reflectance: bool = False,
    shadow_splits: int = 4,
    noise_independent: bool = False,
) -> RenderSettings:
    return RenderSettings(
        shadow_splits=shadow_splits,
        noise_sub_nets=noise_independent and bool(noise_wavelength_nm),
        surface_reflectance=surface_reflectance,
        noise_wavelength_nm=noise_wavelength_nm,
        samples_per_pixel=samples_per_pixel,
        seed=seed,
        tile_size=tile_px(samples_per_pixel),
    )


class _PathHistories:
    def __init__(self, scene: RenderScene, request: RenderRequest) -> None:
        self.request = request
        self.camera = render_camera(request.camera)
        settings = _settings(
            request.samples_per_pixel,
            request.seed,
            request.noise_wavelength_nm,
            surface_reflectance=request.surface_reflectance,
            shadow_splits=request.shadow_splits,
            noise_independent=request.noise_independent,
        )
        self.renderer = PathRenderer(
            scene,
            self.camera,
            request.solar_zenith_deg,
            request.solar_azimuth_deg,
            request.sky_bases,
            replace(
                settings,
                workers=request.workers,
                history_budget_bytes=request.history_budget_bytes,
            ),
            required_nm=(float(request.wavelength_nm[0]), float(request.wavelength_nm[-1])),
            sun_angular_radius_deg=sun_angular_radius_deg(request.earth_sun_distance_au),
            shadows_covered=request.shadows_covered,
        )
        self.renderer.check = request.check_cancelled
        self.workers = self.renderer.tiles_in_flight(request.wavelength_nm.size)
        # also the budget of a preview's tiles, which run beside these
        self.renderer.history_figures = self.renderer.tile_figures(request.wavelength_nm.size)

    def variant(
        self, camera: Camera, samples_per_pixel: int, seed: int, wavelength_nm: FloatArray
    ) -> _PathHistories:
        """See :meth:`Renderer.variant`. The intersector and materials are shared."""
        other = copy.copy(self)
        other.request = replace(
            self.request,
            camera=camera,
            samples_per_pixel=samples_per_pixel,
            seed=seed,
            wavelength_nm=wavelength_nm,
            surface_reflectance=False,
            noise_wavelength_nm=(),
            water_depth=False,
        )
        other.camera = render_camera(camera)
        other.renderer = copy.copy(self.renderer)
        other.renderer.camera = other.camera
        other.renderer.settings = replace(
            _settings(samples_per_pixel, seed, (), shadow_splits=self.request.shadow_splits),
            tile_size=_VARIANT_TILE_PX,
        )
        other.renderer.start_counts()  # a preview's tiles count for nothing in the run's
        return other

    def windows(self) -> list[Window]:
        return [Window(*block) for block in self.renderer.blocks()]

    def provenance(self) -> dict[str, Any]:
        record = self.renderer.provenance()
        record.pop("camera", None)
        return record

    def render(self, window: Window) -> RenderTile:
        block = (window.row, window.column, window.rows, window.columns)
        tile = self.renderer.trace_tile(block, self.request.wavelength_nm)
        t = tile.truth
        truth: dict[str, NDArray[np.generic]] = {
            "instance_id": t.instance_id,
            "class_index": t.class_id,
            "material_index": t.material_id,
            "abundance": t.material_abundance,
            "shadow_fraction": t.shadow_fraction,
            "height_m": t.height_m,
        }
        if t.ground_elevation_m is not None:
            truth["ground_elevation_m"] = t.ground_elevation_m
        if self.request.surface_reflectance:
            truth["surface_reflectance"] = tile.surface_reflectance(self.request.wavelength_nm)
        if self.request.water_depth and tile.on_water is not None:
            depth, below = water_depths(
                self.renderer, (window.row, window.column, window.rows, window.columns)
            )
            truth["water_depth_m"] = np.where(tile.on_water, depth, np.nan).astype(np.float32)
            truth["water_depth_below_m"] = np.where(tile.on_water, below, np.nan).astype(np.float32)
        return RenderTile(tile.transfer(self.request.wavelength_nm), truth, tile.noise)


def default_backend() -> RenderBackend:
    """The renderer runs use. Swapping the implementation happens here."""
    return PathHistoryBackend()
