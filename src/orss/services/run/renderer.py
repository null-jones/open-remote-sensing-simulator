"""The one interface between a run and a renderer.

A backend compiles the scene document (materials drawn through the run's resolver), then traces
it window by window. :func:`default_backend` is the only place that names the implementation.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.model import SkyBasis
from orss.render.camera import Camera as RenderCamera
from orss.render.materials import Curve
from orss.render.renderer import NoiseSamples, RenderSettings, estimate_render
from orss.render.renderer import Renderer as PathRenderer
from orss.render.scene import RenderScene, SpectrumResolver, compile_scene
from orss.render.transfer import TransferBlock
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
#: Sub-pixel grid (per side) of the surface-reflectance truth.
_TRUTH_SIDE = 8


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
    ``abundance`` (per material name), ``shadow_fraction``, ``height_m`` (NaN where nothing is
    seen) and, if asked for, ``surface_reflectance`` on the transfer grid.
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
    ) -> int:
        """Peak bytes of tracing, without what the caller keeps of finished tiles."""
        ...


def _tile_px(samples_per_pixel: int) -> int:
    """Side of a tile; it depends on the run alone, never on the machine."""
    return max(16, min(TILE_PX, math.isqrt(_TILE_SAMPLES // samples_per_pixel)))


class PathHistoryBackend:
    """:mod:`orss.render.renderer`, the path-history renderer."""

    name = "orss-path-histories"
    version = "1"

    def compile(
        self,
        scene: SceneSpec,
        resolver: RunResolver,
        seed: int,
        assets_dir: Path,
        gsd_m: float,
    ) -> RenderScene:
        return compile_scene(
            scene, seed=seed, resolver=resolver, assets_dir=assets_dir, gsd_m=gsd_m
        )

    def memory_bytes(
        self,
        scene: RenderScene,
        camera: Camera,
        samples_per_pixel: int,
        n_sky_bases: int,
        n_wavelengths: int,
        noise_wavelength_nm: tuple[float, ...],
    ) -> int:
        return estimate_render(
            scene,
            render_camera(camera),
            _settings(samples_per_pixel, 0, noise_wavelength_nm),
            n_sky_bases,
            n_wavelengths,
        ).peak_bytes

    def prepare(self, scene: RenderScene, request: RenderRequest) -> Renderer:
        return _PathHistories(scene, request)


def render_camera(camera: Camera) -> RenderCamera:
    return RenderCamera(
        camera.rows,
        camera.columns,
        camera.nadir_gsd_m,
        camera.altitude_m,
        camera.view_zenith_deg,
        camera.view_azimuth_deg,
        heading_deg=0.0,  # no document sets one: the top of the image is north at nadir
        target_m=(camera.target_m[0], camera.target_m[1], 0.0),
        projection="perspective",
    )


def _settings(
    samples_per_pixel: int, seed: int, noise_wavelength_nm: tuple[float, ...]
) -> RenderSettings:
    return RenderSettings(
        noise_wavelength_nm=noise_wavelength_nm,
        samples_per_pixel=samples_per_pixel,
        seed=seed,
        tile_size=_tile_px(samples_per_pixel),
    )


class _PathHistories:
    def __init__(self, scene: RenderScene, request: RenderRequest) -> None:
        camera = request.camera
        self.request = request
        self.camera = render_camera(request.camera)
        self.renderer = PathRenderer(
            scene,
            self.camera,
            request.solar_zenith_deg,
            request.solar_azimuth_deg,
            request.sky_bases,
            _settings(request.samples_per_pixel, request.seed, request.noise_wavelength_nm),
            required_nm=(float(request.wavelength_nm[0]), float(request.wavelength_nm[-1])),
        )
        self.workers = self.renderer.tiles_in_flight(request.wavelength_nm.size)
        self._origin = np.array([camera.target_m[0], camera.target_m[1], 0.0])
        self._geometry = scene.geometry(self._origin) if request.surface_reflectance else None
        self._spectra = (
            scene.materials.spectra(request.wavelength_nm) if request.surface_reflectance else None
        )

    def variant(
        self, camera: Camera, samples_per_pixel: int, seed: int, wavelength_nm: FloatArray
    ) -> _PathHistories:
        """The same scene, sun and sky through another camera over the same target, with its
        own seed and settings: for a live preview. The intersector and materials are shared;
        this renderer and its random numbers are not touched."""
        other = copy.copy(self)
        other.request = replace(
            self.request,
            camera=camera,
            samples_per_pixel=samples_per_pixel,
            seed=seed,
            wavelength_nm=wavelength_nm,
            surface_reflectance=False,
            noise_wavelength_nm=(),
        )
        other.camera = render_camera(camera)
        other.renderer = copy.copy(self.renderer)
        other.renderer.camera = other.camera
        other.renderer.settings = replace(
            _settings(samples_per_pixel, seed, ()), tile_size=_VARIANT_TILE_PX
        )
        other.renderer._truncated = {}
        other.renderer._notes = []
        other._geometry = other._spectra = None
        return other

    def windows(self) -> list[Window]:
        return [Window(*block) for block in self.renderer.blocks()]

    def provenance(self) -> dict[str, Any]:
        record = self.renderer.provenance()
        record.pop("camera", None)
        return record

    def render(self, window: Window) -> RenderTile:
        tile = self.renderer.trace_tile((window.row, window.column, window.rows, window.columns))
        t = tile.truth
        truth: dict[str, NDArray[np.generic]] = {
            "instance_id": t.instance_id,
            "class_index": t.class_id,
            "material_index": t.material_id,
            "abundance": t.material_abundance,
            "shadow_fraction": t.shadow_fraction,
            "height_m": t.height_m,
        }
        if self._spectra is not None:
            truth["surface_reflectance"] = self._surface_reflectance(window)
        return RenderTile(tile.transfer(self.request.wavelength_nm), truth, tile.noise)

    def _surface_reflectance(self, window: Window) -> NDArray[np.float32]:
        """Mean albedo of what a regular sub-pixel grid of camera rays sees first; on a
        layered surface, the mixture by its area fractions at each ray."""
        assert self._geometry is not None  # noqa: S101 - built when asked for
        assert self._spectra is not None  # noqa: S101
        scene, n = self.renderer.scene, _TRUTH_SIDE
        nodes = self.request.wavelength_nm.size
        out = np.full((window.rows, window.columns, nodes), np.nan, dtype=np.float32)
        offsets = (np.arange(n) + 0.5) / n
        u = (window.column + np.arange(window.columns)[:, None] + offsets).ravel()
        for r in range(window.rows):
            vv, uu = np.meshgrid(window.row + r + offsets, u, indexing="ij")
            origin, direction = self.camera.rays(uu.ravel(), vv.ravel(), self._origin)
            o32, d32 = origin.astype(np.float32), direction.astype(np.float32)
            hits = self.renderer.intersector.intersect(o32, d32)
            with np.errstate(divide="ignore", invalid="ignore"):
                ground = -origin[:, 2] / direction[:, 2]
            ground[~(ground > 0)] = np.inf
            material = np.where(np.isfinite(ground), scene.ground_material, -1)
            xy = None
            if scene.layered is not None:
                reach = np.where(np.isfinite(ground), ground, 0.0)
                xy = origin[:, :2] + reach[:, None] * direction[:, :2] + self._origin[:2]
            index = hits.index
            nearer = hits.t <= ground[index] * (1 + 1e-6) + 1e-6
            if nearer.any():
                surface = self._geometry.surface(
                    hits.instance[nearer], hits.face[nearer], hits.u[nearer], hits.v[nearer]
                )
                material[index[nearer]] = surface.material
                if xy is not None:
                    xy[index[nearer]] = surface.point[:, :2] + self._origin[:2]
            if xy is not None:
                self._mix_row(out[r], material, xy, window.columns)
                continue
            material = material.reshape(n, window.columns, n).transpose(1, 0, 2)
            material = material.reshape(window.columns, n * n)
            for c in range(window.columns):
                seen = material[c][material[c] >= 0]
                if seen.size:
                    counts = np.bincount(seen, minlength=len(scene.materials.materials))
                    out[r, c] = counts @ self._spectra[scene.materials.first] / seen.size
        return out

    def _mix_row(
        self,
        out: NDArray[np.float32],
        material: NDArray[np.int64],
        xy_m: FloatArray,
        columns: int,
    ) -> None:
        """One row of pixels of a scene with layered surfaces."""
        assert self._spectra is not None  # noqa: S101
        scene, n = self.renderer.scene, _TRUTH_SIDE
        assert scene.layered is not None  # noqa: S101
        size = len(scene.materials.materials)
        # the rays come row by row of the sub-pixel grid: n rows of columns * n
        column = np.tile(np.repeat(np.arange(columns), n), n)
        seen = material >= 0
        column, material, xy_m = column[seen], material[seen], xy_m[seen]
        plain = scene.layered.entry_of[material] < 0
        counts = (
            np.bincount(column[plain] * size + material[plain], minlength=columns * size)
            .reshape(columns, size)
            .astype(np.float64)
        )
        for at, rows, fractions, _ in scene.layered.fractions(material, xy_m):
            for row, fraction in zip(rows, fractions, strict=True):
                counts[:, row] += np.bincount(column[at], weights=fraction, minlength=columns)
        total = np.bincount(column, minlength=columns)
        lit = total > 0
        spectra = self._spectra[scene.materials.first]
        out[lit] = counts[lit] @ spectra / total[lit, None]


def default_backend() -> RenderBackend:
    """The renderer runs use. Swapping the implementation happens here."""
    return PathHistoryBackend()
