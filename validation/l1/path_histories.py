"""The ORSS path-history renderer plugged into the L1 cases."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from orss.atmosphere.model import IsotropicSky
from orss.render.camera import Camera
from orss.render.renderer import Renderer, RenderSettings
from orss.render.scene import compile_scene
from orss.scene.spec import SunAngles
from validation.l1.cases import Case
from validation.l1.checks import Transfer
from validation.l1.radiometry import ISOTROPIC, SkyShape

#: path limit used where a case asks for all reflections
VERTICES = 40


@dataclass(frozen=True)
class _Basis:
    """A validation sky shape as the renderer's sky basis (it only evaluates it)."""

    shape: SkyShape
    name: str

    def evaluate(self, zenith_deg: np.ndarray, azimuth_deg: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.shape.evaluate(zenith_deg, azimuth_deg), zenith_deg.shape)


@dataclass
class PathHistoryRenderer:
    """A :class:`~validation.l1.checks.RenderFunction` for :mod:`orss.render`."""

    samples: int = 256
    backend: str = "auto"
    #: independent pixel positions: the per-pixel test assumes the binomial scatter of a sliver
    stratify_pixels: bool = False

    def renderer(self, case: Case, seed: int) -> Renderer:
        """The renderer of a case."""
        with tempfile.TemporaryDirectory() as directory:
            case.write_assets(Path(directory))
            scene = compile_scene(case.scene, assets_dir=Path(directory))
        view = case.view
        camera = Camera(
            view.rows,
            view.columns,
            view.nadir_gsd_m,
            view.altitude_m,
            view.view_zenith_deg,
            view.view_azimuth_deg,
            view.heading_deg,
            view.target_m,
            view.projection,
        )
        sun = case.scene.sun
        if not isinstance(sun, SunAngles):
            raise TypeError("validation scenes give the sun by its angles")
        # the even sky as the renderer's own, so that the default loop (Rust) can trace it
        bases = [
            IsotropicSky() if s is ISOTROPIC else _Basis(s, "isotropic" if i == 0 else s.name)
            for i, s in enumerate(case.sky)
        ]
        settings = RenderSettings(
            samples_per_pixel=self.samples,
            seed=seed,
            max_depth=VERTICES if case.vertices is None else case.vertices,
            backend=self.backend,
            stratify_pixels=self.stratify_pixels,
        )
        return Renderer(
            scene,
            camera,
            sun.solar_zenith_deg,
            sun.solar_azimuth_deg,
            bases,  # type: ignore[arg-type]
            settings,
        )

    def __call__(self, case: Case, seed: np.random.SeedSequence) -> Transfer:
        renderer = self.renderer(case, int(seed.generate_state(1, np.uint64)[0]))
        rows, cols = renderer.image_shape
        size = (rows, cols, len(case.wavelength_nm))
        k_dir = np.zeros(size)
        k_sky = np.zeros((len(case.sky), *size))
        abundance = {m: np.zeros(size[:2]) for m in renderer.labels.materials}
        for tile in renderer.tiles():
            block = tile.transfer(case.wavelength_nm)
            where = (
                slice(block.row_offset, block.row_offset + block.shape[0]),
                slice(block.col_offset, block.col_offset + block.shape[1]),
            )
            k_dir[where] = block.k_dir
            k_sky[(slice(None), *where)] = block.k_sky
            for i, name in enumerate(renderer.labels.materials):
                abundance[name][where] = tile.truth.material_abundance[..., i]
        return Transfer(k_dir, k_sky, self.samples, abundance)


def with_limit(case: Case) -> Case:
    """The case with the renderer's real path limit."""
    return case.with_vertices(VERTICES) if case.vertices is None else replace(case)
