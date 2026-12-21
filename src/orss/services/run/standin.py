"""Stand-in renderer: the slow, independent path tracer of the L1 validation suite.

It exists so that the run chain can be exercised before the real backend lands. It renders
boxes, planes and at most one sphere over flat ground, and costs a Python loop over every face
for every ray: use it for small images only. It needs the repository's ``validation`` package.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.model import SkyBasis
from orss.errors import OrssError
from orss.render.transfer import TransferBlock
from orss.scene.spec import Box, Plane, SceneSpec, Sphere
from orss.services.run.renderer import RenderRequest, RenderTile, Surface, Window

__all__ = ["StandInBackend"]

#: Reflections followed; more matters only between very bright surfaces facing each other.
_VERTICES = 8
#: Sub-pixel grid (per side) of the truth layers.
_TRUTH_SIDE = 8


class _Sky:
    """An atmosphere sky basis as the tracer evaluates it: along unit ``(east, north, up)``."""

    def __init__(self, basis: SkyBasis) -> None:
        self._basis = basis

    def along(self, ray: NDArray[np.float64]) -> NDArray[np.float64]:
        zenith = np.degrees(np.arccos(np.clip(ray[:, 2], 0.0, 1.0)))
        azimuth = np.degrees(np.arctan2(ray[:, 0], ray[:, 1])) % 360.0
        return np.asarray(self._basis.evaluate(zenith, azimuth), dtype=np.float64)


@dataclass(frozen=True)
class _Window:
    """A window of a camera, as the tracer sees a whole image."""

    view: object
    row: int
    column: int
    rows: int
    columns: int

    def rays(self, u: NDArray[np.float64], v: NDArray[np.float64]):  # type: ignore[no-untyped-def]
        return self.view.rays(u + self.column, v + self.row)  # type: ignore[attr-defined]


class StandInBackend:
    """:class:`~orss.services.run.renderer.RenderBackend` on the L1 tracer."""

    name = "orss-standin-tracer"
    version = "1"

    def check(self, scene: SceneSpec) -> list[tuple[str, str]]:
        problems = []
        spheres = 0
        for key, item in scene.objects.items():
            if isinstance(item.geometry, Sphere):
                spheres += 1
                if spheres > 1:
                    problems.append(
                        (f"/objects/{key}/geometry", "the stand-in renderer takes one sphere")
                    )
            elif not isinstance(item.geometry, Box | Plane):
                problems.append(
                    (
                        f"/objects/{key}/geometry/type",
                        f"the stand-in renderer cannot render a {item.geometry.type}; it takes "
                        "boxes, planes and one sphere",
                    )
                )
        return problems

    def prepare(self, request: RenderRequest) -> _Scene:
        # Running from a source checkout: make the repository root importable.
        root = Path(__file__).parents[4]
        if (root / "validation" / "l1").is_dir() and str(root) not in sys.path:
            sys.path.append(str(root))
        try:
            return _Scene(request)
        except ImportError as exc:  # pragma: no cover - only in an installed wheel
            raise OrssError(
                "the stand-in renderer needs the repository's validation package"
            ) from exc


class _Scene:
    def __init__(self, request: RenderRequest) -> None:
        from validation.l1.furnace import PortedSphere
        from validation.l1.geometry import View, object_faces
        from validation.l1.tracer import World

        self.request = request
        camera = request.camera
        self.view = View(
            camera.rows,
            camera.columns,
            camera.nadir_gsd_m,
            camera.altitude_m,
            camera.view_zenith_deg,
            camera.view_azimuth_deg,
            0.0,
            (camera.target_m[0], camera.target_m[1], 0.0),
        )
        corner, edge_a, edge_b, albedo = [], [], [], []
        surface_of: list[tuple[Surface, str | None]] = []
        sphere = None
        sphere_surface = None
        for key, item in request.scene.objects.items():
            surface = request.surfaces[key]
            if isinstance(item.geometry, Sphere):
                sphere = PortedSphere(item.transform.translation_m, item.geometry.radius_m, 0.0)
                sphere_surface = surface
                continue
            for face in object_faces(request.scene, key):
                v = face.vertices_m
                corner.append(v[0])
                edge_a.append(v[1] - v[0])
                edge_b.append(v[3] - v[0])
                albedo.append(surface.reflectance[None])
                surface_of.append((surface, None))
        if sphere_surface is not None:
            albedo.append(sphere_surface.reflectance[None])
            surface_of.append((sphere_surface, None))
        albedo.append(request.ground.reflectance[None])
        surface_of.append((request.ground, None))
        self.world = World(
            np.reshape(corner, (-1, 3)),
            np.reshape(edge_a, (-1, 3)),
            np.reshape(edge_b, (-1, 3)),
            np.zeros(len(corner), dtype=bool),
            np.array(albedo),
            sphere,
        )
        self.instance_of = np.array([s.instance_id for s, _ in surface_of], dtype=np.int32)
        self.class_of = np.array([s.class_index for s, _ in surface_of], dtype=np.int32)
        self.material_of = np.array([s.material_index[k] for s, k in surface_of], dtype=np.int32)
        zenith = math.radians(request.solar_zenith_deg)
        azimuth = math.radians(request.solar_azimuth_deg)
        self.sun = np.array(
            [
                math.sin(zenith) * math.sin(azimuth),
                math.sin(zenith) * math.cos(azimuth),
                math.cos(zenith),
            ]
        )
        self.sky = [_Sky(basis) for basis in request.sky_bases]

    def render(self, window: Window) -> RenderTile:
        from validation.l1.tracer import trace

        view = _Window(self.view, window.row, window.column, window.rows, window.columns)
        rng = np.random.default_rng(
            np.random.SeedSequence([self.request.seed, window.row, window.column])
        )
        estimate = trace(
            self.world,
            view,  # type: ignore[arg-type]
            self.sun,
            rng,
            max(2, self.request.samples_per_pixel),
            vertices=_VERTICES,
            shapes=self.sky,  # type: ignore[arg-type]
        )
        block = TransferBlock(
            wavelength_nm=self.request.wavelength_nm,
            k_dir=estimate.k_dir_per_sr,
            k_sky=estimate.k_sky,
            row_offset=window.row,
            col_offset=window.column,
        )
        return RenderTile(block, self._truth(view))

    def _truth(self, view: _Window) -> dict[str, NDArray[np.generic]]:
        """What the middle of every cell of a regular sub-pixel grid sees first."""
        n = _TRUTH_SIDE
        offsets = (np.arange(n) + 0.5) / n
        v, u = np.meshgrid(
            (np.arange(view.rows)[:, None] + offsets).ravel(),
            (np.arange(view.columns)[:, None] + offsets).ravel(),
            indexing="ij",
        )
        origin, ray = view.rays(u.ravel(), v.ravel())
        distance, index, normal = self.world.hit(origin, ray)
        found = index >= 0
        point = origin + np.where(found, distance, 0.0)[:, None] * ray
        facing = np.where(np.sum(normal * ray, axis=1, keepdims=True) > 0, -normal, normal)
        shaded = facing @ self.sun <= 0
        lit = np.flatnonzero(found & ~shaded)
        blocked = (
            self.world.hit(
                point[lit] + 1e-9 * facing[lit], np.broadcast_to(self.sun, (len(lit), 3))
            )[1]
            >= 0
        )
        shaded[lit[blocked]] = True
        shape = (view.rows, n, view.columns, n)

        def cells(values: NDArray[np.generic]) -> NDArray[np.generic]:
            return values.reshape(shape).transpose(0, 2, 1, 3).reshape(view.rows, view.columns, -1)

        hits = cells(np.where(found, index, -1))
        seen = hits >= 0
        count = seen.sum(axis=-1)
        materials = self.request.material_count
        dominant = {}
        for name, table, size in (
            ("instance_id", self.instance_of, None),
            ("class_index", self.class_of, None),
            ("material_index", self.material_of, materials),
        ):
            values = np.where(seen, table[hits], -1)
            dominant[name] = _majority(values)
        material = np.where(seen, self.material_of[hits], -1)
        abundance = np.stack(
            [(material == m).sum(axis=-1) / (n * n) for m in range(materials)], axis=-1
        )
        albedo = self.world.albedo[np.where(seen, hits, 0)]
        with np.errstate(invalid="ignore"):
            reflectance = np.sum(albedo * seen[..., None], axis=2) / count[..., None]
            height = np.where(seen, cells(point[:, 2]), 0.0).sum(axis=-1) / count
            shadow = (cells(shaded) & seen).sum(axis=-1) / count
        return {
            **dominant,
            "abundance": abundance.astype(np.float32),
            "shadow_fraction": shadow.astype(np.float32),
            "height_m": height.astype(np.float32),
            "surface_reflectance": reflectance.astype(np.float32),
        }


def _majority(values: NDArray[np.int64]) -> NDArray[np.int32]:
    """The most frequent value along the last axis; the smallest on a tie."""
    ordered = np.sort(values, axis=-1)
    run = np.ones(ordered.shape, dtype=np.int32)
    for i in range(1, ordered.shape[-1]):
        run[..., i] = np.where(ordered[..., i] == ordered[..., i - 1], run[..., i - 1] + 1, 1)
    best = np.argmax(run, axis=-1)
    return np.take_along_axis(ordered, best[..., None], axis=-1)[..., 0].astype(np.int32)
