"""A small, slow path tracer used only to check the oracles.

It shares the camera and the scene-to-polygon conversion with the oracles, but none of their
radiometry: no form factors, no clipping, no area formulas. It finds what a ray hits by
testing every surface, and estimates transfer by following light paths backwards.

Every surface is Lambertian on both sides. A path makes at most ``vertices`` reflections. At
each one the sun is tested with a shadow ray, and a cosine-distributed direction is drawn;
if that ray escapes upwards it collects the sky.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from orss.scene.spec import Box, Plane, SceneSpec, Sphere
from validation.l1.furnace import PortedSphere
from validation.l1.geometry import FloatArray, View, object_faces
from validation.l1.oracles import reflectance
from validation.l1.radiometry import ISOTROPIC, SkyShape

_EPS = 1e-7


@dataclass
class World:
    """Surfaces to intersect: parallelograms, triangles, one ported sphere and the ground.

    ``albedo`` has one row per surface: the flat pieces in order, then the sphere if any,
    then the ground if any.
    """

    corner: FloatArray
    edge_a: FloatArray
    edge_b: FloatArray
    triangle: np.ndarray
    albedo: FloatArray
    sphere: PortedSphere | None = None
    ground: bool = True
    normal: FloatArray = field(init=False)

    def __post_init__(self) -> None:
        cross = np.cross(self.edge_a, self.edge_b)
        self.normal = cross / np.linalg.norm(cross, axis=1, keepdims=True)

    @classmethod
    def from_scene(
        cls,
        scene: SceneSpec,
        wavelength_nm: FloatArray,
        spheres: dict[str, PortedSphere] | None = None,
    ) -> World:
        """Boxes and planes of a scene document; a mesh object may be given as a sphere."""
        corner, a, b, albedo = [], [], [], []
        sphere, sphere_albedo = None, []
        for name, item in scene.objects.items():
            rho = reflectance(scene, item.material, wavelength_nm)
            if isinstance(item.geometry, Box | Plane):
                for f in object_faces(scene, name):
                    v = f.vertices_m
                    corner.append(v[0])
                    a.append(v[1] - v[0])
                    b.append(v[3] - v[0])
                    albedo.append(rho)
            elif isinstance(item.geometry, Sphere):  # a sphere whose port has closed
                centre = item.transform.translation_m
                sphere, sphere_albedo = PortedSphere(centre, item.geometry.radius_m, 0.0), [rho]
            else:
                sphere, sphere_albedo = (spheres or {})[name], [rho]
        ground = reflectance(scene, scene.ground.material, wavelength_nm)
        return cls(
            np.reshape(corner, (-1, 3)),
            np.reshape(a, (-1, 3)),
            np.reshape(b, (-1, 3)),
            np.zeros(len(corner), dtype=bool),
            np.array([*albedo, *sphere_albedo, ground]),
            sphere,
        )

    def hit(self, origin: FloatArray, ray: FloatArray) -> tuple[FloatArray, np.ndarray, FloatArray]:
        """Distance (inf if none), surface index and normal of the nearest surface."""
        count = len(origin)
        best = np.full(count, np.inf)
        index = np.full(count, -1)
        normal = np.zeros((count, 3))
        for i in range(len(self.corner)):
            n = self.normal[i]
            speed = ray @ n
            with np.errstate(divide="ignore", invalid="ignore"):
                distance = ((self.corner[i] - origin) @ n) / speed
            ok = (distance > _EPS) & (distance < best)
            if not ok.any():
                continue
            local = origin[ok] + distance[ok, None] * ray[ok] - self.corner[i]
            aa, bb = self.edge_a[i] @ self.edge_a[i], self.edge_b[i] @ self.edge_b[i]
            ab = self.edge_a[i] @ self.edge_b[i]
            pa, pb = local @ self.edge_a[i], local @ self.edge_b[i]
            det = aa * bb - ab * ab
            s, t = (pa * bb - pb * ab) / det, (pb * aa - pa * ab) / det
            inside = (s >= 0) & (t >= 0)
            inside &= (s + t <= 1) if self.triangle[i] else ((s <= 1) & (t <= 1))
            chosen = np.flatnonzero(ok)[inside]
            best[chosen], index[chosen], normal[chosen] = distance[chosen], i, n
        extra = len(self.corner)
        if self.sphere is not None:
            self._hit_sphere(origin, ray, best, index, normal)
            extra += 1
        if self.ground:
            with np.errstate(divide="ignore", invalid="ignore"):
                distance = -origin[:, 2] / ray[:, 2]
            ok = (distance > _EPS) & (distance < best)
            best[ok], index[ok], normal[ok] = distance[ok], extra, (0.0, 0.0, 1.0)
        return best, index, normal

    def _hit_sphere(
        self,
        origin: FloatArray,
        ray: FloatArray,
        best: FloatArray,
        index: np.ndarray,
        normal: FloatArray,
    ) -> None:
        assert self.sphere is not None  # noqa: S101
        centre, radius = np.asarray(self.sphere.centre_m), self.sphere.radius_m
        top = centre[2] + radius * math.cos(math.radians(self.sphere.port_half_angle_deg))
        relative = origin - centre
        b = np.sum(relative * ray, axis=1)
        root = b * b - np.sum(relative**2, axis=1) + radius**2
        for sign in (-1.0, 1.0):
            distance = -b + sign * np.sqrt(np.maximum(root, 0))
            point = origin + distance[:, None] * ray
            ok = (root > 0) & (distance > 1e-6) & (distance < best) & (point[:, 2] < top)
            best[ok], index[ok] = distance[ok], len(self.corner)
            normal[ok] = (point[ok] - centre) / radius


@dataclass(frozen=True)
class Estimate:
    """Means and standard errors, ``(rows, columns, bands)`` (sky: one more leading axis)."""

    k_dir_per_sr: FloatArray
    k_dir_se: FloatArray
    k_sky: FloatArray
    k_sky_se: FloatArray


def trace(
    world: World,
    view: View,
    sun: FloatArray,
    rng: np.random.Generator,
    samples: int,
    *,
    vertices: int,
    shapes: Sequence[SkyShape] = (ISOTROPIC,),
) -> Estimate:
    """Estimate transfer with ``samples`` paths per pixel, uniform in the pixel."""
    rows, columns = np.divmod(np.arange(view.rows * view.columns), view.columns)
    pixel = np.repeat(np.arange(view.rows * view.columns), samples)
    count, bands = len(pixel), world.albedo.shape[1]
    origin, ray = view.rays(columns[pixel] + rng.random(count), rows[pixel] + rng.random(count))
    direct = np.zeros((count, bands))
    sky = np.zeros((len(shapes), count, bands))
    weight = np.ones((count, bands))
    live = np.arange(count)
    for _ in range(vertices):
        distance, index, normal = world.hit(origin, ray)
        found = index >= 0
        live, ray = live[found], ray[found]
        point = origin[found] + distance[found, None] * ray
        normal = normal[found]
        normal = np.where(np.sum(normal * ray, axis=1, keepdims=True) > 0, -normal, normal)
        weight[live] *= world.albedo[index[found]]
        alive = weight[live].max(axis=1) > 0
        live, point, normal = live[alive], point[alive], normal[alive]
        if len(live) == 0:
            break
        origin = point + 1e-9 * normal
        cosine = normal @ sun
        lit = np.flatnonzero(cosine > 0)
        blocked = world.hit(origin[lit], np.broadcast_to(sun, (len(lit), 3)))[1] >= 0
        lit = lit[~blocked]
        direct[live[lit]] += weight[live[lit]] * cosine[lit, None] / math.pi
        ray = _cosine_directions(normal, rng)
        escaped = (world.hit(origin, ray)[1] < 0) & (ray[:, 2] > 0)
        for j, shape in enumerate(shapes):
            sky[j, live[escaped]] += weight[live[escaped]] * shape.along(ray[escaped])[:, None]
        live, origin, ray = live[~escaped], origin[~escaped], ray[~escaped]
    size = (view.rows, view.columns, samples, bands)

    def summary(x: FloatArray) -> tuple[FloatArray, FloatArray]:
        cube = x.reshape(size)
        return cube.mean(axis=2), cube.std(axis=2, ddof=1) / math.sqrt(samples)

    k_dir, k_dir_se = summary(direct)
    parts = [summary(x) for x in sky]
    return Estimate(
        k_dir, k_dir_se, np.stack([p[0] for p in parts]), np.stack([p[1] for p in parts])
    )


def closed_furnace(
    world: World,
    origin: FloatArray,
    ray: FloatArray,
    rng: np.random.Generator,
    *,
    vertices: int,
) -> FloatArray:
    """Radiance along rays in an enclosure whose walls all emit 1, ``(rays, bands)``."""
    weight = np.ones((len(origin), world.albedo.shape[1]))
    total = np.zeros_like(weight)
    for k in range(vertices + 1):
        distance, index, normal = world.hit(origin, ray)
        if np.any(index < 0):
            raise ValueError("the enclosure is not closed")
        total += weight
        if k == vertices:
            break
        weight = weight * world.albedo[index]
        normal = np.where(np.sum(normal * ray, axis=1, keepdims=True) > 0, -normal, normal)
        origin = origin + distance[:, None] * ray + 1e-9 * normal
        ray = _cosine_directions(normal, rng)
    return total


def _cosine_directions(normal: FloatArray, rng: np.random.Generator) -> FloatArray:
    """Directions with density ``cos / pi`` about each normal: a point on the unit sphere
    centred at the tip of the normal, normalised."""
    count = len(normal)
    z = 2 * rng.random(count) - 1
    turn = 2 * math.pi * rng.random(count)
    r = np.sqrt(1 - z * z)
    s = normal + np.stack([r * np.cos(turn), r * np.sin(turn), z], axis=1)
    return np.asarray(s / np.linalg.norm(s, axis=1, keepdims=True), dtype=np.float64)
