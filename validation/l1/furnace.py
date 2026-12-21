"""Furnace tests: energy conservation over many reflections, and what a path limit removes.

Notation: ``rho`` reflectance, ``N`` the largest number of surface reflections in a path.

* **Closed enclosure.** A closed surface of uniform ``rho`` that emits radiance ``L_e``
  everywhere has ``L = L_e (1 + rho + ... + rho^N) = L_e (1 - rho^(N+1)) / (1 - rho)`` at
  every point, whatever its shape, because every ray leaving a wall meets a wall in the same
  state. ORSS transfer has no surface emission, so this form is for a renderer with an area
  emitter; the next two use the sky as the source.
* **Open white furnace.** If every surface has ``rho = 1`` and the sky is isotropic with
  radiance 1, then ``L = 1`` solves the transfer equation at every point of any scene:
  ``K_sky,0 = 1`` in every pixel. With at most ``N`` reflections it falls short by the
  probability that a path has not yet escaped, so ``K_sky,0`` rises towards 1 from below.
* **Sphere with a port** (an integrating sphere). From any point inside a sphere, the
  form factor to any part of it is that part's share of the sphere's area. With port share
  ``f`` and an isotropic sky, wall radiance is uniform:
  ``K_sky,0 = rho f sum_{k<N} (rho (1 - f))^k -> rho f / (1 - rho (1 - f))``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from validation.l1.geometry import FloatArray, View
from validation.l1.oracles import Oracle


def geometric_sum(ratio: float, terms: int | None) -> float:
    """``1 + ratio + ... + ratio^(terms - 1)``; ``None`` means infinitely many terms."""
    if terms is None:
        if not 0 <= ratio < 1:
            raise ValueError("the infinite sum needs 0 <= ratio < 1")
        return 1 / (1 - ratio)
    return float(sum(ratio**k for k in range(terms)))


def closed_enclosure_radiance(emitted: float, rho: float, vertices: int | None) -> float:
    """Radiance inside a closed enclosure after at most ``vertices`` reflections.

    The path that ends on the emitting wall it first meets has no reflection, so there are
    ``vertices + 1`` terms. ``rho = 1`` needs a finite ``vertices``: the sum then grows without
    limit (``L_e (N + 1)``), which is why a white *closed* furnace has no steady state.
    """
    return emitted * geometric_sum(rho, None if vertices is None else vertices + 1)


@dataclass(frozen=True)
class PortedSphere:
    """A sphere with its top cap removed, seen from above through the port.

    Attributes:
        centre_m: centre.
        radius_m: radius ``R``.
        port_half_angle_deg: half-angle of the missing cap seen from the centre.
    """

    centre_m: tuple[float, float, float]
    radius_m: float
    port_half_angle_deg: float

    @property
    def port_share(self) -> float:
        """Port area over sphere area, ``(1 - cos(half angle)) / 2``."""
        return (1 - math.cos(math.radians(self.port_half_angle_deg))) / 2

    def k_sky(self, rho: float, vertices: int | None) -> float:
        """Isotropic-sky transfer of the inside wall."""
        f = self.port_share
        return rho * f * geometric_sum(rho * (1 - f), vertices)

    def k_dir_indirect(self, rho: float, sun: FloatArray, vertices: int | None) -> float:
        """Sun transfer of a wall point outside the direct patch.

        The beam through the port carries ``pi a^2 cos(zenith)`` per unit normal irradiance,
        all of which lands on the wall. Its first reflection lights the whole sphere evenly:
        ``K = rho/pi * rho a^2 cos(zenith) / (4 R^2) * sum_{k < N-1} (rho (1 - f))^k``.
        """
        if vertices is not None and vertices < 2:
            return 0.0
        a = self.radius_m * math.sin(math.radians(self.port_half_angle_deg))
        first = rho * a**2 * float(sun[2]) / (4 * self.radius_m**2)
        terms = None if vertices is None else vertices - 1
        return rho / math.pi * first * geometric_sum(rho * (1 - self.port_share), terms)

    def solve(
        self,
        view: View,
        sun: FloatArray,
        rho: FloatArray,
        wavelength_nm: FloatArray,
        vertices: int | None,
        relative_bound: float,
        samples: int = 8,
    ) -> Oracle:
        """Expected image. Only pixels wholly inside the port, and wholly inside or wholly
        outside the directly lit patch, are claimed (tested at ``samples`` squared points
        with the pixel's edges included)."""
        centre, up = np.asarray(self.centre_m), np.array([0.0, 0.0, 1.0])
        rim = centre + self.radius_m * math.cos(math.radians(self.port_half_angle_deg)) * up
        port_radius = self.radius_m * math.sin(math.radians(self.port_half_angle_deg))
        t = np.linspace(0, 1, samples)
        v = np.arange(view.rows)[:, None, None, None] + t[:, None]
        u = np.arange(view.columns)[None, :, None, None] + t
        u, v = np.broadcast_arrays(u, v)
        origin, ray = view.rays(u, v)

        def through_port(point: FloatArray, towards: FloatArray) -> np.ndarray:
            distance = (rim[2] - point[..., 2]) / towards[..., 2]
            crossing = point + distance[..., None] * towards
            offset = np.linalg.norm((crossing - rim)[..., :2], axis=-1)
            return np.asarray(offset < port_radius)

        inside = through_port(origin, ray)
        relative = origin - centre
        b = np.sum(relative * ray, axis=-1)
        c = np.sum(relative**2, axis=-1) - self.radius_m**2
        far = -b + np.sqrt(np.maximum(b**2 - c, 0))
        wall = origin + far[..., None] * ray
        lit = through_port(wall, np.broadcast_to(sun, wall.shape))
        cosine = np.maximum(0.0, (centre - wall) @ sun / self.radius_m)
        every = inside.all(axis=(2, 3))
        patch, clear = lit.all(axis=(2, 3)), ~lit.any(axis=(2, 3))
        # Mean cosine over the pixel: linear in position, so the trapezoid rule is ample.
        w = np.ones(samples)
        w[[0, -1]] = 0.5
        weight = np.outer(w, w) / np.sum(w) ** 2
        direct = np.sum(cosine * weight, axis=(2, 3)) * patch / math.pi
        shape = (view.rows, view.columns, len(rho))
        k_dir = np.stack(
            [direct * r + self.k_dir_indirect(float(r), sun, vertices) for r in rho], axis=-1
        )
        k_sky = np.broadcast_to([self.k_sky(float(r), vertices) for r in rho], shape).copy()
        mask = every & (patch | clear)
        return Oracle(
            wavelength_nm=wavelength_nm,
            k_dir_per_sr=k_dir * mask[..., None],
            k_sky=(k_sky * mask[..., None])[None],
            k_dir_bound_per_sr=relative_bound * float((k_dir * mask[..., None]).max()),
            k_sky_bound=relative_bound * float(k_sky.max()),
            mask=mask,
        )

    def write_mesh(self, path: Path, around: int = 192, down: int = 96) -> None:
        """Write the sphere as an OBJ file centred on the origin, triangles facing inwards.

        Vertices lie on the sphere. The scene document places it at ``centre_m``.
        """
        polar = np.radians(np.linspace(self.port_half_angle_deg, 180, down + 1))[:-1]
        turn = 2 * np.pi * np.arange(around) / around
        ring = np.stack(
            [
                np.outer(np.sin(polar), np.cos(turn)),
                np.outer(np.sin(polar), np.sin(turn)),
                np.outer(np.cos(polar), np.ones(around)),
            ],
            axis=-1,
        ).reshape(-1, 3)
        vertices = self.radius_m * np.vstack([ring, [[0.0, 0.0, -1.0]]])
        lines = [f"v {x:.17g} {y:.17g} {z:.17g}" for x, y, z in vertices]
        for i in range(down - 1):
            for j in range(around):
                a, b = i * around + j, i * around + (j + 1) % around
                lines.append(f"f {a + 1} {b + 1} {a + around + 1}")
                lines.append(f"f {b + 1} {b + around + 1} {a + around + 1}")
        last = (down - 1) * around
        for j in range(around):
            lines.append(f"f {last + j + 1} {last + (j + 1) % around + 1} {len(vertices)}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
