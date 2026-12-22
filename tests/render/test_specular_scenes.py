"""Fresnel surfaces in whole scenes, against a small tracer written in this file (WP-1.15b).

A metal floor under a smaller metal plate, seen at 60 degrees: two roughnesses, a coloured
metal, light that goes back and forth, and the underside of a plate. The tracer here shares
nothing with the renderer but the camera's geometry: its own GGX, exact Fresnel, its own
directional albedo for the energy lobe, and plain Monte Carlo with a mixture of cosine and
half-vector sampling.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from tests.render.render_helpers import (
    WL,
    parts_scene,
    plane,
    renders,
    settings,
    small_camera,
)
from tests.render.test_specular import GRID, METALS

from orss.render.camera import direction_vector
from orss.render.fresnel import node_reflectance
from orss.render.geometry import TriangleMesh, plane_mesh, transform_matrix
from orss.render.materials import MaterialTable, Specular
from orss.render.renderer import Renderer

#: indices at :data:`WL`: a strongly coloured metal, a plain one and an opaque dielectric
INDICES = {
    "coloured": (np.array([1.5, 0.45, 0.17]), np.array([1.9, 2.4, 5.6])),
    "steel": tuple(np.interp(WL, GRID, v) for v in METALS["steel-like"]),
    "dielectric": (np.full(3, 1.5), np.zeros(3)),
}


def exact_fresnel(cos: np.ndarray, n: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Unpolarised reflectance of a smooth interface, from the complex angle of refraction."""
    m = n + 1j * k
    c = np.asarray(cos, np.float64)[..., None]
    t = np.sqrt(1 - (1 - c**2) / m**2)
    s = np.abs((c - m * t) / (c + m * t)) ** 2
    p = np.abs((t - m * c) / (t + m * c)) ** 2
    return (s + p) / 2


def _g1(cos: np.ndarray, alpha: float) -> np.ndarray:
    c2 = np.maximum(cos, 1e-12) ** 2
    return 2 / (1 + np.sqrt(1 + alpha**2 * (1 - c2) / c2))


def _lobe_albedo(mu: float, alpha: float) -> float:
    """``int D G F=1 / (4 cos_o) dOmega_i`` over microfacet slopes ``p = tan(theta_h)``."""
    x, w = np.polynomial.legendre.leggauss(600)
    s, w = (x + 1) / 2, w / 2
    q = (1 - s) ** 4  # the share of slopes above the current one, clustered in the tail
    r = np.sqrt((1 - q) / np.maximum(q, 1e-300))
    weight = 4 * (1 - s) ** 3 * w
    phi = (np.arange(180) + 0.5) * math.pi / 180
    px = alpha * r[:, None] * np.cos(phi)
    ch = 1 / np.sqrt(1 + (alpha * r[:, None]) ** 2)
    oh = (px * math.sqrt(1 - mu**2) + mu) * ch
    ci = 2 * oh * ch - mu
    good = (oh > 0) & (ci > 0)
    value = np.where(good, oh / (ch * mu) * _g1(np.array(mu), alpha) * _g1(ci, alpha), 0.0)
    return float(value.mean(1) @ weight)


class Metal:
    """The renderer's BSDF, written again: ``f cos_i`` about a unit normal."""

    def __init__(self, name: str, alpha: float) -> None:
        self.n, self.k = INDICES[name]
        self.alpha = alpha
        self._t = np.linspace(0.02, 1.0, 50)
        self._lost = np.array([1 - _lobe_albedo(t * t, alpha) for t in self._t])
        x, w = np.polynomial.legendre.leggauss(64)
        mu, w = (x + 1) / 2, w / 2
        self.average_lost = float(2 * np.sum(w * mu * self.lost(mu)))
        mean = 2 * (w * mu) @ exact_fresnel(mu, self.n, self.k)
        lost = self.average_lost
        self.multiple = mean**2 * (1 - lost) / (1 - mean * lost)

    def lost(self, mu: np.ndarray) -> np.ndarray:
        return np.interp(np.sqrt(mu), self._t, self._lost)

    def value(self, normal: np.ndarray, wo: np.ndarray, wi: np.ndarray) -> np.ndarray:
        """``(n, 3)``; 0 for light from below."""
        half = wo + wi
        half /= np.linalg.norm(half, axis=1, keepdims=True)
        dot = lambda a, b: np.einsum("ij,ij->i", a, b)  # noqa: E731
        co, ci, ch, cd = dot(normal, wo), dot(normal, wi), dot(normal, half), dot(wo, half)
        a2 = self.alpha**2
        d = a2 / (math.pi * (ch**2 * (a2 - 1) + 1) ** 2)
        up = ci > 0
        ci = np.where(up, ci, 1.0)
        lobe = d * _g1(co, self.alpha) * _g1(ci, self.alpha) / (4 * co)
        out = lobe[:, None] * exact_fresnel(np.clip(cd, 0, 1), self.n, self.k)
        if self.average_lost > 1e-4:
            both = self.lost(co) * self.lost(ci) / self.average_lost / math.pi * ci
            out += both[:, None] * self.multiple
        return np.where(up[:, None], out, 0.0)


def _oracle(
    floor: Metal, top: Metal, view_deg: float, sun_deg: float, count: int, seed
) -> tuple[np.ndarray, np.ndarray]:
    """``(K_dir, K_sky)`` of the floor under a 2 m plate at 1 m, over the camera's footprint."""
    rng = np.random.default_rng(seed)
    height, half_size, depth = 1.0, 1.0, 14
    x = (rng.random(count) - 0.5) * 0.4
    y = (rng.random(count) - 0.5) * 0.4 / math.cos(math.radians(view_deg))
    point = np.stack([x, y + 0.01 * math.tan(math.radians(view_deg)), np.full(count, 0.01)], 1)
    wo = np.tile(direction_vector(view_deg, 0.0), (count, 1))
    sun = direction_vector(sun_deg, 180.0)
    through = np.ones((count, 3))
    direct, sky = np.zeros((count, 3)), np.zeros((count, 3))
    alive = np.arange(count)
    on_floor = np.ones(count, bool)
    for _ in range(depth):
        m = len(alive)
        normal = np.where(on_floor[:, None], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0])

        def value(wi, normal=normal, wo=wo, on_floor=on_floor):
            out = np.zeros((len(wi), 3))
            for surface, at in ((floor, on_floor), (top, ~on_floor)):
                if at.any():
                    out[at] = surface.value(normal[at], wo[at], wi[at])
            return out

        # the sun reaches only floor points that the plate does not cover
        above = point[:, :2] + sun[:2] / sun[2] * (height - point[:, 2:3])
        lit = on_floor & (np.abs(above) > half_size).any(1)
        direct[alive[lit]] += through[lit] * value(np.tile(sun, (m, 1)))[lit]
        # half cosine, half about the mirror direction
        alpha = np.where(on_floor, floor.alpha, top.alpha)
        u = rng.random((m, 2))
        phi = 2 * math.pi * u[:, 1]
        cosine_pick = rng.random(m) < 0.5
        cos = np.where(
            cosine_pick,
            np.sqrt(1 - u[:, 0]),
            np.sqrt((1 - u[:, 0]) / (1 + (alpha**2 - 1) * u[:, 0])),
        )
        sin = np.sqrt(1 - cos**2)
        v = np.stack([sin * np.cos(phi), sin * np.sin(phi), cos * normal[:, 2]], 1)
        mirrored = 2 * np.sum(v * wo, 1, keepdims=True) * v - wo
        wi = np.where(cosine_pick[:, None], v, mirrored)
        ci = np.sum(wi * normal, 1)
        half = wo + wi
        half /= np.linalg.norm(half, axis=1, keepdims=True)
        ch = np.abs(np.sum(half * normal, 1))
        oh = np.abs(np.sum(half * wo, 1))
        d = alpha**2 / (math.pi * ((alpha**2 - 1) * ch**2 + 1) ** 2)
        pdf = 0.5 * np.maximum(ci, 0) / math.pi + 0.5 * d * ch / (4 * np.maximum(oh, 1e-9))
        good = ci > 0
        weight = np.zeros((m, 3))
        weight[good] = value(wi)[good] / pdf[good, None]
        through = through * weight
        up = wi[:, 2] > 0
        step = np.where(
            up,
            (height - point[:, 2]) / np.where(up, wi[:, 2], 1),
            (0.01 - point[:, 2]) / np.where(up, -1, wi[:, 2]),
        )
        next_point = point + step[:, None] * wi
        under = up & on_floor & (np.abs(next_point[:, :2]) <= half_size).all(1)
        down = ~up & ~on_floor & (np.abs(next_point[:, :2]) <= 2.0).all(1)
        out = good & up & ~under
        sky[alive[out]] += through[out]
        go = good & (under | down)
        alive, point, through = alive[go], next_point[go], through[go]
        point[:, 2] = np.where(under[go], height, 0.01)
        wo, on_floor = -wi[go], down[go]
        if not len(alive):
            break
    return direct.mean(0), sky.mean(0)


def specular_of(name: str, alpha: float) -> Specular:
    n, k = INDICES[name]
    return Specular(f"{name}-{alpha}", WL, node_reflectance(n, k), alpha)


@pytest.mark.parametrize(
    ("floor", "top"),
    [(("steel", 0.3), ("coloured", 0.6)), (("coloured", 0.6), ("steel", 0.35))],
    ids=["coloured-above", "coloured-below"],
)
def test_two_metals_facing_each_other_agree_with_the_tracer_above(floor, top):
    """1 % is the node bound of Fresnel over a metal's reflectance."""
    scene = parts_scene(
        [(*plane(4.0, 0.01), [0]), (*plane(2.0, 1.0), [1])],
        [specular_of(*floor), specular_of(*top)],
    )
    surfaces = Metal(*floor), Metal(*top)
    found = [
        _oracle(*surfaces, 60.0, 55.0, 60_000, seed)
        for seed in np.random.SeedSequence(3001).spawn(8)
    ]
    k_dir, k_sky = renders(
        lambda seed: Renderer(
            scene,
            small_camera(4, 4, gsd=0.1, projection="orthographic", view_zenith_deg=60.0),
            55.0,
            180.0,
            settings=settings(samples_per_pixel=1024, max_depth=14, seed=seed),
        ),
        8,
        3002,
    )
    for ours, theirs in (
        (k_dir.mean((1, 2)), np.array([f[0] for f in found])),
        (k_sky[:, 0].mean((1, 2)), np.array([f[1] for f in found])),
    ):
        error = np.hypot(ours.std(0, ddof=1), theirs.std(0, ddof=1)) / math.sqrt(8)
        want = theirs.mean(0)
        assert np.all(np.abs(ours.mean(0) - want) <= 0.01 * want + 5 * error), (ours.mean(0), want)
        assert np.all(error <= 0.02 * want)


@pytest.mark.parametrize("name", ["coloured", "steel", "dielectric"])
def test_the_energy_lobes_spectrum(name):
    """``Fbar^2 (1 - n) / (1 - Fbar n)`` with exact Fresnel and an ``n`` of this file. 2 %:
    the node bound over ``Fbar^2`` and the renderer's margin of 0.001 on ``n``."""
    material = specular_of(name, 0.6)
    table = MaterialTable([material])
    found = table.spectra(WL)[table.multiple_symbol[0]]
    assert found == pytest.approx(Metal(name, 0.6).multiple, rel=0.02, abs=0.002)


def test_records_use_the_shading_normal():
    """A flat plate whose vertex normals lean 8 degrees towards the sun."""
    lean = math.radians(8.0)
    normal = np.array([0.0, -math.sin(lean), math.cos(lean)])
    # in world size: a scaled instance would turn the normals back up
    mesh = plane_mesh()
    leaning = TriangleMesh(
        mesh.vertices * (200.0, 200.0, 1.0),
        mesh.faces,
        normals=np.tile(normal, (len(mesh.faces), 3, 1)),
    )
    matrix = transform_matrix((0.0, 0.0, 0.01))
    scene = parts_scene([(leaning, matrix, [0])], [specular_of("steel", 0.2)])
    renderer = Renderer(
        scene,
        small_camera(4, 4, projection="orthographic", view_zenith_deg=20.0),
        30.0,
        180.0,
        settings=settings(samples_per_pixel=64),
    )
    k_dir = next(iter(renderer.tiles())).transfer(WL).k_dir.mean((0, 1))
    wo, sun = direction_vector(20.0, 0.0), direction_vector(30.0, 180.0)
    want = Metal("steel", 0.2).value(normal[None], wo[None], sun[None])[0]
    assert k_dir == pytest.approx(want, rel=0.02)
