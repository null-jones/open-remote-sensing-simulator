"""The two intersectors find the same surfaces, and renders agree."""

import numpy as np
import pytest
from tests.render.render_helpers import (
    curve,
    parts_scene,
    plane,
    renders,
    settings,
    small_camera,
    z_of_means,
)
from validation.l1.radiometry import lobe_sky

from orss.atmosphere.model import IsotropicSky
from orss.errors import RenderError
from orss.render.geometry import (
    AlphaMask,
    Geometry,
    Instance,
    TriangleMesh,
    box_mesh,
    cylinder_mesh,
    plane_mesh,
    sphere_mesh,
    transform_matrix,
)
from orss.render.intersect import MaskedIntersector, available_backends, make_intersector
from orss.render.materials import Lambertian, Texture
from orss.render.renderer import Renderer

pytest.importorskip("embreex", reason="the 'render' extra is not installed")


def _geometry(copies: int = 30) -> Geometry:
    rng = np.random.default_rng(9)
    meshes = [box_mesh(), sphere_mesh(2), cylinder_mesh(16), plane_mesh()]
    instances = []
    for k in range(copies):
        at = (*rng.uniform(-4, 4, 2), rng.uniform(0.2, 2))
        matrix = transform_matrix(at, rng.uniform(0, 360, 3), rng.uniform(0.3, 1.5, 3))
        # the plane is used once, so that both instanced and flattened meshes occur
        mesh = 3 if k == 0 else k % 3
        instances.append(Instance(mesh, matrix, (k,)))
    return Geometry(meshes, instances)


def _rays(n: int = 20_000):
    rng = np.random.default_rng(10)
    origin = rng.uniform(-5, 5, (n, 3)).astype(np.float32)
    direction = rng.normal(size=(n, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    return origin, direction.astype(np.float32)


def test_unknown_backend_and_empty_scene():
    with pytest.raises(RenderError, match="backend"):
        make_intersector(_geometry(2), "optix")
    empty = make_intersector(Geometry([], []))
    origin, direction = _rays(3)
    assert not len(empty.intersect(origin, direction).index)
    assert not empty.occluded(origin, direction).any()


def test_embree_against_brute_force():
    geometry = _geometry(8)
    origin, direction = _rays(2000)
    found = make_intersector(geometry, "embree").intersect(origin, direction)
    triangles, owner = [], []
    for k, inst in enumerate(geometry.instances):
        mesh = geometry.meshes[inst.mesh]
        triangles.append(
            (mesh.vertices @ geometry.linear[k].T + geometry.translation[k])[mesh.faces]
        )
        owner += [k] * len(mesh.faces)
    p = np.concatenate(triangles)
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    best = np.full(len(origin), np.inf)
    hit = np.full(len(origin), -1)
    for i, (o, d) in enumerate(zip(origin.astype(float), direction.astype(float), strict=True)):
        h = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, h)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = o - p[:, 0]
            u = np.einsum("ij,ij->i", s, h) / det
            q = np.cross(s, e1)
            v = q @ d / det
            t = np.einsum("ij,ij->i", e2, q) / det
        ok = (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)
        if ok.any():
            j = np.flatnonzero(ok)[t[ok].argmin()]
            best[i], hit[i] = t[j], owner[j]
    mine = np.full(len(origin), -1)
    mine[found.index] = found.instance
    assert np.mean(mine != hit) < 2e-3  # edges and silhouettes, in single precision
    same = (mine == hit) & (hit >= 0)
    distance = np.full(len(origin), np.inf)
    distance[found.index] = found.t
    np.testing.assert_allclose(distance[same], best[same], rtol=1e-4, atol=1e-4)
    occluded = make_intersector(geometry, "embree").occluded(origin, direction)
    assert np.mean(occluded != (hit >= 0)) < 2e-3


@pytest.mark.external
def test_both_backends_find_the_same_surface_points():
    if "mitsuba" not in available_backends():
        pytest.skip("Mitsuba cannot be initialised here")
    geometry = _geometry()
    origin, direction = _rays()
    a = make_intersector(geometry, "embree").intersect(origin, direction)
    b = make_intersector(geometry, "mitsuba").intersect(origin, direction)
    ia, ib = (np.full(len(origin), -1) for _ in range(2))
    ia[a.index], ib[b.index] = a.instance, b.instance
    assert np.mean(ia != ib) < 1e-3
    same = (ia == ib) & (ia >= 0)
    points = []
    for found in (a, b):
        keep = same[found.index]
        surface = geometry.surface(
            found.instance[keep], found.face[keep], found.u[keep], found.v[keep]
        )
        points.append(surface.point)
    assert np.median(np.abs(points[0] - points[1])) < 1e-5
    assert np.mean(np.abs(points[0] - points[1]).max(axis=1) > 1e-3) < 1e-3


@pytest.mark.external
def test_renders_agree_between_backends():
    if "mitsuba" not in available_backends():
        pytest.skip("Mitsuba cannot be initialised here")
    grey = Lambertian(curve("a", 0.2, 0.5, 0.8))
    red = Lambertian(curve("b", 0.7, 0.3, 0.1))
    placed = [
        (*plane(2.0, 0.8, (30, 0, 0)), [1]),
        (box_mesh(), transform_matrix((1.0, 1.0, 0.5), (0, 0, 30)), [0]),
        (box_mesh(), transform_matrix((-1.0, -1.0, 0.5), (0, 0, 70)), [1]),
        (sphere_mesh(2), transform_matrix((-1.0, 1.0, 0.6), scale=(0.6, 0.6, 0.6)), [1]),
    ]

    def make(backend):
        def build(seed):
            scene = parts_scene(placed, [grey, red], grey)
            return Renderer(
                scene, small_camera(12, 12, 0.35, view_zenith_deg=25.0), 40.0, 120.0,
                [IsotropicSky(), lobe_sky_basis()], settings(backend=backend, seed=seed,
                                                             samples_per_pixel=32),
            )  # fmt: skip

        return build

    a = renders(make("embree"), 24, 101)
    b = renders(make("mitsuba"), 24, 102)
    for x, y in zip(a, b, strict=True):
        z = z_of_means(x, y)
        assert np.abs(z).max() < 6.5  # thousands of comparisons at 24 renders (Student t)
        assert np.sqrt(np.mean(z**2)) < 1.4
        axes = (-3, -2)
        assert np.abs(z_of_means(x.mean(axes), y.mean(axes))).max() < 5


def lobe_sky_basis():
    from validation.l1.path_histories import _Basis

    return _Basis(lobe_sky(40, 200), "lobe")


def _masked_geometry() -> Geometry:
    """Cards with holes among solid meshes, some stacked, so that a ray meets several layers."""
    rng = np.random.default_rng(11)
    holes = AlphaMask(Texture(rng.integers(0, 2, (8, 8)).astype(np.float64)), 0.5)
    flat = plane_mesh()
    card = TriangleMesh(
        flat.vertices, flat.faces, uvs=flat.uvs, masks=(holes,), face_mask=np.zeros(2, int)
    )
    instances = []
    for k in range(60):
        at = (*rng.uniform(-3, 3, 2), rng.uniform(-2, 2))
        matrix = transform_matrix(at, rng.uniform(0, 360, 3), rng.uniform(0.5, 2.5, 3))
        instances.append(Instance(0 if k % 3 else 1, matrix, (k,)))
    return Geometry([card, box_mesh()], instances)


class _Counted:
    """An intersector that counts the rays given to each of its two queries."""

    def __init__(self, inner) -> None:
        self.inner, self.name, self.thread_safe = inner, inner.name, inner.thread_safe
        self.closest = self.any_hit = 0

    def intersect(self, origin, direction):
        self.closest += len(origin)
        return self.inner.intersect(origin, direction)

    def occluded(self, origin, direction):
        self.any_hit += len(origin)
        return self.inner.occluded(origin, direction)


def test_masked_occlusion_walks_only_the_blocked_rays():
    masked = make_intersector(_masked_geometry(), "embree")
    assert isinstance(masked, MaskedIntersector)
    counted = _Counted(masked.inner)
    masked.inner = counted
    origin, direction = _rays()

    # the oracle: the walk of closest hits over every ray, which is what occluded() was
    expected = np.zeros(len(origin), bool)
    expected[masked.intersect(origin, direction).index] = True
    of_every_ray, counted.closest = counted.closest, 0

    found = masked.occluded(origin, direction)
    assert np.array_equal(found, expected)
    assert counted.any_hit == len(origin)
    # most rays meet nothing; those are not walked (a margin, not a rounding)
    assert counted.closest < 0.8 * of_every_ray
    # both answers occur, and some ray went through every hole it met
    met = counted.inner.occluded(origin, direction)
    assert expected.any()
    assert (met & ~expected).any()
    assert (~met).any()


def test_masked_occlusion_of_rays_that_meet_nothing():
    masked = make_intersector(_masked_geometry(), "embree")
    origin = np.tile(np.array((0, 0, 50), np.float32), (3, 1))
    up = np.tile(np.array((0, 0, 1), np.float32), (3, 1))
    assert masked.occluded(origin, up).tolist() == [False] * 3
    assert masked.occluded(origin[:0], up[:0]).tolist() == []
