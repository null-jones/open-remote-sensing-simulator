"""Furnace formulas against the tracer, limits, and the mesh that stands for the sphere."""

import math

import numpy as np
import pytest
from validation.l1 import cases
from validation.l1.furnace import closed_enclosure_radiance, geometric_sum
from validation.l1.geometry import object_faces
from validation.l1.oracles import sun_direction
from validation.l1.radiometry import form_factor
from validation.l1.reference import TracerRenderer
from validation.l1.tracer import World, closed_furnace

GRID = np.array([450.0, 550.0, 850.0])


def test_geometric_sum_and_its_limit():
    assert geometric_sum(0.5, 3) == 1.75
    assert geometric_sum(0.5, None) == 2.0
    assert geometric_sum(1.0, 7) == 7.0
    with pytest.raises(ValueError, match="ratio"):
        geometric_sum(1.0, None)


@pytest.mark.parametrize("vertices", [0, 1, 4, 30])
def test_closed_enclosure_from_random_rays(vertices):
    """No variance at all: in a closed box every path collects the same series."""
    scene = cases.make_scene(
        (0, 0),
        "wall",
        {"wall": cases.spectrum(0.2, 0.7, 1.0)},
        {"room": ({"type": "box", "size_m": [2.0, 3.0, 4.0]}, {}, "wall")},
    )
    world = World.from_scene(scene, GRID)
    world.ground = False
    rng = np.random.default_rng(2)
    rays = rng.normal(size=(200, 3))
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    got = closed_furnace(world, np.zeros((200, 3)), rays, rng, vertices=vertices)
    expected = [closed_enclosure_radiance(1.0, rho, vertices) for rho in (0.2, 0.7, 1.0)]
    assert got == pytest.approx(np.tile(expected, (200, 1)), rel=1e-12)


def test_closed_enclosure_limit():
    assert closed_enclosure_radiance(2.0, 0.6, None) == pytest.approx(5.0, rel=1e-12)
    assert closed_enclosure_radiance(2.0, 0.6, 60) == pytest.approx(5.0, rel=1e-12)


def test_white_open_furnace_rises_to_one():
    """Truncated paths fall short by the share not yet escaped, and never exceed 1."""
    case = cases.white_open_furnace()
    seed = np.random.SeedSequence(11)
    images = [
        TracerRenderer(samples=200)(case.with_vertices(n), seed).k_sky[0] for n in (1, 2, 4, 64)
    ]
    means = [image.mean() for image in images]
    assert means[0] < 0.95  # one reflection is visibly not enough
    assert means[0] < means[1] < means[2] <= means[3]
    assert images[3] == pytest.approx(np.ones_like(images[3]), abs=1e-12)
    assert case.oracle().k_sky == pytest.approx(np.ones((1, 12, 12, 3)), abs=0)


@pytest.mark.parametrize("rho", [0.3, 0.9])
def test_ported_sphere_limits(rho):
    sphere = cases.ported_sphere().spheres["sphere"]
    f = sphere.port_share
    assert sphere.k_sky(rho, 1) == pytest.approx(rho * f, rel=1e-12)
    assert sphere.k_sky(rho, 400) == pytest.approx(sphere.k_sky(rho, None), rel=1e-12)
    assert sphere.k_sky(1.0, None) == pytest.approx(1.0, rel=1e-12)  # white furnace again
    sun = np.array([0.0, 0.0, 1.0])
    assert sphere.k_dir_indirect(rho, sun, 1) == 0.0
    # Energy: absorbed plus escaped light equals the light that came in.
    a2 = (sphere.radius_m * math.sin(math.radians(sphere.port_half_angle_deg))) ** 2
    sphere_area = 4 * math.pi * sphere.radius_m**2
    indirect = sphere.k_dir_indirect(rho, sun, None) * math.pi / rho  # irradiance
    out = (rho * math.pi * a2 + rho * indirect * sphere_area * (1 - f)) * f
    absorbed = (1 - rho) * (math.pi * a2 + indirect * sphere_area * (1 - f))
    assert out + absorbed == pytest.approx(math.pi * a2, rel=1e-12)


def _read_obj(path):
    rows = [line.split() for line in path.read_text().splitlines()]
    vertices = np.array([[float(x) for x in r[1:]] for r in rows if r[0] == "v"])
    faces = np.array([[int(x) for x in r[1:]] for r in rows if r[0] == "f"]) - 1
    return vertices[faces]


def test_sphere_mesh_has_only_the_port_open_and_faces_inwards(tmp_path):
    case = cases.ported_sphere()
    case.write_assets(tmp_path)
    triangles = _read_obj(tmp_path / "meshes" / "ported_sphere.obj")
    areas = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]) / 2
    centres = triangles.mean(axis=1)
    assert (np.sum(areas * centres, axis=1) < 0).all()
    # Area vectors of a surface add to minus those of the hole: a disc facing up.
    a = 5 * math.sin(math.radians(40))
    assert areas.sum(axis=0) == pytest.approx([0, 0, math.pi * a**2], abs=0.02)
    share = np.linalg.norm(areas, axis=1).sum() / (4 * math.pi * 25)
    assert share == pytest.approx(1 - case.spheres["sphere"].port_share, rel=5e-4)


def test_flat_facets_stay_within_the_stated_bound(tmp_path):
    """Pixel means of the sun's cosine and of the port's form factor, facets against sphere.

    A facet's normal differs from the sphere's by up to half its width, which changes the
    value inside a pixel at first order and mostly averages out over the facets it covers.
    """
    case = cases.ported_sphere()
    case.write_assets(tmp_path)
    sphere, oracle = case.spheres["sphere"], case.oracle()
    t = _read_obj(tmp_path / "meshes" / "ported_sphere.obj")
    normals = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    row, column = np.nonzero(oracle.mask)
    step = (np.arange(24) + 0.5) / 24
    v = row[:, None, None] + step[:, None] + 0 * step
    u = column[:, None, None] + step + 0 * step[:, None]
    origin, ray = case.view.rays(u, v)
    start = origin - np.array(sphere.centre_m)
    b = np.sum(start * ray, axis=-1)
    wall = start + (-b + np.sqrt(b**2 - np.sum(start**2, axis=-1) + 25))[..., None] * ray
    down = (np.degrees(np.arccos(wall[..., 2] / 5)) - 40) / 140 * 96
    turn = (np.arctan2(wall[..., 1], wall[..., 0]) % (2 * math.pi)) / (2 * math.pi) * 192
    i, j = np.minimum(down.astype(int), 95), turn.astype(int) % 192
    second = (turn % 1) + (down % 1) > 1
    normal = normals[np.where(i < 95, 2 * (i * 192 + j) + second, 2 * 95 * 192 + j)]
    sun = sun_direction(case.scene)
    error = np.mean(normal @ sun + wall @ sun / 5, axis=(1, 2))
    assert np.abs(error).max() < 1e-3 * np.max(-wall @ sun / 5)

    ring = 2 * math.pi * np.arange(192) / 192
    radius, height = 5 * math.sin(math.radians(40)), 5 * math.cos(math.radians(40))
    port = np.stack([radius * np.cos(ring), radius * np.sin(ring), np.full(192, height)], axis=1)
    some = wall[:, ::4, ::4].reshape(-1, 3)
    # The port's flux vector: each component from the polygon formula, pointing at the port.
    flux = np.stack([form_factor(some, axis, port) for axis in np.eye(3)], axis=1)
    flux *= np.where(np.arange(3) < 2, -np.sign(some), 1.0)
    exact = np.sum(flux * -some / 5, axis=1)
    faceted = np.sum(flux * normal[:, ::4, ::4].reshape(-1, 3), axis=1)
    assert exact == pytest.approx(np.full(len(some), sphere.port_share), rel=1e-3)
    difference = (faceted - exact).reshape(len(row), -1).mean(axis=1)
    assert np.abs(difference).max() < 1e-3 * sphere.port_share


def test_the_ported_sphere_scene_places_the_mesh_at_the_centre():
    case = cases.ported_sphere()
    item = case.scene.objects["sphere"]
    assert item.transform.translation_m == case.spheres["sphere"].centre_m
    with pytest.raises(TypeError):
        object_faces(case.scene, "sphere")
