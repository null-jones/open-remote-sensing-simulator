"""WP-8.3 review: a water scene of a document, pixel by pixel against a closed form.

The oracle below shares no geometry and no radiometry with the renderer: it has its own Snell
and Fresnel laws, its own zone lookup (rectangles and a triangle) and its own search for where a
ray meets the bed or a wall (stretch by stretch between the edges, WP-8.9a). It takes from
the renderer only the camera's rays (the pixel grid) and the optical constants ``a`` and ``n``
of pure water.

Water that only absorbs, lit by the sun alone (no sky), over a matt bottom of reflectance ``rho``
at depth ``d``; radiance per unit irradiance normal to the sun:

    L = A(d) rho / (1 - s(d) rho),
    A(d) = (1 - F(view)) / n^2 * exp(-a d (1/mu_v + 1/mu_0)) * cos(sun) (1 - F(sun)) / pi

with ``mu`` the cosines in water (index 1.34), ``F`` Fresnel's law at ``n(lambda)`` and ``s``
the share of the bottom's light that the surface and the water send back down to it. A wall of
reflectance ``rho_w`` over a floor ``rho`` at depth ``D`` gets (ADR-0009, section 1.4)

    L = [m_x A(d) + (1 - w) q rho g A(D) / ...] rho_w / (1 - s rho)

``m_x`` its side towards the sun, ``q = s(D)/s(0)`` with ``s`` and the denominator of the second
part at ``D``, ``g`` the share of the floor in front that is sunlit and ``w`` the sky's share.
"""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import yaml

from orss.render.camera import Camera
from orss.render.renderer import Renderer, RenderSettings
from orss.render.scene import compile_scene
from orss.render.water_column import pure_water
from orss.render.water_truth import water_depths
from orss.services.specs.documents import check_text

INDEX = 1.34
WAVELENGTH_NM = np.array([450.0, 520.0, 560.0, 600.0, 650.0, 705.0, 760.0])
SUN_ZENITH_DEG, SUN_AZIMUTH_DEG = 30.0, 200.0
PIXELS, GSD_M, TILE = 64, 0.11, 24
#: off centre, and at no round number, so that no ray of the truth's grid lies on an edge
TARGET_M = (0.4137, -0.2071, 0.0)
SIDE = 12  # points a side of a pixel that the oracle averages
NUDGE_M = 1e-9
RHO = {"g": 0.2, "sand": 0.45, "dark": 0.08, "floor": 0.7}
OUTLINE = (-3.0, -3.0, 3.0, 3.0)  # x0, y0, x1, y1
HOLE = (1.0, -2.0, 2.0, -1.0)
TRIANGLE = [[1.0, 1.0], [2.5, 1.3], [1.8, 2.6]]
PATCH_X = 1.8  # the layered bottom of the triangle is sand west of this and dark east of it


def ring(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def document(level_m: float = 0.0, outline: bool = True) -> dict[str, Any]:
    zones = [
        {"depth_m": 0.6, "areas": [{"outer_m": ring(-3, -3, -1, 3)}]},
        {"depth_m": 2.0, "material": "dark", "areas": [{"outer_m": ring(-1, -3, 0.5, 0)}]},
        {"depth_m": 1.2, "material": "patched", "areas": [{"outer_m": TRIANGLE}]},
    ]
    water: dict[str, Any] = {"bottom": {"depth": 5.0, "material": "floor", "zones": zones}}
    if outline:
        water["outline"] = {"areas": [{"outer_m": ring(*OUTLINE), "holes_m": [ring(*HOLE)]}]}
    if level_m:
        water["level_m"] = level_m
    patch = {"type": "inside_areas", "areas": [{"outer_m": ring(0, 0, PATCH_X, 3)}]}
    materials: dict[str, Any] = {name: {"reflectance": value} for name, value in RHO.items()}
    materials["patched"] = {
        "type": "layered",
        "base": {"material": "dark"},
        "layers": [{"type": "noise", "material": "sand", "coverage": 1.0, "masks": [patch]}],
    }
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {
            "type": "angles",
            "solar_zenith_deg": SUN_ZENITH_DEG,
            "solar_azimuth_deg": SUN_AZIMUTH_DEG,
        },
        "ground": {"material": "g"},
        "materials": materials,
        "water": water,
    }


# -- the oracle -----------------------------------------------------------------------------


def fresnel(cos_air: np.ndarray, n: np.ndarray) -> np.ndarray:
    cos_water = np.sqrt(1 - (1 - cos_air**2) / n**2)
    across = (cos_air - n * cos_water) / (cos_air + n * cos_water)
    along = (n * cos_air - cos_water) / (n * cos_air + cos_water)
    return 0.5 * (across**2 + along**2)


QUADRATURE = np.polynomial.legendre.leggauss(100)


def returned(depth: float, a: np.ndarray, n: np.ndarray) -> np.ndarray:
    """``s = 2 int R(mu) exp(-2 a d / mu) mu dmu``: total reflection below the critical cosine."""
    x, w = QUADRATURE
    x, w = (x[:, None] + 1) / 2, w[:, None] / 2
    critical = np.sqrt(1 - 1 / n**2)
    low = x * critical
    high = critical + x * (1 - critical)
    cos_air = np.sqrt(np.clip(1 - n**2 * (1 - high**2), 0, 1))
    out = np.sum(w * critical * low * np.exp(-2 * a * depth / low), 0)
    out += np.sum(
        w * (1 - critical) * high * fresnel(cos_air, n) * np.exp(-2 * a * depth / high), 0
    )
    return 2 * out


def radiance(view_deg: float, depth: float, rho: float) -> np.ndarray:
    a, n, _ = pure_water().evaluate(WAVELENGTH_NM)
    cos = np.cos(np.radians([view_deg, SUN_ZENITH_DEG]))
    mu = np.sqrt(1 - (1 - cos**2) / INDEX**2)
    out = (1 - fresnel(cos[0], n)) / n**2 * np.exp(-a * depth * (1 / mu).sum())
    out *= cos[1] * (1 - fresnel(cos[1], n)) * rho / np.pi
    return out / (1 - returned(depth, a, n) * rho)


def from_above() -> float:
    """``w`` of an upright face under level water, by the midpoint rule."""
    critical = np.arcsin(1 / INDEX)
    t = (np.arange(20_000) + 0.5) * critical / 20_000
    light = 1 - fresnel(np.sqrt(1 - (INDEX * np.sin(t)) ** 2), np.float64(INDEX))
    return float(np.sum(light * np.sin(t) ** 2) / (np.pi * np.sum(light * np.sin(t) * np.cos(t))))


def in_box(p: np.ndarray, box: tuple[float, ...]) -> np.ndarray:
    return (p[:, 0] >= box[0]) & (p[:, 0] < box[2]) & (p[:, 1] >= box[1]) & (p[:, 1] < box[3])


def in_triangle(p: np.ndarray) -> np.ndarray:
    a, b, c = np.array(TRIANGLE)
    sides = [
        (q[0] - s[0]) * (p[:, 1] - s[1]) - (q[1] - s[1]) * (p[:, 0] - s[0])
        for s, q in ((a, b), (b, c), (c, a))
    ]
    return np.all(np.array(sides) > 0, axis=0)


def in_water(p: np.ndarray) -> np.ndarray:
    return in_box(p, OUTLINE) & ~in_box(p, HOLE)


def floor_at(p: np.ndarray, outline: bool) -> np.ndarray:
    """The depth of the bed at ``p``, m: 0 beside the water."""
    depth = np.full(len(p), 5.0)
    depth[in_triangle(p)] = 1.2
    depth[in_box(p, (-1, -3, 0.5, 0))] = 2.0
    depth[in_box(p, (-3, -3, -1, 3))] = 0.6
    if outline:
        depth[~in_water(p)] = 0.0
    return depth


def rho_at(part: np.ndarray, place: np.ndarray) -> np.ndarray:
    """The reflectance of the material of the part of the bed at ``part``, taken at ``place``
    (layers are those of the place itself, as on the ground)."""
    rho = np.full(len(part), RHO["floor"])
    patched = np.where(in_box(place, (0, 0, PATCH_X, 3)), RHO["sand"], RHO["dark"])
    rho = np.where(in_triangle(part), patched, rho)
    return np.where(in_box(part, (-1, -3, 0.5, 0)), RHO["dark"], rho)


def slope_of(zenith_deg: float, azimuth_deg: float) -> np.ndarray:
    """Horizontal travel in water, per metre of depth, towards ``azimuth_deg``."""
    sin = np.sin(np.radians(zenith_deg)) / INDEX
    azimuth = np.radians(azimuth_deg)
    return sin / np.sqrt(1 - sin**2) * np.array([np.sin(azimuth), np.cos(azimuth)])


def edges() -> np.ndarray:
    """``(e, 2, 2)``: every straight edge at which the depth of the bed may change."""
    rings = [ring(*OUTLINE), ring(*HOLE), TRIANGLE, ring(-3, -3, -1, 3), ring(-1, -3, 0.5, 0)]
    return np.array([(r[i], r[(i + 1) % len(r)]) for r in rings for i in range(len(r))], float)


def stretches(point: np.ndarray, step: np.ndarray, length: np.ndarray) -> np.ndarray:
    """``(n, k)``, sorted: 0, every ``t`` below ``length`` at which ``point + step t`` crosses
    an edge, and ``length`` (repeated to fill). The bed is one depth between two of them."""
    cuts = [np.zeros(len(point)), length]
    for a, b in edges():
        along = b - a
        denom = step[0] * along[1] - step[1] * along[0]
        if denom == 0:
            continue
        to = a - point
        t = (to[:, 0] * along[1] - to[:, 1] * along[0]) / denom
        u = (to[:, 0] * step[1] - to[:, 1] * step[0]) / denom
        cuts.append(np.where((u >= 0) & (u <= 1) & (t > 0) & (t < length), t, length))
    return np.sort(np.stack(cuts, axis=1), axis=1)


def first_solid(point: np.ndarray, step: np.ndarray, outline: bool) -> np.ndarray:
    """The depth at which ``point + step t`` is first as deep as the bed."""
    cuts = stretches(point, step, np.full(len(point), 6.0))
    found = np.full(len(point), np.nan)
    for low, high in zip(cuts.T[:-1], cuts.T[1:], strict=True):
        floor = floor_at(point + step * ((low + high) / 2)[:, None], outline)
        here = np.isnan(found) & (high - low > 1e-9) & (floor <= high)
        found[here] = np.maximum(low, floor)[here]
    return found


def clear_to_the_surface(
    start: np.ndarray, step: np.ndarray, depth: np.ndarray, outline: bool
) -> np.ndarray:
    """Whether a ray rising from ``depth`` at ``start``, ``step`` along the ground for each
    metre risen, stays above the bed up to the surface."""
    cuts = stretches(start, step, depth)
    clear = np.ones(len(start), bool)
    for low, high in zip(cuts.T[:-1], cuts.T[1:], strict=True):
        floor = floor_at(start + step * ((low + high) / 2)[:, None], outline)
        clear &= (high - low <= 1e-9) | (depth - low <= floor + 1e-6)
    return clear


def model(
    point: np.ndarray, view_deg: float, view_from_deg: float, outline: bool
) -> tuple[np.ndarray, ...]:
    """``(radiance, depth, depth straight below, wet)`` of rays meeting the water's plane at
    ``point`` (n, 2)."""
    wet = in_water(point) if outline else np.ones(len(point), bool)
    under = -slope_of(view_deg, view_from_deg)  # away from the viewer
    towards_sun = slope_of(SUN_ZENITH_DEG, SUN_AZIMUTH_DEG)
    depth = np.zeros(len(point))
    depth[wet] = first_solid(point[wet], under, outline)
    below = floor_at(point, outline)
    end = point + under * depth[:, None]
    past = point + under * (depth + 1e-7)[:, None]
    before = point + under * (depth - 1e-7)[:, None]
    wall = wet & (floor_at(past, outline) < depth - 1e-5)
    # a wall belongs to the part behind it, the shallower; beside the water, to the one before
    behind = floor_at(past, outline) > 0
    part = np.where(wall[:, None], np.where(behind[:, None], past, before), end)
    rho = rho_at(part, end)

    # the sun: up the refracted ray it must stay in the water, then cross the surface in it
    facing = np.where(wall, 0.0, 1.0)
    normal = np.zeros((len(point), 2))
    at = np.flatnonzero(wall)
    first, along = edges()[:, 0], edges()[:, 1] - edges()[:, 0]
    to = end[at][:, None] - first[None]
    t = np.clip(np.sum(to * along, 2) / np.sum(along**2, 1), 0, 1)
    nearest = np.argmin(np.linalg.norm(to - t[..., None] * along, axis=2), axis=1)
    across = np.stack([-along[:, 1], along[:, 0]], axis=1) / np.linalg.norm(along, axis=1)[:, None]
    n = across[nearest]
    normal[at] = np.where((n @ under > 0)[:, None], -n, n)
    sun = np.array([np.sin(np.radians(SUN_AZIMUTH_DEG)), np.cos(np.radians(SUN_AZIMUTH_DEG))])
    sin = np.sin(np.radians(SUN_ZENITH_DEG)) / INDEX
    tangent = sin / np.sqrt(1 - sin**2)
    facing[wall] = np.maximum(normal[wall] @ sun, 0.0) * tangent
    lit = facing > 0
    start = end + 1e-6 * normal
    lit &= clear_to_the_surface(start, towards_sun, depth, outline)

    # the floor in front of each wall, at one place
    floor = floor_at(end[at] + 1e-6 * normal[at], outline)
    top = floor_at(end[at] - 1e-6 * normal[at], outline)
    height = np.maximum(floor - depth[at], 0.0)
    shadow = (floor - top) * np.maximum(-(normal[at] @ towards_sun), 0.0)
    reach = np.hypot(height, shadow)
    share = np.divide(height, reach, out=np.zeros(len(at)), where=reach > 0)
    away = np.maximum(reach, 1e-6)
    for _ in range(8):
        away = np.where(floor_at(end[at] + away[:, None] * normal[at], outline) < depth[at],
                        away / 2, away)  # fmt: skip
    place = end[at] + away[:, None] * normal[at]
    place_m = floor_at(place, outline)
    share *= clear_to_the_surface(place, towards_sun, place_m, outline)
    beside = rho_at(place, place)

    dry = np.cos(np.radians(SUN_ZENITH_DEG)) * RHO["g"] / np.pi
    out = np.full((len(point), len(WAVELENGTH_NM)), dry)
    bed = wet & ~wall
    for d in np.unique(depth[bed]):
        for value in np.unique(rho[bed]):
            chosen = bed & (depth == d) & (rho == value)
            out[chosen] = radiance(view_deg, d, value) * lit[chosen, None]
    # walls are at any depth: A and s in a table, 5 mm a step (1e-5 of the value)
    a, n_water, _ = pure_water().evaluate(WAVELENGTH_NM)
    levels = np.linspace(0.0, 5.0, 1001)
    light = np.array([radiance(view_deg, d, 1.0) for d in levels])
    back = np.array([returned(d, a, n_water) for d in levels])
    light *= 1 - back

    def read(table: np.ndarray, d: np.ndarray) -> np.ndarray:
        return np.stack([np.interp(d, levels, column) for column in table.T], axis=1)

    rho_b = beside[:, None]
    direct = read(light, depth[at]) / (1 - read(back, depth[at]) * rho_b)
    direct *= (facing[at] * lit[at])[:, None]
    q = read(back, place_m) / back[0]
    floor_light = read(light, place_m) / (1 - read(back, place_m) * rho_b)
    bounced = (1 - from_above()) * q * rho_b * share[:, None] * floor_light
    out[at] = (direct + bounced) * rho[at, None]
    return out, depth, below, wet


# -- the comparison -------------------------------------------------------------------------


def render(
    doc: dict[str, Any], view_deg: float, view_from_deg: float
) -> tuple[Renderer, np.ndarray, np.ndarray]:
    """The renderer, its radiance and its two depth layers, tile by tile."""
    checked = check_text(yaml.safe_dump(doc), kind="scene")
    assert checked.spec is not None, checked.issues
    camera = Camera(
        PIXELS,
        PIXELS,
        GSD_M,
        view_zenith_deg=view_deg,
        view_azimuth_deg=view_from_deg,
        target_m=TARGET_M,
        projection="orthographic",
    )
    scene = compile_scene(checked.spec)
    assert scene.water is not None
    # the oracle is water that only absorbs; what scattering adds is tested with the solver
    scene = replace(scene, water=replace(scene.water, optics=pure_water(None)))
    found = Renderer(
        scene,
        camera,
        SUN_ZENITH_DEG,
        SUN_AZIMUTH_DEG,
        settings=RenderSettings(samples_per_pixel=32, tile_size=TILE, workers=1),
    )
    light = np.zeros((PIXELS, PIXELS, len(WAVELENGTH_NM)))
    depths = np.full((2, PIXELS, PIXELS), np.nan)
    tiles = 0
    for tile in found.tiles():
        block = tile.transfer(WAVELENGTH_NM)
        rows, cols = block.shape
        at = np.s_[
            block.row_offset : block.row_offset + rows, block.col_offset : block.col_offset + cols
        ]
        light[at] = block.k_dir
        window = (block.row_offset, block.col_offset, rows, cols)
        depths[(slice(None), *at)] = water_depths(found, window)
        tiles += 1
    assert tiles > 4
    return found, light, depths


def surface_points(
    camera: Camera, level_m: float, side: int, *, corners: bool = False
) -> np.ndarray:
    """Where the rays of ``side`` x ``side`` points a pixel meet the plane at ``level_m``,
    ``(rows, side, cols, side, 2)``; with ``corners`` the points reach the pixel's edges, else
    they are the middles of its parts."""
    offsets = np.linspace(0, 1, side) if corners else (np.arange(side) + 0.5) / side
    along = (np.arange(PIXELS)[:, None] + offsets).ravel()
    u, v = np.meshgrid(along, along)
    origin, direction = camera.rays(u.ravel(), v.ravel())
    t = (level_m - origin[:, 2]) / direction[:, 2]
    point = origin + t[:, None] * direction
    return point[:, :2].reshape(PIXELS, side, PIXELS, side, 2)


CASES = [
    pytest.param(0.0, True, 0.0, 0.0, id="outline-nadir"),
    pytest.param(0.0, True, 40.0, 90.0, id="outline-from-east"),
    pytest.param(-1.5, False, 40.0, 215.0, id="below-zero-from-south-west"),
    pytest.param(2.0, False, 35.0, 90.0, id="above-zero-from-east"),
]


@pytest.mark.parametrize(("level_m", "outline", "view_deg", "view_from_deg"), CASES)
def test_review_h2_radiance_and_depths_of_a_document_agree_with_a_closed_form(
    level_m: float, outline: bool, view_deg: float, view_from_deg: float
) -> None:
    found, light, depths = render(document(level_m, outline), view_deg, view_from_deg)

    # radiance: the oracle's mean over each pixel
    def seen(corners: bool) -> np.ndarray:
        point = surface_points(found.camera, level_m, SIDE, corners=corners).reshape(-1, 2)
        out = model(point, view_deg, view_from_deg, outline)[0]
        return out.reshape(PIXELS, SIDE, PIXELS, SIDE, -1)

    want = seen(False)
    mean = want.mean((1, 3))
    # pure pixels see one thing, to their very edges: no edge, step or shadow crosses them
    edges = seen(True)
    pure = np.ptp(edges, axis=(1, 3)).max(-1) < 1e-9
    pure &= np.abs(edges.mean((1, 3)) - mean).max(-1) < 1e-9
    assert pure.mean() > 0.6
    # no noise in a pure pixel (no sky, one bottom); the column is interpolated between depth
    # and direction nodes, to 0.2 % at most (docs/science/physics/water.md), and what is left of
    # the light at many optical depths is less exact in proportion, but 1e-5 is nothing
    assert np.all(np.abs(light - mean)[pure] <= 5e-3 * mean[pure] + 1e-5)
    # edge pixels: 32 jittered samples place an edge to a few per cent of the contrast, which
    # is at most 0.4 in reflectance
    edge = np.pi * (light - mean)[~pure]
    assert np.abs(edge).max() < 0.08
    assert np.sqrt(np.mean(edge**2)) < 0.01

    # depths: the oracle on the same 4 x 4 rays that the truth uses
    point = surface_points(found.camera, level_m, 4).reshape(-1, 2)
    _, depth, below, wet = model(point, view_deg, view_from_deg, outline)
    count = wet.reshape(PIXELS, 4, PIXELS, 4).sum((1, 3))
    for got, expected in zip(depths, (depth, below), strict=True):
        total = np.where(wet, expected, 0.0).reshape(PIXELS, 4, PIXELS, 4).sum((1, 3))
        assert np.array_equal(np.isnan(got), count == 0)
        # float32 layers
        assert got[count > 0] == pytest.approx((total / np.maximum(count, 1))[count > 0], abs=1e-5)


def test_wp89a_the_step_and_its_wall_are_where_snells_law_puts_them_in_the_image() -> None:
    """Seen from the east at 40 degrees, the step at x = -1 m (0.6 m deep west of it, 5 m east)
    shows its wall: a ray from x east of the step is ``(x + 1) / k`` deep, between 0.6 and 5 m,
    ``k`` the tangent of the refracted angle; straight below, the step stays at x = -1."""
    found, _, (depth, below) = render(document(), 40.0, 90.0)
    rays = surface_points(found.camera, 0.0, 4)[:, :, :, :, 0]  # the truth's own
    north = surface_points(found.camera, 0.0, 1)[:, 0, 0, 0, 1]
    row = int(np.argmin(np.abs(north - 0.5)))  # north of the dark zone
    x = rays[row].transpose(1, 0, 2).reshape(PIXELS, -1)
    window = np.flatnonzero((x.min(axis=1) > -2.0) & (x.max(axis=1) < -0.4))
    assert len(window) > 8
    k = slope_of(40.0, 90.0)[0]
    want = np.where(x < -1.0, 0.6, np.clip((x + 1.0) / k, 0.6, 5.0)).mean(axis=1)
    assert depth[row, window] == pytest.approx(want[window], abs=1e-3)
    assert below[row, window] == pytest.approx(
        np.where(x < -1.0, 0.6, 5.0).mean(axis=1)[window], abs=1e-3
    )


@pytest.mark.parametrize("view_deg", [0.0, 40.0])
def test_review_h2_an_object_over_the_water_hides_it_in_the_depth_layers(view_deg: float) -> None:
    doc = document()
    doc["objects"] = {
        "raft": {
            "geometry": {"type": "box", "size_m": [1.2, 1.0, 0.1]},
            "transform": {"translation_m": [-0.3, 1.0, 1.5]},
            "material": "g",
            "semantic_class": "raft",
            "instance_id": 1,
        }
    }
    found, _, (depth, _) = render(doc, view_deg, 90.0)
    hidden = np.ones((PIXELS, PIXELS), bool)
    seen = np.zeros((PIXELS, PIXELS), bool)
    for z in (1.45, 1.55):  # inside the raft's outline at both faces: hidden for sure
        p = surface_points(found.camera, z, 4)
        inside = (np.abs(p[..., 0] + 0.3) < 0.59) & (np.abs(p[..., 1] - 1.0) < 0.49)
        hidden &= inside.all((1, 3))
        seen |= ((np.abs(p[..., 0] + 0.3) < 0.61) & (np.abs(p[..., 1] - 1.0) < 0.51)).any((1, 3))
    water = in_water(surface_points(found.camera, 0.0, 1).reshape(-1, 2)).reshape(PIXELS, PIXELS)
    assert hidden.sum() > 40
    assert np.all(np.isnan(depth[hidden]))
    inner = water & ~seen & np.isfinite(depth)
    assert inner.sum() > 1000
    # and only the raft hides: nine tenths of the other water pixels have a depth
    assert np.isfinite(depth[water & ~seen]).mean() > 0.9
