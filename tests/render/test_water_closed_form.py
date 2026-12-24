"""WP-8.3 review: a water scene of a document, pixel by pixel against a closed form.

The oracle below shares no geometry and no radiometry with the renderer: it has its own Snell
and Fresnel laws, its own zone lookup (rectangles and a triangle) and its own rule for the bank
(beyond the outline the bottom goes on as at the nearest point of the outline). It takes from
the renderer only the camera's rays (the pixel grid) and the optical constants ``a`` and ``n``
of pure water.

Water that only absorbs, lit by the sun alone (no sky), over a matt bottom of reflectance ``rho``
at depth ``d``; radiance per unit irradiance normal to the sun:

    L = (1 - F(view)) / n^2 * exp(-a d (1/mu_v + 1/mu_0)) * cos(sun) (1 - F(sun)) rho / pi
        / (1 - s rho)

with ``mu`` the cosines in water (index 1.34), ``F`` Fresnel's law at ``n(lambda)`` and ``s``
the share of the bottom's light that the surface and the water send back down to it.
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


def returned(depth: float, a: np.ndarray, n: np.ndarray) -> np.ndarray:
    """``s = 2 int R(mu) exp(-2 a d / mu) mu dmu``: total reflection below the critical cosine."""
    x, w = np.polynomial.legendre.leggauss(100)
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


def at_the_bank(p: np.ndarray) -> np.ndarray:
    """``p``, or the nearest point of the outline (just inside it) for those beyond."""
    out = p.copy()
    low, high = np.array(OUTLINE[:2]), np.array(OUTLINE[2:])
    beyond = ~in_box(p, OUTLINE)
    out[beyond] = np.clip(p[beyond], low + NUDGE_M, high - NUDGE_M)
    island = np.flatnonzero(in_box(p, HOLE))
    x, y = p[island, 0], p[island, 1]
    sides = np.stack([x - HOLE[0], HOLE[2] - x, y - HOLE[1], HOLE[3] - y])
    nearest = np.argmin(sides, axis=0)
    for side, (axis, value) in enumerate(
        ((0, HOLE[0] - NUDGE_M), (0, HOLE[2] + NUDGE_M), (1, HOLE[1]), (1, HOLE[3] + NUDGE_M))
    ):
        out[island[nearest == side], axis] = value - (NUDGE_M if side == 2 else 0)
    return out


def slope_of(zenith_deg: float, azimuth_deg: float) -> np.ndarray:
    """Horizontal travel in water, per metre of depth, towards ``azimuth_deg``."""
    sin = np.sin(np.radians(zenith_deg)) / INDEX
    azimuth = np.radians(azimuth_deg)
    return sin / np.sqrt(1 - sin**2) * np.array([np.sin(azimuth), np.cos(azimuth)])


def model(
    point: np.ndarray, view_deg: float, view_from_deg: float, outline: bool
) -> tuple[np.ndarray, ...]:
    """``(radiance, depth, depth straight below, wet)`` of rays meeting the water's plane at
    ``point`` (n, 2)."""
    wet = in_water(point) if outline else np.ones(len(point), bool)
    under = -slope_of(view_deg, view_from_deg)  # away from the viewer
    towards_sun = slope_of(SUN_ZENITH_DEG, SUN_AZIMUTH_DEG)

    def bottom(slope: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        depth, rho = np.full(len(point), 5.0), np.full(len(point), RHO["floor"])
        free = np.ones(len(point), bool)
        for zone_depth in (0.6, 1.2, 2.0):
            p = point + slope * zone_depth
            q = at_the_bank(p) if outline else p
            if zone_depth == 0.6:
                hit = free & in_box(q, (-3, -3, -1, 3))
                value = np.full(len(point), RHO["floor"])
            elif zone_depth == 2.0:
                hit = free & in_box(q, (-1, -3, 0.5, 0))
                value = np.full(len(point), RHO["dark"])
            else:
                hit = free & in_triangle(q)
                # layers are those of the place itself, as on the ground
                patched = in_box(p, (0, 0, PATCH_X, 3))
                value = np.where(patched, RHO["sand"], RHO["dark"])
            depth[hit], rho[hit], free = zone_depth, value[hit], free & ~hit
        return depth, rho

    depth, rho = bottom(under)
    below, _ = bottom(np.zeros(2))
    leaves = point + (under + towards_sun) * depth[:, None]
    lit = in_water(leaves) if outline else np.ones(len(point), bool)
    dry = np.cos(np.radians(SUN_ZENITH_DEG)) * RHO["g"] / np.pi
    out = np.full((len(point), len(WAVELENGTH_NM)), dry)
    for d in np.unique(depth):
        for value in np.unique(rho):
            chosen = wet & (depth == d) & (rho == value)
            if chosen.any():
                out[chosen] = radiance(view_deg, d, value) * lit[chosen, None]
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

    # depths: the oracle on the same 4 x 4 rays that the truth uses, so they agree exactly
    point = surface_points(found.camera, level_m, 4).reshape(-1, 2)
    _, depth, below, wet = model(point, view_deg, view_from_deg, outline)
    count = wet.reshape(PIXELS, 4, PIXELS, 4).sum((1, 3))
    for got, expected in zip(depths, (depth, below), strict=True):
        total = np.where(wet, expected, 0.0).reshape(PIXELS, 4, PIXELS, 4).sum((1, 3))
        assert np.array_equal(np.isnan(got), count == 0)
        # float32 layers
        assert got[count > 0] == pytest.approx((total / np.maximum(count, 1))[count > 0], abs=1e-5)


def test_review_h2_the_depth_step_is_where_snells_law_puts_it_in_the_image() -> None:
    """Seen from the east at 40 degrees, the step at x = -1 m (0.6 m deep west of it) shows
    where the surface is 0.6 tan(refracted angle) = 0.33 m further east. The refraction moves
    it 1.4 pixels from where a straight ray would put it, and the displacement 3 pixels from
    the step's own place; both are far more than the 0.3 pixel allowed."""
    found, _, (depth, below) = render(document(), 40.0, 90.0)
    point = surface_points(found.camera, 0.0, 1)[:, 0, :, 0]
    row = int(np.argmin(np.abs(point[:, 0, 1] - 0.5)))  # north of the dark zone
    x = point[row, :, 0]  # at the pixel centres, rising to the east
    step = np.diff(x).mean()
    assert step == pytest.approx(GSD_M / np.cos(np.radians(40.0)), rel=1e-9, abs=0)
    window = np.flatnonzero((x > -2.0) & (x < 0.0))

    def column_of(edge_x: float) -> float:
        return float(window[0] + (edge_x - (x[window[0]] - step / 2)) / step)

    refracted = -1.0 + 0.6 * slope_of(40.0, 90.0)[0]
    straight = -1.0 + 0.6 * np.tan(np.radians(40.0))
    assert abs(column_of(refracted) - column_of(straight)) > 1.2
    for layer, edge in ((depth, refracted), (below, -1.0)):
        shallow = (5.0 - layer[row, window]) / (5.0 - 0.6)
        assert np.all((shallow > -1e-5) & (shallow < 1 + 1e-5))
        measured = window[0] + shallow.sum()
        # the four rays of a pixel place an edge to an eighth of a pixel
        assert measured == pytest.approx(column_of(edge), abs=0.3)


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
