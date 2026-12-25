"""WP-8.9a: the shape of the water's bed, its walls and slopes (ADR-0009, sections 1.4 and 4).

Oracles: Snell's and Fresnel's laws and Beer-Lambert written here, and a backward Monte Carlo of
a tilted bed (:mod:`tests.render.bed_mc`) that shares no code with ``orss``.
"""

from __future__ import annotations

import hashlib
import math
import platform
import sys
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from tests.render.bed_mc import radiance
from tests.render.render_helpers import WL, parts_scene, renders
from tests.render.test_water import (
    ABSORPTION,
    N,
    cos_water,
    grey,
    image,
    look,
    optics,
    pool,
    rectangle,
    turbid,
)
from tests.render.test_water_column import _fresnel, _underside_return
from tests.render.water_mc import fournier_forand

from orss.errors import RenderError
from orss.render.geometry import box_mesh, transform_matrix
from orss.render.renderer import Renderer
from orss.render.water import BottomZone, Slope, Water, water_shape_sha256, with_water
from orss.render.water_bed import bed_of
from orss.render.water_column import (
    DEPTH_NODES_M,
    REFRACTION_INDEX,
    WaterOptics,
    depth_weights,
)
from orss.render.water_document import compile_water, document_optics
from orss.render.water_phase import FournierForandPhase
from orss.render.water_trace import _PATH, WaterTrace, water_records_per_pixel, water_tile_bytes
from orss.render.water_truth import SUBRAYS, water_depths
from orss.scene.spec.water import WaterBody
from orss.scene.surface.areas import InsideAreas
from validation import reference_wall

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

BIG = rectangle(-40, -40, 40, 40)


def tan_water(view_deg: float) -> float:
    """Horizontal travel of the refracted ray for each metre of depth, by Snell's law."""
    return math.tan(math.asin(math.sin(math.radians(view_deg)) / REFRACTION_INDEX))


def surface_x(renderer: Renderer) -> np.ndarray:
    """East coordinates, ``(rows, cols, SUBRAYS**2)``, where the truth's rays meet the water:
    the camera's own rays, met with the plane z = 0."""
    rows, cols = renderer.image_shape
    along = (np.arange(SUBRAYS) + 0.5) / SUBRAYS
    u = (np.arange(cols)[:, None] + along).ravel()
    v = (np.arange(rows)[:, None] + along).ravel()
    uu, vv = np.meshgrid(u, v)
    starts, directions = renderer.camera.rays(uu.ravel(), vv.ravel(), np.zeros(3))
    t = -starts[:, 2] / directions[:, 2]
    x = (starts[:, 0] + t * directions[:, 0]).reshape(rows, SUBRAYS, cols, SUBRAYS)
    return x.transpose(0, 2, 1, 3).reshape(rows, cols, -1)


# -- criterion 1: depth at a step ----------------------------------------------------------------


def step_depth(x: np.ndarray, towards: int, view: float, shallow: float, deep: float) -> np.ndarray:
    """By hand, over a bed ``shallow`` deep west of x = 0 and ``deep`` east of it: the depth of
    the ray that enters at ``x`` and goes ``towards`` east (+1) or west (-1)."""
    k = tan_water(view)
    west = x < 0
    if k == 0:
        return np.where(west, shallow, deep)
    at_step = np.abs(x) / k  # the depth at which the ray is over x = 0
    if towards > 0:  # out of the shallow part, into the deep one
        return np.where(west & (at_step >= shallow), shallow, deep)
    # from the deep part: the bed there, the wall, or on over the shallow part
    return np.where(west, shallow, np.clip(at_step, shallow, deep))


@pytest.mark.parametrize("view", [0.0, 30.0, 60.0])
@pytest.mark.parametrize("azimuth", [90.0, 270.0])
def test_wp89a_the_depth_along_a_row_at_a_step_is_snells(view: float, azimuth: float) -> None:
    """WP-8.9a: a step from 1 m (west) to 3 m at x = 0, seen from both sides. Each pixel of a row
    reads the mean, over the truth's rays, of the depth worked out by hand, within 1 mm; no
    pixel is deeper than what it can see."""
    scene = pool([(1.0, 0, rectangle(-40, -40, 0, 40)), (3.0, 0, None)], [grey(0.3)], outline=BIG)
    renderer = look(scene, view, azimuth=azimuth, rows=1, cols=80, gsd=0.1)
    depth, below = water_depths(renderer, (0, 0, 1, 80))
    x = surface_x(renderer)
    assert x.min() < -3 < 3 < x.max()  # the row spans the step and more than the ray travels
    towards = -1 if azimuth == 90.0 else 1  # the camera in the east looks west
    want = step_depth(x, towards, view, 1.0, 3.0).mean(axis=2)
    np.testing.assert_allclose(depth, want, atol=1e-3)
    np.testing.assert_allclose(below, np.where(x < 0, 1.0, 3.0).mean(axis=2), atol=1e-3)
    assert depth.max() <= 3.0 + 1e-5
    if towards < 0:  # looking west, west of the step only the shallow bed is in sight
        assert np.all(depth[(x < 0).all(axis=2)] <= 1.0 + 1e-5)


def test_wp89a_no_thin_line_of_the_deepest_bed_at_a_step_between_shallow_parts() -> None:
    """WP-8.9a, the fault reported: 1 m, then 3 m, then 10 m deep from the west, seen from the
    east at 40 degrees. West of x = -2 nothing deeper than the 3 m beside it can be seen."""
    zones = [
        (1.0, 0, rectangle(-40, -40, -2, 40)),
        (3.0, 0, rectangle(-2, -40, 2, 40)),
        (10.0, 0, None),
    ]
    renderer = look(pool(zones, [grey(0.3)], outline=BIG), 40.0, rows=1, cols=200, gsd=0.05)
    depth, _ = water_depths(renderer, (0, 0, 1, 200))
    x = surface_x(renderer)
    assert np.all(depth[(x < -2).all(axis=2)] <= 1.0 + 1e-5)
    assert np.all(depth[(x < 2).all(axis=2)] <= 3.0 + 1e-5)


def test_wp89a_a_wall_stands_at_the_outline() -> None:
    """WP-8.9a: seen from the east at 30 degrees, the west edge of a 2 m pool shows its wall:
    the depth grows from 0 at the edge by 1 / tan(theta_w) for each metre."""
    scene = pool([(2.0, 0, None)], [grey(0.3)], outline=rectangle(-5, -5, 5, 5))
    renderer = look(scene, 30.0, rows=1, cols=60, gsd=0.03, target=(-4.5, 0.0))
    depth, _ = water_depths(renderer, (0, 0, 1, 60))
    x = surface_x(renderer)
    want = np.where(x > -5, np.minimum((x + 5) / tan_water(30.0), 2.0), np.nan)
    with np.errstate(invalid="ignore"):
        wet = np.isfinite(want).any(axis=2)
        mean = np.nanmean(np.where(wet[..., None], want, 0.0), axis=2)
    np.testing.assert_allclose(depth[wet], mean[wet], atol=1e-3)


# -- criterion 2: level pools and old documents --------------------------------------------------


def test_wp89a_a_level_pool_away_from_its_edges_is_endless_water_to_the_byte() -> None:
    """WP-8.9a: walls far off change nothing, sun or sky, with and without scattering."""
    for water in (optics(), turbid()):
        walled = pool([(2.0, 0, None)], [grey(0.3)], outline=BIG, optics=water)
        endless = pool([(2.0, 0, None)], [grey(0.3)], optics=water)
        for view in (0.0, 45.0):
            for one, other in zip(
                image(look(walled, view)), image(look(endless, view)), strict=True
            ):
                np.testing.assert_array_equal(one, other)


def test_wp89a_a_level_pool_gives_the_bytes_of_before_walls() -> None:
    """WP-8.9a: the digest of level pools away from their edges, taken with the code before the
    walls (commit a31b0c5e). The exact digest holds on macOS arm64; elsewhere the sums."""
    cases = [
        pool([(2.0, 0, None)], [grey(0.3)], outline=rectangle(-20, -20, 20, 20)),
        pool([(2.0, 0, None)], [grey(0.3)], outline=rectangle(-20, -20, 20, 20), optics=turbid()),
        pool([(2.0, 0, None)], [grey(0.3)]),
    ]
    digest = hashlib.sha256()
    sums = np.zeros(2)
    for scene in cases:
        for view in (0.0, 30.0, 60.0):
            for tile in look(scene, view, azimuth=60.0).tiles():
                block = tile.transfer(WL)
                for array in (
                    block.k_dir,
                    block.k_sky,
                    tile.truth.shadow_fraction,
                    tile.truth.height_m,
                ):
                    digest.update(np.ascontiguousarray(array).tobytes())
                sums += block.k_dir.sum(), block.k_sky.sum()
    assert sums == pytest.approx(SUMS_BEFORE, rel=2e-3, abs=0)
    if sys.platform == "darwin" and platform.machine() == "arm64":
        assert digest.hexdigest() == BEFORE


BEFORE = "681438a5dcd06f2caaeb002c49c880be0fa88b32f4459577db84b173f2408c9c"
SUMS_BEFORE = (5.748255894519389, 34.383777529001236)


# -- criterion 3: tilted bottom ------------------------------------------------------------------


def tilted(slope_deg: float, toward_deg: float, water: WaterOptics, rho: float = 0.4) -> object:
    outline = rectangle(-12, -12, 12, 12)  # no wall within reach of the pixel's light
    scene = pool([(5.0, 0, None)], [grey(rho)], outline=outline, optics=water)
    assert scene.water is not None
    slope = Slope((0.0, 0.0), slope_deg, toward_deg)
    return with_water(scene, Water(scene.water.bottom, water, outline, slope=slope))


def scattering(a: float, b: float) -> WaterOptics:
    return optics((a, a, a)).with_scatterer(b, FournierForandPhase())


CLEAR, COASTAL = (0.07, 0.3), (0.15, 2.0)


@pytest.mark.parametrize(
    ("water", "sun", "slope"),
    [
        (CLEAR, 30.0, -20.0),
        (CLEAR, 30.0, 20.0),
        (CLEAR, 60.0, -20.0),
        (CLEAR, 60.0, 20.0),
        pytest.param(CLEAR, 30.0, -10.0, marks=pytest.mark.slow),
        pytest.param(CLEAR, 60.0, 10.0, marks=pytest.mark.slow),
        pytest.param(COASTAL, 30.0, -20.0, marks=pytest.mark.slow),
        pytest.param(COASTAL, 30.0, 20.0, marks=pytest.mark.slow),
        pytest.param(COASTAL, 60.0, -20.0, marks=pytest.mark.slow),
        pytest.param(COASTAL, 60.0, 20.0, marks=pytest.mark.slow),
    ],
)
def test_wp89a_a_tilted_bottom_agrees_with_monte_carlo(
    water: tuple[float, float], sun: float, slope: float
) -> None:
    """WP-8.9a: the sun's light seen straight down over a bed tilted towards (+) or away from
    (-) the sun, 5 m deep below the pixel, reflectance 0.4, against 16 batches of the Monte Carlo
    (standard error below 1 %): |z| < 5 beside the 3 % of the ADR's column, section 1.4."""
    a, b = water
    toward = 180.0 if slope > 0 else 0.0  # the sun is in the south
    renderer = look(
        tilted(abs(slope), toward, scattering(a, b)),  # type: ignore[arg-type]
        rows=1,
        cols=1,
        gsd=0.01,
        sun=(sun, 180.0),
    )
    k_dir, _ = image(renderer)
    seed = np.random.SeedSequence((89, int(sun), int(slope) + 90, int(100 * a)))
    walks = 30_000 if water == CLEAR else 90_000  # more scattering, more noise
    mean, error = radiance(
        a, b, fournier_forand(), sun, N, 5.0, math.tan(math.radians(slope)), 0.4, walks, 16, seed
    )
    assert error < 0.01 * mean
    assert abs(k_dir[0, 0, 0] - mean) < 5 * error + 0.03 * mean


def test_wp89a_the_tilt_is_what_the_monte_carlo_sees() -> None:
    """The oracle can tell: a level column is more than 15 % off the bed tilted 20 degrees away
    from the sun at 30 degrees."""
    k_dir, _ = image(look(tilted(0.0, 0.0, scattering(*CLEAR)), rows=1, cols=1, gsd=0.01))  # type: ignore[arg-type]
    mean, _ = radiance(
        *CLEAR,
        fournier_forand(),
        30.0,
        N,
        5.0,
        -math.tan(math.radians(20.0)),
        0.4,
        20_000,
        4,
        np.random.SeedSequence(891),
    )
    assert k_dir[0, 0, 0] > 1.15 * mean


@pytest.mark.parametrize("azimuth", [90.0, 270.0])
def test_wp89a_the_depth_on_a_slope_is_where_the_ray_meets_the_plane(azimuth: float) -> None:
    """WP-8.9a: 4 m deep at x = 0, 12 degrees deeper towards the east, seen at 30 degrees: the
    ray from x meets ``t = (4 + g x) / (1 - s g k)``; straight below it is ``4 + g x``."""
    outline = rectangle(-10, -10, 10, 10)
    scene = pool([(4.0, 0, None)], [grey(0.3)], outline=outline)
    assert scene.water is not None
    water = Water(scene.water.bottom, optics(), outline, slope=Slope((0.0, 0.0), 12.0, 90.0))
    renderer = look(with_water(scene, water), 30.0, azimuth=azimuth, rows=1, cols=40, gsd=0.25)
    depth, below = water_depths(renderer, (0, 0, 1, 40))
    x = surface_x(renderer)
    g, s = math.tan(math.radians(12.0)), -1 if azimuth == 90.0 else 1
    under = 4.0 + g * x
    np.testing.assert_allclose(below, under.mean(axis=2), atol=1e-3)
    np.testing.assert_allclose(
        depth, (under / (1 - s * g * tan_water(30.0))).mean(axis=2), atol=1e-3
    )


# -- criterion 4: no slope is a constant depth ---------------------------------------------------


def test_wp89a_a_slope_of_zero_is_a_constant_depth() -> None:
    scene = pool([(2.0, 0, None)], [grey(0.3)], outline=rectangle(-3, -3, 3, 3), optics=turbid())
    assert scene.water is not None
    level = Water(scene.water.bottom, turbid(), scene.water.outline, slope=Slope((1.0, 2.0), 0, 77))
    for view in (0.0, 45.0):
        one = image(look(scene, view, rows=8, cols=8, gsd=0.9))
        other = image(look(with_water(scene, level), view, rows=8, cols=8, gsd=0.9))
        for first, second in zip(one, other, strict=True):
            np.testing.assert_allclose(first, second, rtol=0, atol=1e-12)


# -- criterion 5: the furnace --------------------------------------------------------------------


@pytest.mark.parametrize("view", [0.0, 30.0, 60.0])
@pytest.mark.parametrize("scatters", [False, True])
@pytest.mark.parametrize("deepest_m", [2.0, 10.0])
def test_wp89a_furnace_with_walls_a_step_and_a_slope(
    view: float, scatters: bool, deepest_m: float
) -> None:
    """WP-8.9a: uniform sky 1, no absorption, bed and walls 1: every pixel is 1, to the 0.5 %
    of ADR-0009, section 9. The frame holds walls, a step and a 15 degree slope; to 10 m the walls
    reach far above the bed beside them, so that the water between counts."""
    clear = WaterOptics(WL, np.zeros(3), np.full(3, N), np.zeros(3))
    if scatters:
        clear = clear.with_scatterer(0.3, FournierForandPhase())
    outline = rectangle(-2, -2, 2, 2)
    zone = rectangle(-2, -2, -0.5, 2)
    scene = pool([(1.0, 0, zone), (deepest_m, 0, None)], [grey(1.0)], outline=outline, optics=clear)
    assert scene.water is not None
    water = Water(scene.water.bottom, clear, outline, slope=Slope((0.0, 0.0), 15.0, 90.0))
    gsd = 3.9 * math.cos(math.radians(view)) / 12  # all of the frame is water, wall to wall
    renderer = look(with_water(scene, water), view, rows=12, cols=12, gsd=gsd, max_depth=40)
    across = np.clip(surface_x(renderer).ravel()[::7], -1.99, 1.99)
    hits = water.bed.cast(
        np.stack([across, np.zeros(len(across))], axis=1),
        np.tile([-tan_water(view), 0.0], (len(across), 1)),
    )
    assert view == 0 or hits.wall.any()
    _, k_sky = image(renderer)
    np.testing.assert_allclose(k_sky, 1.0, atol=5e-3)


# -- the light on a wall -------------------------------------------------------------------------


def closed_wall(sun_deg: float, view_deg: float, depth: float, a: float, rho: float) -> float:
    """A wall facing the sun squarely in water that only absorbs:
    ``(1-F0)(1-Fv) cos0 tan0w rho exp(-a d (1/mu0 + 1/muv)) / (pi n^2 (1 - s rho))``."""
    cos0 = math.cos(math.radians(sun_deg))
    mu0, muv = cos_water(sun_deg), cos_water(view_deg)
    into = (1 - _fresnel(cos0, N)) * (1 - _fresnel(math.cos(math.radians(view_deg)), N))
    across = cos0 * math.sqrt(1 - mu0**2) / mu0
    path = math.exp(-a * depth * (1 / mu0 + 1 / muv))
    return into * across * rho * path / (math.pi * N**2 * (1 - _underside_return(depth, a) * rho))


def from_above(n: float = N) -> float:
    """``w``: what an upright wall gets of a uniform sky through level water, of what a level
    bed gets, by quadrature over the cone under the surface."""
    t = np.linspace(0.0, math.asin(1.0 / n), 20_001)[:-1]
    light = np.array([1.0 - _fresnel(math.sqrt(1 - (n * math.sin(x)) ** 2), n) for x in t])
    return float(np.sum(light * np.sin(t) ** 2) / (math.pi * np.sum(light * np.sin(t) * np.cos(t))))


def test_wp89a_a_wall_is_lit_from_the_side_and_by_the_bed_in_front() -> None:
    """WP-8.9a: the west wall of a 2 m pool, seen from the east at 30 degrees, 0.6 m down. With
    the sun in the east, the closed form of the wall and ``(1-w) q rho B_z`` from the bed,
    ``q = s(d)/s(0)``; with the sun in the west only the bed's part, times the share
    ``h / hypot(h, L)`` of it that lies beyond the wall's own shadow. 0.5 %."""
    k = tan_water(30.0)
    x, depth, rho = -5 + 0.6 * k, 0.6, 0.5
    scene = pool([(2.0, 0, None)], [grey(rho)], outline=rectangle(-5, -5, 5, 5))
    kw = {"rows": 1, "cols": 1, "gsd": 0.001, "target": (x, 0.0)}
    east, _ = image(look(scene, 30.0, sun=(40.0, 90.0), **kw))  # type: ignore[arg-type]
    west, _ = image(look(scene, 30.0, sun=(40.0, 270.0), **kw))  # type: ignore[arg-type]
    mu0 = cos_water(40.0)
    side = np.array([closed_wall(40.0, 30.0, depth, a, rho) for a in ABSORPTION])
    # the floor sends the sun that went down to it, 2 m, and s and q are of that depth
    q = np.array([_underside_return(2.0, a) / _underside_return(0.0, a) for a in ABSORPTION])
    floor = np.array([closed_wall(40.0, 30.0, 2.0, a, rho) for a in ABSORPTION])
    bed = floor * (1 - from_above()) * q * rho * mu0 / math.sqrt(1 - mu0**2)
    assert east[0, 0] == pytest.approx(side + bed, rel=5e-3, abs=0)
    height, shadow = 2.0 - depth, 2.0 * tan_water(40.0)
    # two falling functions of depth are interpolated as one: 5 % at the red end, at 2 m
    assert west[0, 0] == pytest.approx(bed * height / math.hypot(height, shadow), rel=0.06, abs=0)


def test_wp89a_a_wall_may_have_a_material_of_its_own() -> None:
    """A black wall in a pool with a white-ish bed: nothing from the wall, the bed as before."""
    k = tan_water(30.0)
    scene = pool([(2.0, 0, None)], [grey(0.5), grey(0.0)], outline=rectangle(-5, -5, 5, 5))
    assert scene.water is not None
    water = Water(scene.water.bottom, optics(), scene.water.outline, wall_material=1)
    black = with_water(scene, water)
    kw = {"rows": 1, "cols": 1, "gsd": 0.001, "sun": (40.0, 90.0)}
    on_wall, _ = image(look(black, 30.0, target=(-5 + 0.6 * k, 0.0), **kw))  # type: ignore[arg-type]
    on_bed, _ = image(look(black, 30.0, target=(0.0, 0.0), **kw))  # type: ignore[arg-type]
    plain, _ = image(look(scene, 30.0, target=(0.0, 0.0), **kw))  # type: ignore[arg-type]
    assert np.all(on_wall == 0)
    np.testing.assert_allclose(on_bed, plain, rtol=1e-6)  # the rows are summed in another order


@pytest.mark.parametrize("side", [-1, 1])
def test_wp89a_a_step_shades_the_deeper_bed(side: int) -> None:
    """WP-8.9a: the sun in the west over a step from 1 m (west) to 3 m: the deep bed is dark as
    far as ``(3 - 1) tan(theta0 in water)`` east of the step, and lit beyond."""
    reach = 2.0 * tan_water(40.0)
    scene = pool([(1.0, 0, rectangle(-40, -40, 0, 40)), (3.0, 0, None)], [grey(0.3)], outline=BIG)
    x = reach + side * 0.02
    k_dir, _ = image(look(scene, sun=(40.0, 270.0), rows=1, cols=1, gsd=0.001, target=(x, 0.0)))
    assert np.all(k_dir > 0) if side > 0 else np.all(k_dir == 0)


def test_wp89a_bounced_light_on_walls_and_slopes_keeps_the_furnace() -> None:
    """WP-8.9a: with a white box in the water, paths that bounce off it and then meet walls and
    a slope still read 1; |z| < 5 and 1 %, 6 seeds."""
    clear = optics((0.0, 0.0, 0.0))
    outline = rectangle(-2, -2, 2, 2)
    box = ((0.0, 0.0, 0.4), (0.8, 0.8, 0.8), 0)
    centre, size, material = box
    placed = [(box_mesh(), transform_matrix(centre, scale=size), [material])]
    # white ground beside the water, so that what a bounce sends there comes back
    scene = parts_scene(placed, [grey(1.0)], grey(1.0))
    water = Water((BottomZone(1.0, 0),), clear, outline, slope=Slope((0.0, 0.0), 10.0, 90.0))
    sloped = with_water(scene, water)

    def make(seed: int) -> Renderer:
        return look(
            sloped,
            35.0,
            0.0,
            rows=6,
            cols=6,
            gsd=0.5,
            seed=seed,
            samples_per_pixel=32,
            max_depth=40,
        )

    _, k_sky = renders(make, 6, 89)
    mean = k_sky[:, 0].mean(axis=(1, 2))
    error = mean.std(axis=0, ddof=1) / math.sqrt(len(mean))
    assert np.all(np.abs(mean.mean(axis=0) - 1) < 5 * error + 1e-3)
    assert mean.mean(axis=0) == pytest.approx(np.ones(3), abs=0.01)


# -- the bed itself, and what a run is told ------------------------------------------------------


def test_wp89a_normals_point_out_of_the_solid() -> None:
    """A wall faces the side the ray came from, a slope tilts towards where it gets deeper."""
    water = Water(
        (BottomZone(1.0, 0, rectangle(-4, -4, 0, 4)), BottomZone(3.0, 1, None)),
        outline=rectangle(-4, -4, 4, 4),
    )
    start = np.array([[0.5, 0.0], [3.9, 0.0], [-3.9, 0.0], [2.0, 0.0]])
    step = np.array([[-0.5, 0.0], [0.5, 0.0], [-0.5, 0.0], [0.0, 0.0]])
    hit = bed_of(water).cast(start, step)
    np.testing.assert_allclose(hit.depth_m, [1.0, 0.2, 0.2, 3.0], atol=1e-9)
    assert hit.wall.tolist() == [False, True, True, False]
    np.testing.assert_allclose(hit.normal[1], [-1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(hit.normal[2], [1, 0, 0], atol=1e-12)
    assert hit.material.tolist() == [0, 1, 0, 1]  # the wall of the part it borders
    sloped = Water((BottomZone(3.0, 0),), outline=rectangle(-4, -4, 4, 4),
                   slope=Slope((0.0, 0.0), 10.0, 90.0))  # fmt: skip
    normal = sloped.bed.cast(np.zeros((1, 2)), np.zeros((1, 2))).normal[0]
    ten = math.radians(10.0)
    np.testing.assert_allclose(normal, [math.sin(ten), 0.0, math.cos(ten)], atol=1e-12)


def test_wp89a_water_refuses_a_slope_that_leaves_the_water() -> None:
    bottom = (BottomZone(1.0, 0),)
    with pytest.raises(RenderError, match="outline"):
        Water(bottom, slope=Slope((0.0, 0.0), 5.0, 0.0))
    with pytest.raises(RenderError, match="above the water at"):
        Water(bottom, outline=rectangle(-50, -50, 50, 50), slope=Slope((0.0, 0.0), 5.0, 0.0))
    with pytest.raises(RenderError, match="0 to 45"):
        Water(bottom, outline=rectangle(-1, -1, 1, 1), slope=Slope((0.0, 0.0), 60.0, 0.0))


def test_wp89a_a_run_says_how_many_pixels_show_a_wall() -> None:
    """The approximated note has the share; a view straight down shows no wall and says
    nothing."""
    scene = pool([(2.0, 0, None)], [grey(0.3)], outline=rectangle(-5, -5, 5, 5))
    slant = look(scene, 30.0, rows=1, cols=20, gsd=0.5)
    notes = [n for n in slant.issues if "approximated" in n]
    assert len(notes) == 1
    # the west wall shows in the first (2 m deep) * tan(theta_w) = 0.81 m of the 10 m water
    share = float(notes[0].split("show in ")[1].split(" %")[0])
    x = -5 + 0.25 + 0.5 * np.arange(20)
    assert share == pytest.approx(100 * np.mean(x < -5 + 2.0 * tan_water(30.0)), abs=5)
    assert not [n for n in look(scene, 0.0).issues if "approximated" in n]
    assert slant.provenance()["water"]["shapes_sha256"] == water_shape_sha256(scene.water)  # type: ignore[arg-type]


def test_wp89a_the_estimate_counts_walls_and_slopes() -> None:
    base = water_tile_bytes(1, 10)
    assert water_tile_bytes(1, 10, walled=True) > base
    # their records are histories: walls and a slope write more of them
    assert water_records_per_pixel(1, sloping=True) > water_records_per_pixel(1)


# -- walls and slopes with something in the water (WP-8.5a) ----------------------------------------


def preset(name: str) -> WaterOptics:
    body = WaterBody.model_validate({"preset": name, "bottom": {"depth": 1.0}})
    return document_optics(body)


def at_nm(water: WaterOptics, wavelength_nm: float) -> tuple[float, float, object]:
    """``(a, b, phase function of the angle)`` of ``water``: what the Monte Carlo takes."""
    grid = water.wavelength_nm
    a = float(np.interp(wavelength_nm, grid, water.absorption_per_m))
    parts = [(float(np.interp(wavelength_nm, grid, s.b_per_m)), s.phase) for s in water.scatterers]
    b = sum(part for part, _ in parts)
    return a, b, lambda psi: sum(part * phase.at_angle(psi) for part, phase in parts) / b


@pytest.mark.parametrize(("name", "slope"), [("coastal", -20.0), ("green_lake", 20.0)])
def test_wp89a_a_slope_in_water_with_content_agrees_with_monte_carlo(
    name: str, slope: float
) -> None:
    """The sun's light at 550 nm seen straight down over a bed 1.5 m deep, tilted 20 degrees,
    sun at 30: |z| < 5 beside 3 %."""
    water = preset(name)
    a, b, phase = at_nm(water, float(WL[1]))
    outline = rectangle(-3, -3, 3, 3)  # its corners stay under water
    scene = pool([(1.5, 0, None)], [grey(0.4)], outline=outline, optics=water)
    assert scene.water is not None
    toward = 180.0 if slope > 0 else 0.0
    sloped = Water(scene.water.bottom, water, outline, slope=Slope((0.0, 0.0), 20.0, toward))
    k_dir, _ = image(look(with_water(scene, sloped), rows=1, cols=1, gsd=0.01, sun=(30.0, 180.0)))
    mean, error = radiance(
        a, b, phase, 30.0, N, 1.5, math.tan(math.radians(slope)), 0.4, 60_000, 16,
        np.random.SeedSequence((89, 5, int(slope) + 90)),
    )  # fmt: skip
    assert error < 0.01 * mean
    assert abs(k_dir[0, 0, 1] - mean) < 5 * error + 0.03 * mean


@pytest.mark.parametrize(("name", "size"), [("coastal", 0.05), ("green_lake", 0.17)])
def test_wp89a_a_sunny_wall_in_water_with_content_is_within_its_measured_error(
    name: str, size: float
) -> None:
    """The sun's light at 550 nm off the wall of a 1.5 m pool, 0.6 m down, facing the sun,
    against a Monte Carlo with the wall in it. Measured: 3 % low in coastal water and 14 % low
    in a green lake; the tolerances are these and a little."""
    water = preset(name)
    a, b, phase = at_nm(water, float(WL[1]))
    k = tan_water(30.0)
    scene = pool([(1.5, 0, None)], [grey(0.4)], outline=rectangle(-5, -5, 5, 5), optics=water)
    seen = look(scene, 30.0, sun=(40.0, 90.0), rows=1, cols=1, gsd=0.001, target=(-5 + 0.6 * k, 0))
    k_dir, _ = image(seen)
    mean, error = radiance(
        a, b, phase, 40.0, N, 1.5, 0.0, 0.4, 60_000, 16,
        np.random.SeedSequence((89, 6, len(name))), view_deg=30.0, wall_m=0.6 * k,
    )  # fmt: skip
    assert error < 0.01 * mean
    assert abs(k_dir[0, 0, 1] - mean) < 5 * error + size * mean


#: ``(b, sun azimuth from the wall's normal, wall, bed)`` and the largest error of the sun's
#: and of the sky's light at any of the three wavelengths that the test allows: the measured
#: one and a tenth of it
WALL_CASES = [
    (0.0, 0.0, 0.4, 0.4, 0.10, 0.11),
    (0.0, 180.0, 0.4, 0.4, 0.80, 0.11),
    (0.3, 60.0, 0.4, 0.4, 0.14, 0.15),
    (0.0, 0.0, 0.1, 0.6, 0.17, 0.13),
]


def wall_case(b: float, azimuth: float, rho_wall: float, rho_bed: float) -> np.ndarray:
    """``(2, wavelengths)``: the renderer's sun and sky off a wall 1.5 m high, 0.6 m down, the
    sun at 40 degrees, seen at 30 towards the wall; without the mirrored sky."""
    absorption = np.array(WALL_ABSORPTION[b])
    water = WaterOptics(WL, absorption, np.full(3, N), np.zeros(3))
    if b > 0:
        water = water.with_scatterer(b, FournierForandPhase())
    bed = Water((BottomZone(1.5, 0),), water, rectangle(-5, -300, 600, 300), wall_material=1)
    scene = with_water(parts_scene([], [grey(rho_bed), grey(rho_wall)], grey(0.0)), bed)
    k_dir, k_sky = image(
        look(scene, 30.0, sun=(40.0, (90.0 + azimuth) % 360.0), rows=1, cols=1, gsd=0.001,
             target=(-5 + 0.6 * tan_water(30.0), 0.0))
    )  # fmt: skip
    mirrored = _fresnel(math.cos(math.radians(30.0)), N)
    return np.array([k_dir[0, 0], k_sky[0, 0] - mirrored])


WALL_ABSORPTION = {0.0: (0.02, 0.1, 0.4), 0.3: (0.07, 0.2, 0.5)}


@pytest.mark.parametrize(
    ("b", "azimuth", "rho_wall", "rho_bed", "sun_size", "sky_size"), WALL_CASES
)
def test_wp89a_the_light_on_a_wall_is_within_its_measured_error(
    b: float, azimuth: float, rho_wall: float, rho_bed: float, sun_size: float, sky_size: float
) -> None:
    """WP-8.9a: sun and sky off a wall, facing the sun, turned away and between, and with a bed
    of another reflectance, against ``validation/reference_wall.py``. A sky on a wall like a
    level bed's would be out by several times."""
    mean, error = reference_wall.estimate(
        reference_wall.WallScene(WALL_ABSORPTION[b], 1.5, rho_wall, rho_bed, b_per_m=b),
        40.0, azimuth, 0.6, 30.0,
        seed=896 + int(azimuth) + int(100 * rho_bed) + int(10 * b),
        walks=40_000,
    )  # fmt: skip
    got = wall_case(b, azimuth, rho_wall, rho_bed)
    assert np.all(error < 0.02 * mean)
    for channel, size in enumerate((sun_size, sky_size)):
        assert np.all(
            np.abs(got[channel] - mean[channel]) < 5 * error[channel] + size * mean[channel]
        )


@pytest.mark.parametrize("name", ["coastal", "green_lake"])
def test_wp89a_furnace_with_content_walls_a_step_and_a_slope(name: str) -> None:
    """As the furnace above, with the scatterers of a preset and no absorption."""
    water = preset(name)
    lossless = replace(water, absorption_per_m=np.zeros_like(water.absorption_per_m))
    lossless = replace(lossless, k=np.zeros_like(water.k), n=np.full_like(water.n, N))
    outline = rectangle(-2, -2, 2, 2)
    zone = rectangle(-2, -2, -0.5, 2)
    scene = pool([(1.0, 0, zone), (2.0, 0, None)], [grey(1.0)], outline=outline, optics=lossless)
    assert scene.water is not None
    sloped = Water(scene.water.bottom, lossless, outline, slope=Slope((0.0, 0.0), 15.0, 90.0))
    gsd = 3.9 * math.cos(math.radians(30.0)) / 12
    renderer = look(with_water(scene, sloped), 30.0, rows=12, cols=12, gsd=gsd, max_depth=40)
    _, k_sky = image(renderer)
    np.testing.assert_allclose(k_sky, 1.0, atol=5e-3)


@pytest.mark.parametrize("slope", [None, Slope((0.0, 0.0), 12.0, 70.0)])
def test_wp89a_rays_far_from_every_edge_are_answered_as_the_march_answers_them(
    slope: Slope | None,
) -> None:
    """The shortcut of rays that cannot reach an edge gives the very hits and shadows that
    testing every edge gives."""
    zones = [
        BottomZone(1.0, 0, rectangle(-6, -6, -2, 6)),
        BottomZone(3.0, 1, InsideAreas([(((-2, -6), (3, 0), (-2, 4)), ())])),
        BottomZone(10.0, 2),
    ]
    outline = rectangle(-6, -6, 6, 6)
    bed = bed_of(Water(tuple(zones), outline=outline, slope=slope))
    rng = np.random.default_rng(89)
    start = rng.uniform(-5.999, 5.999, (20_000, 2))
    for scale in (0.0, 0.05, 0.5, 1.5):
        step = np.tile([-scale, 0.3 * scale], (len(start), 1))
        hit = bed.cast(start, step)
        for got, want in zip(hit, bed._march(start, step), strict=True):
            np.testing.assert_array_equal(got, want)
        toward = -step[0]
        shaded = bed.blocked(start, hit.depth_m, hit.normal, toward)
        with pytest.MonkeyPatch.context() as patch:
            nowhere = np.full(len(start), -1)
            patch.setattr(bed, "_clear", lambda xy, out=nowhere: (out.astype(float), out))
            np.testing.assert_array_equal(
                shaded, bed.blocked(start, hit.depth_m, hit.normal, toward)
            )


def test_wp89a_a_wall_material_of_its_own_leaves_the_zones_theirs() -> None:
    body = WaterBody.model_validate(
        {
            "outline": {"areas": [{"outer_m": [[-6, -6], [6, -6], [6, 6], [-6, 6]]}]},
            "bottom": {
                "depth": 10,
                "zones": [{"depth_m": 1.0, "areas": [{"outer_m": [[-6, -6], [-2, -6], [-2, 6]]}]}],
                "wall_material": "w",
            },
        }
    )
    # the numbers of the rest's material, the zone's and the walls'
    water = compile_water(body, [10, 11, 12])
    assert water.wall_material == 12
    assert [zone.material for zone in water.bottom] == [11, 10]


@pytest.mark.parametrize("east", [-0.9, 0.9])
def test_wp89a_shadows_on_a_slope_are_those_of_a_fine_march(east: float) -> None:
    """``blocked`` on a sloping bed with walls at the outline and round a 7 m hole in it, against
    steps of 1/4000 of the depth along each ray; rays that only graze an edge (under 2 cm) are
    left out. The shadow of the slope's edge on the floor of the hole depends on the sign."""
    slope = Slope((0.0, 0.0), 20.0, 90.0)
    hole = BottomZone(7.0, 0, rectangle(-2, -2, 2, 2))
    water = Water((hole, BottomZone(4.0, 0)), outline=rectangle(-6, -6, 6, 6), slope=slope)
    rng = np.random.default_rng(892)
    xy = rng.uniform(-5.999, 5.999, (4000, 2))
    depth = water.bed.vertical(xy).depth_m
    normal = water.bed.vertical(xy).normal
    step = np.array([east, 0.3])  # horizontal travel for each metre risen
    up = np.linspace(0.0, 1.0, 4001)[None, :] * depth[:, None]
    x = xy[:, :1] + step[0] * up
    y = xy[:, 1:] + step[1] * up
    plane = 4.0 + math.tan(math.radians(20.0)) * x
    bed = np.where((np.abs(x) <= 2) & (np.abs(y) <= 2), 7.0, plane)
    bed = np.where((np.abs(x) <= 6) & (np.abs(y) <= 6), bed, 0.0)
    under = (depth[:, None] - up - bed).max(axis=1)  # how far into the solid the ray goes
    ends = xy + step * depth[:, None]  # a ray that leaves the outline just below the surface
    clear = (under > 0.02) | ((under < 1e-6) & (np.abs(ends).max(axis=1) < 5.99))
    found = water.bed.blocked(xy, depth, normal, step)
    np.testing.assert_array_equal(found[clear], under[clear] > 0.02)
    assert 0.1 < found.mean() < 0.9


def test_wp89a_light_by_way_of_the_bed_in_front_has_the_depth_of_that_bed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Over a level 10 m bed, every history of light by way of the bed in front of a wall holds
    the term and the share ``rho / (1 - s rho)`` of nodes of 10 m, sun and sky, by camera paths
    and after a bounce, not of the wall's own depth."""
    box = [(box_mesh(), transform_matrix((0.0, 0.0, 0.4), scale=(0.8, 0.8, 0.8)), [0])]
    scene = parts_scene(box, [grey(1.0)], grey(1.0))
    water = Water((BottomZone(10.0, 0),), turbid(), rectangle(-2, -2, 2, 2))
    of_the_bed = set(depth_weights(np.array([10.0]))[0].ravel().tolist())
    seen: list[tuple[bool, int, set[int]]] = []
    write = WaterTrace._write

    def spy(self: WaterTrace, *args: Any) -> None:
        paths, index, symbols, channel, _ = args[2:]
        if len(index) and len(symbols) == 3:
            every = np.arange(len(DEPTH_NODES_M))
            reflected = self._beside_symbol(1, every, np.zeros_like(every))
            floor = np.isin(symbols[2], reflected)
            if floor.any():
                depth = np.searchsorted(reflected, symbols[2][floor])
                term = symbols[0][floor] - self._symbol(0, 0, 0)
                directions = int(self._symbol(0, 1, 0) - self._symbol(0, 0, 0))
                assert (term // directions % len(DEPTH_NODES_M) == depth).all()
                bounced = bool(hasattr(paths, "length") and np.any(paths.length[index] > 0))
                seen.append((bounced, channel, set(depth.tolist())))
        write(self, *args)

    monkeypatch.setattr(WaterTrace, "_write", spy)
    image(
        look(with_water(scene, water), 35.0, 0.0, sun=(20.0, 90.0), rows=6, cols=6, gsd=0.5,
             max_depth=8, samples_per_pixel=64)
    )  # fmt: skip
    assert {(bounced, channel) for bounced, channel, _ in seen} >= {
        (False, 0), (False, 1), (True, 0), (True, 1)
    }  # fmt: skip
    assert all(depths <= of_the_bed for _, _, depths in seen)


def bounced_records(monkeypatch: pytest.MonkeyPatch, water: Water) -> list[tuple[Any, ...]]:
    """``(tracer, symbols, weights, m_z)`` of every record written after a bounce, over a white
    box in ``water``; ``m_z`` is that of the record's own hits."""
    box = [(box_mesh(), transform_matrix((0.0, 0.0, 0.4), scale=(0.8, 0.8, 0.8)), [0])]
    scene = with_water(parts_scene(box, [grey(1.0)], grey(1.0)), water)
    found: list[tuple[Any, ...]] = []
    upright: list[np.ndarray] = []
    below, write = WaterTrace._below, WaterTrace._write

    def spy_below(self: WaterTrace, *args: Any) -> Any:
        out = below(self, *args)
        upright[:] = [out[6][0]]
        return out

    def spy_write(self: WaterTrace, *args: Any) -> None:
        paths, index, symbols, _, weight = args[2:]
        if hasattr(paths, "length") and len(index) and np.any(paths.length[index] > 0):
            found.append((self, symbols, weight, upright[0][index]))
        write(self, *args)

    monkeypatch.setattr(WaterTrace, "_below", spy_below)
    monkeypatch.setattr(WaterTrace, "_write", spy_write)
    image(
        look(scene, 35.0, 0.0, sun=(20.0, 90.0), rows=6, cols=6, gsd=0.5, max_depth=8,
             samples_per_pixel=64)
    )  # fmt: skip
    return found


def test_wp89a_after_a_bounce_walls_get_the_path_light_between(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``P(D) - P(d)`` of the sky after a bounce: records of the path light times the wall's own
    spectrum, of the bed's nodes and of the wall point's, that all but cancel in their sum of
    weights (each half sums to the same share of the light)."""
    water = Water((BottomZone(10.0, 0),), turbid(), rectangle(-2, -2, 2, 2))
    total, size = 0.0, 0.0
    for trace, symbols, weight, _ in bounced_records(monkeypatch, water):
        first = trace._symbol(2 + _PATH, 0, 0)
        end = trace._symbol(2 + _PATH, len(DEPTH_NODES_M), 0)
        if len(symbols) == 2 and first <= symbols[0][0] < end:
            total += float(weight.sum())
            size += float(np.abs(weight).sum())
    assert size > 0
    assert abs(total) < 0.2 * size


def test_wp89a_after_a_bounce_a_slope_has_nothing_by_way_of_a_bed_beside(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    water = Water(
        (BottomZone(1.0, 0),), turbid(), rectangle(-2, -2, 2, 2), slope=Slope((0, 0), 20.0, 90.0)
    )
    on_slopes, on_walls = 0, 0
    for trace, symbols, _, m_z in bounced_records(monkeypatch, water):
        on_slopes += int(((m_z > 0) & (m_z < 1)).sum())
        if len(symbols) == 3:
            every = np.arange(len(DEPTH_NODES_M))
            floor = np.isin(symbols[2], trace._beside_symbol(1, every, np.zeros_like(every)))
            assert np.all(m_z[floor] == 0)
            on_walls += int(floor.sum())
    assert on_slopes > 0
    assert on_walls > 0


def test_wp89a_a_crack_in_the_bed_lights_its_walls_from_no_higher_than_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A trench 3 mm wide and 2 m deep in a 0.5 m pool: the floor in front of a wall point is
    never taken above the point, which would light the wall as at the surface."""
    sides = (rectangle(-2.0, -2.0, 0.0, 2.0), rectangle(0.003, -2.0, 2.0, 2.0))
    bottom = (*(BottomZone(0.5, 0, side) for side in sides), BottomZone(2.0, 0))
    water = Water(bottom, optics(), rectangle(-2, -2, 2, 2))
    scene = with_water(parts_scene([], [grey(0.4)], grey(0.0)), water)
    beside = WaterTrace._beside
    seen: list[tuple[np.ndarray, np.ndarray]] = []

    def spy(self: WaterTrace, tracer: Any, on_wall: np.ndarray, hit: Any) -> Any:
        out = beside(self, tracer, on_wall, hit)
        seen.append((hit.depth_m, out[2]))
        return out

    monkeypatch.setattr(WaterTrace, "_beside", spy)
    image(
        look(scene, 30.0, sun=(20.0, 90.0), rows=1, cols=1, gsd=0.0005,
             target=(0.5 * tan_water(30.0) + 0.0015, 0.0))
    )  # fmt: skip
    assert seen
    for own, floor in seen:
        assert np.all(own > 0.5)
        assert np.all(floor >= own)


def test_wp89a_after_a_bounce_a_shaded_wall_gets_no_sun_from_the_side(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With nothing under water seeing the sun, no record of the sun's ``B_x`` may be written,
    by camera paths or after a bounce; some are, when it is seen."""
    box = [(box_mesh(), transform_matrix((0.0, 0.0, 0.4), scale=(0.8, 0.8, 0.8)), [0])]
    scene = parts_scene(box, [grey(1.0)], grey(1.0))
    water = Water((BottomZone(1.0, 0),), optics(ABSORPTION), rectangle(-0.9, -0.9, 0.9, 0.9))
    walled = with_water(scene, water)
    written: list[tuple[bool, int]] = []
    write = WaterTrace._write

    def spy(self: WaterTrace, *args: Any) -> None:
        paths, index, symbols, channel, weight = args[2:]
        first = self.first_symbol + self._tilt_rows()
        across = (symbols[0] >= first) & (symbols[0] < first + len(DEPTH_NODES_M) * 15)
        if channel == 0 and len(index) and np.any(weight[across] != 0):
            written.append((bool(np.any(paths.length[index] > 0)), int(across.sum())))
        write(self, *args)

    def draw_once() -> None:
        written.clear()
        image(
            look(walled, 35.0, 0.0, sun=(40.0, 90.0), rows=6, cols=6, gsd=0.5, max_depth=8,
                 samples_per_pixel=64)
        )  # fmt: skip

    monkeypatch.setattr(WaterTrace, "_write", spy)
    draw_once()
    assert any(bounced for bounced, _ in written)
    monkeypatch.setattr(
        WaterTrace, "sunlit_bottom", lambda self, tracer, bottom, hit: np.zeros(len(bottom), bool)
    )
    draw_once()
    assert written == []
