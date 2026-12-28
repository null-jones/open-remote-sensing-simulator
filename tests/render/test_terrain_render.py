"""The renderer on terrain (WP-2.9b-4, ADR-0003 decision 8).

Oracles are closed forms written here (the irradiance of a tilted plane, the length of a
ridge's shadow, two-dimensional view factors) and the flat analytic ground for flat terrain.
Terrains are built from UTM grids on the zone's central meridian, where the local frame's
axes are the grid's, so that shapes can be given in local metres. Albedo is that of RHO.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from tests.render.render_helpers import WL, curve, parts_scene, plane, settings, z_of_means
from tests.scene.test_terrain_document import document
from validation.l1.radiometry import lobe_sky

from orss.atmosphere.model import IsotropicSky
from orss.errors import OutsideTerrainError, RenderError
from orss.geo import ElevationGrid, GridCrs, LocalFrame, TerrainSurface, build_terrain, to_utm
from orss.render import intersect
from orss.render.camera import Camera
from orss.render.geometry import TriangleMesh
from orss.render.intersect import available_backends
from orss.render.materials import Lambertian, Texture
from orss.render.renderer import Renderer, estimate_render
from orss.render.scene import compile_scene
from orss.render.terrain import _faces
from orss.scene.spec.models import SceneSpec

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

RHO = curve("rho", 0.2, 0.5, 0.8)
R = RHO.evaluate(WL)
FRAME = LocalFrame(45.0, -3.0)  # on the central meridian of UTM zone 30
BASE_M = 500.0
_K0 = 0.9996

Shape = Callable[[np.ndarray, np.ndarray], np.ndarray]


def terrain_of(
    shape: Shape, half_x: float, half_y: float, dx: float = 2.0, dy: float = 2.0
) -> TerrainSurface:
    """Terrain whose posts, ``dx`` by ``dy`` metres apart, lie at elevation BASE_M + shape."""
    east, north = (float(v) for v in to_utm(FRAME.origin_latitude_deg, -3.0, zone=30)[:2])
    cols, rows = round(2 * half_x / dx) + 1, round(2 * half_y / dy) + 1

    def build(elevation: np.ndarray) -> TerrainSurface:
        grid = ElevationGrid(
            elevation_m=elevation,
            x_first=east - _K0 * half_x,
            y_first=north + _K0 * half_y,
            x_step=_K0 * dx,
            y_step=_K0 * dy,
            crs=GridCrs(32630, "WGS 84", 30, False),
            registration="point",
            vertical_datum="EGM2008",
            vertical_datum_from_file=True,
            sha256="0" * 64,
            window=(0, 0),
        )
        return build_terrain(grid, FRAME)

    flat = build(np.full((rows, cols), BASE_M))
    x, y = flat.vertices_m[..., 0], flat.vertices_m[..., 1]
    np.testing.assert_allclose([x.min(), x.max()], [-half_x, half_x], atol=0.05)
    return build(BASE_M + shape(x, y))


def level(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.zeros_like(x)


def slope_towards(azimuth_deg: float, slope_deg: float) -> Shape:
    """A plane that faces (falls towards) ``azimuth_deg``."""
    east, north = math.sin(math.radians(azimuth_deg)), math.cos(math.radians(azimuth_deg))
    return lambda x, y: -math.tan(math.radians(slope_deg)) * (x * east + y * north)


def bare(
    terrain: TerrainSurface, camera: Camera, sun: float = 30.0, azimuth: float = 130.0, **kw
) -> Renderer:
    """Bare ground of albedo RHO."""
    scene = parts_scene([], [], Lambertian(RHO))
    return Renderer(
        scene, camera.on_terrain(terrain), sun, azimuth, settings=settings(**kw), terrain=terrain
    )


def nadir(rows: int, cols: int, gsd: float, **kw) -> Camera:
    return Camera(rows, cols, gsd, projection="orthographic", **kw)


def transfer(renderer: Renderer):
    (tile,) = renderer.tiles()
    return tile, tile.transfer(WL)


def independent(
    make: Callable[[int], Renderer], count: int, entropy: int
) -> tuple[np.ndarray, np.ndarray]:
    """(K_dir, K_sky isotropic) of ``count`` renders with hashed seeds, stacked."""
    seeds = np.random.SeedSequence(entropy).generate_state(count)
    blocks = [transfer(make(int(seed)))[1] for seed in seeds]
    return np.stack([b.k_dir for b in blocks]), np.stack([b.k_sky[0] for b in blocks])


def assert_matches(
    values: np.ndarray, expected: np.ndarray, rel: float, atol: np.ndarray | float = 1e-9
) -> None:
    """Independent renders along the first axis against an exact value: |z| < 5 of their
    mean, and within ``atol + rel * value``."""
    mean = values.mean(0)
    error = values.std(0, ddof=1) / math.sqrt(len(values))
    expected = np.broadcast_to(expected, mean.shape)
    assert (np.abs(mean - expected) <= atol + rel * np.abs(expected)).all(), mean / expected
    z = (mean - expected) / np.maximum(error, 1e-6 * np.abs(expected) + 1e-12)
    assert np.abs(z).max() < 5


# -- acceptance 1: a tilted plane is the closed-form plate -----------------------------------


@pytest.mark.parametrize(
    ("slope", "turn", "sun_zenith"),
    [(10, 0, 30), (35, 0, 30), (35, 90, 30), (35, 180, 30), (35, 180, 60), (35, 37, 60)],
)
def test_acceptance_tilted_plane_direct(slope, turn, sun_zenith):
    azimuth = 130.0  # off every grid axis and diagonal
    terrain = terrain_of(slope_towards(azimuth + turn, slope), 100, 100)
    tile, block = transfer(bare(terrain, nadir(4, 4, 0.5), sun_zenith, azimuth, max_depth=1))
    a, s = math.radians(slope), math.radians(sun_zenith)
    cos_i = math.cos(a) * math.cos(s) + math.sin(a) * math.sin(s) * math.cos(math.radians(turn))
    expected = R * max(cos_i, 0.0) / math.pi
    # exact on a plane; the tolerance covers single precision and the grid's millimetre bend
    np.testing.assert_allclose(
        block.k_dir, np.broadcast_to(expected, block.k_dir.shape), rtol=1e-3, atol=1e-9
    )
    np.testing.assert_array_equal(tile.truth.shadow_fraction, 0.0 if cos_i > 0 else 1.0)


@pytest.mark.parametrize("slope", [10, 35])
def test_acceptance_tilted_plane_sky(slope):
    terrain = terrain_of(slope_towards(250.0, slope), 100, 100)

    def make(seed):
        return bare(terrain, nadir(4, 4, 0.5), samples_per_pixel=1024, max_depth=1, seed=seed)

    _, k_sky = independent(make, 8, entropy=2941 + slope)
    assert_matches(k_sky.mean((1, 2)), R * (1 + math.cos(math.radians(slope))) / 2, rel=5e-3)


# -- acceptance 2: a ridge casts the computed shadow -----------------------------------------

#: crest along +y; and along the cells' north-west to south-east diagonal, with cells twice as
#: wide as tall, so that a wrong triangle split or swapped axes move the facets
RIDGES = {
    "along_a_grid_line": ((1.0, 0.0), 20.0, {"dx": 1.0, "dy": 1.0}),
    "diagonal": ((1 / math.sqrt(5), 2 / math.sqrt(5)), 45 / math.sqrt(5), {"dx": 1.0, "dy": 0.5}),
}


def ridge(name: str) -> tuple[TerrainSurface, np.ndarray, float]:
    """A ridge with 45 degree flanks on flat ground: terrain, unit normal of the crest, height."""
    normal, height, cells = RIDGES[name]
    n = np.array(normal)
    terrain = terrain_of(
        lambda x, y: np.maximum(height - np.abs(x * n[0] + y * n[1]), 0.0), 120, 120, **cells
    )
    return terrain, n, height


def lee_profile(
    terrain: TerrainSurface, n: np.ndarray, centre: float, zenith: float, delta: float
) -> np.ndarray:
    """K_dir at the last wavelength over that of flat ground, along 24 pixels of 0.5 m across
    the ridge around ``centre`` metres to its lee side, with the sun ``delta`` degrees off."""
    azimuth = math.degrees(math.atan2(-n[0], -n[1])) + delta
    heading = math.degrees(math.atan2(-n[1], n[0]))  # image columns run along the normal
    camera = nadir(4, 24, 0.5, heading_deg=heading, target_m=(*(centre * n), 0.0))
    _, block = transfer(bare(terrain, camera, zenith, azimuth, samples_per_pixel=64, max_depth=1))
    flat = R[2] * math.cos(math.radians(zenith)) / math.pi
    out: np.ndarray = block.k_dir[..., 2].mean(0) / flat
    return out


@pytest.mark.parametrize("name", RIDGES)
@pytest.mark.parametrize(("delta", "length"), [(0.0, 54.95), (50.0, 35.32), (-50.0, 35.32)])
def test_acceptance_ridge_shadow_ends_where_computed(name, delta, length):
    terrain, n, height = ridge(name)
    end = height * math.tan(math.radians(70)) * math.cos(math.radians(delta))
    if name == "along_a_grid_line":
        assert end == pytest.approx(length, abs=0.01)
    profile = lee_profile(terrain, n, end, 70.0, delta)
    assert profile[0] < 1e-6
    assert profile[-1] == pytest.approx(1.0, rel=1e-3, abs=0)
    # the shadowed length of the 12 m window; a pixel is 0.5 m
    assert end - 6 + 0.5 * np.sum(1 - profile) == pytest.approx(end, abs=0.5)


@pytest.mark.parametrize("name", RIDGES)
def test_acceptance_ridge_shadow_starts_at_the_crest(name):
    terrain, n, _ = ridge(name)
    profile = lee_profile(terrain, n, 0.0, 70.0, 0.0)
    # sunward flank: cos i = cos 45 cos 70 + sin 45 sin 70
    sunward = math.cos(math.radians(25)) / math.cos(math.radians(70))
    np.testing.assert_allclose(profile[:11], sunward, rtol=1e-3)
    np.testing.assert_allclose(profile[13:], 0.0, atol=1e-6)
    assert -6 + 0.5 * np.sum(profile) / sunward == pytest.approx(0.0, abs=0.5)


@pytest.mark.parametrize("name", RIDGES)
def test_acceptance_ridge_casts_no_shadow_under_a_high_sun(name):
    terrain, n, height = ridge(name)
    profile = lee_profile(terrain, n, height, 30.0, 0.0)  # around the lee toe
    flank = math.cos(math.radians(75)) / math.cos(math.radians(30))  # cos(45 + 30) / cos 30
    np.testing.assert_allclose(profile[:11], flank, rtol=1e-3)
    np.testing.assert_allclose(profile[13:], 1.0, rtol=1e-3)


# -- acceptance 3: a valley sees the computed share of the sky -------------------------------


def test_acceptance_valley_floor_sky_share():
    """Floor 40 m wide, walls at 45 degrees to 30 m, 2 km long: cos(atan(30 / 50))."""
    terrain = terrain_of(
        lambda x, y: np.clip(np.abs(x) - 20.0, 0.0, 30.0), 70, 1000, dx=1.0, dy=10.0
    )

    def make(seed):
        return bare(terrain, nadir(4, 4, 0.25), samples_per_pixel=1024, max_depth=1, seed=seed)

    _, k_sky = independent(make, 8, entropy=2943)
    share = math.cos(math.atan2(30, 50))
    assert share == pytest.approx(0.857493, abs=1e-6)
    assert_matches(k_sky.mean((1, 2)), R * share, rel=5e-3)


# -- acceptance: light goes from slope to slope ----------------------------------------------

_V_HEIGHT = 20.0  # walls at 45 degrees from an apex line to rims this high and this far out


def _v_first_bounce(x: np.ndarray, sun_zenith: float) -> tuple[np.ndarray, np.ndarray]:
    """In the cross-section of an endless V valley, at horizontal positions ``x`` on its walls:
    the cosine-weighted share of sky seen, and the cosine of incidence of a sun in the west
    where it is not shaded."""
    side = np.where(x >= 0, 1.0, -1.0)
    # elevation of the opposite rim from the point, and the wall's normal, 45 degrees from up
    rim = np.arctan2(_V_HEIGHT - np.abs(x), _V_HEIGHT + np.abs(x))
    # angles from the normal: the sky reaches from the own wall's plane to the opposite rim
    sky = 0.5 * (1.0 + np.sin(math.pi / 4 - rim))
    zenith = math.radians(sun_zenith)
    # the normal of the eastern wall leans west, towards the sun
    cos_i = (math.cos(zenith) + side * math.sin(zenith)) / math.sqrt(2)
    # the western rim (-H, H) shades points below its sun line on the eastern wall
    shaded = (side > 0) & (np.arctan2(_V_HEIGHT - x, x + _V_HEIGHT) > math.pi / 2 - zenith)
    return sky, np.where(shaded, 0.0, np.maximum(cos_i, 0.0))


def _v_second_bounce(x: np.ndarray, sun_zenith: float, n: int = 4000):
    """(sky, sun) irradiance factors including one reflection off the opposite wall: a midpoint
    rule over the directions of the cross-section, each weighted by ``d(sin angle) / 2``."""
    out_sky, out_sun = [], []
    for x0 in x:
        side = 1.0 if x0 >= 0 else -1.0
        sky, sun = _v_first_bounce(np.array([x0]), sun_zenith)
        angle = -math.pi / 2 + (np.arange(n) + 0.5) * math.pi / n  # from the normal
        weight = 0.5 * np.cos(angle) * math.pi / n
        # direction in (x, z): the normal (-side, 1)/sqrt 2 turned by the angle
        normal = math.atan2(1.0, -side)
        dx, dz = np.cos(normal + angle), np.sin(normal + angle)
        # meet the opposite wall z = -side * X: |x0| + t dz = -side (x0 + t dx)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -2 * abs(x0) / (dz + side * dx)
        hit_x = x0 + t * dx
        hits = (t > 0) & (-side * hit_x >= 0) & (-side * hit_x <= _V_HEIGHT)
        sky2, sun2 = _v_first_bounce(hit_x[hits], sun_zenith)
        out_sky.append((sky[0], np.sum(weight[hits] * sky2)))
        out_sun.append((sun[0], np.sum(weight[hits] * sun2)))
    return np.array(out_sky), np.array(out_sun)


def _v_pixel_mean(
    left: float, width: float, edges: tuple[float, ...], sun_zenith: float
) -> tuple[np.ndarray, np.ndarray]:
    """:func:`_v_second_bounce` averaged over a pixel: a midpoint rule on each part between
    the places where the sunlit ground jumps."""
    breaks = [left, *sorted(e for e in edges if left < e < left + width), left + width]
    sky, sun = np.zeros(2), np.zeros(2)
    for low, high in itertools.pairwise(breaks):
        x = low + (np.arange(100) + 0.5) * (high - low) / 100
        part_sky, part_sun = _v_second_bounce(x, sun_zenith)
        sky += part_sky.mean(0) * (high - low) / width
        sun += part_sun.mean(0) * (high - low) / width
    return sky, sun


def test_acceptance_light_goes_from_slope_to_slope():
    """Two bounces in a V valley with 45 degree walls, sky and a low western sun."""
    terrain = terrain_of(lambda x, y: np.minimum(np.abs(x), _V_HEIGHT), 40, 1000, dx=1.0, dy=10.0)
    sun, cols, gsd = 60.0, 8, 4.0  # columns cover x from -16 to 16
    tangent = math.tan(math.radians(90 - sun))
    edges = (0.0, _V_HEIGHT * (1 - tangent) / (1 + tangent))  # the apex and the shadow's end
    means = [_v_pixel_mean(c * gsd - cols * gsd / 2, gsd, edges, sun) for c in range(cols)]
    sky, direct = (np.array([m[k] for m in means]) for k in (0, 1))
    expect_sky = R * sky[:, :1] + R**2 * sky[:, 1:]
    expect_dir = (R * direct[:, :1] + R**2 * direct[:, 1:]) / math.pi
    # the second reflection is a large part of the value, so the test can see it
    assert (R[2] ** 2 * sky[:, 1] > 0.1 * expect_sky[:, 2]).all()

    def make(seed):
        return bare(
            terrain, nadir(4, cols, gsd), sun, 270.0,
            samples_per_pixel=1024, max_depth=2, seed=seed,
        )  # fmt: skip

    k_dir, k_sky = independent(make, 8, entropy=2944)
    assert_matches(k_sky.mean(1), expect_sky, rel=1e-2)
    # some pixels see only a little reflected sun: 1% of what flat ground would show
    flat = R * math.cos(math.radians(sun)) / math.pi
    assert_matches(k_dir.mean(1), expect_dir, rel=0.0, atol=1e-2 * flat)


# -- acceptance 4: flat terrain looks as the flat ground does --------------------------------


def _objects_on_level_ground(terrain: TerrainSurface | None, seed: int) -> Renderer:
    matte = Lambertian(curve("m", 0.6, 0.6, 0.6))
    paint = Lambertian(curve("p", 0.9, 0.1, 0.4))
    scene = parts_scene(
        [
            (*plane(3.0, 1.5, rotation=(0.0, 20.0, 0.0)), [0]),
            (*plane(2.0, 1.0, rotation=(90.0, 0.0, 30.0), at=(2.0, -1.0)), [0]),
            (*plane(2.0, 0.0, at=(-3.0, -2.0)), [1]),  # paint lying on the ground
        ],
        [matte, paint],
        Lambertian(RHO),
    )
    camera = Camera(16, 16, 0.6, view_zenith_deg=25.0, view_azimuth_deg=200.0)
    return Renderer(
        scene, camera, 40.0, 130.0,
        settings=settings(samples_per_pixel=64, seed=seed), terrain=terrain,
    )  # fmt: skip


def test_acceptance_flat_terrain_matches_flat_ground():
    terrain = terrain_of(level, 500, 500, dx=10, dy=10)
    # 16 renders each: with 8 (14 degrees of freedom) a |z| above 5 turns up by chance among
    # these 768 values
    mesh = independent(lambda s: _objects_on_level_ground(terrain, s), 16, entropy=2945)
    flat = independent(lambda s: _objects_on_level_ground(None, s), 16, entropy=2946)
    # per pixel: the scenes differ only in the ground's representation, and in light from
    # ground beyond 500 m, which is below 1e-4 here
    for on_mesh, on_plane in zip(mesh, flat, strict=True):
        assert np.abs(z_of_means(on_mesh, on_plane)).max() < 5
        assert on_mesh.mean() == pytest.approx(on_plane.mean(), rel=2e-3, abs=0)

    renderer = _objects_on_level_ground(terrain, 1)
    (a,) = renderer.tiles()
    (b,) = _objects_on_level_ground(None, 1).tiles()
    # the same seed draws the same pixel positions, so labels agree but for rounding at edges
    same = a.truth.instance_id == b.truth.instance_id
    assert same.mean() > 0.99
    assert set(np.unique(a.truth.instance_id)) == set(np.unique(b.truth.instance_id))
    assert 3 in a.truth.instance_id  # the paint wins over the ground it lies on
    np.testing.assert_allclose(
        a.truth.class_abundance[same], b.truth.class_abundance[same], atol=0.05
    )
    np.testing.assert_allclose(a.truth.height_m[same], b.truth.height_m[same], atol=0.02)
    np.testing.assert_allclose(a.truth.ground_elevation_m, BASE_M, atol=1e-3)
    assert b.truth.ground_elevation_m is None
    assert renderer.edge_shares() == (0.0, 0.0)
    assert not any("terrain" in note for note in renderer.issues)


# -- the run is told, and refused ------------------------------------------------------------


def test_heights_are_above_the_ground_under_them():
    terrain = terrain_of(slope_towards(90.0, 20.0), 50, 50)
    scene = parts_scene([(*plane(0.3, 2.0), [0])], [Lambertian(RHO)], Lambertian(RHO))
    camera = nadir(1, 2, 0.1, target_m=(0.0, 0.0, 0.0))
    (over_plate,) = Renderer(scene, camera, 0.0, 0.0, settings=settings(), terrain=terrain).tiles()
    np.testing.assert_allclose(over_plate.truth.height_m, 2.0, atol=0.05)
    np.testing.assert_allclose(over_plate.truth.ground_elevation_m, BASE_M, atol=0.05)
    downhill = nadir(1, 1, 0.1, target_m=(10.0, 0.0, 0.0))
    (tile,) = bare(terrain, downhill).tiles()
    assert tile.truth.height_m.item() == pytest.approx(0.0, abs=1e-3)
    assert tile.truth.ground_elevation_m.item() == pytest.approx(
        BASE_M - 10 * math.tan(math.radians(20)), abs=1e-3
    )


def test_objects_are_measured_from_the_ground_under_them_away_from_the_origin():
    terrain = terrain_of(slope_towards(90.0, 20.0), 50, 50)
    under = -12.0 * math.tan(math.radians(20))
    scene = parts_scene(
        [(*plane(0.3, under + 2.0, at=(12.0, 0.0)), [0])], [Lambertian(RHO)], Lambertian(RHO)
    )
    camera = nadir(1, 2, 0.1, target_m=(12.0, 0.0, 0.0)).on_terrain(terrain)
    (tile,) = Renderer(scene, camera, 0.0, 0.0, settings=settings(), terrain=terrain).tiles()
    np.testing.assert_allclose(tile.truth.height_m, 2.0, atol=0.05)


def test_rays_leaving_the_sides_are_counted_and_reported():
    slope = 35.0
    renderer = bare(terrain_of(slope_towards(250.0, slope), 100, 100), nadir(4, 4, 0.5))
    assert renderer.edge_shares() == (0.0, 0.0)  # nothing traced yet
    list(renderer.tiles())
    sun, sky = renderer.edge_shares()
    assert sun == 0.0  # the sun is high: its rays leave above the highest ground
    # at least the share of the hemisphere below the horizon, (1 - cos a) / 2
    assert sky > (1 - math.cos(math.radians(slope))) / 2
    assert any("left the terrain at its sides" in note for note in renderer.issues)
    record = renderer.provenance()["terrain"]
    assert record["edge_share_sky"] == sky
    assert record["vertical_datum"] == "EGM2008"
    assert record["triangles"] == 100 * 100 * 2


def test_a_frame_past_the_edge_is_refused_with_the_distance():
    terrain = terrain_of(level, 50, 50)
    with pytest.raises(RenderError, match=r"reaches up to 31 m beyond the terrain"):
        bare(terrain, nadir(8, 8, 20.125))  # half width 80.5 m
    with pytest.raises(RenderError, match=r"beyond the terrain"):
        bare(terrain, Camera(8, 8, 1.0, view_zenith_deg=40.0, target_m=(0.0, 49.0, 0.0)))
    with pytest.raises(RenderError, match="at or above the horizon"):
        bare(terrain, Camera(8, 8, 200.0, altitude_m=100.0, view_zenith_deg=60.0))
    bare(terrain, nadir(8, 8, 12.4))  # half width 49.6 m: just inside


def test_looking_under_the_edge_is_past_the_edge():
    """A 30 degree slope that falls away from a camera at 20 degrees elevation: every ray to
    the middle comes in under the high edge and meets the ground from below, though it does
    meet it."""
    terrain = terrain_of(slope_towards(90.0, 30.0), 50, 50)
    camera = nadir(4, 4, 1.0, view_zenith_deg=70.0, view_azimuth_deg=270.0)
    with pytest.raises(RenderError, match="beyond the terrain"):
        bare(terrain, camera)


def test_the_camera_must_stand_over_the_terrain():
    terrain = terrain_of(slope_towards(0.0, 30.0), 50, 50)
    scene = parts_scene([], [], Lambertian(RHO))
    low = Camera(4, 4, 0.5, target_m=(0.0, 10.0, 0.0))
    with pytest.raises(RenderError, match=r"must be on the terrain.*on_terrain"):
        Renderer(scene, low, 30.0, 0.0, terrain=terrain)
    off = Camera(4, 4, 0.5, target_m=(200.0, 0.0, 0.0))
    with pytest.raises(RenderError, match="off the terrain"):
        Renderer(scene, off, 30.0, 0.0, terrain=terrain)
    with pytest.raises(OutsideTerrainError):
        off.on_terrain(terrain)
    # far lower than the top of the slope, but above the ground beneath it: that is enough
    Renderer(scene, Camera(4, 4, 0.05, altitude_m=20.0).on_terrain(terrain), 30.0, 0.0,
             terrain=terrain)  # fmt: skip
    # 5 m above the target and 65 degrees over, uphill: 10.7 m out the ground has risen 6.2 m
    uphill = 0.0 if terrain.height(0.0, 10.0) > terrain.height(0.0, -10.0) else 180.0
    under = nadir(4, 4, 0.05, view_zenith_deg=65.0, view_azimuth_deg=uphill)
    under = replace(under, altitude_m=5.0).on_terrain(terrain)
    with pytest.raises(RenderError, match="above the ground beneath it"):
        Renderer(scene, under, 30.0, 0.0, terrain=terrain)


# counts what the Python tracer holds (terrain is its own)
@pytest.mark.usefixtures("python_tracer")
def test_the_estimate_counts_the_terrain():
    terrain = terrain_of(level, 500, 500, dx=10, dy=10)
    scene = parts_scene([], [], Lambertian(RHO))
    with_terrain = estimate_render(scene, nadir(4, 4, 1.0), settings(), 1, 3, terrain=terrain)
    without = estimate_render(scene, nadir(4, 4, 1.0), settings(), 1, 3)
    assert with_terrain.peak_bytes - without.peak_bytes == 200 * terrain.triangle_count


@pytest.mark.external
def test_the_mitsuba_backend_traces_terrain_too():
    if "mitsuba" not in available_backends():
        pytest.skip("Mitsuba cannot be initialised here")
    terrain, n, _ = ridge("diagonal")
    camera = nadir(4, 24, 0.5, heading_deg=math.degrees(math.atan2(-n[1], n[0])),
                   target_m=(*(54.0 * n), 0.0))  # fmt: skip
    azimuth = math.degrees(math.atan2(-n[0], -n[1]))
    results = {}
    for backend in ("embree", "mitsuba"):
        renderer = bare(terrain, camera, 70.0, azimuth, backend=backend, max_depth=1)
        results[backend] = transfer(renderer)[1].k_dir
    np.testing.assert_allclose(results["mitsuba"], results["embree"], rtol=2e-2, atol=1e-6)


def test_the_faces_are_those_of_the_surface() -> None:
    terrain = terrain_of(slope_towards(40.0, 10.0), 14, 10)
    faces = _faces(*terrain.filled.shape)
    assert faces.dtype == np.uint32
    np.testing.assert_array_equal(faces, terrain.triangles())


# -- single precision ------------------------------------------------------------------------


@pytest.mark.parametrize("slope", [35, 60])
@pytest.mark.parametrize("cell", [2, 30, 90, 300])
def test_steep_ground_does_not_shade_itself_whatever_the_cell(cell, slope):
    """Seen at 5 cm pixels at the frame's origin, where the coordinates are small and only the
    facet's size tells how far single precision puts a hit off the ground."""
    terrain = terrain_of(slope_towards(217.0, slope), 10 * cell, 10 * cell, cell, cell)
    camera = nadir(48, 48, 0.05, altitude_m=20000.0, target_m=(0.31 * cell, 0.17 * cell, 0.0))
    tile, block = transfer(bare(terrain, camera, 40.0, 217.0, samples_per_pixel=64, max_depth=1))
    assert not tile.truth.shadow_fraction.any()
    exact = R * math.cos(math.radians(40 - slope)) / math.pi
    np.testing.assert_allclose(block.k_dir, np.broadcast_to(exact, block.k_dir.shape), rtol=1e-3)


def _patch(terrain: TerrainSurface, centre: float, size: float) -> TriangleMesh:
    """A square lying on the terrain, ``size`` metres wide, around (centre, centre)."""
    x = centre + size / 2 * np.array([-1.0, 1.0, 1.0, -1.0])
    y = centre + size / 2 * np.array([-1.0, -1.0, 1.0, 1.0])
    corners = np.column_stack([x, y, terrain.height(x, y)])
    return TriangleMesh(corners, np.array([[0, 1, 2], [0, 2, 3]]))


@pytest.mark.parametrize("centre", [0.0, 1860.0, 2900.0])
def test_paint_on_high_ground_far_from_the_target_wins_over_it(centre):
    """Paint on a plane that rises 370 m, seen with the camera's target at the origin."""
    terrain = terrain_of(slope_towards(217.0, 10.0), 3000, 3000, 30, 30)
    size = 100.0
    paint = Lambertian(curve("p", 0.9, 0.9, 0.9))
    mesh = _patch(terrain, centre, size)
    scene = parts_scene([(mesh, np.eye(3, 4), [0] * len(mesh.slots))], [paint], Lambertian(RHO))
    gsd = size * 0.9 / 32
    pixels = 2 * int(centre / gsd + 16) + 2
    camera = nadir(pixels, pixels, gsd, altitude_m=9000.0).on_terrain(terrain)
    renderer = Renderer(
        scene, camera, 40.0, 217.0,
        settings=settings(samples_per_pixel=64, max_depth=1), terrain=terrain,
    )  # fmt: skip
    row, col = int(pixels / 2 - centre / gsd) - 14, int(pixels / 2 + centre / gsd) - 14
    tile = renderer.trace_tile((row, col, 28, 28))
    np.testing.assert_allclose(tile.truth.material_abundance[..., 0], 1.0, atol=1e-9)
    assert not tile.truth.shadow_fraction.any()


@pytest.mark.parametrize(("depth_m", "seen"), [(1e-5, True), (1e-3, False)])
def test_at_the_target_only_what_is_within_rounding_under_the_ground_wins(depth_m, seen):
    """A plateau 3000 m above the scene's origin, up a 45 degree ramp: the frame's origin is at
    the target's height, so paint a millimetre under the ground stays under it."""
    terrain = terrain_of(lambda x, y: np.clip(x, 0.0, 3000.0), 3600, 100, 100, 100)
    x = 3300.0 + np.array([-2.0, 2.0, 2.0, -2.0])
    y = np.array([-2.0, -2.0, 2.0, 2.0])
    mesh = TriangleMesh(
        np.column_stack([x, y, terrain.height(x, y) - depth_m]), np.array([[0, 1, 2], [0, 2, 3]])
    )
    scene = parts_scene(
        [(mesh, np.eye(3, 4), [0] * len(mesh.slots))], [Lambertian(RHO)], Lambertian(RHO)
    )
    camera = nadir(4, 4, 0.5, target_m=(3300.0, 0.0, 0.0)).on_terrain(terrain)
    (tile,) = Renderer(scene, camera, 30.0, 0.0, settings=settings(), terrain=terrain).tiles()
    assert (tile.truth.instance_id == int(seen)).all()


# -- what slips past the frame check ---------------------------------------------------------


@pytest.mark.parametrize(("where", "row"), [("near", 336), ("far", 0)])
def test_what_slips_between_the_frame_checks_rays_is_missing_and_reported(where, row):
    """A 4 m spike at the near edge, which rays pass under, and a 4 m slot in the far one,
    which rays pass through: narrower than the 8 m between the check's rays."""
    centre = 2048 / 256 / 2  # between two of them
    rim, height, target_y = (-480.0, 60.0, -215.0) if where == "near" else (300.0, -60.0, 215.0)

    def shape(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        beyond = y < rim if where == "near" else y > rim
        return np.where((np.abs(x - centre) < 1.95) & beyond, height, 0.0)

    target = (0.0, target_y, 0.0)
    terrain = terrain_of(shape, 1064, 500)
    camera = Camera(
        400, 2048, 1.0, altitude_m=5000.0, view_zenith_deg=45.0, view_azimuth_deg=180.0,
        target_m=target, projection="orthographic",
    )  # fmt: skip
    # the sun overhead: nothing seen from above is dark
    renderer = bare(terrain, camera, 0.0, samples_per_pixel=4)
    tile = renderer.trace_tile((row, 992, 64, 64))
    assert tile.missed.any()
    k = tile.transfer(WL).k_dir
    assert np.isnan(k[tile.missed]).all()
    assert (k[~tile.missed] > 0).all()  # nothing seen from below passes for shadow
    assert any(f"{int(tile.missed.sum())} pixels see past" in note for note in renderer.issues)


def test_a_notch_between_the_corners_is_seen_before_rendering():
    terrain = terrain_of(lambda x, y: np.where((np.abs(x) < 20) & (y > 30), -60.0, 0.0), 100, 50)
    camera = Camera(
        40, 100, 1.0, view_zenith_deg=45.0, view_azimuth_deg=180.0, target_m=(0.0, 20.0, 0.0),
        projection="orthographic",
    )  # fmt: skip
    with pytest.raises(RenderError, match="beyond the terrain"):
        bare(terrain, camera)


# -- origins and overhangs -------------------------------------------------------------------


def test_ground_maps_are_placed_as_on_the_flat_ground():
    """A 2 by 2 checker of 1 m, seen around a target off the origin."""
    check = Texture(np.array([[1.0, 0.2], [0.2, 1.0]]))
    scene = parts_scene([], [], Lambertian(RHO, check))
    camera = nadir(8, 8, 0.25, target_m=(7.25, 3.75, 0.0))
    terrain = terrain_of(level, 50, 50)
    images = [
        transfer(Renderer(scene, camera, 30.0, 0.0, settings=settings(max_depth=1), terrain=t))[
            1
        ].k_dir
        for t in (terrain, None)
    ]
    assert images[1].max() > 2 * images[1].min()
    np.testing.assert_allclose(images[0], images[1], rtol=1e-5)


def test_an_object_past_the_edge_does_not_blank_the_heights_of_its_pixel():
    """A roof 2 m up, partly beyond the western edge, seen from the west: a pixel's samples
    over ground give its heights."""
    terrain = terrain_of(level, 50, 50)
    scene = parts_scene(
        [(*plane(4.0, 2.0, at=(-52.0, 0.0)), [0])], [Lambertian(RHO)], Lambertian(RHO)
    )
    camera = nadir(
        1, 1, 4.0, view_zenith_deg=60.0, view_azimuth_deg=270.0, target_m=(-45.0, 0.0, 0.0)
    )
    (tile,) = Renderer(
        scene, camera, 30.0, 0.0, settings=settings(samples_per_pixel=256), terrain=terrain
    ).tiles()
    abundance = tile.truth.material_abundance[0, 0]
    assert 0 < abundance[0] < 1  # the roof is part of the pixel
    assert np.isfinite(tile.truth.height_m).all()
    assert tile.truth.ground_elevation_m.item() == pytest.approx(BASE_M, abs=1e-3)


def test_a_pixel_that_sees_only_a_roof_past_the_edge_has_its_reflectance():
    """Seen from the west at 60 degrees, a pixel aimed at the ground 2.5 m inside the edge meets
    a roof 2 m up and 1 m outside it: no terrain under what it sees, so no height, but the
    roof's reflectance."""
    terrain = terrain_of(level, 50, 50)
    roof = Lambertian(curve("roof", 0.7, 0.3, 0.1))
    scene = parts_scene([(*plane(4.0, 2.0, at=(-52.0, 0.0)), [0])], [roof], Lambertian(RHO))
    camera = nadir(
        1, 1, 0.5, view_zenith_deg=60.0, view_azimuth_deg=270.0, target_m=(-47.5, 0.0, 0.0)
    )
    (tile,) = Renderer(
        scene, camera, 30.0, 0.0, settings=settings(surface_reflectance=True), terrain=terrain
    ).tiles()
    assert tile.truth.instance_id.item() == 1
    assert np.isnan(tile.truth.height_m).all()
    np.testing.assert_allclose(tile.surface_reflectance(WL)[0, 0], roof.reflectance.evaluate(WL))


def test_surface_reflectance_of_paint_on_a_tilted_plane_is_abundance_times_spectra():
    """Paint drawn on layered ground lies on the slope. A nadir orthographic view keeps plan
    areas, so the paint seen also adds up to the stroke's length times its width."""
    values = {"low": (0.05, 0.1, 0.4), "paint": (0.5, 0.9, 0.2)}
    stroke = {"type": "segment", "start_m": [-3, -1], "end_m": [3, -0.6], "width_m": 0.3}
    document = {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 30.0, "solar_azimuth_deg": 130.0},
        "ground": {"material": "worn"},
        "materials": {
            **{
                name: {
                    "reflectance": {
                        "type": "tabulated",
                        "wavelength_nm": [float(w) for w in WL],
                        "values": list(v),
                    }
                }
                for name, v in values.items()
            },
            "worn": {
                "type": "layered",
                "base": {"material": "low"},
                "layers": [{"type": "markings", "material": "paint", "strokes": [stroke]}],
            },
        },
    }
    scene = compile_scene(SceneSpec.model_validate(document), seed=3)
    terrain = terrain_of(slope_towards(40.0, 25.0), 30, 30)
    renderer = Renderer(
        scene,
        nadir(16, 16, 0.5).on_terrain(terrain),
        30.0,
        130.0,
        settings=settings(samples_per_pixel=64, surface_reflectance=True),
        terrain=terrain,
    )
    (tile,) = renderer.tiles()
    names = renderer.labels.materials
    table = np.array([values.get(name, (0.0, 0.0, 0.0)) for name in names])
    abundance = tile.truth.material_abundance
    reflectance = tile.surface_reflectance(WL)
    assert np.abs(reflectance - abundance @ table).max() < 1e-6  # float32 rounding
    share = abundance[..., names.index("paint")]
    assert ((share > 0.05) & (share < 0.95)).sum() > 3
    # 2 %: 64 stratified samples in each of the pixels the stroke crosses
    length = math.hypot(6.0, 0.4)
    assert float(share.sum()) * 0.5**2 == pytest.approx(length * 0.3, rel=0.02, abs=0)


def test_sky_light_is_stopped_by_terrain_with_two_sky_bases():
    """With more than the isotropic basis the sky is also sampled directly, and each such ray
    must meet the valley's walls: the floor's closed form, and agreement with sampling off."""
    terrain = terrain_of(
        lambda x, y: np.clip(np.abs(x) - 20.0, 0.0, 30.0), 70, 1000, dx=1.0, dy=10.0
    )
    bases = [IsotropicSky(), lobe_sky(70, 90)]

    def renders_of(sampling: bool, entropy: int) -> np.ndarray:
        out = []
        for seed in np.random.SeedSequence(entropy).generate_state(8):
            renderer = Renderer(
                parts_scene([], [], Lambertian(RHO)),
                nadir(4, 4, 0.25).on_terrain(terrain), 30.0, 130.0, bases,
                settings=settings(
                    samples_per_pixel=1024, max_depth=1, seed=int(seed), sky_sampling=sampling
                ),
                terrain=terrain,
            )  # fmt: skip
            out.append(transfer(renderer)[1].k_sky.mean((1, 2)))
        return np.stack(out)

    sampled, unsampled = renders_of(True, 2947), renders_of(False, 2948)
    assert_matches(sampled[:, 0], R * math.cos(math.atan2(30, 50)), rel=5e-3)
    assert np.abs(z_of_means(sampled[:, 1], unsampled[:, 1])).max() < 5


def test_parallel_rays_may_not_start_under_the_ground():
    # seen from 80 degrees off nadir, the lower edge of a parallel camera's plane is below the
    # ground although its middle is above it
    terrain = terrain_of(level, 1500, 1500, dx=10, dy=10)
    camera = Camera(64, 64, 4.0, altitude_m=100.0, view_zenith_deg=80.0, projection="orthographic")
    with pytest.raises(RenderError, match="above the ground beneath it"):
        bare(terrain, camera)


def test_seated_copies_over_the_instancing_threshold_look_as_when_written_out(monkeypatch):
    """WP-2.9b and WP-1.18 together: objects are seated on the terrain before their copies are
    grouped, the terrain itself stays one mesh, and both routes see the same scene."""
    terrain = terrain_of(slope_towards(90.0, 15.0), 40, 40)
    boxes = {
        f"box{n}": {
            "geometry": {"type": "box", "size_m": [3, 2, 2]},
            "transform": {
                "translation_m": [8 * (n % 5) - 16, 8 * (n // 5) - 16, 1.0],
                "rotation_deg": [0, 0, 13 * n],
            },
            "material": "m",
            "semantic_class": "building",
            "instance_id": n + 1,
        }
        for n in range(25)
    }
    spec = SceneSpec.model_validate({**document(), "objects": boxes})
    camera = nadir(64, 64, 0.75).on_terrain(terrain)

    def render() -> tuple[object, object, float]:
        scene = compile_scene(spec, seed=3, terrain=terrain)
        renderer = Renderer(scene, camera, 35.0, 130.0, settings=settings(), terrain=terrain)
        tile, block = transfer(renderer)
        heights = [float(i.matrix[2, 3]) for i in scene.instances]
        assert max(heights) - min(heights) > 6.0  # seated on the slope, not at their z = 1 m
        route = renderer.provenance().get("intersector")
        return (tile, block, route)

    flat_tile, flat, flat_route = render()
    monkeypatch.setattr(intersect, "FLAT_TRIANGLES", 0)
    monkeypatch.setattr(intersect, "MIN_SAVED_TRIANGLES", 0)
    tile, block, route = render()

    assert flat_route != "embree-instanced"
    assert route == "embree-instanced"
    same = tile.truth.instance_id == flat_tile.truth.instance_id
    assert same.mean() > 0.995  # rays along an edge may go either way
    assert set(np.unique(tile.truth.instance_id)) == set(range(26))
    np.testing.assert_allclose(tile.truth.height_m[same], flat_tile.truth.height_m[same], atol=2e-3)
    for ours, theirs in ((block.k_dir, flat.k_dir), (block.k_sky, flat.k_sky)):
        assert ours.mean() == pytest.approx(theirs.mean(), rel=2e-3, abs=0)
        assert np.mean(np.isclose(ours, theirs, rtol=1e-3, atol=1e-6)) > 0.98
