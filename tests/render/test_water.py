"""WP-8.2: flat water in the tracer (ADR-0009, sections 1, 2 and 9).

Oracles are closed forms written here (Fresnel, Snell, Beer-Lambert, the sun's shadow), sharing
no code with the water modules.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from tests.render.render_helpers import WL, curve, parts_scene, renders, settings
from tests.render.test_layered import compiled, document, layered, uniform_mix
from tests.render.test_water_column import _fresnel, _underside_return

from orss.atmosphere.model import IsotropicSky
from orss.atmosphere.sky import TabulatedSky
from orss.errors import RenderError
from orss.render import rust_loop
from orss.render.camera import Camera
from orss.render.geometry import box_mesh, transform_matrix
from orss.render.materials import Lambertian, Material, Specular, constant_curve
from orss.render.renderer import Renderer
from orss.render.scene import RenderScene
from orss.render.water import BottomZone, Water, with_water
from orss.render.water_column import SKY, SUN, WaterOptics, pure_water
from orss.render.water_phase import FournierForandPhase
from orss.render.water_solver import water_column
from orss.render.water_trace import water_records_per_pixel, water_tile_bytes
from orss.scene.surface.areas import InsideAreas

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

N = 1.34
#: made-up absorption at the three test wavelengths, m^-1
ABSORPTION = (0.1, 0.35, 0.9)


def optics(a: tuple[float, ...] = ABSORPTION, n: float = N) -> WaterOptics:
    values = np.array(a)
    return WaterOptics(WL, values, np.full(3, n), np.zeros(3))


def rectangle(x0: float, y0: float, x1: float, y1: float) -> InsideAreas:
    return InsideAreas([(((x0, y0), (x1, y0), (x1, y1), (x0, y1)), ())])


def grey(value: float) -> Lambertian:
    return Lambertian(constant_curve(value))


def pool(
    zones: list[tuple[float, int, InsideAreas | None]],
    materials: list[Material],
    boxes: list[tuple[tuple[float, float, float], tuple[float, float, float], int]] = (),
    **water: object,
) -> RenderScene:
    """Water over the zones; the ground is black, ``materials`` are numbers 0, 1, ..."""
    placed = [
        (box_mesh(), transform_matrix(at, scale=size), [material]) for at, size, material in boxes
    ]
    scene = parts_scene(placed, list(materials), grey(0.0))
    bottom = tuple(BottomZone(depth, material, areas) for depth, material, areas in zones)
    water.setdefault("optics", optics())
    return with_water(scene, Water(bottom, **water))


def look(
    scene: RenderScene,
    view: float = 0.0,
    azimuth: float = 90.0,
    sun: tuple[float, float] = (30.0, 180.0),
    rows: int = 4,
    cols: int = 4,
    gsd: float = 0.25,
    target: tuple[float, float] = (0.0, 0.0),
    **kw: object,
) -> Renderer:
    camera = Camera(
        rows,
        cols,
        gsd,
        view_zenith_deg=view,
        view_azimuth_deg=azimuth,
        target_m=(*target, 0.0),
        projection="orthographic",
    )
    return Renderer(scene, camera, *sun, settings=settings(**kw))


def image(renderer: Renderer) -> tuple[np.ndarray, np.ndarray]:
    """(K_dir, K_sky of the first basis), ``(rows, cols, 3)``."""
    rows, cols = renderer.image_shape
    k_dir, k_sky = np.zeros((rows, cols, 3)), np.zeros((rows, cols, 3))
    for tile in renderer.tiles():
        block = tile.transfer(WL)
        r, c = block.row_offset, block.col_offset
        h, w = block.shape
        k_dir[r : r + h, c : c + w] = block.k_dir
        k_sky[r : r + h, c : c + w] = block.k_sky[0]
    return k_dir, k_sky


# -- closed forms -------------------------------------------------------------------------------


def cos_water(angle_deg: float) -> float:
    return math.cos(math.asin(math.sin(math.radians(angle_deg)) / N))


def closed_sun(sun_deg: float, view_deg: float, depth: float, a: float, rho: float) -> float:
    """``(1-F0)(1-Fv) cos0 rho exp(-a d (1/mu0 + 1/muv)) / (pi n^2 (1 - s rho))``."""
    cos0 = math.cos(math.radians(sun_deg))
    path = math.exp(-a * depth * (1 / cos_water(sun_deg) + 1 / cos_water(view_deg)))
    into = (1 - _fresnel(cos0, N)) * (1 - _fresnel(math.cos(math.radians(view_deg)), N))
    bounce = 1 - _underside_return(depth, a) * rho
    return into * cos0 * rho * path / (math.pi * N**2 * bounce)


def closed_sky(view_deg: float, depth: float, a: float, rho: float) -> float:
    """The mirrored sky ``F(view)`` plus what the bottom sends up, lit by a uniform sky."""
    x, w = np.polynomial.legendre.leggauss(80)
    cos_air = (x + 1) / 2
    down = sum(
        2
        * wi
        / 2
        * c
        * (1 - _fresnel(c, N))
        * math.exp(-a * depth / cos_water(math.degrees(math.acos(c))))
        for c, wi in zip(cos_air, w, strict=True)
    )
    seen = _fresnel(math.cos(math.radians(view_deg)), N)
    up = math.exp(-a * depth / cos_water(view_deg))
    bounce = 1 - _underside_return(depth, a) * rho
    return seen + (1 - seen) * down * rho * up / (N**2 * bounce)


# -- the physics --------------------------------------------------------------------------------


@pytest.mark.parametrize("view", [0.0, 30.0, 60.0])
def test_wp82_furnace_a_white_bottom_under_a_uniform_sky_reads_one(view: float) -> None:
    """WP-8.2 furnace: no absorption, bottom 1: every pixel is 1 at every angle.

    Tolerance 0.5 % (ADR-0009, section 9): the angle nodes of the reflection and the
    wavelength-independent weight of the transmission (n from 1.33 to 1.34 here).
    """
    water = WaterOptics(WL, np.zeros(3), np.array([1.34, 1.335, 1.329]), np.zeros(3))
    scene = pool([(3.0, 0, None)], [grey(1.0)], optics=water)
    _, k_sky = image(look(scene, view))
    assert k_sky == pytest.approx(np.ones((4, 4, 3)), abs=5e-3)


def test_wp82_furnace_holds_after_a_bounce_off_a_white_box() -> None:
    """WP-8.2: with a white box in the water (reflectance 1, sky 1) everything reads 1, so the
    one part a bounced path takes is right on average. |z| < 5 and 1 %, 6 seeds."""
    clear = optics((0.0, 0.0, 0.0))
    box = ((0.0, 0.0, 0.4), (0.8, 0.8, 0.8), 0)
    scene = pool([(1.0, 0, None)], [grey(1.0)], [box], optics=clear)

    def make(seed: int) -> Renderer:
        return look(
            scene,
            35.0,
            0.0,
            rows=6,
            cols=6,
            gsd=0.25,
            seed=seed,
            samples_per_pixel=32,
            max_depth=40,
        )

    _, k_sky = renders(make, 6, 82)
    mean = k_sky[:, 0].mean(axis=(1, 2))  # one mean of the image per render
    error = mean.std(axis=0, ddof=1) / math.sqrt(len(mean))
    assert np.all(np.abs(mean.mean(axis=0) - 1) < 5 * error + 1e-3)
    assert mean.mean(axis=0) == pytest.approx(np.ones(3), abs=0.01)


@pytest.mark.parametrize("view", [0.0, 60.0])
def test_wp82_the_reflection_is_fresnels(view: float) -> None:
    """WP-8.2: a black bottom under a uniform sky reads the Fresnel reflectance, with the true
    n(lambda). Tolerance 0.004, the node bound of ADR-0004."""
    water = pure_water()
    scene = pool([(2.0, 0, None)], [grey(0.0)], optics=water)
    _, k_sky = image(look(scene, view))
    _, n, _ = water.evaluate(WL)
    want = [_fresnel(math.cos(math.radians(view)), float(v)) for v in n]
    assert k_sky == pytest.approx(np.broadcast_to(want, k_sky.shape), abs=4e-3)


@pytest.mark.parametrize(("view", "sun"), [(0.0, 30.0), (30.0, 60.0), (60.0, 30.0)])
def test_wp82_an_absorbing_pool_over_grey(view: float, sun: float) -> None:
    """WP-8.2: sun and sky through absorbing water over 0.3 grey against the closed form.

    Tolerance 0.5 % (ADR-0009, section 9) for the sun; the sky's also holds the node bound of
    the reflection, 0.004.
    """
    scene = pool([(2.0, 0, None)], [grey(0.3)])
    k_dir, k_sky = image(look(scene, view, sun=(sun, 180.0)))
    want_dir = [closed_sun(sun, view, 2.0, a, 0.3) for a in ABSORPTION]
    want_sky = [closed_sky(view, 2.0, a, 0.3) for a in ABSORPTION]
    assert k_dir == pytest.approx(np.broadcast_to(want_dir, k_dir.shape), rel=5e-3, abs=0)
    assert k_sky == pytest.approx(np.broadcast_to(want_sky, k_sky.shape), rel=5e-3, abs=4e-3)


def test_wp82_an_absorbing_pool_over_two_greys_within_the_noise() -> None:
    """WP-8.2: the middle pixel sees half 0.2 and half 0.4 bottom, so the camera's samples carry
    noise; 10 seeds, |z| < 5 and 0.5 % of the closed form's mean of the two."""
    scene = pool([(2.0, 1, rectangle(-99, -99, 0.0, 99)), (2.0, 0, None)], [grey(0.4), grey(0.2)])

    def make(seed: int) -> Renderer:
        return look(scene, rows=1, cols=1, gsd=1.0, seed=seed, stratify_pixels=False)

    k_dir, _ = renders(make, 10, 8201)
    got = k_dir[:, 0, 0]
    want = np.array(
        [
            0.5 * (closed_sun(30, 0, 2.0, a, 0.2) + closed_sun(30, 0, 2.0, a, 0.4))
            for a in ABSORPTION
        ]
    )
    error = got.std(axis=0, ddof=1) / math.sqrt(len(got))
    assert np.all(error > 0)
    assert np.all(np.abs(got.mean(axis=0) - want) < 5 * error + 5e-3 * want)


def test_wp82_a_bottom_edge_is_displaced_by_snells_law() -> None:
    """WP-8.2: at 30 degrees view, an edge of the bottom 2 m down is seen at the surface at
    ``edge + d tan(theta_w)`` = 0.807 m, not at the straight ray's ``d tan(30)`` = 1.155 m.

    The camera is east of its target; black bottom west of x = 0, white east. Tolerance 1 cm
    (the pixel is 5 cm and its share is stratified to about 1/64 of it).
    """
    scene = pool(
        [(2.0, 0, rectangle(-99, -99, 0.0, 99)), (2.0, 1, None)],
        [grey(0.0), grey(0.8)],
        optics=optics((0.05, 0.05, 0.05)),
    )
    renderer = look(
        scene, 30.0, 90.0, rows=1, cols=60, gsd=0.05, target=(0.8, 0.0), samples_per_pixel=64
    )
    k_dir, _ = image(renderer)
    row = k_dir[0, :, 1]
    share = (row - row[0]) / (row[-1] - row[0])  # of each pixel over the white bottom
    camera = renderer.camera
    origin, direction = camera.rays(np.arange(61.0), np.full(61, 0.5))
    edges = origin[:, 0] - origin[:, 2] / direction[:, 2] * direction[:, 0]  # on the surface
    assert edges[1] > edges[0]
    found = edges[-1] - float(share.sum()) * (edges[1] - edges[0])
    tan_water = math.tan(math.asin(math.sin(math.radians(30)) / N))
    assert found == pytest.approx(2.0 * tan_water, abs=0.01)


def test_wp82_a_post_shades_the_bottom_where_the_refracted_sun_puts_it() -> None:
    """WP-8.2: a post from the bottom (2 m down) to 1 m above the water, sun 40 degrees in the
    east: its shadow on the bottom ends ``2 tan(theta_w) + 1 tan(40)`` = 1.93 m west of it
    (2.52 m without refraction); 0.5 m west of it the part under water shades. Nadir view, so
    the bottom point lies under the pixel. Tolerance 1 cm.
    """
    post = ((0.0, 0.0, -0.5), (0.2, 0.2, 3.0), 1)
    scene = pool([(2.0, 0, None)], [grey(0.5), grey(0.0)], [post])
    renderer = look(
        scene,
        sun=(40.0, 90.0),
        rows=1,
        cols=60,
        gsd=0.05,
        target=(-1.65, 0.0),
        samples_per_pixel=64,
    )
    k_dir, _ = image(renderer)
    row = k_dir[0, :, 0]
    open_water = closed_sun(40, 0, 2.0, ABSORPTION[0], 0.5)
    assert row[0] == pytest.approx(open_water, rel=5e-3, abs=0)  # beyond the tip: lit
    assert row[-1] == 0  # 0.3 m west of the post: under water only its foot shades
    lit = row / open_water
    left = -1.65 - 30 * 0.05
    tip = left + float(lit.sum()) * 0.05
    tan_water = math.tan(math.asin(math.sin(math.radians(40)) / N))
    want = -0.1 - 2.0 * tan_water - 1.0 * math.tan(math.radians(40))
    assert tip == pytest.approx(want, abs=0.01)
    renderer = look(scene, sun=(40.0, 90.0), rows=1, cols=2, gsd=0.05, target=(-0.5, 0.0))
    assert np.all(image(renderer)[0] == 0)  # only the part below the water is in the way here


def test_wp82_the_ground_beside_a_pool_shades_its_bottom() -> None:
    """WP-8.2: with an outline the deck stops sunlight: under the east side of a pool 2 m deep,
    sun 40 degrees in the east, the first ``2 tan(theta_w)`` = 1.09 m are dark."""
    scene = pool([(2.0, 0, None)], [grey(0.5)], outline=rectangle(-3, -3, 3, 3))
    renderer = look(
        scene, sun=(40.0, 90.0), rows=1, cols=40, gsd=0.05, target=(2.0, 0.0), samples_per_pixel=64
    )
    row = image(renderer)[0][0, :, 0]
    open_water = closed_sun(40, 0, 2.0, ABSORPTION[0], 0.5)
    lit = float(np.sum(row[:-1] / open_water)) * 0.05  # the last pixel is at x > 2.95
    tan_water = math.tan(math.asin(math.sin(math.radians(40)) / N))
    assert 1.0 + lit == pytest.approx(3.0 - 2.0 * tan_water, abs=0.02)


def test_wp82_the_mirror_shows_a_wall_and_hides_the_sky() -> None:
    """WP-8.2: a black wall 6 m west; the camera east looks west at 45 degrees, its mirrored ray
    climbs westward and meets the wall where the water is near it: there the black bottom and
    black wall give 0, elsewhere the Fresnel reflection of the sky."""
    wall = ((-3.0, 0.0, 1.5), (0.2, 8.0, 3.0), 0)
    scene = pool([(2.0, 0, None)], [grey(0.0)], [wall])
    renderer = look(scene, 45.0, 90.0, rows=1, cols=2, gsd=0.05, target=(-1.0, 0.0))
    assert np.all(image(renderer)[1] == 0)
    renderer = look(scene, 45.0, 90.0, rows=1, cols=2, gsd=0.05, target=(2.0, 0.0))
    want = _fresnel(math.cos(math.radians(45)), N)
    assert image(renderer)[1] == pytest.approx(np.full((1, 2, 3), want), abs=4e-3)


def test_wp82_the_sun_glints_off_flat_water() -> None:
    """WP-8.2: looking down the mirror of the sun, the disc's radiance times F: the sun's
    irradiance over the solid angle ``2 pi (1 - cos r)`` of the disc. 2 % (disc and nodes)."""
    scene = pool([(2.0, 0, None)], [grey(0.0)])
    renderer = look(scene, 30.0, 270.0, sun=(30.0, 90.0), rows=1, cols=2)
    k_dir = image(renderer)[0]
    radius = math.radians(renderer.sun_angular_radius_deg)
    want = _fresnel(math.cos(math.radians(30)), N) / (2 * math.pi * (1 - math.cos(radius)))
    assert k_dir == pytest.approx(np.full((1, 2, 3), want), rel=0.02, abs=0)
    away = look(scene, 25.0, 270.0, sun=(30.0, 90.0), rows=1, cols=2)
    assert np.all(image(away)[0] == 0)


def test_wp82_a_layered_bottom_is_seen_where_its_layers_are() -> None:
    """WP-8.2: the bottom takes the layers of the ground (ADR-0002), at the refracted point.
    With half 0.2 and half 0.4 everywhere it reads the mean of the two."""
    doc = document(uniform_mix(0.5))
    doc["materials"]["low"]["reflectance"] = 0.2
    doc["materials"]["high"]["reflectance"] = 0.4
    scene = compiled(doc)
    water = Water((BottomZone(2.0, scene.ground_material),), optics=optics())
    k_dir = image(look(with_water(scene, water), sun=(40.0, 150.0)))[0]
    want = [0.5 * (closed_sun(40, 0, 2, a, 0.2) + closed_sun(40, 0, 2, a, 0.4)) for a in ABSORPTION]
    assert k_dir == pytest.approx(np.broadcast_to(want, k_dir.shape), rel=5e-3, abs=0)


def test_wp82_a_noisy_layered_bottom_lies_between_its_two_materials() -> None:
    """WP-8.2: picked materials at the bottom give values between the two, not one of them."""
    doc = document(
        layered({"type": "noise", "material": "high", "coverage": 0.5, "scales_m": [0.6, 0.1]})
    )
    doc["materials"]["low"]["reflectance"] = 0.2
    doc["materials"]["high"]["reflectance"] = 0.4
    scene = compiled(doc, seed=4)
    water = Water((BottomZone(1.0, scene.ground_material),), optics=optics())
    k_dir = image(look(with_water(scene, water), sun=(40.0, 150.0), rows=8, cols=8))[0][..., 0]
    low, high = (closed_sun(40, 0, 1, ABSORPTION[0], rho) for rho in (0.2, 0.4))
    assert np.all((k_dir > 0.995 * low) & (k_dir < 1.005 * high))
    assert k_dir.std() > 0.05 * (high - low)


# -- truth, noise and the rest ------------------------------------------------------------------


def test_wp82_the_truth_of_water() -> None:
    """WP-8.2: class and material ``water``, the level as height, no surface reflectance."""
    scene = pool([(2.0, 0, None)], [grey(0.3)], outline=rectangle(-9, -9, 0, 9))
    renderer = look(scene, rows=1, cols=8, gsd=0.25, surface_reflectance=True)
    (tile,) = renderer.tiles()
    water_material = renderer.labels.materials.index("water")
    water_class = renderer.labels.classes.index("water")
    truth = tile.truth
    assert truth.material_abundance[0, 0, water_material] == 1
    assert truth.class_id[0, 0] == water_class
    assert truth.class_id[0, -1] != water_class
    assert truth.height_m[0, 0] == 0
    reflectance = tile.surface_reflectance(WL)
    assert np.isnan(reflectance[0, 0]).all()
    assert reflectance[0, -1] == pytest.approx(np.zeros(3))


def test_wp82_noise_estimate_and_new_spectra_without_a_new_trace() -> None:
    """WP-8.2: the noise groups' mean is the image; a new bottom spectrum needs no new trace."""
    scene = pool([(2.0, 0, None)], [Lambertian(curve("sand", 0.3, 0.3, 0.3))])
    renderer = look(scene, noise_wavelength_nm=(450.0, 550.0, 850.0))
    (tile,) = renderer.tiles()
    block = tile.transfer(WL)
    assert tile.noise is not None
    assert tile.noise.k_dir.mean(axis=0) == pytest.approx(block.k_dir, rel=1e-5, abs=1e-9)
    spectra = renderer.scene.materials.spectra(WL)
    spectra[renderer.labels.spectra.index("sand")] = 0.6
    new = tile.transfer(WL, spectra).k_dir
    want = [closed_sun(30, 0, 2, a, 0.6) for a in ABSORPTION]
    assert new == pytest.approx(np.broadcast_to(want, new.shape), rel=5e-3, abs=0)


def test_wp82_a_missing_wavelength_of_water_is_refused_or_noted() -> None:
    """WP-8.2: outside the water's constants a run that needs the wavelength is refused."""
    scene = pool([(2.0, 0, None)], [grey(0.3)])
    (tile,) = look(scene).tiles()
    with pytest.raises(RenderError, match="water"):
        tile.transfer([300.0, 450.0])


def test_wp82_the_rust_loop_leaves_water_to_python() -> None:
    """WP-8.2: a scene with water is listed as unsupported by the Rust loop."""
    scene = pool([(2.0, 0, None)], [grey(0.3)])
    renderer = look(scene)
    assert "water" in rust_loop.UNSUPPORTED_FEATURES
    assert renderer.unsupported == ("water",)
    assert renderer.tracer_name == "python"
    assert any("absorption only" in note for note in renderer.issues)


def test_wp82_parts_below_water_are_noted() -> None:
    scene = pool([(2.0, 0, None)], [grey(0.3)], [((0.0, 0.0, -0.5), (0.2, 0.2, 3.0), 0)])
    assert any("below the water" in note for note in look(scene).issues)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: Water(()), "last zone"),
        (lambda: Water((BottomZone(1.0, 0, rectangle(0, 0, 1, 1)),)), "last zone"),
        (lambda: Water((BottomZone(1.0, 0), BottomZone(2.0, 0))), "only the last"),
        (lambda: Water((BottomZone(-1.0, 0),)), "not negative"),
        (lambda: Water((BottomZone(3.0, 0, rectangle(0, 0, 1, 1)), BottomZone(1.0, 0))), "deeper"),
        (lambda: Water((BottomZone(1.0, 0),), level_m=math.inf), "finite"),
        (
            lambda: Water((BottomZone(1.0, 0),), level_m=1.0, outline=rectangle(0, 0, 1, 1)),
            "must be 0",
        ),
    ],
)
def test_wp82_water_is_checked(make, message: str) -> None:
    with pytest.raises(RenderError, match=message):
        make()


def test_wp82_bottoms_that_cannot_be_are_refused() -> None:
    scene = parts_scene([], [grey(0.3)], grey(0.0))
    with pytest.raises(RenderError, match="not in the scene"):
        with_water(scene, Water((BottomZone(1.0, 7),)))
    wavelength = np.array([400.0, 900.0])
    constants = np.full((24, 2), 0.5)
    metal = Specular("m", wavelength, constants, 0.1)
    with pytest.raises(RenderError, match="matt"):
        with_water(parts_scene([], [metal], grey(0.0)), Water((BottomZone(1.0, 0),)))


def test_wp82_water_at_another_level_without_an_outline() -> None:
    """WP-8.2: everywhere-water sits at its level; the bottom is measured from it."""
    scene = pool([(2.0, 0, None)], [grey(0.3)], level_m=1.5)
    (tile,) = look(scene).tiles()
    assert tile.truth.height_m[0, 0] == pytest.approx(1.5)
    want = [closed_sun(30, 0, 2, a, 0.3) for a in ABSORPTION]
    assert tile.transfer(WL).k_dir[0, 0] == pytest.approx(np.array(want), rel=5e-3, abs=0)


def test_wp82_steps_in_the_bottom_are_each_seen_at_their_depth() -> None:
    """WP-8.2: a step 1 m deep west of x = 0 in a pool 2 m deep, seen from straight above."""
    scene = pool([(1.0, 0, rectangle(-99, -99, 0.0, 99)), (2.0, 0, None)], [grey(0.3)])
    k_dir = image(look(scene, rows=1, cols=4, gsd=0.5))[0]
    for column, depth in ((0, 1.0), (3, 2.0)):
        want = [closed_sun(30, 0, depth, a, 0.3) for a in ABSORPTION]
        assert k_dir[0, column] == pytest.approx(np.array(want), rel=5e-3, abs=0)


def test_wp82_a_sky_brighter_to_one_side_enters_by_its_irradiance() -> None:
    """WP-8.2: a second sky basis, 1 + cos(azimuth) strong: open water mirrors it as it is, and
    what the bottom returns is weighted by the irradiance the basis sends through the surface
    (ADR-0009, 1.3), here computed by a second quadrature. Tolerance 1 %."""
    azimuth = np.radians(10 * np.arange(36) + 5)
    table = [list(1 + 0.8 * np.cos(azimuth))] * 13
    sky = TabulatedSky(0.0, table)
    scene = pool([(2.0, 0, None)], [grey(0.3)])
    camera = Camera(
        1, 1, 0.1, view_zenith_deg=30.0, view_azimuth_deg=90.0, projection="orthographic"
    )
    renderer = Renderer(
        scene, camera, 30.0, 180.0, sky_bases=(IsotropicSky(), sky), settings=settings()
    )
    (tile,) = renderer.tiles()
    block = tile.transfer(WL)
    x, w = np.polynomial.legendre.leggauss(60)
    cos, weight = (x + 1) / 2, w / 2
    phi = np.arange(0.5, 360.0)
    into = np.array([wi * c * (1 - _fresnel(c, N)) for c, wi in zip(cos, weight, strict=True)])
    values = np.array([sky.evaluate(np.full(360, math.degrees(math.acos(c))), phi) for c in cos])
    share = float(into @ values.sum(axis=1) / (into.sum() * 360))
    seen = _fresnel(math.cos(math.radians(30)), N)
    # the mirror of a camera to the east looks west, azimuth 270
    mirrored = float(sky.evaluate(np.array([30.0]), np.array([270.0]))[0])
    below = [closed_sky(30, 2.0, a, 0.3) - seen for a in ABSORPTION]
    want = [seen * mirrored + share * b for b in below]
    assert block.k_sky[1, 0, 0] == pytest.approx(np.array(want), rel=0.01, abs=0)


def test_wp82_a_lit_wall_is_seen_in_the_water() -> None:
    """WP-8.2: the mirrored ray goes on to the wall, which the sun lights: F times its
    radiance ``rho cos(45) / pi``, plus nothing from a black bottom. Sun east, 45 degrees."""
    wall = ((-3.0, 0.0, 1.5), (0.2, 8.0, 3.0), 1)
    scene = pool([(2.0, 0, None)], [grey(0.0), grey(0.6)], [wall])
    renderer = look(
        scene,
        45.0,
        90.0,
        sun=(45.0, 90.0),
        rows=1,
        cols=2,
        gsd=0.05,
        target=(-1.0, 0.0),
        samples_per_pixel=256,
        max_depth=2,
    )
    k_dir = image(renderer)[0]
    want = _fresnel(math.cos(math.radians(45)), N) * 0.6 * math.cos(math.radians(45)) / math.pi
    # one of two angle nodes is taken at random: 256 samples, 3 %
    assert k_dir == pytest.approx(np.full((1, 2, 3), want), rel=0.03, abs=0)


# -- findings of the scientific review ----------------------------------------------------------


def mirror(value: float) -> Specular:
    """A sharp mirror of reflectance ``value`` at every angle."""
    return Specular("mirror", np.array([400.0, 900.0]), np.full((24, 2), value), 0.0)


def mirrored_disc(angle: float, *extra_boxes) -> tuple[Renderer, float]:
    """Camera (east, ``angle`` from nadir) -> polished wall 3 m west -> water -> sun (east, at
    ``angle``); the ray meets the wall 1 m above the water. Returns the renderer and ``R F /
    Omega``: the disc's radiance over its irradiance, seen in water and wall."""
    wall = ((-3.0, 0.0, 5.0), (0.2, 60.0, 10.0), 1)
    scene = pool([(2.0, 0, None)], [grey(0.0), mirror(0.9), grey(0.0)], [wall, *extra_boxes])
    target = -2.9 - math.tan(math.radians(angle))
    renderer = look(
        scene, angle, 90.0, sun=(angle, 90.0), rows=1, cols=1, gsd=0.01, target=(target, 0.0)
    )
    radius = math.radians(renderer.sun_angular_radius_deg)
    solid = 2 * math.pi * (1 - math.cos(radius))
    return renderer, 0.9 * _fresnel(math.cos(math.radians(angle)), N) / solid


@pytest.mark.parametrize("angle", [30.0, 45.0, 60.0, 75.0])
def test_wp82_the_suns_disc_in_water_seen_in_a_mirror(angle: float) -> None:
    """Review H1: the disc after a mirror is ``R F / Omega``, within 2 % (angle nodes), with
    no noise from the choice between mirroring and going below."""
    renderer, want = mirrored_disc(angle)
    assert image(renderer)[0] == pytest.approx(np.full((1, 1, 3), want), rel=0.02, abs=0)


def test_wp82_an_object_hides_the_disc_seen_in_a_mirror() -> None:
    """Review M3: a small black box on the way from the water to the sun, clear of the camera's
    ray to the wall and of the wall's way down: no disc."""
    tan = math.tan(math.radians(45.0))
    box = ((-2.9 + 2 * tan, 0.0, 1.0), (0.2, 0.4, 0.2), 2)
    renderer, _ = mirrored_disc(45.0, box)
    assert np.all(image(renderer)[0] == 0)


@pytest.mark.parametrize("depth", [0.002, 0.02, 0.04])
def test_wp82_a_shallow_bottom_under_strong_absorption(depth: float) -> None:
    """Review H2: centimetres of water at infrared absorptions (12, 126 and 576 m^-1), bottom
    0.4. Tolerance 0.0005 in reflectance, the interpolation in depth."""
    a = (12.0, 126.0, 576.0)
    scene = pool([(depth, 0, None)], [grey(0.4)], optics=optics(a))
    k_dir, _ = image(look(scene, rows=1, cols=1))
    want = [closed_sun(30, 0, depth, v, 0.4) for v in a]
    to_reflectance = math.pi / math.cos(math.radians(30))
    assert k_dir[0, 0] * to_reflectance == pytest.approx(np.array(want) * to_reflectance, abs=5e-4)


def test_wp82_deep_bottoms_are_seen_down_to_325_m_and_no_further() -> None:
    """Review H3: with little absorption a bottom at 300 m shows as the closed form says (not as
    one at 40 m); beyond the last node, 325 m, there is no bottom, and the run says so."""
    a = (0.0002, 0.002, 0.01)
    scene = pool([(300.0, 0, None)], [grey(0.4)], optics=optics(a))
    renderer = look(scene, rows=1, cols=1)
    want = [closed_sun(30, 0, 300.0, v, 0.4) for v in a]
    assert image(renderer)[0][0, 0] == pytest.approx(np.array(want), rel=0.02, abs=1e-6)
    assert not any("no bottom" in note for note in renderer.issues)
    deep = look(pool([(1000.0, 0, None)], [grey(0.4)], optics=optics((0.0, 0.0, 0.0))))
    k_dir, k_sky = image(deep)
    assert np.all(k_dir == 0)
    mirrored = _fresnel(1.0, N)
    assert k_sky == pytest.approx(np.full(k_sky.shape, mirrored), abs=4e-3)
    assert any("no bottom" in note for note in deep.issues)


def test_wp82_a_patch_in_a_dark_lake_does_not_depend_on_the_frame() -> None:
    """Review M1: the same point, a white patch (0.8) in a dark (0.05) lake that absorbs nothing,
    seen in frames of 2 m and 20 m: the closed form ``rho / (1 - s rho)`` in both."""
    patch = rectangle(-1.0, -1.0, 1.0, 1.0)
    scene = pool(
        [(1.0, 0, patch), (1.0, 1, None)],
        [grey(0.8), grey(0.05)],
        optics=optics((0.0, 0.0, 0.0)),
    )
    want = closed_sun(30, 0, 1.0, 0.0, 0.8)
    for side in (8, 80):
        k_dir, _ = image(look(scene, rows=side, cols=side, gsd=0.25, samples_per_pixel=2))
        assert k_dir[side // 2, side // 2] == pytest.approx(np.full(3, want), rel=1e-4, abs=0)


@pytest.mark.parametrize(("view", "bottom"), [(75.0, 0.0), (30.0, 0.8)])
def test_wp82_roulette_of_a_path_through_water_is_made_good(view: float, bottom: float) -> None:
    """Review M3: with roulette from the first bounce, a mirror beside clear water still shows
    ``R`` times the water: the mirrored sky (at 75 degrees, black bottom) and the light from
    below (a white-ish bottom). 2 %, over |z| < 5 of the 2^16 samples' noise (0.6 %)."""
    wall = ((-3.0, 0.0, 5.0), (0.2, 60.0, 10.0), 1)
    clear = optics((0.0, 0.0, 0.0))
    scene = pool([(2.0, 0, None)], [grey(bottom), mirror(0.9)], [wall], optics=clear)
    target = -2.9 - math.tan(math.radians(view))
    renderer = look(
        scene,
        view,
        90.0,
        sun=(30.0, 90.0),
        rows=1,
        cols=1,
        gsd=0.01,
        target=(target, 0.0),
        samples_per_pixel=1 << 16,
        samples_per_batch=1 << 12,
        roulette_from=1,
        roulette_survival=0.5,
    )
    _, k_sky = image(renderer)
    want = 0.9 * closed_sky(view, 2.0, 0.0, bottom)
    assert k_sky[0, 0] == pytest.approx(np.full(3, want), rel=0.03, abs=0)


def test_wp82_a_mirrored_path_takes_both_angle_nodes_after_a_bounce() -> None:
    """Review M3: at 80 degrees the reflectance's two angle nodes differ by about 8 %; a mirror
    beside water over a black bottom shows ``R F`` interpolated between them, within 3 %."""
    angle = 80.0
    wall = ((-3.0, 0.0, 15.0), (0.2, 60.0, 30.0), 1)
    scene = pool([(2.0, 0, None)], [grey(0.0), mirror(0.9)], [wall])
    target = -2.9 - math.tan(math.radians(angle))
    renderer = look(
        scene,
        angle,
        90.0,
        sun=(30.0, 90.0),
        rows=1,
        cols=1,
        gsd=0.01,
        target=(target, 0.0),
        samples_per_pixel=1 << 16,
        samples_per_batch=1 << 12,
    )
    _, k_sky = image(renderer)
    want = 0.9 * _fresnel(math.cos(math.radians(angle)), N)
    assert k_sky[0, 0] == pytest.approx(np.full(3, want), rel=0.03, abs=0)


def test_wp82_a_sky_brighter_overhead_enters_the_water_by_its_weight() -> None:
    """Review M3: a sky basis that varies with zenith (3 overhead, 0.5 at the horizon). Its share
    of a uniform sky's light into water is ``int (1-F) g cos / int (1-F) cos``; 1 % (the
    table is read between its rows, as here)."""
    table = [[3.0 - 2.5 * i / 12] * 36 for i in range(13)]
    sky = TabulatedSky(0.0, table)
    scene = pool([(2.0, 0, None)], [grey(0.3)], optics=optics((0.0, 0.0, 0.0)))
    camera = Camera(1, 1, 0.1, view_zenith_deg=0.0, projection="orthographic")
    renderer = Renderer(
        scene, camera, 30.0, 180.0, sky_bases=(IsotropicSky(), sky), settings=settings()
    )
    (tile,) = renderer.tiles()
    block = tile.transfer(WL)
    x, w = np.polynomial.legendre.leggauss(80)
    cos, weight = (x + 1) / 2, w / 2
    into = np.array([wi * c * (1 - _fresnel(c, N)) for c, wi in zip(cos, weight, strict=True)])
    values = np.array(
        [sky.evaluate(np.array([math.degrees(math.acos(c))]), np.array([0.0]))[0] for c in cos]
    )
    share = float(into @ values / into.sum())
    assert abs(share - 1) > 0.3  # the case tells a weight of 1 apart
    seen = _fresnel(1.0, N)
    mirrored = float(sky.evaluate(np.array([0.0]), np.array([0.0]))[0])
    want = seen * mirrored + share * (closed_sky(0.0, 2.0, 0.0, 0.3) - seen)
    assert block.k_sky[1, 0, 0] == pytest.approx(np.full(3, want), rel=0.01, abs=0)


def test_wp82_the_shadow_of_water_is_that_of_its_surface() -> None:
    """Review M3 and L4: the truth's shadow fraction over water is 1 where a box keeps the sun
    from the surface (1 m up, sun 45 degrees east) and 0 where it does not."""
    box = ((0.0, 0.0, 1.0), (1.0, 1.0, 0.2), 0)
    scene = pool([(2.0, 0, None)], [grey(0.3)], [box])
    for target, want in ((-1.1, 1.0), (1.5, 0.0)):
        (tile,) = look(
            scene, sun=(45.0, 90.0), rows=1, cols=1, gsd=0.05, target=(target, 0.0)
        ).tiles()
        assert tile.truth.shadow_fraction[0, 0] == want


def test_wp82_the_notes_name_the_main_limits() -> None:
    """Review M2: each main limit of the water in a short note of its own."""
    notes = look(pool([(2.0, 0, None)], [grey(0.3)], optics=pure_water(None))).issues
    for words in ("absorption only", "illustrative", "endless", "onto walls", "polarisation"):
        assert sum(words in note for note in notes) == 1, words
    own = look(pool([(2.0, 0, None)], [grey(0.3)])).issues
    assert not any("illustrative" in note for note in own)


def test_wp82_provenance_tells_water_scenes_apart() -> None:
    """Review M5: outline, zone shapes, bottom materials and the sun's disc are recorded."""

    def record(zone, material=0, outline=None, **kw):
        scene = pool(
            [(1.0, material, zone), (2.0, 0, None)],
            [grey(0.3), Lambertian(curve("sand", 0.2, 0.2, 0.2))],
            outline=outline,
        )
        return look(scene, **kw).provenance()["water"]

    base = record(rectangle(0, 0, 1, 1))
    assert base == record(rectangle(0, 0, 1, 1))
    assert base != record(rectangle(0, 0, 2, 1))
    assert base != record(rectangle(0, 0, 1, 1), material=1)
    assert record(rectangle(0, 0, 1, 1), outline=rectangle(-5, -5, 5, 5)) != record(
        rectangle(0, 0, 1, 1), outline=rectangle(-5, -5, 6, 5)
    )
    assert base["sun_angular_radius_deg"] > 0


def test_wp82_what_water_adds_to_a_tile_is_stated() -> None:
    """Review M4: the records of a water pixel and the bytes, which the estimate can call."""
    scene = pool([(2.0, 1, rectangle(-99, -99, 0.0, 99)), (2.0, 0, None)], [grey(0.4), grey(0.2)])
    (tile,) = look(scene, rows=1, cols=1, gsd=1.0).tiles()
    assert len(tile.histories.pixel) <= water_records_per_pixel(2)
    (tile,) = look(pool([(2.0, 0, None)], [grey(0.3)]), rows=1, cols=1).tiles()
    assert len(tile.histories.pixel) <= water_records_per_pixel(1)
    one = water_tile_bytes(1000, n_sky_bases=1, spectra_per_pixel=1, n_wavelengths=100)
    eight = water_tile_bytes(1000, n_sky_bases=8, spectra_per_pixel=1, n_wavelengths=100)
    assert eight > one > 1000 * water_records_per_pixel(1) * 8


def test_wp82_water_constants_reach_beyond_2500_nm_and_are_never_silently_missing() -> None:
    """Review L1: the built-in water has constants to 4000 nm; outside, a run is refused."""
    scene = pool([(2.0, 0, None)], [grey(0.3)], optics=pure_water())
    (tile,) = look(scene).tiles()
    block = tile.transfer([450.0, 2500.0, 2520.0])
    assert np.all(np.isfinite(block.k_dir))
    assert np.all(np.isfinite(block.k_sky))
    with pytest.raises(RenderError, match=r"water.*4100"):
        tile.transfer([450.0, 4100.0])


# -- WP-8.1b: water that scatters -----------------------------------------------------------------


def turbid(b: float = 0.3, a: tuple[float, ...] = ABSORPTION) -> WaterOptics:
    return optics(a).with_scatterer(b, FournierForandPhase())


@pytest.mark.parametrize(("view", "depth"), [(0.0, 2.0), (45.0, 2.0), (30.0, 500.0)])
def test_wp81b_1_the_renderer_shows_the_column(view: float, depth: float) -> None:
    """Criteria 1 and 6: open water is the column behind Fresnel's law, without noise, sun and
    sky, with the path light; 1e-6, and 5e-4 on the reflected sky's angle nodes. 500 m: no
    bottom, the path light alone."""
    water_optics = turbid()
    scene = pool([(depth, 0, None)], [grey(0.3)], optics=water_optics)
    k_dir, k_sky = image(look(scene, view, azimuth=60.0, sun=(30.0, 180.0)))
    column = water_column(water_optics, WL, 30.0)
    zenith = math.radians(view)
    # u = sin(zenith) towards the viewer (azimuth 60), the sun to the south
    along = math.sin(zenith) * -math.cos(math.radians(60.0))
    across = -math.sin(zenith) * math.sin(math.radians(60.0))
    seen = _fresnel(math.cos(zenith), N)
    through = (1 - seen) / N**2
    sun = column.below(SUN, depth, along, across, 0.3)[0]
    sky = column.below(SKY, depth, along, across, 0.3)[0]
    assert k_dir[1, 2] == pytest.approx(through * sun, rel=1e-6, abs=0)
    # the reflected sky is read between the reflectance's angle nodes (ADR-0004)
    assert k_sky[1, 2] == pytest.approx(seen + through * sky, rel=0, abs=5e-4)
    assert np.ptp(k_dir, axis=(0, 1)).max() <= 1e-6 * k_dir.max()
    if depth > 400:
        assert np.all(column.path(SUN, depth, along, across) > 0)


def test_wp81b_2_white_furnace_through_the_renderer() -> None:
    """Criterion 2: no absorption, white bottom, uniform sky: every pixel is 1, 0.5 %."""
    scene = pool([(3.0, 0, None)], [grey(1.0)], optics=turbid(1.0, (0.0, 0.0, 0.0)))
    for view in (0.0, 50.0):
        _, k_sky = image(look(scene, view))
        assert k_sky == pytest.approx(np.ones_like(k_sky), rel=0, abs=0.005), view


def test_wp81b_3_water_that_does_not_scatter_gives_the_same_bytes() -> None:
    """Criterion 3: a scatterer of coefficient 0 changes nothing, to the bit, also seen in a
    mirror (paths after a bounce)."""
    wall = ((-3.0, 0.0, 5.0), (0.2, 60.0, 10.0), 1)

    def render(water_optics: WaterOptics) -> tuple[np.ndarray, np.ndarray]:
        scene = pool([(2.0, 0, None)], [grey(0.3), mirror(0.9)], [wall], optics=water_optics)
        return image(look(scene, 30.0, target=(-3.5, 0.0), samples_per_pixel=16))

    for one, two in zip(render(optics()), render(turbid(0.0)), strict=True):
        assert np.array_equal(one, two)


def test_wp81b_1_path_light_seen_in_a_mirror() -> None:
    """Criterion 1: after a bounce one node of each table is drawn at random: a mirror beside
    turbid water shows R times the water seen from the mirrored side, 3 % (|z| < 5 of the
    noise of 2^16 samples)."""
    wall = ((-3.0, 0.0, 5.0), (0.2, 60.0, 10.0), 1)
    scene = pool([(2.0, 0, None)], [grey(0.1), mirror(0.9)], [wall], optics=turbid(1.0))
    view = 30.0
    target = -2.9 - math.tan(math.radians(view))
    common = {"rows": 1, "cols": 1, "gsd": 0.01, "sun": (30.0, 180.0)}
    mirrored = look(
        scene,
        view,
        90.0,
        target=(target, 0.0),
        samples_per_pixel=1 << 16,
        samples_per_batch=1 << 12,
        **common,
    )
    # far enough east that the ray from the west passes over the wall
    direct = look(scene, view, 270.0, target=(20.0, 0.0), **common)
    for seen, water_itself in zip(image(mirrored), image(direct), strict=True):
        assert seen[0, 0] == pytest.approx(0.9 * water_itself[0, 0], rel=0.03, abs=0)


def test_wp81b_5_a_box_over_the_water_shades_the_path_light() -> None:
    """Criterion 5: the sun on the light scattered in the water is tested where the view ray
    enters: under the shadow of a box, deep water sends up no sunlight."""
    box = ((0.0, 0.0, 1.0), (1.0, 1.0, 0.2), 0)
    scene = pool([(500.0, 0, None)], [grey(0.3)], [box], optics=turbid())
    values = [
        image(look(scene, sun=(45.0, 90.0), rows=1, cols=1, gsd=0.05, target=(x, 0.0)))[0]
        for x in (-1.1, 1.5)
    ]
    assert np.all(values[0] == 0)
    assert np.all(values[1][0, 0] > 0)


def test_wp81b_6_the_records_of_scattering_water() -> None:
    """Criterion 6: the most records of a pixel, with the path light, which the estimate of
    memory can call."""
    scene = pool(
        [(2.0, 1, rectangle(-99, -99, 0.0, 99)), (2.0, 0, None)],
        [grey(0.4), grey(0.2)],
        optics=turbid(),
    )
    (tile,) = look(scene, 40.0, rows=1, cols=1, gsd=1.0).tiles()
    assert len(tile.histories.pixel) <= water_records_per_pixel(2, scatters=True)
    assert water_records_per_pixel(1, scatters=True) == water_records_per_pixel(1) + 80
    clear = water_tile_bytes(1000, 1, 1, 100)
    assert water_tile_bytes(1000, 1, 1, 100, scatters=True) > clear


def test_wp81b_7_a_run_says_what_scattering_water_leaves_out() -> None:
    """Criterion 7 and the run's notes: scattering is in, waves and walls are not; the
    absorption below 700 nm stays marked illustrative; provenance names the scattering."""
    renderer = look(pool([(2.0, 0, None)], [grey(0.3)], optics=pure_water()))
    notes = renderer.issues
    for words in ("it scatters", "no waves or walls", "sideways", "surface only", "illustrative"):
        assert sum(words in note for note in notes) == 1, words
    assert not any("absorption only" in note for note in notes)
    record = renderer.provenance()["water"]
    assert "0.835" in record["phase_functions"][0]
    other = look(pool([(2.0, 0, None)], [grey(0.3)], optics=turbid())).provenance()["water"]
    assert other["optics_sha256"] != record["optics_sha256"]
