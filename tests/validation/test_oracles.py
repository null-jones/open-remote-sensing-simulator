"""Every oracle against hand-worked values and against the brute-force tracer."""

import math
from dataclasses import replace

import numpy as np
import pytest
from validation.l1 import cases, oracles
from validation.l1.checks import run_case, with_sun
from validation.l1.geometry import View, direction
from validation.l1.radiometry import ISOTROPIC, form_factor, gradient_sky
from validation.l1.reference import TracerRenderer

from orss.scene.spec import SceneSpec
from orss.services.specs.documents import dump_text, load_text

GREY = np.array([0.2, 0.5, 0.8])


@pytest.mark.parametrize("case", cases.all_cases(), ids=lambda c: c.name)
def test_scene_documents_survive_a_round_trip(case):
    assert load_text(dump_text(case.scene)) == case.scene


def _label(case):
    return f"{case.name}-{case.scene.sun.solar_zenith_deg:g}-{case.scene.sun.solar_azimuth_deg:g}"


@pytest.mark.parametrize(
    "case",
    [c for c in cases.all_cases() if c.name not in ("white_open_furnace", "ported_sphere")],
    ids=_label,
)
def test_oracle_agrees_with_the_tracer(case):
    """|z| < 5 per pixel and for the image mean; an error of 5% of the peak would be seen."""
    case = case.with_vertices(5)
    # the bright-patch sky on the shaded plate needs more paths for its mean to see 5%
    samples = 150 if case.name == "sloped_receiver" else 60
    results = run_case(
        TracerRenderer(samples=samples), case, np.random.SeedSequence([1, 10, 3]), resolution=0.05
    )
    assert all(r.passed for r in results), "\n".join(map(str, results))


@pytest.mark.slow
@pytest.mark.parametrize("case", cases.all_cases(), ids=_label)
def test_oracle_agrees_with_the_tracer_closely(case):
    if case.name == "white_open_furnace":
        pytest.skip("tested without noise in test_furnace.py")
    case = case.with_vertices(8)
    # as above: seeing 1% of the bright-patch sky on the shaded plate takes more paths
    samples = 4000 if case.name == "sloped_receiver" else 1500
    results = run_case(
        TracerRenderer(samples=samples), case, np.random.SeedSequence([1, 10, 4]), resolution=0.01
    )
    assert all(r.passed for r in results), "\n".join(map(str, results))


@pytest.mark.parametrize("zenith", [0.0, 30.0, 60.0, 80.0])
def test_horizontal_plate_by_hand(zenith):
    oracle = cases.horizontal_plate(zenith).oracle()
    expected = GREY * math.cos(math.radians(zenith)) / math.pi
    assert oracle.k_dir_per_sr[3, 4] == pytest.approx(expected, rel=1e-12)
    assert oracle.k_sky[0, 3, 4] == pytest.approx(GREY, rel=1e-12)
    # A sideways gradient adds nothing to a horizontal surface.
    assert oracle.k_sky[1, 3, 4] == pytest.approx(GREY, rel=1e-10)


def test_tilted_plate_by_hand():
    oracle = cases.tilted_plate(35, 70, 30, 140).oracle()
    cosine = math.cos(math.radians(35)) * math.cos(math.radians(30)) + math.sin(
        math.radians(35)
    ) * math.sin(math.radians(30)) * math.cos(math.radians(70))
    assert oracle.k_dir_per_sr[6, 6] == pytest.approx(GREY * cosine / math.pi, rel=1e-12)
    slope = (1 + math.cos(math.radians(35))) / 2
    assert oracle.k_sky[0, 6, 6] == pytest.approx(GREY * slope, rel=1e-10)
    # Total area: the plate's footprint is 36 cos(35) m2, enlarged by its height below 500 m.
    pixels = oracle.abundance["grey"].sum() * 0.49
    assert pixels == pytest.approx(36 * math.cos(math.radians(35)) * (500 / 496) ** 2, rel=1e-3)


def test_plate_facing_away_from_the_sun_is_black():
    oracle = cases.tilted_plate(70, 70, 60, 250).oracle()
    assert not oracle.k_dir_per_sr.any()
    assert oracle.k_sky[0].max() > 0.1


def test_shadow_edge_lies_where_geometry_puts_it():
    """Sun due west at 45 degrees: the slab (x from -3 to 3, bottom 4 m, top 4.2 m) shades the
    ground from x = 1 to x = 7.2."""
    case = cases.shadow_edge()
    oracle = case.oracle()
    row = 10
    lit = 1 - oracle.shadow_fraction[row]
    edge_columns = case.view.project([[1.0, 0, 0], [7.2, 0, 0]])[:, 0]
    # Everything visible left of the shadow is slab or lit ground; integrate the dark part.
    dark = np.sum(1 - lit)
    slab = case.view.project([[3.0, 0, 4.0]])[0, 0]
    assert dark == pytest.approx(edge_columns[1] - max(edge_columns[0], slab), rel=1e-6)
    right = int(edge_columns[1])
    assert oracle.k_dir_per_sr[row, right - 1].max() == 0.0
    lit_value = GREY * math.cos(math.radians(45)) / math.pi
    assert oracle.k_dir_per_sr[row, right + 1] == pytest.approx(lit_value, rel=1e-12)
    part = edge_columns[1] - right
    assert oracle.k_dir_per_sr[row, right] == pytest.approx(lit_value * (1 - part), rel=1e-9)


def test_umbra_under_the_sky_by_hand():
    """Sky factor of one ground point: 1 minus the underside and the one side it faces."""
    case = cases.shadow_edge()
    oracle = case.oracle()
    column, row = 14, 10
    x, y, _ = case.view.to_plane(np.array([column + 0.5, row + 0.5]), [0, 0, 0.0], [0, 0, 1.0])
    assert x > 3
    z = np.array([0, 0, 1.0])
    under = np.array([[-3.0, -3, 4], [3, -3, 4], [3, 3, 4], [-3, 3, 4]])
    side = np.array([[3.0, -3, 4], [3, 3, 4], [3, 3, 4.2], [3, -3, 4.2]])
    point = np.array([[x, y, 0.0]])
    seen = 1 - form_factor(point, z, under)[0] - form_factor(point, z, side)[0]
    assert oracle.shadow_fraction[row, column] == pytest.approx(1.0, rel=1e-12)
    # The pixel mean differs from its centre by the curvature over a 0.55 m pixel.
    assert oracle.k_sky[0, row, column] == pytest.approx(GREY * seen, rel=2e-3)


def test_quadrature_over_pixels_has_converged():
    for case in (cases.shadow_edge(), cases.oblique_box("ground")):
        coarse = case.oracle()
        fine = oracles.flat_scene(case.scene, case.view, case.wavelength_nm, order=12)
        assert np.abs(coarse.k_sky - fine.k_sky).max() < 1e-5  # the stated bound is 2e-5
    case = cases.sloped_receiver()
    args = (case.scene, case.view, case.wavelength_nm, case.sky)
    fine = oracles.receiver_and_wall(*args, order=5, wall_order=40)
    assert np.abs(case.oracle().k_sky - fine.k_sky).max() < 1e-6
    case = cases.perpendicular_plates()
    fine = oracles.two_plates(case.scene, case.view, case.wavelength_nm, nodes=30, order=7)
    coarse = case.oracle()
    assert np.abs(coarse.k_sky - fine.k_sky).max() < 1e-6
    assert np.abs(coarse.k_dir_per_sr - fine.k_dir_per_sr).max() < 1e-6


@pytest.mark.parametrize(("height", "zenith"), [(4.0, 45.0), (20.0, 30.0)])
def test_penumbra_profile_against_a_sampled_sun_disc(height, zenith):
    radius, count = 0.2666, 400_000
    rng = np.random.default_rng(5)
    r, turn = radius * np.sqrt(rng.random(count)), 2 * math.pi * rng.random(count)
    slope = np.tan(np.radians(zenith + r * np.cos(turn)))  # zenith angle in the sun's plane
    for part in (-0.7, -0.2, 0.0, 0.5):
        width = 2 * math.radians(radius) * height / math.cos(math.radians(zenith)) ** 2
        x = part * width / 2
        # Edge at (0, height); a point x beyond the geometric edge sees rays steeper than it.
        seen = np.mean(height * slope < height * math.tan(math.radians(zenith)) + x)
        expected = cases.sunlit_fraction(x, height, radius, zenith)
        assert seen == pytest.approx(expected, abs=5 * 0.5 / math.sqrt(count) + 0.003)
    assert cases.sunlit_fraction(-width, height, radius, zenith) == 0.0
    assert cases.sunlit_fraction(width, height, radius, zenith) == 1.0


def test_diagonal_pixels_are_exactly_half():
    abundance = cases.diagonal_mixture().oracle().abundance
    for r in range(8):
        for c in range(8):
            expected = 0.5 if r + c == 7 else float(r + c < 7)
            assert abundance["above"][r, c] == pytest.approx(expected, abs=1e-9)


def test_slanted_line_areas_by_hand():
    """A line of slope tan(28) through the centre: trapezium areas right of the centre."""
    abundance = cases.diagonal_mixture(28.0).oracle().abundance["below"]
    slope = math.tan(math.radians(28))
    # Pixel (3, 4) spans x 0..1, y 0..1: below the line lies a triangle of area slope / 2.
    assert abundance[3, 4] == pytest.approx(slope / 2, abs=1e-9)
    # Pixel (3, 5) spans x 1..2: the line crosses y = 1 at x = 1 / slope.
    assert abundance[3, 5] == pytest.approx(1 - (1 / slope - 1) ** 2 * slope / 2, abs=1e-9)


@pytest.mark.parametrize("case", [cases.panel_mosaic(), cases.orientation_scene()])
def test_abundances_add_to_one(case):
    total = sum(case.oracle().abundance.values())
    assert total == pytest.approx(np.ones(total.shape), abs=1e-9)


def test_leaning_box_covers_what_geometry_says():
    """Orthographic view: the top is displaced from the base by H tan(zenith), away from the
    sensor, and the visible area is the sum of face area x cos(angle to the view)."""
    case = cases.oblique_box("box")
    view = case.view.orthographic()
    oracle = case.with_view(view).oracle()
    to_sensor = direction(35, 60)
    turn = math.radians(20)
    east, north = (math.cos(turn), math.sin(turn), 0), (-math.sin(turn), math.cos(turn), 0)
    area = 6 * to_sensor[2] + 12 * abs(to_sensor @ east) + 8 * abs(to_sensor @ north)
    assert oracle.abundance["grey"].sum() * 0.16 == pytest.approx(area, rel=1e-9)
    base, top = view.project([[0, 0, 0.0], [0, 0, 4.0]])
    ground = view.to_plane(np.array([base, top]), [0, 0, 0.0], [0, 0, 1.0])
    away = -direction(90, 60) * 4 * math.tan(math.radians(35))
    assert ground[1] - ground[0] == pytest.approx(away, abs=1e-9)


def test_two_plates_first_bounces_add_up():
    """Energy: with one reflection the plates are alone; each further one adds less."""
    images = [
        cases.perpendicular_plates(n).oracle().k_dir_per_sr.sum(axis=(0, 1)) for n in (1, 2, 3)
    ]
    full = cases.perpendicular_plates().oracle().k_dir_per_sr.sum(axis=(0, 1))
    first, second, third = images
    assert ((second - first) > 0.02 * first).any()
    assert (third > second).all()
    assert (full > third).all()
    assert (full - third < second - first).all()


def test_shaded_floor_glows_with_the_colour_of_the_wall():
    """Second method for the floor's centre: the lit wall's radiance times its form factor,
    exact for two reflections because the wall is then uniform."""
    case = cases.coloured_shadow(vertices=2)
    oracle = case.oracle()
    u, v = case.view.project([0.5, 0.0, 0.5])
    row, column = int(v), int(u)
    centre = case.view.to_plane(np.array([column + 0.5, row + 0.5]), [0, 0, 0.5], [0, 0, 1.0])
    wall = np.array(
        [[-0.25, y, z] for y, z in ((-0.5, 0.75), (0.5, 0.75), (0.5, 1.75), (-0.5, 1.75))]
    )
    factor = form_factor(centre[None], np.array([0, 0, 1.0]), wall)[0]
    wall_radiance = np.array([0.3, 0.8, 0.9]) * math.sin(math.radians(50)) / math.pi
    expected = np.array([0.9, 0.5, 0.2]) * wall_radiance * factor
    # Curvature of the form factor over the 0.1 m pixel.
    assert oracle.k_dir_per_sr[row, column] == pytest.approx(expected, rel=0.01)
    assert cases.coloured_shadow(1).oracle().k_dir_per_sr[row, column].max() == 0.0


def test_a_plate_that_shades_the_other_is_refused():
    case = cases.perpendicular_plates()
    data = case.scene.model_dump()
    data["objects"]["wall"]["transform"] = {
        "translation_m": (1.5, 0.0, 1.5),
        "rotation_deg": (0.0, 0.0, 0.0),
    }
    stacked = replace(case, scene=SceneSpec.model_validate(data))
    with pytest.raises(ValueError, match="not shade each other"):
        stacked.oracle()


def test_a_screen_in_the_wrong_place_is_refused():
    case = cases.coloured_shadow()

    def moved(x, z, material="black"):
        data = case.scene.model_dump()
        data["objects"]["screen"]["transform"]["translation_m"] = (x, 0.0, z)
        data["objects"]["screen"]["material"] = material
        return replace(case, scene=SceneSpec.model_validate(data))

    for x, z, material, message in (
        (3.0, 2.9, "black", "partly in shadow"),
        (3.0, 1.0, "black", "above both plates"),
        (3.0, 2.65, "wall", "must be black"),
        (1.0, 3.0, "black", "hide a plate"),
    ):
        with pytest.raises(ValueError, match=message):
            moved(x, z, material).oracle()


def test_solvers_refuse_scenes_they_cannot_solve():
    grid = cases.WAVELENGTH_NM
    box = cases.oblique_box("box")
    with pytest.raises(ValueError, match="one black box"):
        oracles.flat_scene(box.scene, box.view, grid)
    ground = cases.oblique_box("ground")
    with pytest.raises(ValueError, match="only the isotropic sky"):
        oracles.flat_scene(ground.scene, ground.view, grid, (gradient_sky(0),))
    with pytest.raises(ValueError, match="black ground"):
        oracles.convex_object(ground.scene, ground.view, grid)
    tilted = cases.tilted_plate()
    with pytest.raises(ValueError, match="horizontal"):
        oracles.flat_scene(tilted.scene, tilted.view, grid)
    with pytest.raises(ValueError, match="two planes"):
        oracles.two_plates(tilted.scene, tilted.view, grid)
    plates = cases.perpendicular_plates()
    with pytest.raises(ValueError, match="face the sun"):
        oracles.two_plates(with_sun(plates.scene, 50, 270), plates.view, grid)
    with pytest.raises(ValueError, match="partly in shadow"):
        replace(
            cases.sloped_receiver(), scene=with_sun(cases.sloped_receiver().scene, 17, 270)
        ).oracle()
    data = cases.sloped_receiver().scene.model_dump()
    data["objects"]["wall"]["material"] = "grey"
    grey_wall = SceneSpec.model_validate(data)
    with pytest.raises(ValueError, match="must be black"):
        oracles.receiver_and_wall(grey_wall, View(4, 4, 0.3), grid, (ISOTROPIC,))
    with pytest.raises(ValueError, match="'box' or 'ground'"):
        cases.oblique_box("both")


def test_reflectance_lookup():
    scene = cases.horizontal_plate().scene
    assert oracles.reflectance(scene, "grey", np.array([500.0])) == pytest.approx([0.35], rel=1e-12)
    with pytest.raises(ValueError, match="outside its table"):
        oracles.reflectance(scene, "grey", np.array([350.0]))
