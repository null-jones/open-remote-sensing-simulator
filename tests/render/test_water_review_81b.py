"""Scientific review of WP-8.1b, finding M1: five faults that no water test saw, and no
comparison of the path light off nadir with another code."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pytest
from tests.render import water_mc
from tests.render.render_helpers import WL, settings
from tests.render.test_water import N, grey, image, look, mirror, pool, turbid

from orss.atmosphere.model import IsotropicSky
from orss.atmosphere.sky import TabulatedSky
from orss.render.camera import Camera
from orss.render.fresnel import fresnel_reflectance
from orss.render.renderer import Renderer
from orss.render.water_column import DEPTH_NODES_M, SKY, SUN, WaterOptics, absorbing_column
from orss.render.water_phase import FournierForandPhase, MolecularPhase
from orss.render.water_solver import SolverSettings, scattering_column, water_column

W = np.array([550.0])


def one(a: float, b: float = 0.0, phase=None, n: float = N) -> WaterOptics:
    grid = np.array([400.0, 800.0])
    out = WaterOptics(grid, np.full(2, a), np.full(2, n), np.zeros(2))
    return out if phase is None else out.with_scatterer(b, phase)


@dataclass(frozen=True)
class Mixed:
    """One phase function that is a share of the molecules' and the rest of the particles'."""

    share: float

    def __call__(self, cos_angle):
        molecules, particles = MolecularPhase()(cos_angle), FournierForandPhase()(cos_angle)
        return self.share * molecules + (1 - self.share) * particles

    def at_angle(self, angle_rad):
        molecules = MolecularPhase().at_angle(angle_rad)
        particles = FournierForandPhase().at_angle(angle_rad)
        return self.share * molecules + (1 - self.share) * particles


@pytest.mark.parametrize("phase", [MolecularPhase(), FournierForandPhase()], ids=repr)
def test_review81b_m1_path_light_of_the_sky_in_a_thin_layer_is_single_scattering(phase) -> None:
    """Fault 04. A sky of unit radiance over a layer 2 mm deep with nothing under it: going
    straight up, ``b/2 int_0^1 (1 - F(c)) p(-mu) (1 - exp(-C d (1 + 1/mu))) / (C (1 + 1/mu))
    c / mu dc`` with ``c`` the cosine in air, ``mu`` in water and ``C = a + b``. What is
    scattered twice is below 0.1 % here; 0.2 %."""
    a, b = 0.02, 0.05
    depth = float(DEPTH_NODES_M[np.argmin(np.abs(DEPTH_NODES_M - 0.002))])
    x, w = np.polynomial.legendre.leggauss(400)
    c, weight = (x + 1) / 2, w / 2
    mu = np.sqrt(1 - (1 - c**2) / N**2)
    both = (a + b) * (1 + 1 / mu)
    reached = -np.expm1(-both * depth) / both
    into = 1 - fresnel_reflectance(c, N)
    single = b / 2 * np.sum(weight * into * phase(-mu) * reached * c / mu)
    got = water_column(one(a, b, phase), W, 30.0).path(SKY, depth, 0.0, 0.0)[0, 0]
    assert got == pytest.approx(single, rel=0.002, abs=0)


def test_review81b_m1_two_scatterers_are_one_with_their_mixed_phase_function() -> None:
    """Fault 25: the shares of two scatterers, in the path light and the bottom's."""
    b_water, b_particles = 0.05, 0.4
    two = one(0.1, b_water, MolecularPhase()).with_scatterer(b_particles, FournierForandPhase())
    mixed = one(0.1, b_water + b_particles, Mixed(b_water / (b_water + b_particles)))
    got, want = water_column(two, W, 40.0), water_column(mixed, W, 40.0)
    for channel in (SUN, SKY):
        for u in (0.0, 0.7, -0.7):
            assert got.below(channel, 2.0, u, 0.0, 0.3) == pytest.approx(
                want.below(channel, 2.0, u, 0.0, 0.3), rel=1e-5, abs=0
            )


@pytest.mark.parametrize("n", [1.30, 1.35])
def test_review81b_m1_the_underside_takes_the_waters_own_index(n: float) -> None:
    """Fault 26: with next to no scattering (albedo 1e-3) the solver's share returned by the
    surface and the sky's light on the bottom are the closed form's at that index, 0.3 %."""
    water = one(0.1, 1e-4, MolecularPhase(), n=n)
    got, want = water_column(water, W, 30.0), absorbing_column(water, W, 30.0)
    for depth in (0.0, 1.0, 5.0):
        i = int(np.argmin(np.abs(DEPTH_NODES_M - depth)))
        assert got.s[i] == pytest.approx(want.s[i], rel=0.003, abs=0), depth
        assert got.b_z[SKY, i, 0] == pytest.approx(want.b_z[SKY, i, 0], rel=0.003, abs=0), depth


def test_review81b_m1_the_path_light_takes_the_weight_of_each_sky() -> None:
    """Fault 19: a sky 3 times brighter overhead than the mean and 0.5 at the horizon sends
    into the water ``int (1-F) g c / int (1-F) c`` of what a uniform sky does, over water too
    deep for a bottom; 1 % as the reflected sky is read between its rows."""
    table = [[3.0 - 2.5 * i / 12] * 36 for i in range(13)]
    sky = TabulatedSky(0.0, table)
    scene = pool([(500.0, 0, None)], [grey(0.3)], optics=turbid(1.0, (0.01, 0.01, 0.01)))
    camera = Camera(1, 1, 0.1, view_zenith_deg=0.0, projection="orthographic")
    renderer = Renderer(
        scene, camera, 30.0, 180.0, sky_bases=(IsotropicSky(), sky), settings=settings()
    )
    (tile,) = renderer.tiles()
    block = tile.transfer(WL)
    x, w = np.polynomial.legendre.leggauss(80)
    cos, weight = (x + 1) / 2, w / 2
    into = weight * cos * (1 - fresnel_reflectance(cos, N))
    degrees = np.degrees(np.arccos(cos))
    share = float(into @ sky.evaluate(degrees, np.zeros_like(degrees)) / into.sum())
    assert abs(share - 1) > 0.3  # the case tells a weight of 1 apart
    seen = float(fresnel_reflectance(1.0, N))
    mirrored = float(sky.evaluate(np.array([0.0]), np.array([0.0]))[0])
    glow = block.k_sky[0, 0, 0] - seen
    assert np.all(glow > 0.005)
    assert block.k_sky[1, 0, 0] == pytest.approx(seen * mirrored + share * glow, rel=0.01, abs=0)


def test_review81b_m1_a_box_shades_the_path_light_seen_in_a_mirror() -> None:
    """Fault 27: a mirror beside deep turbid water shows the water at x = -2.32 m; a box whose
    shadow lies there, and which the view does not pass through, takes the sunlight from it."""
    wall = ((-3.0, 0.0, 5.0), (0.2, 60.0, 10.0), 1)
    view = 30.0
    target = -2.9 - math.tan(math.radians(view))
    entry = -2.9 + (-2.9 - target)
    # sun from the south, 30 degrees from the zenith: 1 m up, the box's shadow is 0.58 m north
    box = ((entry, -math.tan(math.radians(30.0)), 1.0), (0.4, 0.4, 0.2), 0)
    seen = []
    for boxes in ([wall], [wall, box]):
        scene = pool([(500.0, 0, None)], [grey(0.1), mirror(0.9)], boxes, optics=turbid(1.0))
        renderer = look(
            scene,
            view,
            90.0,
            sun=(30.0, 180.0),
            rows=1,
            cols=1,
            gsd=0.01,
            target=(target, 0.0),
            samples_per_pixel=256,
        )
        seen.append(image(renderer)[0][0, 0])
    assert np.all(seen[0] > 0)
    assert np.all(seen[1] == 0)


VIEWS = ((0.8, 0.0), (-0.8, 0.0), (0.0, 0.8), (0.5, -0.5))


@dataclass(frozen=True)
class HenyeyGreenstein:
    """A forward-peaked function whose Monte Carlo has a usable variance, unlike Fournier and
    Forand's, whose local estimate off nadir is heavy-tailed."""

    g: float

    def at_angle(self, angle_rad):
        return self(np.cos(angle_rad))

    def __call__(self, cos_angle):
        g = self.g
        return (1 - g * g) / (1 + g * g - 2 * g * np.asarray(cos_angle)) ** 1.5


def test_review81b_m1_path_light_off_nadir_against_an_independent_monte_carlo() -> None:
    """Criterion 1 off nadir: turbid water 2 m deep over a black bottom, particles peaked
    forward (Henyey-Greenstein, g = 0.6), sun 40 degrees. |z| < 5 against 8 independent runs,
    and 2 %."""
    a, b, depth = 0.2, 1.0, 2.0
    phase = HenyeyGreenstein(0.6)
    seeds = np.random.SeedSequence(20261224).spawn(8)
    args = (a, b, phase.at_angle, 40.0, N, depth, 0.0, [0.0], 40_000)
    runs = np.array([water_mc.run(*args, seed, VIEWS).lu_view[0] for seed in seeds])
    mean, error = runs.mean(axis=0), runs.std(axis=0, ddof=1) / math.sqrt(len(seeds))
    column = water_column(one(a, b, phase), W, 40.0)
    got = np.array([column.path(SUN, depth, *view)[0, 0] for view in VIEWS])
    assert np.all(np.abs(got - mean) < 5 * error), (got / mean - 1, error / mean)
    assert got == pytest.approx(mean, rel=0.02, abs=0)


def test_review81b_l1_an_opaque_wavelength_does_not_change_the_others() -> None:
    """Finding L1: a = 1e4 m^-1 beside clear water changes the others by less than 1e-4."""
    grid = np.array([500.0, 600.0, 700.0])
    water = WaterOptics(grid, np.array([0.05, 0.3, 1e4]), np.full(3, N), np.zeros(3))
    water = water.with_scatterer(10.0, MolecularPhase())
    together = scattering_column(water, grid, 30.0)
    alone = scattering_column(water, grid[:2], 30.0)
    for name in ("p_sun", "p_sky", "b_z", "s"):
        np.testing.assert_allclose(
            getattr(together, name)[..., :2], getattr(alone, name), rtol=1e-4, err_msg=name
        )


def test_review81b_l2_light_from_a_bottom_that_is_all_but_gone_is_not_negative() -> None:
    """Finding L2: the cubic between depth nodes dips below 0 where nothing is left."""
    column = absorbing_column(one(3.0), W, 30.0)
    depths = np.linspace(0.01, 320.0, 4000)
    assert np.all(column.below(SUN, depths, 0.0, 0.0, 1.0) >= 0)


def test_review81b_speed_threads_give_the_same_bytes() -> None:
    """Blocks of wavelengths solved side by side: the same bytes for any number of threads."""
    grid = np.linspace(400.0, 800.0, 5)
    water = WaterOptics(grid, np.array([0.01, 0.05, 0.5, 5.0, 50.0]), np.full(5, N), np.zeros(5))
    water = water.with_scatterer(0.3, FournierForandPhase())
    settings_ = SolverSettings(nodes=8, modes=2)
    one_thread = scattering_column(water, grid, 30.0, settings_, threads=1)
    four = scattering_column(water, grid, 30.0, settings_, threads=4)
    for name in ("p_sun", "p_sky", "b_z", "b_x", "s"):
        assert np.array_equal(getattr(one_thread, name), getattr(four, name)), name
