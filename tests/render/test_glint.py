"""Sun glint: the disc, smooth mirrors, the flux of a glint and caustic roughening (WP-1.15c).

The oracles are closed forms: a mirror shows ``F`` times the sun's mean radiance; over a sphere
of radius ``r`` seen from one side, the glint summed over the picture is ``F r^2 / 4`` times the
integral of the microfacet distribution, whatever the roughness; a flat mirror throws onto the
floor the sunlight that it intercepts, times ``F``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from tests.render.render_helpers import WL, parts_scene, plane, renders, settings, small_camera
from tests.render.test_specular import GRID, METALS, metal, pane, plate, white

from orss.errors import RenderError
from orss.render import glint
from orss.render.camera import direction_vector
from orss.render.fresnel import fresnel_reflectance
from orss.render.fresnel import slab_reflectance_transmittance as slab
from orss.render.geometry import TriangleMesh
from orss.render.materials import Lambertian, MaterialTable, constant_curve
from orss.render.renderer import Renderer


def _steel():
    return (np.interp(WL, GRID, v) for v in METALS["steel-like"])


def _solid_radiance(radius_deg: float) -> float:
    """Radiance of a uniform disc per unit irradiance facing it, by quadrature of
    ``int cos dOmega`` over the cap."""
    x, w = np.polynomial.legendre.leggauss(32)
    top = math.radians(radius_deg)
    angle = top / 2 * (x + 1)
    return float(1 / (2 * math.pi * np.sum(top / 2 * w * np.cos(angle) * np.sin(angle))))


def test_the_disc_has_the_suns_angular_radius():
    # the solar semi-diameter at 1 AU is 959.6 arcseconds (Astronomical Almanac)
    assert glint.sun_angular_radius_deg(1.0) == pytest.approx(959.6 / 3600, rel=1e-3)
    assert glint.sun_angular_radius_deg(0.983) == pytest.approx(
        glint.sun_angular_radius_deg(1.0) / 0.983, rel=1e-4
    )
    assert glint.disc_radiance_factor(0.2665) == pytest.approx(_solid_radiance(0.2665), rel=1e-9)
    with pytest.raises(RenderError):
        glint.sun_angular_radius_deg(0.0)


@pytest.mark.parametrize("radius_deg", [0.2665, 5.0])
def test_disc_directions_are_uniform_in_solid_angle(radius_deg):
    sun = direction_vector(40.0, 130.0)
    u = np.random.default_rng(np.random.SeedSequence(7)).random((200_000, 2))
    towards = glint.disc_directions(sun, radius_deg, u).astype(np.float64)
    assert np.linalg.norm(towards, axis=1) == pytest.approx(1.0, abs=1e-6)
    # from the chord: an arccos would lose an angle this small
    angle = 2 * np.arcsin(np.linalg.norm(towards - sun, axis=1) / 2)
    top = math.radians(radius_deg)
    # float32 directions: an angle is good to a few 1e-7 rad
    assert angle.max() <= top + 1e-6
    # half the solid angle lies within top / sqrt(2) (small angles)
    assert np.mean(angle < top / math.sqrt(2)) == pytest.approx(0.5, abs=0.006)
    # the mean of a cap is along its axis, (1 + cos R) / 2 long; each component of one
    # direction spreads by about R / 2
    centre = sun * (1 + math.cos(top)) / 2
    assert towards.mean(0) == pytest.approx(centre, abs=5 * top / 2 / math.sqrt(len(u)) + 1e-7)


@pytest.mark.parametrize("offset_deg", [0.0, 0.2, -0.2])
def test_a_flat_mirror_shows_the_suns_radiance_times_fresnel(offset_deg):
    """Exact but for the interpolation between angle nodes (1 % of this metal's ``F``)."""
    n, k = _steel()
    want = fresnel_reflectance(math.cos(math.radians(30.0 + offset_deg)), n, k)
    want = want * _solid_radiance(glint.sun_angular_radius_deg())
    renderer = plate(metal("steel-like", 0.0, WL), view_zenith_deg=30.0 + offset_deg)
    k_dir = next(iter(renderer.tiles())).transfer(WL).k_dir
    assert k_dir == pytest.approx(np.broadcast_to(want, k_dir.shape), rel=0.01)
    assert k_dir.min() > 1000  # thousands of times a matt surface


@pytest.mark.parametrize("offset_deg", [0.3, -0.3, 2.0])
def test_a_flat_mirror_is_dark_beside_the_disc(offset_deg):
    """The mirror direction is ``offset`` from the sun's centre, further than its 0.266."""
    renderer = plate(metal("steel-like", 0.0, WL), view_zenith_deg=30.0 + offset_deg)
    assert next(iter(renderer.tiles())).transfer(WL).k_dir.max() == 0.0


def test_a_flat_pane_adds_its_interior_to_the_mirror():
    cos = math.cos(math.radians(30.0))
    glass = np.full(WL.size, 1.52)
    reflected, through = slab(cos, WL, glass, 0.0, 4.0)
    want = reflected * _solid_radiance(glint.sun_angular_radius_deg())
    want = want + through**2 * 0.2 * cos / math.pi
    renderer = plate(pane(0.0, 0.2, WL), view_zenith_deg=30.0)
    k_dir = next(iter(renderer.tiles())).transfer(WL).k_dir
    assert k_dir == pytest.approx(np.broadcast_to(want, k_dir.shape), rel=0.01)


def test_a_flat_mirror_reflects_a_uniform_sky_by_fresnel():
    n, k = _steel()
    want = fresnel_reflectance(0.5, n, k)
    renderer = plate(metal("steel-like", 0.0, WL), view_zenith_deg=60.0)
    k_sky = next(iter(renderer.tiles())).transfer(WL).k_sky
    assert k_sky[0] == pytest.approx(np.broadcast_to(want, k_sky[0].shape), rel=0.01)


@pytest.mark.parametrize("alpha", [1e-6, 0.005, 0.0099, -0.1, 1.5])
def test_roughness_between_mirror_and_the_lobe_is_refused_with_the_reason(alpha):
    with pytest.raises(RenderError, match="narrow as the sun's disc"):
        MaterialTable([white(alpha)])


def test_a_smooth_surface_needs_a_sun_of_some_size():
    scene = parts_scene([(*plane(2.0, 0.01), [0])], [white(0.0, WL)])
    with pytest.raises(RenderError, match="no point sun"):
        Renderer(scene, small_camera(), 30.0, 180.0, sun_angular_radius_deg=0.0)
    with pytest.raises(RenderError, match=r"\[0, 10\)"):
        Renderer(scene, small_camera(), 30.0, 180.0, sun_angular_radius_deg=-1.0)


# --------------------------------------------------------------------------- flux of a glint

SUN_ZENITH = 40.0
# A radius of 2 degrees, larger than the sun's, so that a few samples in each pixel find a
# mirror's glint.
CAP = 0.35  # rad of normals about the glint's
SPHERE_M = 1.0


def _cap() -> tuple[TriangleMesh, np.ndarray]:
    """A piece of a sphere of radius :data:`SPHERE_M` around the point that mirrors the sun
    into a nadir camera, with exact normals; its matrix puts that point above the origin."""
    half = direction_vector(SUN_ZENITH / 2, 180.0)
    across = np.array([1.0, 0.0, 0.0])
    other = np.cross(half, across)
    rings, around = 48, 96
    theta = np.linspace(0.0, CAP, rings + 1)[1:]
    phi = np.arange(around) * 2 * math.pi / around
    ring = np.sin(theta)[:, None, None] * (
        np.cos(phi)[None, :, None] * across + np.sin(phi)[None, :, None] * other
    )
    normals = np.concatenate(
        [half[None], (np.cos(theta)[:, None, None] * half + ring).reshape(-1, 3)]
    )

    def at(i: int, j: int) -> int:
        return 1 + i * around + j % around

    faces = [(0, at(0, j), at(0, j + 1)) for j in range(around)]
    for i in range(rings - 1):
        for j in range(around):
            faces += [
                (at(i, j), at(i + 1, j), at(i + 1, j + 1)),
                (at(i, j), at(i + 1, j + 1), at(i, j + 1)),
            ]
    index = np.array(faces)
    mesh = TriangleMesh(SPHERE_M * normals, index, normals=normals[index])
    matrix = np.hstack([np.eye(3), (np.array([0.0, 0.0, 2.0]) - SPHERE_M * half)[:, None]])
    return mesh, matrix


def _expected_flux(alpha: float) -> np.ndarray:
    """``F r^2 / 4 int D G1 G1 dOmega`` over the cap, per unit normal irradiance, m^2."""
    n, k = _steel()
    value = fresnel_reflectance(math.cos(math.radians(SUN_ZENITH / 2)), n, k)
    if alpha == 0:
        return value * SPHERE_M**2 / 4
    # in ln(1 + (theta/alpha)^2), which has the lobe's own width
    x, w = np.polynomial.legendre.leggauss(200)
    top = math.log1p((CAP / alpha) ** 2)
    s = top / 2 * (x + 1)
    theta = alpha * np.sqrt(np.expm1(s))
    measure = top / 2 * w * alpha**2 * np.exp(s) / (2 * theta)
    d = alpha**2 / (math.pi * (np.cos(theta) ** 2 * (alpha**2 - 1) + 1) ** 2)
    g = 1.0
    for cos in (math.cos(math.radians(SUN_ZENITH / 2)),) * 2:
        g *= 2 / (1 + math.sqrt(1 + alpha**2 * (1 / cos**2 - 1)))
    return value * SPHERE_M**2 / 4 * g * float(np.sum(2 * math.pi * np.sin(theta) * d * measure))


@pytest.mark.parametrize(
    ("alpha", "radius_deg"),
    [(0.0, 2.0), (0.01, 2.0), (0.02, 2.0), (0.02, 0.0), (0.1, 0.0), (0.1, 2.0)],
)
def test_the_flux_of_a_glint_does_not_depend_on_the_roughness(alpha, radius_deg):
    """Summed over the picture of a curved mirror, which is over all the mirrored directions,
    for a disc and for a point sun (radius 0). 1 % is the node bound of this metal and the flat
    facets of the sphere."""
    mesh, matrix = _cap()
    scene = parts_scene([(mesh, matrix, [0])], [metal("steel-like", alpha, WL)])
    gsd, size = 0.006, 120

    def make(seed: int) -> Renderer:
        return Renderer(
            scene,
            small_camera(size, size, gsd, projection="orthographic"),
            SUN_ZENITH,
            180.0,
            settings=settings(samples_per_pixel=16, seed=seed),
            sun_angular_radius_deg=radius_deg,
        )

    k_dir, _ = renders(make, 8, 170)
    flux = k_dir.sum((1, 2)) * gsd**2
    mean, error = flux.mean(0), flux.std(0, ddof=1) / math.sqrt(len(flux))
    want = _expected_flux(alpha)
    print(f"glint flux alpha={alpha}: {mean / want} +- {error / want}")  # noqa: T201 - the measured numbers
    assert np.all(np.abs(mean - want) <= 0.01 * want + 5 * error), (mean, want, error)
    assert np.all(error <= 0.02 * want)  # the test can see a few per cent


# --------------------------------------------------------------------------- caustics

FLOOR = 0.05  # dark, so that light the mirror sends back and forth adds under 1.5 %
MIRROR_M = 0.5


def _caustic_scene(alpha: float):
    """A vertical mirror facing a sun at 45 degrees throws its light on the floor before it."""
    return parts_scene(
        [(*plane(MIRROR_M, 0.45, rotation=(90.0, 0.0, 0.0)), [0])],
        [metal("steel-like", alpha, WL)],
        ground=Lambertian(constant_curve(FLOOR)),
    )


def _floor_flux(alpha: float, caustic_roughening: bool) -> tuple[np.ndarray, np.ndarray]:
    """What the mirror adds to ``int K_dir dA`` of the floor before it, m^2 sr^-1."""
    size, gsd = 60, 0.1
    scene = _caustic_scene(alpha)

    def make(seed: int) -> Renderer:
        return Renderer(
            scene,
            small_camera(size, size, gsd, projection="orthographic", target_m=(0.0, -3.05, 0.0)),
            45.0,
            180.0,
            settings=settings(
                samples_per_pixel=256, seed=seed, caustic_roughening=caustic_roughening
            ),
        )

    k_dir, _ = renders(make, 8, 171)
    direct = FLOOR * math.cos(math.radians(45.0)) / math.pi
    flux = (k_dir - direct).sum((1, 2)) * gsd**2
    return flux.mean(0), flux.std(0, ddof=1) / math.sqrt(len(flux))


def test_caustic_roughening_keeps_the_light_on_the_floor_nearly():
    """Reflected flux onto the floor: ``rho / pi F A cos 45``. Without roughening the renderer
    is unbiased, shown at ``alpha`` 0.05, where its noise allows it. With it a sharper mirror
    (0.02, traced as 0.1) spreads the light, a few per cent of it beyond the 6 m window."""
    n, k = _steel()
    cos = math.cos(math.radians(45.0))
    want = FLOOR / math.pi * fresnel_reflectance(cos, n, k) * MIRROR_M**2 * cos
    sharp, sharp_error = _floor_flux(0.05, False)
    rough, rough_error = _floor_flux(0.02, True)
    print(f"caustic flux / closed form: sharp {sharp / want} +- {sharp_error / want}")  # noqa: T201 - the measured numbers
    print(f"caustic flux / closed form: rough {rough / want} +- {rough_error / want}")  # noqa: T201 - the measured numbers
    assert np.all(np.abs(sharp - want) <= 0.02 * want + 5 * sharp_error), (sharp, want)
    assert np.all(np.abs(rough - want) <= 0.07 * want + 5 * rough_error), (rough, want)
    assert np.all(rough <= 1.015 * want + 5 * rough_error)  # nothing is made
    assert np.all(sharp_error <= 0.04 * want)
    assert np.all(rough_error <= 0.02 * want)
