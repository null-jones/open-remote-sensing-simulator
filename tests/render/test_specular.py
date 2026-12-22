"""Fresnel surfaces in the path tracer (WP-1.15b).

Energy is proved by quadrature of the directional albedo of the very terms the renderer records
(:func:`orss.render.specular.terms`), and renders only have to agree with that quadrature. All
statistical tests have bounded sample weights (a uniform or a capped sky, or ``alpha >= 0.3``
where a diffuse-to-glossy-to-sun path could be heavy-tailed), so their variance is finite; a
point sun on a flat plate seen with parallel rays has no randomness at all.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from tests.render.render_helpers import (
    WL,
    curve,
    parts_scene,
    plane,
    renders,
    settings,
    small_camera,
)

from orss.atmosphere.model import IsotropicSky
from orss.errors import RenderError
from orss.render import specular
from orss.render.camera import direction_vector
from orss.render.fresnel import fresnel_reflectance, node_reflectance, node_slab
from orss.render.fresnel import slab_reflectance_transmittance as slab
from orss.render.glint import sun_angular_radius_deg
from orss.render.materials import (
    Curve,
    Gloss,
    Lambertian,
    MaterialTable,
    Specular,
    constant_curve,
)
from orss.render.optical_constants import SODA_LIME_GLASS
from orss.render.renderer import Renderer

GRID = np.array([400.0, 550.0, 1000.0, 1650.0, 2500.0])
#: test values, not data: an aluminium-like, a steel-like and a good conductor
METALS = {
    "aluminium-like": ([0.5, 0.9, 1.4, 1.7, 3.3], [4.9, 6.6, 9.5, 16.0, 25.0]),
    "steel-like": ([1.5, 2.1, 3.7, 4.8, 5.9], [2.8, 3.7, 5.2, 6.6, 8.5]),
    "silver-like": ([0.17, 0.12, 0.2, 0.5, 1.2], [2.0, 3.3, 7.0, 11.0, 17.0]),
}


def metal(name: str, alpha: float, grid: np.ndarray = GRID) -> Specular:
    n, k = (np.interp(grid, GRID, v) for v in METALS[name])
    return Specular(f"{name}-{alpha}", grid, node_reflectance(n, k), alpha)


def white(alpha: float, grid: np.ndarray = GRID) -> Specular:
    """``F = 1`` everywhere."""
    return Specular(f"white-{alpha}", grid, np.ones((24, grid.size)), alpha)


def pane(
    alpha: float, inside: float, grid: np.ndarray = GRID, n: float = 1.52, k: float = 0.0
) -> Specular:
    r, t = node_slab(grid, n, k, 4.0)
    return Specular(f"pane-{n}-{k}-{alpha}-{inside}", grid, r, alpha, t, constant_curve(inside))


def table_of(material: Specular) -> tuple[MaterialTable, np.ndarray]:
    table = MaterialTable([material])
    return table, table.spectra(material.wavelength_nm)


def _value(spectra: np.ndarray, symbols: np.ndarray, weight: np.ndarray) -> np.ndarray:
    out = np.repeat(weight[:, None], spectra.shape[1], axis=1)
    for column in symbols.T:
        used = column >= 0
        out[used] *= spectra[column[used]]
    return out


def bsdf_cos(table, spectra, wo: np.ndarray, wi: np.ndarray, which=slice(None)) -> np.ndarray:
    """``f cos_i`` of material 0 about +z, ``(n, W)``, summed from the recorded terms."""
    count = len(wi)
    wo = np.broadcast_to(wo, (count, 3))
    normal = np.broadcast_to([0.0, 0.0, 1.0], (count, 3))
    material = np.zeros(count, np.int64)
    found = specular.terms(table, material, normal, wo, wi, wo[:, 2])
    return sum(_value(spectra, s, w) for s, w in found[which])


def albedo(table, spectra, mu_o: float, n_h: int = 600) -> np.ndarray:
    """Directional albedo: the lobe over a grid of GGX half vectors (Walter et al. 2007,
    eqs. 35, 36), the rest over a cosine-weighted grid. Neither is the renderer's sampler."""
    wo = np.array([math.sqrt(1 - mu_o**2), 0.0, mu_o])
    a = float(table.alpha[0])
    # points clustered at both ends: at small alpha the light lost below the horizon comes
    # from the last few thousandths of the first number
    x, w = np.polynomial.legendre.leggauss(n_h)
    s = (x + 1) / 2
    u, weight_u = s * s * (3 - 2 * s), w / 2 * 6 * s * (1 - s)
    n_phi = n_h // 2
    phi = (np.arange(n_phi) + 0.5) * 2 * math.pi / n_phi
    u_, phi_ = (x.ravel() for x in np.meshgrid(u, phi, indexing="ij"))
    weight = np.repeat(weight_u, n_phi) / n_phi
    cos_h = np.sqrt((1 - u_) / (1 + (a**2 - 1) * u_))
    sin_h = np.sqrt(1 - cos_h**2)
    h = np.stack([sin_h * np.cos(phi_), sin_h * np.sin(phi_), cos_h], axis=1)
    o_h = h @ wo
    wi = 2 * o_h[:, None] * h - wo
    d = a**2 / (math.pi * (cos_h**2 * (a**2 - 1) + 1) ** 2)
    keep = (o_h > 0) & (wi[:, 2] > 0)
    pdf = d[keep] * cos_h[keep] / (4 * o_h[keep])
    lobe = (
        bsdf_cos(table, spectra, wo, wi[keep], slice(0, 2)) * (weight[keep] / pdf)[:, None]
    ).sum(0)
    # these terms depend on cos_i only, and peak near grazing: a fine grid in cos^2
    u2 = (np.arange(20_000) + 0.5) / 20_000
    mu = np.sqrt(1 - u2)
    wi = np.stack([np.sqrt(u2), np.zeros_like(u2), mu], axis=1)
    rest = (bsdf_cos(table, spectra, wo, wi, slice(2, None)) * (math.pi / mu)[:, None]).mean(0)
    return lobe + rest


ANGLES = [0.0, 30.0, 60.0, 75.0, 85.0, 89.0]
ALPHAS = [0.01, 0.05, 0.2, 0.5, 1.0]


@pytest.mark.parametrize("alpha", ALPHAS)
def test_no_surface_returns_more_than_it_receives(alpha):
    """Coordinator's criterion: albedo <= 1 + 0.001 over angle, roughness and wavelength.

    The panes have the brightest interior there is, so that a rough pane, whose lobe averages
    ``R`` over microfacets while the interior uses the surface normal, is at its worst.
    """
    materials = [metal(name, alpha) for name in METALS]
    materials += [pane(alpha, 1.0, n=n) for n in (1.3, 1.52, 2.4)]
    materials += [pane(alpha, 0.05), pane(alpha, 1.0, k=1e-5)]
    for material in materials:
        table, spectra = table_of(material)
        for angle in ANGLES:
            found = albedo(table, spectra, math.cos(math.radians(angle)), 300)
            assert found.max() <= 1.001, (material.key, angle, found)
            assert found.min() >= 0


@pytest.mark.parametrize("alpha", ALPHAS)
def test_white_furnace_by_quadrature(alpha):
    """``F = 1``: the two parts add to 1, less the margin of 0.001 on the tabulated albedo."""
    table, spectra = table_of(white(alpha))
    for angle in ANGLES:
        found = albedo(table, spectra, math.cos(math.radians(angle)))
        assert found == pytest.approx(np.full(GRID.size, 0.999), abs=0.0015), angle


@pytest.mark.parametrize(
    "material",
    [metal("aluminium-like", 0.3), metal("steel-like", 0.05), pane(0.02, 0.4), pane(0.6, 1.0)],
    ids=["aluminium", "steel", "sharp-pane", "rough-pane"],
)
def test_the_bsdf_is_reciprocal(material):
    table, spectra = table_of(material)
    rng = np.random.default_rng(np.random.SeedSequence(151))
    for _ in range(200):
        pair = rng.normal(size=(2, 3))
        pair[:, 2] = np.abs(pair[:, 2]) + 0.05
        wo, wi = pair / np.linalg.norm(pair, axis=1, keepdims=True)
        there = bsdf_cos(table, spectra, wo, wi[None])[0] / wi[2]
        back = bsdf_cos(table, spectra, wi, wo[None])[0] / wo[2]
        assert there == pytest.approx(back, rel=1e-6, abs=1e-12)


def test_light_from_below_gives_nothing():
    table, spectra = table_of(pane(0.3, 0.5))
    wo = np.array([0.0, 0.0, 1.0])
    assert not bsdf_cos(table, spectra, wo, np.array([[0.6, 0.0, -0.8]])).any()


@pytest.mark.parametrize(
    "material",
    [metal("aluminium-like", 0.01), metal("steel-like", 0.4), white(1.0), pane(0.05, 0.7)],
    ids=["sharp-metal", "rough-metal", "white", "pane"],
)
@pytest.mark.parametrize("angle", [0.0, 70.0])
def test_sampled_directions_give_the_albedo(material, angle):
    """The tracer's sampler and weights, with the spectra of each chosen term, average to the
    quadrature. Weights are bounded, so the z-score holds at every roughness."""
    table, spectra = table_of(material)
    mu = math.cos(math.radians(angle))
    wo = np.array([math.sqrt(1 - mu**2), 0.0, mu])
    means = []
    count = 50_000
    for seed in np.random.SeedSequence([152, int(angle)]).spawn(8):
        rng = np.random.default_rng(seed)
        u, v = rng.random((count, 3)), rng.random((count, 3))
        r, phi = np.sqrt(u[:, 0]), 2 * math.pi * u[:, 1]
        cosine = np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(1 - u[:, 0])], axis=1)
        _, symbols, factor, _ = specular.sample(
            table,
            np.zeros(count, np.int64),
            np.broadcast_to([0.0, 0.0, 1.0], (count, 3)),
            np.broadcast_to(wo, (count, 3)),
            np.full(count, mu),
            u,
            cosine,
            v,
        )
        means.append(_value(spectra, symbols, factor).mean(0))
    means = np.array(means)
    error = means.std(0, ddof=1) / math.sqrt(len(means))
    want = albedo(table, spectra, mu)
    # 3e-4: the error of the quadrature itself
    assert np.all(np.abs(means.mean(0) - want) <= 5 * error + 3e-4), (means.mean(0), want, error)


def test_each_material_is_sampled_by_its_own_tables():
    """The second of two materials whose energy lobes have very different shapes: its samples,
    weighted by its densities, must still average to its own albedo."""
    materials = [metal("steel-like", 0.05), metal("aluminium-like", 1.0)]
    table = MaterialTable(materials)
    spectra = table.spectra(GRID)
    wo = np.array([0.6, 0.0, 0.8])
    count = 50_000
    means = []
    for seed in np.random.SeedSequence(158).spawn(8):
        rng = np.random.default_rng(seed)
        u, v = rng.random((count, 3)), rng.random((count, 3))
        r, phi = np.sqrt(u[:, 0]), 2 * math.pi * u[:, 1]
        cosine = np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(1 - u[:, 0])], axis=1)
        _, symbols, factor, _ = specular.sample(
            table,
            np.ones(count, np.int64),
            np.broadcast_to([0.0, 0.0, 1.0], (count, 3)),
            np.broadcast_to(wo, (count, 3)),
            np.full(count, 0.8),
            u,
            cosine,
            v,
        )
        means.append(_value(spectra, symbols, factor).mean(0))
    means = np.array(means)
    error = means.std(0, ddof=1) / math.sqrt(len(means))
    alone = table_of(materials[1])
    want = albedo(*alone, 0.8)
    assert np.all(np.abs(means.mean(0) - want) <= 5 * error + 3e-4), (means.mean(0), want, error)


# --------------------------------------------------------------------------- renders


def plate(material, seed=0, samples=64, sun=30.0, sky=(), **camera) -> Renderer:
    scene = parts_scene([(*plane(200.0, 0.01), [0])], [material])
    kwargs = {"sky_bases": sky} if sky else {}
    camera = {"projection": "orthographic", **camera}
    return Renderer(
        scene,
        small_camera(4, 4, **camera),
        sun,
        180.0,
        settings=settings(samples_per_pixel=samples, seed=seed),
        **kwargs,
    )


def mean_and_error(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return values.mean(0), values.std(0, ddof=1) / math.sqrt(len(values))


@pytest.mark.parametrize("alpha", [0.05, 0.2, 0.5, 1.0])
@pytest.mark.parametrize("kind", ["white", "steel", "pane"])
def test_a_plate_under_a_uniform_sky_agrees_with_the_quadrature(kind, alpha):
    material = {
        "white": white(alpha, WL),
        "steel": metal("steel-like", alpha, WL),
        "pane": pane(alpha, 1.0, WL),
    }[kind]
    table, spectra = table_of(material)
    for angle in (0.0, 45.0, 75.0):
        _, k_sky = renders(
            lambda seed, a=angle: plate(material, seed, view_zenith_deg=a), 8, 153 + int(angle)
        )
        mean, error = mean_and_error(k_sky[:, 0].mean((1, 2)))
        want = albedo(table, spectra, math.cos(math.radians(angle)))
        assert np.all(np.abs(mean - want) <= 5 * error + 5e-4), (angle, mean, want, error)


@pytest.mark.parametrize("angle", [0.0, 60.0])
def test_the_smoothest_surfaces_reflect_a_uniform_sky_by_fresnel(angle):
    """``alpha = 0.01``: the smooth limit, against exact Fresnel and the exact slab.

    0.005 is the node bound (0.004) and the albedo table's margin."""
    mu = math.cos(math.radians(angle))
    n, k = (np.interp(WL, GRID, v) for v in METALS["aluminium-like"])
    _, k_sky = renders(
        lambda seed: plate(metal("aluminium-like", 0.01, WL), seed, view_zenith_deg=angle), 4, 154
    )
    assert k_sky[:, 0].mean((0, 1, 2)) == pytest.approx(fresnel_reflectance(mu, n, k), abs=0.005)
    # a pane adds what the sky puts into its interior: rho T(view) 2 int T(mu) mu dmu
    x, w = np.polynomial.legendre.leggauss(200)
    x, w = (x + 1) / 2, w / 2
    hemispherical = 2 * np.sum(w * x * slab(x, 550.0, 1.52, 0.0, 4.0)[1])
    reflected, through = slab(mu, 550.0, 1.52, 0.0, 4.0)
    # light goes back and forth between the interior and the pane's inner face
    inner = 2 * np.sum(w * x * slab(x, 550.0, 1.52, 0.0, 4.0)[0])
    want = reflected + 0.3 * through * hemispherical / (1 - 0.3 * inner)
    _, k_sky = renders(
        lambda seed: plate(pane(0.01, 0.3, WL), seed, samples=256, view_zenith_deg=angle), 4, 155
    )
    assert k_sky[:, 0].mean((0, 1, 2)) == pytest.approx(np.full(3, want), abs=0.005)


def _lobe(alpha: float, wo: np.ndarray, wi: np.ndarray) -> tuple[float, float]:
    """``(D G / (4 cos_o), cos of the angle to the microfacet normal)``."""
    h = (wo + wi) / np.linalg.norm(wo + wi)
    d = alpha**2 / (math.pi * (h[2] ** 2 * (alpha**2 - 1) + 1) ** 2)
    g = 1.0
    for c in (wo[2], wi[2]):
        g *= 2 / (1 + math.sqrt(1 + alpha**2 * (1 / c**2 - 1)))
    return d * g / (4 * wo[2]), float(wo @ h)


def _disc(sun: np.ndarray, radius_deg: float):
    """Directions and weights (sum 1) that average a function over the disc, uniform in solid
    angle: Gauss-Legendre in ``cos``, equal steps in azimuth."""
    x, w = np.polynomial.legendre.leggauss(24)
    top = math.cos(math.radians(radius_deg))
    cos = (1 + top) / 2 + (1 - top) / 2 * x
    phi = (np.arange(48) + 0.5) * 2 * math.pi / 48
    across = np.array([1.0, 0.0, 0.0]) if abs(sun[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    a = np.cross(across, sun)
    a /= np.linalg.norm(a)
    b = np.cross(sun, a)
    for c, weight in zip(cos, w / 2, strict=True):
        s = math.sqrt(1 - c**2)
        for angle in phi:
            yield c * sun + s * (math.cos(angle) * a + math.sin(angle) * b), weight / len(phi)


@pytest.mark.parametrize("alpha", [0.02, 0.1])
@pytest.mark.parametrize("view_zenith_deg", [30.0, 31.0, 33.0])
def test_the_sun_on_a_flat_facet(alpha, view_zenith_deg):
    """The disc of a sun at 30 degrees, the camera on and beside the mirror direction: the lobe
    averaged over the disc. 1.5 % is the node bound over a metal's reflectance, the energy lobe
    and 0.2 % for disc sampling."""
    wo, sun = direction_vector(view_zenith_deg, 0.0), direction_vector(30.0, 180.0)
    n, k = (np.interp(WL, GRID, v) for v in METALS["steel-like"])
    glass = np.full(WL.size, 1.52)
    want_metal = np.zeros(WL.size)
    want_pane = np.zeros(WL.size)
    for wi, weight in _disc(sun, sun_angular_radius_deg()):
        value, cos_d = _lobe(alpha, wo, wi)
        want_metal += weight * value * fresnel_reflectance(cos_d, n, k)
        inside = (
            0.2
            * slab(wo[2], WL, glass, 0.0, 4.0)[1]
            * slab(wi[2], WL, glass, 0.0, 4.0)[1]
            * wi[2]
            / math.pi
        )
        want_pane += weight * (value * slab(cos_d, WL, glass, 0.0, 4.0)[0] + inside)
    for material, want, rel in (
        (metal("steel-like", alpha, WL), want_metal, 0.015),
        (pane(alpha, 0.2, WL), want_pane, 0.04),
    ):
        k_dir, _ = renders(
            lambda seed, m=material: plate(m, seed, view_zenith_deg=view_zenith_deg), 8, 160
        )
        mean, error = mean_and_error(k_dir.mean((1, 2)))
        assert np.all(np.abs(mean - want) <= rel * want + 5 * error + 0.003), (mean, want, error)


class Spot:
    """A dim sky with a bright disc of radius 5 degrees where a mirror at 30 degrees looks."""

    name = "spot"

    def evaluate(self, zenith_deg, azimuth_deg):
        zenith, azimuth = np.broadcast_arrays(np.radians(zenith_deg), np.radians(azimuth_deg))
        direction = np.stack(
            [np.sin(zenith) * np.sin(azimuth), np.sin(zenith) * np.cos(azimuth), np.cos(zenith)],
            axis=-1,
        )
        near = direction @ direction_vector(30.0, 180.0) > math.cos(math.radians(5.0))
        return np.where(near, 20.0, 0.1)

    def to_spec(self):
        return {}


@pytest.mark.parametrize("alpha", [0.05, 0.3])
def test_a_bright_spot_in_the_sky_with_light_and_lobe_sampling(alpha):
    """Next-event estimation of the sky is on (two bases). Quadrature over the whole
    hemisphere, fine enough for the spot."""
    material = metal("steel-like", alpha, WL)
    table, spectra = table_of(material)
    wo_world = direction_vector(30.0, 0.0)
    mu = (np.arange(1500) + 0.5) / 1500
    phi = (np.arange(1440) + 0.5) * 2 * math.pi / 1440
    want = np.zeros(len(WL))
    for p in phi:
        s = np.sqrt(1 - mu**2)
        wi = np.stack([s * math.sin(p), s * math.cos(p), mu], axis=1)  # east, north, up
        light = Spot().evaluate(np.degrees(np.arccos(mu)), math.degrees(p))
        want += (bsdf_cos(table, spectra, wo_world, wi) * light[:, None]).sum(0)
    want *= (2 * math.pi / 1440) / 1500
    _, k_sky = renders(
        lambda seed: plate(
            material, seed, samples=256, sky=(IsotropicSky(), Spot()), view_zenith_deg=30.0
        ),
        8,
        156,
    )
    mean, error = mean_and_error(k_sky[:, 1].mean((1, 2)))
    # 0.3 %: the quadrature at the edge of the spot
    assert np.all(np.abs(mean - want) <= 5 * error + 3e-3 * want), (mean, want, error)


def test_two_facing_plates_are_reciprocal():
    """A rough metal floor and wall on black ground: the light they send from the sun into the
    camera, summed over the image area, is the same with sun and camera swapped. ``alpha`` 0.3,
    so that the floor-to-wall-to-sun paths have no heavy tail."""
    materials = [metal("steel-like", 0.3, WL), metal("aluminium-like", 0.3, WL)]
    scene = parts_scene(
        [(*plane(3.0, 0.01), [0]), (*plane(3.0, 1.5, rotation=(0, 90, 0), at=(-1.5, 0)), [1])],
        materials,
    )

    def total(view: float, sun: float, entropy: int) -> np.ndarray:
        def make(seed: int) -> Renderer:
            camera = small_camera(
                40,
                40,
                gsd=0.25,
                view_zenith_deg=view,
                view_azimuth_deg=90.0,
                projection="orthographic",
            )
            s = settings(samples_per_pixel=64, seed=seed)
            return Renderer(scene, camera, sun, 90.0, settings=s)

        k_dir, _ = renders(make, 8, entropy)
        return k_dir.sum((1, 2))

    a, b = total(20.0, 50.0, 157), total(50.0, 20.0, 158)
    error = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
    assert np.all(np.abs(a.mean(0) - b.mean(0)) <= 5 * error), (a.mean(0), b.mean(0), error)
    assert np.all(error < 0.02 * a.mean(0))  # the comparison could see a few per cent


def test_a_closed_white_groove_keeps_the_light():
    """Many reflections between white plates under a uniform sky: each loses 0.001."""
    material = white(0.3, WL)
    scene = parts_scene(
        [
            (*plane(4.0, 1.0, rotation=(0, 90, 0), at=(-0.5, 0)), [0]),
            (*plane(4.0, 1.0, rotation=(0, -90, 0), at=(0.5, 0)), [0]),
        ],
        [material],
        ground=material,
    )

    def make(seed: int) -> Renderer:
        camera = small_camera(4, 4, gsd=0.2, projection="orthographic")
        s = settings(samples_per_pixel=256, max_depth=40, seed=seed)
        return Renderer(scene, camera, 30.0, 180.0, settings=s)

    _, k_sky = renders(make, 8, 159)
    mean, error = mean_and_error(k_sky[:, 0].mean((1, 2)))
    assert np.all(mean <= 1.0 + 5 * error)
    assert np.all(mean >= 0.985 - 5 * error), mean


def test_an_unused_fresnel_material_changes_no_byte():
    """Plain scenes are traced with the same numbers and the same history keys."""
    plain = [
        Lambertian(curve("a", 0.2, 0.3, 0.4)),
        Gloss(curve("d", 0.1, 0.1, 0.1), curve("f", 0.04, 0.04, 0.04), 0.2),
    ]
    placed = [
        (*plane(3.0, 0.5, at=(-1, 0)), [0]),
        (*plane(3.0, 1.0, rotation=(40, 0, 0), at=(2, 0)), [1]),
    ]
    ground = Lambertian(curve("g", 0.3, 0.3, 0.3))
    images = []
    for extra in ([], [metal("steel-like", 0.2, WL)]):
        scene = parts_scene(placed, [*plain, *extra], ground=ground)
        renderer = Renderer(scene, small_camera(), 30.0, 180.0, settings=settings(seed=5))
        block = next(iter(renderer.tiles())).transfer(WL)
        images.append(block.k_dir.tobytes() + block.k_sky.tobytes())
    assert images[0] == images[1]


def _diffuse(n: float, k: float = 0.0, thickness_mm: float = 4.0) -> tuple[float, float]:
    """``(2 int R mu dmu, 2 int T mu dmu)`` of the exact slab at 550 nm."""
    x, w = np.polynomial.legendre.leggauss(200)
    x, w = (x + 1) / 2, w / 2
    r, t = slab(x, 550.0, n, k, thickness_mm)
    return float(2 * np.sum(w * x * r)), float(2 * np.sum(w * x * t))


@pytest.mark.parametrize("n", [1.3, 1.52])
@pytest.mark.parametrize("rho", [0.05, 0.2, 0.5, 1.0])
def test_light_between_the_pane_and_its_interior(rho, n):
    """The closed form of a slab over a matt floor: ``R + T Td rho / (1 - rho Rd)``, with
    ``Rd``, ``Td`` the slab's diffuse reflectance and transmittance. 0.005 is the node bound."""
    table, spectra = table_of(pane(0.01, rho, n=n))
    reflected_d, through_d = _diffuse(n)
    for angle in (0.0, 45.0, 60.0):
        mu = math.cos(math.radians(angle))
        reflected, through = slab(mu, 550.0, n, 0.0, 4.0)
        want = reflected + through * through_d * rho / (1 - rho * reflected_d)
        found = albedo(table, spectra, mu)[1]
        assert found == pytest.approx(want, abs=0.005)
        assert found <= 1.001


@pytest.mark.parametrize("value", [1.5, -0.3, np.inf, 1.0 + 1e-6])
@pytest.mark.parametrize("name", ["reflectance_nodes", "transmittance_nodes"])
def test_node_values_outside_zero_to_one_are_refused(value, name):
    fine = np.full((24, 3), 0.1)
    given = {"reflectance_nodes": fine, "transmittance_nodes": fine, name: np.full((24, 3), value)}
    with pytest.raises(RenderError, match=name):
        Specular("x", WL, alpha=0.1, interior=constant_curve(0.1), **given)


def test_missing_node_values_pass():
    nodes = np.full((24, 3), 0.1)
    nodes[:, 1] = np.nan
    MaterialTable([Specular("x", WL, nodes, 0.1)])


def test_the_label_keeps_the_detail_of_the_interior():
    """An interior with a narrow feature between the wavelengths of the material."""
    inside = Curve(
        "in", np.array([400.0, 690.0, 700.0, 710.0, 900.0]), np.array([0.1, 0.1, 0.9, 0.1, 0.1])
    )
    material = Specular.pane("p", SODA_LIME_GLASS, 0.1, WL, thickness_mm=4.0, interior=inside)
    table = MaterialTable([material])
    label = table.spectra(np.array([700.0, 800.0]))[table.first[0]]
    assert label[0] > label[1] + 0.5


def test_a_normal_that_faces_away_is_sampled_as_its_density_says():
    """Smooth normals on a coarse mesh can face away from the viewer. The share of samples in a
    cap must still be the integral of the density over it."""
    table, _ = table_of(metal("steel-like", 0.4))
    wo = np.array([math.sqrt(1 - 0.15**2), 0.0, -0.15])
    count = 400_000
    rng = np.random.default_rng(np.random.SeedSequence(159))
    u, v = rng.random((count, 3)), rng.random((count, 3))
    r, phi = np.sqrt(u[:, 0]), 2 * math.pi * u[:, 1]
    cosine = np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(1 - u[:, 0])], axis=1)
    flat = np.broadcast_to([0.0, 0.0, 1.0], (count, 3))
    views, material = np.broadcast_to(wo, (count, 3)), np.zeros(count, np.int64)
    clamped = np.full(count, 1e-4)
    towards = specular.sample(table, material, flat, views, clamped, u, cosine, v)[0]
    # a uniform grid over the hemisphere, for the integral
    z = (np.arange(1200) + 0.5) / 1200
    angle = (np.arange(720) + 0.5) * 2 * math.pi / 720
    zz, aa = (a.ravel() for a in np.meshgrid(z, angle, indexing="ij"))
    ring = np.sqrt(1 - zz**2)
    grid = np.stack([ring * np.cos(aa), ring * np.sin(aa), zz], axis=1)
    m = len(grid)
    pdf = specular.density(
        table,
        np.zeros(m, np.int64),
        np.broadcast_to([0.0, 0.0, 1.0], (m, 3)),
        np.broadcast_to(wo, (m, 3)),
        grid,
        np.full(m, 1e-4),
    )
    for low, high in ((0.0, 0.1), (0.1, 0.4), (0.4, 1.0)):
        for side in (-1, 1):
            want = (
                float(
                    (
                        pdf * ((grid[:, 2] >= low) & (grid[:, 2] < high) & (grid[:, 0] * side > 0))
                    ).sum()
                )
                * 2
                * math.pi
                / m
            )
            found = np.mean(
                (towards[:, 2] >= low) & (towards[:, 2] < high) & (towards[:, 0] * side > 0)
            )
            assert found == pytest.approx(want, abs=0.004), (low, high, side)


def test_the_first_symbol_is_the_normal_incidence_reflectance():
    """What the surface-reflectance truth reads: head-on, the interior included."""
    table, spectra = table_of(pane(0.1, 0.5, WL))
    n_glass = SODA_LIME_GLASS.evaluate(WL)[0] * 0 + 1.52
    r = ((n_glass - 1) / (n_glass + 1)) ** 2
    reflected, through = 2 * r / (1 + r), (1 - r) / (1 + r)
    bounces = 1 - 0.5 * _diffuse(n_glass[0])[0]
    assert spectra[table.first[0]] == pytest.approx(
        reflected + through**2 * 0.5 / bounces, rel=1e-3
    )
    table, spectra = table_of(metal("aluminium-like", 0.1, WL))
    n, k = (np.interp(WL, GRID, v) for v in METALS["aluminium-like"])
    assert spectra[table.first[0]] == pytest.approx(((n - 1) ** 2 + k**2) / ((n + 1) ** 2 + k**2))


def test_built_from_optical_constants_and_refusals():
    made = Specular.pane(
        "w", SODA_LIME_GLASS, 0.01, WL, thickness_mm=4.0, interior=constant_curve(0.05)
    )
    n_glass = SODA_LIME_GLASS.evaluate(WL)[0]
    r = ((n_glass - 1) / (n_glass + 1)) ** 2
    inner = np.array([_diffuse(n)[0] for n in n_glass])
    # 4 mm of this glass absorbs a little, which the label includes and this leaves out
    want = 2 * r / (1 + r) + 0.05 * ((1 - r) / (1 + r)) ** 2 / (1 - 0.05 * inner)
    assert made.normal_incidence().evaluate(WL) == pytest.approx(want, rel=0.02)
    assert Specular.metal("g", SODA_LIME_GLASS, 0.5, WL).transmittance_nodes is None
    nodes = np.full((24, 3), 0.6)
    with pytest.raises(RenderError, match="both"):
        Specular("x", WL, nodes, 0.1, nodes)
    with pytest.raises(RenderError, match="exceeds 1"):
        Specular("x", WL, nodes, 0.1, nodes, constant_curve(0.1))
    with pytest.raises(RenderError, match="shape"):
        Specular("x", WL, nodes[:5], 0.1)
    with pytest.raises(RenderError, match="alpha"):
        MaterialTable([Specular("x", WL, nodes, 0.001)])
    with pytest.raises(RenderError, match="have the key"):
        MaterialTable([Specular("x", WL, nodes, 0.1), Specular("x", WL, nodes / 2, 0.1)])


def test_the_surface_reflectance_label_is_the_normal_incidence_reflectance():
    """Criterion of WP-1.15b: the label of a glossy surface, through a render."""
    material = pane(0.1, 0.5, WL)
    scene = parts_scene([(*plane(200.0, 0.01), [0])], [material])
    renderer = Renderer(
        scene,
        small_camera(4, 4),
        30.0,
        180.0,
        settings=settings(surface_reflectance=True),
    )
    label = next(iter(renderer.tiles())).surface_reflectance(WL)
    assert label == pytest.approx(
        np.broadcast_to(material.normal_incidence().evaluate(WL), label.shape), 1e-5
    )
