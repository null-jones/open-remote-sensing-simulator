"""Two-material mixtures, grey maps and gloss against independent answers."""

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
    z_of_means,
)

from orss.atmosphere.model import IsotropicSky
from orss.errors import RenderError
from orss.render.camera import direction_vector
from orss.render.geometry import Instance
from orss.render.gloss import lobe_albedo
from orss.render.materials import Gloss, Lambertian, Mixture, Texture, constant_curve
from orss.render.renderer import Renderer
from orss.render.scene import build_scene

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

A = np.array([0.1, 0.4, 0.8])
B = np.array([0.7, 0.2, 0.3])
SUN_DEG = 30.0
COS_SUN = math.cos(math.radians(SUN_DEG))


def plate(material, seed=0, samples=16, size=6.0, **camera) -> Renderer:
    scene = parts_scene([(*plane(size, 0.01), [0])], [material])
    return Renderer(
        scene,
        small_camera(8, 8, **camera),
        SUN_DEG,
        180.0,
        settings=settings(samples_per_pixel=samples, seed=seed),
    )


def image(renderer: Renderer) -> tuple[np.ndarray, np.ndarray, object]:
    tile = next(iter(renderer.tiles()))
    block = tile.transfer(WL)
    return block.k_dir, block.k_sky[0], tile.truth


def test_a_mixed_plate_is_the_weighted_mean_and_splits_its_abundance():
    mixture = Mixture(curve("a", *A), curve("b", *B), 0.25)
    scene = build_scene(
        [plane(6.0, 0.01)[0]],
        [Instance(0, plane(6.0, 0.01)[1], (0,), 1, 0)],
        [mixture, Lambertian(constant_curve(0.0))],
        ground_material=1,
        material_names=[("leaf", "soil"), "black"],
    )
    renderer = Renderer(scene, small_camera(), SUN_DEG, 180.0, settings=settings())
    k_dir, k_sky, truth = image(renderer)
    want = 0.75 * A + 0.25 * B
    np.testing.assert_allclose(k_dir, np.broadcast_to(want * COS_SUN / math.pi, k_dir.shape), 1e-5)
    # the sun term is split; the sky follows one sampled material, so it is right in the mean
    assert k_sky.mean((0, 1)) == pytest.approx(want, rel=0.05, abs=0)
    by_name = {
        name: truth.material_abundance[..., i] for i, name in enumerate(renderer.labels.materials)
    }
    np.testing.assert_allclose(by_name["leaf"], 0.75, rtol=1e-5)
    np.testing.assert_allclose(by_name["soil"], 0.25, rtol=1e-5)


def test_only_a_mixture_may_have_two_names():
    with pytest.raises(RenderError, match="Mixture"):
        build_scene(
            [],
            [],
            [Lambertian(constant_curve(0.5))],
            ground_material=0,
            material_names=[("a", "b")],
        )


def quadrants(values) -> Texture:
    """A 64 by 64 map of four flat quadrants, [[north-west, north-east], [south-west, ...]]."""
    return Texture(np.repeat(np.repeat(np.array(values, np.float32), 32, 0), 32, 1))


@pytest.mark.parametrize("kind", ["weight", "scale"])
def test_maps_change_the_right_part_of_the_image(kind):
    values = np.array([[0.0, 0.25], [0.5, 1.0]])
    texture = quadrants(values)
    material = (
        Mixture(curve("a", *A), curve("b", *B), texture)
        if kind == "weight"
        else Lambertian(curve("a", *A), texture)
    )
    k_dir, _, _ = image(plate(material, projection="orthographic"))
    for (row, col), value in (
        ((1, 1), values[0, 0]),
        ((1, 6), values[0, 1]),
        ((6, 1), values[1, 0]),
        ((6, 6), values[1, 1]),
    ):
        want = (1 - value) * A + value * B if kind == "weight" else value * A
        np.testing.assert_allclose(k_dir[row, col], want * COS_SUN / math.pi, 1e-5, 1e-7)


def groove(material, seed: int) -> Renderer:
    half = 4.0 / (2.0 * math.sqrt(2.0))
    placed = [
        (*plane(4.0, half, (0.0, 45.0, 0.0), (-half, 0.0)), [0]),
        (*plane(4.0, half, (0.0, -45.0, 0.0), (half, 0.0)), [0]),
    ]
    return Renderer(
        parts_scene(placed, [material]),
        small_camera(4, 4),
        SUN_DEG,
        90.0,
        settings=settings(samples_per_pixel=256, seed=seed, max_depth=24),
    )


def test_a_mixed_groove_matches_the_groove_of_the_mean_spectrum():
    """Below the pixel each reflection meets either material, so only the mean matters."""
    mixture = Mixture(curve("a", *A), curve("b", *B), 0.25)
    mean = Lambertian(curve("mean", *(0.75 * A + 0.25 * B)))
    mixed = renders(lambda seed: groove(mixture, seed), 8, 50)
    plain = renders(lambda seed: groove(mean, seed), 8, 51)
    for a, b in zip(mixed, plain, strict=True):
        axis = 1 if a.ndim == 4 else 2
        means = [x.mean((axis, axis + 1)) for x in (a, b)]
        assert np.abs(z_of_means(*means)).max() < 5
        np.testing.assert_allclose(means[0].mean(0), means[1].mean(0), rtol=0.02)


F0 = np.array([0.04, 0.2, 0.5])
ALPHA = 0.3


def brdf(wo: np.ndarray, wi: np.ndarray) -> np.ndarray:
    """rho/pi + D G F / (4 cos_i cos_o) for normal +z, written from Walter et al. 2007."""
    cos_o, cos_i = wo[2], wi[..., 2]
    h = wo + wi
    h = h / np.linalg.norm(h, axis=-1, keepdims=True)
    tan2 = 1.0 / h[..., 2] ** 2 - 1.0
    d = ALPHA**2 / (math.pi * h[..., 2] ** 4 * (ALPHA**2 + tan2) ** 2)

    def g1(c):
        return 2.0 / (1.0 + np.sqrt(1.0 + ALPHA**2 * (1.0 / c**2 - 1.0)))

    schlick = (1.0 - np.sum(wo * h, axis=-1)) ** 5
    fresnel = F0 + (1.0 - F0) * schlick[..., None]
    lobe = (d * g1(cos_i) * g1(cos_o) / (4.0 * cos_i * cos_o))[..., None] * fresnel
    # the substrate: rho/pi (1 - E(o)) (1 - E(i)) / (1 - mean E), E of the lobe at the largest f0
    g_o = 1.0 - albedo(ALPHA, F0.max(), np.array([cos_o]))[0]
    nodes, weights = np.polynomial.legendre.leggauss(48)
    mu, weights = (nodes + 1) / 2, weights / 2
    g_mu = 1.0 - albedo(ALPHA, F0.max(), mu)
    norm = np.sum(2 * mu * g_mu * weights)
    g_i = np.interp(
        cos_i, np.concatenate([[0], mu, [1]]), np.concatenate([g_mu[:1], g_mu, g_mu[-1:]])
    )
    return A / math.pi * (g_o * g_i / norm)[..., None] + lobe


def albedo(alpha: float, f0: float, mu_o: np.ndarray) -> np.ndarray:
    """Directional albedo of the lobe, by quadrature over incident directions (not over half
    vectors as the renderer's table is made), in equal steps of the half vector's ``theta``."""
    n_t, n_p = 600, 400
    out = []
    # half-vector angle mapped so that the steps are fine where D is large
    s = (np.arange(n_t) + 0.5) / n_t
    theta = np.arctan(alpha * np.tan(s * math.pi / 2))
    d_theta = (
        alpha
        * (math.pi / 2)
        / np.cos(s * math.pi / 2) ** 2
        / (1 + (alpha * np.tan(s * math.pi / 2)) ** 2)
    ) / n_t
    phi = (np.arange(n_p) + 0.5) * math.pi / n_p
    t, p = np.meshgrid(theta, phi, indexing="ij")
    h = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], axis=-1)
    d = alpha**2 / (math.pi * (np.cos(t) ** 2 * (alpha**2 - 1) + 1) ** 2)
    solid = np.sin(t) * d_theta[:, None] * (2 * math.pi / n_p)

    def g1(c):
        return 2.0 / (1.0 + np.sqrt(1.0 + alpha**2 * (1.0 / np.maximum(c, 1e-6) ** 2 - 1.0)))

    for m in np.atleast_1d(mu_o):
        wo = np.array([math.sqrt(1 - m**2), 0.0, m])
        oh = h @ wo
        cos_i = 2 * oh * h[..., 2] - m
        fresnel = f0 + (1 - f0) * np.clip(1 - oh, 0, 1) ** 5
        # d omega_i = 4 (o.h) d omega_h
        value = d * g1(cos_i) * g1(m) * fresnel / (4 * m) * 4 * oh
        out.append(np.sum(np.where((oh > 0) & (cos_i > 0), value, 0.0) * solid))
    return np.array(out)


@pytest.mark.parametrize("view_zenith_deg", [30.0, 60.0])
def test_a_glossy_plate_matches_the_closed_form_and_quadrature(view_zenith_deg):
    """View in the mirror direction of the sun (30 deg) and at a grazing-er one."""
    wo = direction_vector(view_zenith_deg, 0.0)
    sun = direction_vector(SUN_DEG, 180.0)
    want_dir = brdf(wo, sun) * COS_SUN
    # midpoint rule over the hemisphere, equal steps in cos(theta) and azimuth
    mu = (np.arange(2000) + 0.5) / 2000
    phi = (np.arange(1440) + 0.5) * 2 * math.pi / 1440
    m, p = np.meshgrid(mu, phi, indexing="ij")
    s = np.sqrt(1 - m**2)
    wi = np.stack([s * np.cos(p), s * np.sin(p), m], axis=-1)
    want_sky = (brdf(wo, wi) * m[..., None]).sum((0, 1)) * (2 * math.pi / 1440 / 2000)

    def make(seed: int) -> Renderer:
        material = Gloss(curve("a", *A), curve("f0", *F0), ALPHA)
        return plate(
            material,
            seed,
            samples=256,
            size=40.0,
            view_zenith_deg=view_zenith_deg,
            view_azimuth_deg=0.0,
            projection="orthographic",
        )

    k_dir, k_sky = renders(make, 8, 60)
    # the sun term has no randomness on a plate under a parallel view
    # the margin on the tabulated albedo darkens the substrate by up to 0.1 per cent
    np.testing.assert_allclose(k_dir.mean((0, 1, 2)), want_dir, rtol=1e-3)
    values = k_sky[:, 0].mean((1, 2))
    error = values.std(0, ddof=1) / math.sqrt(len(values))
    assert np.all(np.abs(values.mean(0) - want_sky) <= 5 * error + 2e-4 * want_sky)
    np.testing.assert_allclose(values.mean(0), want_sky, rtol=0.01)


class Cap:
    """A sky that is bright within 25 degrees of the sun's side, at 30 degrees from the zenith."""

    name = "cap"

    def evaluate(self, zenith_deg, azimuth_deg):
        zenith, azimuth = np.broadcast_arrays(np.radians(zenith_deg), np.radians(azimuth_deg))
        towards = direction_vector(SUN_DEG, 180.0)
        direction = np.stack(
            [
                np.sin(zenith) * np.sin(azimuth),
                np.sin(zenith) * np.cos(azimuth),
                np.cos(zenith),
            ],
            axis=-1,
        )
        return np.where(direction @ towards > math.cos(math.radians(25.0)), 1.0, 0.05)

    def to_spec(self):
        return {}


def test_gloss_under_a_concentrated_sky_with_next_event_estimation():
    wo = direction_vector(30.0, 0.0)
    mu = (np.arange(2000) + 0.5) / 2000
    phi = (np.arange(1440) + 0.5) * 2 * math.pi / 1440
    m, p = np.meshgrid(mu, phi, indexing="ij")
    s = np.sqrt(1 - m**2)
    wi = np.stack([s * np.cos(p), s * np.sin(p), m], axis=-1)
    bright = Cap().evaluate(np.degrees(np.arccos(m)), np.degrees(p) * 0 + 90 - np.degrees(p))
    want = (brdf(wo, wi) * (m * bright)[..., None]).sum((0, 1)) * (2 * math.pi / 1440 / 2000)

    def make(seed: int) -> Renderer:
        material = Gloss(curve("a", *A), curve("f0", *F0), ALPHA)
        scene = parts_scene([(*plane(40.0, 0.01), [0])], [material])
        return Renderer(
            scene,
            small_camera(8, 8, view_zenith_deg=30.0, projection="orthographic"),
            SUN_DEG,
            180.0,
            sky_bases=(IsotropicSky(), Cap()),
            settings=settings(samples_per_pixel=256, seed=seed),
        )

    _, k_sky = renders(make, 8, 61)
    values = k_sky[:, 1].mean((1, 2))
    error = values.std(0, ddof=1) / math.sqrt(len(values))
    assert np.all(np.abs(values.mean(0) - want) <= 5 * error + 2e-3 * want)
    np.testing.assert_allclose(values.mean(0), want, rtol=0.02)


@pytest.mark.parametrize("alpha", [0.02, 0.2, 1.0])
@pytest.mark.parametrize("f0", [0.0, 0.04, 0.5, 1.0])
def test_a_white_glossy_plate_never_returns_more_than_it_receives(alpha, f0):
    """White furnace: substrate reflectance 1 under a uniform sky of radiance 1."""
    for view_zenith_deg in (0.0, 60.0, 80.0, 87.0):
        material = Gloss(curve("white", 1, 1, 1), curve("f0", f0, f0, f0), alpha)
        camera = {"view_zenith_deg": view_zenith_deg, "projection": "orthographic"}
        values = []
        for seed in np.random.SeedSequence(80).generate_state(6):
            _, k_sky, _ = image(plate(material, int(seed), samples=128, size=200.0, **camera))
            values.append(k_sky.mean((0, 1))[0])
        mean = np.mean(values)
        error = np.std(values, ddof=1) / math.sqrt(len(values))
        # never more than 1; and here exactly E + (1 - E) = 1, because f0 is its own largest
        # value and the substrate reflects everything, less the margin on the tabulated albedo
        assert mean <= 1.0 + 5 * error + 5e-4, (view_zenith_deg, mean, error)
        assert mean >= 1.0 - 5 * error - 3e-3, (view_zenith_deg, mean, error)
        mu = math.cos(math.radians(view_zenith_deg))
        assert mean >= albedo(alpha, f0, np.array([mu]))[0] - 0.02


def test_gloss_is_reciprocal():
    """Swapping sun and view leaves f unchanged (K_dir / cos of the sun)."""
    values = []
    for view, sun in ((20.0, 70.0), (70.0, 20.0)):
        material = Gloss(curve("a", *A), curve("f0", *F0), ALPHA)
        scene = parts_scene([(*plane(200.0, 0.01), [0])], [material])
        camera = small_camera(2, 2, view_zenith_deg=view, projection="orthographic")
        renderer = Renderer(scene, camera, sun, 180.0, settings=settings())
        k_dir, _, _ = image(renderer)
        values.append(k_dir.mean((0, 1)) / math.cos(math.radians(sun)))
    np.testing.assert_allclose(values[0], values[1], rtol=2e-4)


def test_a_glossy_material_with_a_map_keeps_the_map_in_its_substrate_and_its_glint():
    """The map multiplies the substrate on every bounce and never the lobe: in a groove it gives
    what a substrate spectrum scaled by the same factor gives, and over a black substrate the
    glint is that of the material without the map."""
    f0, black = constant_curve(0.2), constant_curve(0.0)
    half = Texture(np.full((4, 4), 0.5, np.float32))

    def radiance(diffuse, scale: Texture | None) -> tuple[np.ndarray, np.ndarray]:
        k_dir, k_sky, _ = image(groove(Gloss(diffuse, f0, 0.3, scale), 3))
        return k_dir, k_sky

    mapped = radiance(curve("a", *A), half)
    scaled = radiance(curve("half-a", *(0.5 * A)), None)
    plain = radiance(curve("a", *A), None)
    glint = radiance(black, None)
    for got, want in zip(mapped, scaled, strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-7)
    for got, want in zip(radiance(black, half), glint, strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-7)
    # the case is not trivial: the glint is there, and the map darkens the rest
    assert glint[0].mean() > 1e-3
    assert np.all(mapped[0].mean((0, 1)) < 0.9 * plain[0].mean((0, 1)))


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.063, 0.2, 1.0])
def test_the_lobes_albedo_against_a_quadrature_over_slopes(alpha):
    """An integral over microfacet slopes, which shares nothing with the renderer's over
    visible normals. Equally spaced points were 0.0035 low near ``alpha`` 0.063."""
    x, w = np.polynomial.legendre.leggauss(1500)
    s, w = (x + 1) / 2, w / 2
    q = (1 - s) ** 4  # the share of slopes above the current one, clustered in the tail
    slope = alpha * np.sqrt((1 - q) / q)[:, None]
    weight = 4 * (1 - s) ** 3 * w
    phi = (np.arange(720) + 0.5) * math.pi / 720
    cos_h = 1 / np.sqrt(1 + slope**2)

    def g1(c):
        return 2 / (1 + np.sqrt(1 + alpha**2 * (1 / np.maximum(c, 1e-12) ** 2 - 1)))

    mu = np.array([0.02, 0.1, 0.3, 0.7, 1.0])
    want = np.empty(mu.size)
    for i, m in enumerate(mu):
        o_h = (slope * np.cos(phi) * math.sqrt(1 - m**2) + m) * cos_h
        cos_i = 2 * o_h * cos_h - m
        good = (o_h > 0) & (cos_i > 0)
        value = np.where(good, o_h / (cos_h * m) * g1(m) * g1(cos_i), 0.0)
        want[i] = value.mean(1) @ weight
    assert lobe_albedo(alpha, mu)[0] == pytest.approx(want, abs=3e-4)
