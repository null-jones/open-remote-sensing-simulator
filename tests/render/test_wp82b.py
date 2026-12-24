"""WP-8.2b in whole scenes: mirrors see the sky without the steps of its bins.

The artificial sky of these tests has bins of 1 everywhere and mirror samples that are a smooth
function, so that every lookup tells which of the two it used.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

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
from tests.render.test_water import grey, pool

from orss.atmosphere import discrete_ordinates as do
from orss.atmosphere.model import AtmosphereState, IsotropicSky, SunViewGeometry
from orss.atmosphere.sky import MIRROR_AZIMUTH_DEG, MIRROR_ZENITH_DEG, TabulatedSky
from orss.atmosphere.solar_irradiance import synthetic_solar_irradiance
from orss.core import SpectralGrid
from orss.render import assembly, rust_loop, specular
from orss.render import tracer as tracer_module
from orss.render.camera import Camera
from orss.render.fresnel import node_weights
from orss.render.materials import (
    ANGLE_NODES,
    Gloss,
    Lambertian,
    MaterialTable,
    Specular,
    constant_curve,
)
from orss.render.optical_constants import SODA_LIME_GLASS
from orss.render.renderer import Renderer
from orss.render.scene import RenderScene
from orss.render.water_column import WaterOptics

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

SUN_AZIMUTH = 180.0
FLAT = np.ones((13, 36))


def of_sky(zenith: np.ndarray, from_sun: np.ndarray) -> np.ndarray:
    """The samples' sky: zenith / 90 + azimuth from the sun / 180 (bilinear, so interpolation
    is exact below the last row). It lights a level surface as a sky of 1 does, as the basis
    requires of samples and bins."""
    return zenith / 90.0 + from_sun / 180.0


def sampled(azimuth: float = SUN_AZIMUTH) -> TabulatedSky:
    z, a = np.meshgrid(MIRROR_ZENITH_DEG, MIRROR_AZIMUTH_DEG, indexing="ij")
    return TabulatedSky(azimuth, FLAT.tolist(), of_sky(z, a))


def binned(azimuth: float = SUN_AZIMUTH) -> TabulatedSky:
    return TabulatedSky(azimuth, FLAT.tolist())


def mirror_of(name: str, alpha: float, reflectance: float = 0.9) -> Specular:
    nodes = np.full((ANGLE_NODES, len(WL)), reflectance)
    return Specular(f"{name}-{alpha}-{reflectance}", WL, nodes, alpha)


def floor(material, size: float = 20.0) -> RenderScene:
    return parts_scene([(*plane(size, 0.01), [0])], [material])


def seen(
    scene: RenderScene,
    view: float,
    sky: tuple,
    *,
    azimuth: float = 30.0,
    count: int = 1,
    entropy: int = 82,
    **kw,
) -> np.ndarray:
    """``K_sky`` of ``count`` renders, ``(renders, bases, wavelengths)``, mean over pixels."""

    def make(seed: int) -> Renderer:
        camera = small_camera(
            2,
            2,
            gsd=0.01,
            view_zenith_deg=view,
            view_azimuth_deg=azimuth,
            projection="orthographic",
        )
        return Renderer(scene, camera, 35.0, SUN_AZIMUTH, sky, settings(seed=seed, **kw))

    return renders(make, count, entropy)[1].mean((2, 3))


def mirrored_sky(view: float, azimuth: float) -> float:
    """The samples' sky seen in a level mirror from the direction ``(view, azimuth)``: the
    reflected ray leaves towards ``azimuth + 180``."""
    from_sun = abs((azimuth + 180.0 - SUN_AZIMUTH + 180.0) % 360.0 - 180.0)
    return float(of_sky(np.array(view), np.array(from_sun)))


# -- what each surface looks up ----------------------------------------------------------------


@pytest.mark.parametrize("view", [3.0, 29.9, 30.1, 57.0])
def test_wp82b_a_smooth_mirror_shows_the_sky_in_its_own_direction(view: float) -> None:
    out = seen(floor(mirror_of("m", 0.0)), view, (IsotropicSky(), sampled()))[0]
    # the ratio of the two bases is the sky's value: 2e-3 for the float32 rays and samples
    assert out[1] / out[0] == pytest.approx(mirrored_sky(view, 30.0), rel=2e-3, abs=0)


@pytest.mark.parametrize("azimuth", [10.0, 130.0, 200.0, 310.0])
def test_wp82b_the_mirrored_azimuth_is_that_of_the_reflected_ray(azimuth: float) -> None:
    out = seen(floor(mirror_of("m", 0.0)), 40.0, (IsotropicSky(), sampled()), azimuth=azimuth)[0]
    assert out[1] / out[0] == pytest.approx(mirrored_sky(40.0, azimuth), rel=2e-3, abs=0)


@pytest.mark.parametrize("sampling", [False, True])
@pytest.mark.parametrize("alpha", [0.02, 0.05])
def test_wp82b_a_narrow_lobe_uses_the_samples_with_and_without_next_event_estimation(
    alpha: float, sampling: bool
) -> None:
    """Both estimators of the lobe look up the same function, or their mixture would not be
    the integral. The oracle: a lobe this narrow sees about the sky in the mirror direction,
    within 3 % at these roughnesses for this sky."""
    out = seen(
        floor(mirror_of("m", alpha)),
        40.0,
        (IsotropicSky(), sampled()),
        count=8,
        sky_sampling=sampling,
        samples_per_pixel=1024,
    )
    ratio = out[:, 1] / out[:, 0]
    assert ratio.mean(0) == pytest.approx(mirrored_sky(40.0, 30.0), rel=0.03, abs=0)


def test_wp82b_next_event_estimation_of_a_narrow_lobe_is_consistent() -> None:
    scene = floor(mirror_of("m", 0.05))
    both = [
        seen(
            scene,
            40.0,
            (IsotropicSky(), sampled()),
            count=12,
            entropy=entropy,
            sky_sampling=sampling,
            samples_per_pixel=512,
        )[:, 1]
        for sampling, entropy in ((False, 821), (True, 822))
    ]
    assert np.abs(z_of_means(*both)).max() < 5


@pytest.mark.parametrize("sampling", [False, True])
def test_wp82b_a_rough_lobe_keeps_the_bins(sampling: bool) -> None:
    scene = floor(mirror_of("m", 0.1))
    a, b = (
        seen(scene, 40.0, (IsotropicSky(), sky), sky_sampling=sampling)
        for sky in (sampled(), binned())
    )
    assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize(("alpha", "sampling"), [(0.0, False), (0.01, False), (0.01, True)])
def test_wp82b_a_panes_lobe_uses_the_samples_and_its_interior_the_bins(
    alpha: float, sampling: bool
) -> None:
    """Glass over a bright interior. With bins of 1, what the samples add to the sky of 1 is
    the reflection alone: ``R (f - 1)`` with ``R`` the pane's at 40 degrees. An interior that
    looked up the samples would add ten times as much again."""
    inside = constant_curve(0.6)
    glass = Specular.pane("p", SODA_LIME_GLASS, alpha, WL, thickness_mm=4.0, interior=inside)
    out = seen(
        floor(glass),
        40.0,
        (IsotropicSky(), sampled()),
        count=8,
        sky_sampling=sampling,
        samples_per_pixel=1024,
    )
    low, t = node_weights(np.array([math.cos(math.radians(40.0))]))
    nodes = glass.reflectance_nodes
    r = nodes[low[0]] * (1 - t[0]) + nodes[low[0] + 1] * t[0]
    added = (out[:, 1] - out[:, 0]).mean(0)
    # the lobe of roughness 0.01 averages the sky about its direction; the interior's noise
    assert added == pytest.approx(r * (mirrored_sky(40.0, 30.0) - 1.0), rel=0.05, abs=0)


@pytest.mark.parametrize(("alpha", "uses_samples"), [(0.03, True), (0.3, False)])
def test_wp82b_gloss_looks_up_as_bare_metal_does(alpha: float, uses_samples: bool) -> None:
    paint = Gloss(constant_curve(0.0), constant_curve(0.04), alpha)
    out = seen(
        floor(paint), 40.0, (IsotropicSky(), sampled()), count=6, samples_per_pixel=1024
    ).mean(0)
    plain = seen(
        floor(paint), 40.0, (IsotropicSky(), binned()), count=6, samples_per_pixel=1024
    ).mean(0)
    if uses_samples:
        assert out[1] / out[0] == pytest.approx(mirrored_sky(40.0, 30.0), rel=0.05, abs=0)
        assert plain[1] == pytest.approx(plain[0], rel=1e-5, abs=0)
    else:
        assert out.tobytes() == plain.tobytes()


def test_wp82b_water_reflects_the_samples() -> None:
    """Black deep water under no other light than the mirror: the two bases' ratio is the sky
    in the mirrored direction, at any view angle, either side of the old bins' edges."""
    scene = pool(
        [(3.0, 0, None)],
        [grey(0.0)],
        optics=WaterOptics(WL, np.full(3, 50.0), np.full(3, 1.34), np.zeros(3)),
    )
    for view in (9.9, 10.1, 33.0, 59.0):
        out = seen(scene, view, (IsotropicSky(), sampled()))[0]
        assert out[1] / out[0] == pytest.approx(mirrored_sky(view, 30.0), rel=2e-3, abs=0)


def test_wp82b_a_path_mirrored_by_water_keeps_the_mirrors_lookup() -> None:
    """A smooth metal wall in black water, looked at so that the wall shows the water and the
    water the sky: the last surface before the sky is the water, whose mirrored paths look the
    sky up unbinned too."""
    wall = mirror_of("wall", 0.0)
    dark = WaterOptics(WL, np.full(3, 50.0), np.full(3, 1.34), np.zeros(3))
    boxes = [((0.0, 3.0, 0.0), (20.0, 0.2, 20.0), 1)]
    scene = pool([(3.0, 0, None)], [grey(0.0), wall], boxes, optics=dark)
    camera = Camera(
        1,
        1,
        0.01,
        view_zenith_deg=50.0,
        view_azimuth_deg=180.0,
        target_m=(0.0, 2.9, 1.5),
        projection="orthographic",
    )
    out = renders(
        lambda seed: Renderer(
            scene,
            camera,
            35.0,
            SUN_AZIMUTH,
            (IsotropicSky(), sampled()),
            settings(seed=seed, samples_per_pixel=256),
        ),
        1,
        5,
    )[1][0][:, 0, 0]
    # north and down to the wall, south and down to the water, south and up: the sky from the
    # sun's own azimuth, where the lookup is held at its first column
    want = of_sky(np.array(50.0), np.array(MIRROR_AZIMUTH_DEG[0]))
    assert out[0].min() > 0.0
    assert out[1] == pytest.approx(out[0] * want, rel=2e-3, abs=0)


# -- criteria of the work package ---------------------------------------------------------------


BANDS_NM = np.array([450.0, 560.0, 865.0, 1640.0, 2200.0])
STATE = AtmosphereState(
    surface_pressure_hpa=1013.25,
    aod_550nm=0.1,
    angstrom_exponent=1.4,
    aerosol_single_scattering_albedo=0.925,
    aerosol_asymmetry=0.70,
)


@pytest.fixture(scope="module")
def tables():
    geometry = SunViewGeometry(
        solar_zenith_deg=35.0,
        solar_azimuth_deg=SUN_AZIMUTH,
        view_zenith_deg=0.0,
        view_azimuth_deg=0.0,
        earth_sun_distance_au=1.0,
        sensor_altitude_m=None,
    )
    backend = do.default_backend(synthetic_solar_irradiance())
    return backend.compute(STATE, geometry, SpectralGrid(np.arange(450.0, 2201.0, 5.0)))


def _black_water() -> RenderScene:
    n = np.full(len(BANDS_NM), 1.33)
    dark = WaterOptics(BANDS_NM, np.full(len(BANDS_NM), 1000.0), n, np.zeros(len(BANDS_NM)))
    return pool([(3.0, 0, None)], [grey(0.0)], optics=dark)


def _sky_radiance(tables, scene: RenderScene, camera: Camera, bases: tuple) -> np.ndarray:
    """The mirrored sky's radiance, ``(rows, cols, bands)``, per unit solar irradiance."""
    renderer = Renderer(scene, camera, 35.0, SUN_AZIMUTH, bases, settings(seed=3))
    at = [int(np.argmin(np.abs(tables.grid.wavelength_nm - w))) for w in BANDS_NM]
    coeff = tables.sky_radiance_coeff_w_m2_sr_nm[:, at] / tables.solar_irradiance_toa_w_m2_nm[at]
    out = np.zeros((camera.rows, camera.cols, len(BANDS_NM)))
    for block in renderer.transfer_blocks(BANDS_NM):
        r, c = block.row_offset, block.col_offset
        h, w = block.shape
        out[r : r + h, c : c + w] = np.einsum("jhwn,jn->hwn", block.k_sky, coeff)
    return out


@pytest.mark.parametrize("heading", [0.0, 90.0])
def test_wp82b_a_cut_across_flat_black_water_has_no_step(tables, heading: float) -> None:
    """Criterion 1: half field 45 degrees. A step is what a difference of neighbouring pixels
    holds beyond the median difference around it: below 1 % of the radiance at 0, 10, 20,
    30 and 40 degrees. The bins gave up to 20 %."""
    camera = Camera(1, 400, 0.5, altitude_m=100.0, heading_deg=heading)
    out = _sky_radiance(tables, _black_water(), camera, tables.sky_bases)[0]
    x = (np.arange(400) + 0.5 - 200) * 0.5
    zenith = np.degrees(np.arctan(np.abs(x) / 100.0))
    difference = np.diff(out, axis=0)
    for edge in (0.0, 10.0, 20.0, 30.0, 40.0):
        crossing = np.flatnonzero((zenith[:-1] - edge) * (zenith[1:] - edge) <= 0.0)
        for i in crossing if edge else [199]:
            around = [j for j in range(i - 8, i + 9) if j != i]
            trend = np.median(difference[around], axis=0)
            step = np.abs(difference[i] - trend) / out[i]
            assert step.max() < 0.01, (edge, step)


def test_wp82b_exact_nadir_over_water_does_not_depend_on_the_suns_azimuth(tables) -> None:
    """Criterion 2."""
    scene = _black_water()
    camera = Camera(1, 1, 0.01, projection="orthographic")
    found = []
    for azimuth in (0.0, 35.0, 100.0, 180.0, 260.0, 355.0):
        bases = (
            tables.sky_bases[0],
            *(TabulatedSky(azimuth, b.radiance, b.mirror_samples) for b in tables.sky_bases[1:]),
        )
        found.append(_sky_radiance(tables, scene, camera, bases)[0, 0])
    found = np.array(found)
    assert (found.max(0) / found.min(0) - 1.0).max() < 0.005


def test_wp82b_matt_scenes_do_not_look_at_the_samples() -> None:
    """Criterion 4: to the byte, with next-event estimation and without."""
    matt = [Lambertian(curve("a", 0.2, 0.4, 0.6)), Lambertian(constant_curve(0.5))]
    scene = parts_scene(
        [(*plane(3.0, 0.5, (0.0, 25.0, 0.0)), [0]), (*plane(2.0, 1.5), [1])], matt, matt[1]
    )
    for sampling in (False, True):
        a, b = (
            renders(
                lambda seed, sky=sky, sampling=sampling: Renderer(
                    scene,
                    small_camera(6, 6, view_zenith_deg=30.0),
                    35.0,
                    SUN_AZIMUTH,
                    (IsotropicSky(), sky),
                    settings(seed=seed, sky_sampling=sampling),
                ),
                1,
                11,
            )
            for sky in (sampled(), binned())
        )
        assert a[0].tobytes() == b[0].tobytes()
        assert a[1].tobytes() == b[1].tobytes()


@pytest.mark.parametrize("alpha", [0.0, 0.05])
def test_wp82b_furnace_of_bare_metal(alpha: float) -> None:
    """Criterion 5: a mirror of reflectance 1 under a uniform sky reads 1, given as the
    isotropic sky or as a tabulated one with constant samples."""
    constant = TabulatedSky(
        SUN_AZIMUTH, FLAT.tolist(), np.ones((len(MIRROR_ZENITH_DEG), len(MIRROR_AZIMUTH_DEG)))
    )
    out = seen(
        floor(mirror_of("white", alpha, 1.0)), 40.0, (IsotropicSky(), constant), count=4
    ).mean(0)
    # the energy lobe's table margin, twice, as ADR-0004's furnace
    assert out == pytest.approx(np.ones((2, 3)), abs=0.003)


def test_wp82b_furnace_of_glass_and_water() -> None:
    constant = TabulatedSky(
        SUN_AZIMUTH, FLAT.tolist(), np.ones((len(MIRROR_ZENITH_DEG), len(MIRROR_AZIMUTH_DEG)))
    )
    plain = WaterOptics(WL, np.zeros(3), np.full(3, 1.34), np.zeros(3))
    water = pool([(3.0, 0, None)], [grey(1.0)], optics=plain)
    for view in (0.0, 45.0):
        a, b = (
            seen(water, view, (IsotropicSky(), sky), samples_per_pixel=64)[0]
            for sky in (constant, binned())
        )
        assert a == pytest.approx(np.ones((2, 3)), abs=0.01)
        assert a == pytest.approx(b, rel=1e-6, abs=0)


def test_wp82b_the_rust_loop_leaves_every_mirror_to_python() -> None:
    """Criterion 6: the core has neither glass, bare metal, gloss nor water, so it never needs
    the samples; a matt scene it traces gets the bins, as before."""
    for material in (mirror_of("m", 0.0), Gloss(constant_curve(0.2), constant_curve(0.04), 0.02)):
        table = MaterialTable([material, grey(0.5)])
        assert table.has_specular or (table.kind == 2).any()
    scene = floor(mirror_of("m", 0.0))
    camera = small_camera(2, 2)
    renderer = Renderer(scene, camera, 35.0, SUN_AZIMUTH, (IsotropicSky(), sampled()))
    needs = rust_loop.unsupported_features(
        renderer._trace_scene, renderer.sky_bases, renderer._trace_settings()
    )
    assert needs == ["glass or bare metal"]
    assert rust_loop.sky_rows((sampled(),)) == rust_loop.sky_rows((binned(),))


# -- which light each term of a surface gets -------------------------------------------------------


def _records_of_next_event_estimation(
    monkeypatch: pytest.MonkeyPatch, material: Specular | Gloss, lobe_light: float
) -> list[float]:
    """The weight of each record written for one lit vertex, seen and lit at 40 degrees,
    when the light is 1 and the light for the lobes is ``lobe_light``."""
    scene = floor(material)
    tracer = tracer_module._Tracer(scene, np.array([0.0, 0.0, 1.0]), (IsotropicSky(),), settings())
    index = int(np.flatnonzero(tracer.scene.materials.alpha > 0)[0])
    direction = np.array([[0.0, math.sin(math.radians(40.0)), math.cos(math.radians(40.0))]])
    paths = SimpleNamespace(
        pixel=np.zeros(1, np.int64),
        key=np.zeros(1, np.uint64),
        symbols=np.zeros((1, 4), np.uint16),
        length=np.zeros(1, np.int32),
        split=None,
    )
    paths.take = lambda rows: paths
    one = np.zeros(1, np.int64)
    vertex = SimpleNamespace(
        material=np.full(1, index),
        kind=tracer.scene.materials.kind[[index]],
        shading=np.array([[0.0, 0.0, 1.0]]),
        wo=direction * np.array([1.0, -1.0, 1.0]),
        cos_o=direction[:, 2],
        weight=np.ones(1),
        mix=np.zeros(1),
        tint=np.ones(1),
        symbol_1=one,
        symbol_2=one,
        paths=paths,
    )
    weights: list[float] = []
    histories = SimpleNamespace(
        add=lambda pixel, key, symbols, length, channel, weight, split=None: weights.append(
            float(weight[0, 0])
        )
    )
    monkeypatch.setattr(tracer_module, "_append", lambda s, n, k, new, keys: (s, n, k))
    tracer_module._light_records(
        tracer,
        histories,
        vertex,
        np.arange(1),
        direction,
        0,
        np.ones((1, 1), np.float32),
        np.full((1, 1), lobe_light, np.float32),
    )
    return weights


def _scaled_records(monkeypatch: pytest.MonkeyPatch, material: Specular | Gloss) -> list[float]:
    """How many times each record grows when the lobes' light grows 1000 times."""
    once = _records_of_next_event_estimation(monkeypatch, material, 1.0)
    scaled = _records_of_next_event_estimation(monkeypatch, material, 1000.0)
    return [b / a for a, b in zip(once, scaled, strict=True)]


def test_wp82b_next_event_estimation_gives_metals_energy_lobe_the_bins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first two terms are the lobe's (one per angle node), the third the energy a rough
    microfacet surface would lose, which a path samples as matt light and so sees in bins."""
    metal = mirror_of("energy", 0.09)
    assert specular.LOBE_TERMS == 2
    assert _scaled_records(monkeypatch, metal) == pytest.approx([1000.0, 1000.0, 1.0], rel=1e-4)


def test_wp82b_next_event_estimation_gives_the_gloss_the_samples_and_the_paint_the_bins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paint = Gloss(constant_curve(0.5), constant_curve(0.04), 0.09)
    assert _scaled_records(monkeypatch, paint) == pytest.approx([1.0, 1000.0, 1000.0], rel=1e-4)


def test_wp82b_the_paint_under_a_narrow_gloss_keeps_the_bins() -> None:
    """A plate tilted 45 degrees to face north, away from the sun. What the samples add to
    the bins is the gloss's alone, so it is the same with paint under the gloss as without:
    paint that looked up the samples would add the sky of the north, a quarter more than 1."""

    def added(diffuse: float) -> np.ndarray:
        paint = Gloss(constant_curve(diffuse), constant_curve(0.04), 0.03)
        scene = parts_scene([(*plane(5.0, 1.0, rotation=(-45.0, 0.0, 0.0)), [0])], [paint])
        sky = [
            seen(scene, 10.0, (IsotropicSky(), basis), azimuth=0.0, samples_per_pixel=4096)[0]
            for basis in (sampled(), binned())
        ]
        return sky[0][1] - sky[1][1]

    bare, painted = added(0.0), added(0.5)
    assert np.abs(bare).min() > 0.01
    assert painted == pytest.approx(bare, rel=0.25, abs=0)


# -- what a record holds -----------------------------------------------------------------------


def test_wp82b_the_records_of_a_run_hold_hashes_not_samples(tables) -> None:
    sky = assembly._provenance(tables, "none", ()).sky
    camera = small_camera(2, 2, gsd=0.01)
    renderer = Renderer(
        floor(mirror_of("m", 0.0)), camera, 35.0, SUN_AZIMUTH, tables.sky_bases, settings()
    )
    for specs in ([spec for _, spec in sky], [b["spec"] for b in renderer.provenance()["sky"]]):
        shaped = [spec for spec in specs if "mirror_samples" in spec]
        assert shaped
        assert all(spec["mirror_samples"].startswith("sha256:") for spec in shaped)
