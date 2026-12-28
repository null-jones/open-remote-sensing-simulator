"""CR-1: paint under a clear coat against an integral of the GGX lobe written here."""

import math
from typing import Any

import numpy as np
import pytest
from tests.render.render_helpers import WL, curve, parts_scene, plane, settings, small_camera

from orss.render.camera import direction_vector
from orss.render.coat import MEASUREMENT_ANGLE_DEG, coated_gloss
from orss.render.materials import Gloss, Lambertian, constant_curve
from orss.render.renderer import Renderer
from orss.render.scene import compile_scene
from orss.scene.spec.models import SceneSpec

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

PAINT = np.array([0.05, 0.3, 0.8])
F0, ALPHA = 0.04, 0.03  # the defaults of a coat
SUN_DEG = 30.0
COS_SUN = math.cos(math.radians(SUN_DEG))
#: (zenith, azimuth) of the camera; the sun stands in the south, so azimuth 0 faces its mirror
VIEWS = ((0.0, 0.0), (30.0, 0.0), (30.0, 180.0), (45.0, 0.0), (60.0, 90.0))


def lobe(wo: np.ndarray, wi: np.ndarray, f0: float, alpha: float) -> np.ndarray:
    """``D G F / (4 cos_o cos_i)`` of Walter et al. 2007 with Schlick's F, up = z."""
    h = wo + wi
    h = h / np.linalg.norm(h, axis=-1, keepdims=True)
    cos_o, cos_i, cos_h = wo[..., 2], wi[..., 2], h[..., 2]
    d = alpha**2 / (math.pi * (cos_h**2 * (alpha**2 - 1) + 1) ** 2)

    def g1(c: np.ndarray) -> np.ndarray:
        return 2 / (1 + np.sqrt(1 + alpha**2 * (1 / c**2 - 1)))

    fresnel = f0 + (1 - f0) * (1 - np.clip((wo * h).sum(-1), 0, 1)) ** 5
    return d * g1(cos_o) * g1(cos_i) * fresnel / (4 * cos_o * cos_i)


def albedo(mu: float, f0: float = F0, alpha: float = ALPHA) -> float:
    """The lobe integrated over the hemisphere of light, by a midpoint rule over the half
    vector's slope (so that a narrow lobe is resolved); ``d wi = 4 (o.h) d h``."""
    n = 800
    u = (np.arange(n) + 0.5) / n
    phi = (np.arange(n) + 0.5) * 2 * math.pi / n
    # tan(theta_h) = alpha sqrt(u / (1 - u)) spreads the points as D does
    slope = alpha * np.sqrt(u / (1 - u))
    theta = np.arctan(slope)[:, None]
    h = np.stack(
        np.broadcast_arrays(
            np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)
        ),
        axis=-1,
    )
    wo = np.array([math.sqrt(1 - mu**2), 0.0, mu])
    oh = h @ wo
    wi = 2 * oh[..., None] * h - wo
    up = (oh > 0) & (wi[..., 2] > 0)
    value = np.zeros(up.shape)
    value[up] = lobe(wo, wi[up], f0, alpha) * wi[up][:, 2] * 4 * oh[up]
    # d(theta) / du of the spacing above
    spread = (alpha**2 / (2 * slope * (1 - u) ** 2 * (1 + slope**2)))[:, None]
    return float((value * np.sin(theta) * spread).sum() * (2 * math.pi / n) / n)


def substrate(paint: np.ndarray) -> np.ndarray:
    """``rho`` such that a surface returns ``paint`` under the light of the measurement."""
    e8 = albedo(math.cos(math.radians(MEASUREMENT_ANGLE_DEG)))
    return (paint - e8) / (1 - e8)


def plate(seed: int, paint: np.ndarray, view: tuple[float, float], samples: int = 256) -> Renderer:
    material = coated_gloss(curve("paint", *paint), F0, ALPHA)
    scene = parts_scene([(*plane(200.0, 0.01), [0])], [material])
    camera = small_camera(
        8, 8, view_zenith_deg=view[0], view_azimuth_deg=view[1], projection="orthographic"
    )
    return Renderer(
        scene, camera, SUN_DEG, 180.0, settings=settings(samples_per_pixel=samples, seed=seed)
    )


def terms(renderer: Renderer) -> tuple[np.ndarray, np.ndarray]:
    block = next(iter(renderer.tiles())).transfer(WL)
    return block.k_dir.mean((0, 1)), block.k_sky[0].mean((0, 1))


def test_cr1_2_a_coated_plate_matches_the_integral_of_the_lobe_in_five_directions():
    rho = substrate(PAINT)
    sun = direction_vector(SUN_DEG, 180.0)
    # g(mu) = 1 - E(mu), n = 2 int g mu dmu
    mu = (np.arange(48) + 0.5) / 48
    g = np.array([1 - albedo(float(m)) for m in mu])
    norm = 2 * float((g * mu).sum()) / 48
    for view in VIEWS:
        wo = direction_vector(*view)
        e_o = albedo(float(wo[2]))
        f = lobe(wo, sun, F0, ALPHA) + rho / math.pi * (1 - e_o) * (1 - albedo(COS_SUN)) / norm
        want_sun = f * COS_SUN
        want_sky = e_o + rho * (1 - e_o)
        found = [
            terms(plate(int(seed), PAINT, view))
            for seed in np.random.SeedSequence([201, int(view[0]), int(view[1])]).generate_state(8)
        ]
        k_dir = np.array([a for a, _ in found])
        k_sky = np.array([b for _, b in found])
        # the sun term has no randomness on a plate seen in parallel rays: 0.001 of albedo is
        # added to the table against energy creation, 0.3 per cent at most of the substrate
        np.testing.assert_allclose(k_dir.mean(0), want_sun, rtol=3e-3)
        error = k_sky.std(0, ddof=1) / math.sqrt(len(k_sky))
        # the same margin, absolute
        assert np.all(np.abs(k_sky.mean(0) - want_sky) <= 5 * error + 1.5e-3), view
        np.testing.assert_allclose(k_sky.mean(0), want_sky, atol=6e-3)


def test_cr1_2_under_the_light_of_the_measurement_the_plate_returns_its_spectrum():
    """Nothing is counted twice: seen 8 degrees off the normal (the same, by reciprocity)."""
    found = np.array(
        [
            terms(plate(int(seed), PAINT, (MEASUREMENT_ANGLE_DEG, 0.0)))[1]
            for seed in np.random.SeedSequence(202).generate_state(8)
        ]
    )
    error = found.std(0, ddof=1) / math.sqrt(len(found))
    assert np.all(np.abs(found.mean(0) - PAINT) <= 5 * error + 1.5e-3)


@pytest.mark.parametrize("view_zenith_deg", [0.0, 45.0, 75.0, 87.0])
def test_cr1_3_a_coated_white_plate_never_returns_more_than_it_receives(view_zenith_deg):
    white = np.ones(3)
    found = np.array(
        [
            terms(plate(int(seed), white, (view_zenith_deg, 0.0), samples=128))[1]
            for seed in np.random.SeedSequence(203).generate_state(6)
        ]
    )
    error = found.std(0, ddof=1) / math.sqrt(len(found))
    assert np.all(found.mean(0) <= 1.0 + 5 * error + 5e-4)
    assert np.all(found.mean(0) >= 0.99 - 5 * error)  # and hardly anything is lost


def test_cr1_1_paint_darker_than_its_coat_keeps_its_spectrum():
    dark = curve("dark", 0.02, 0.04, 0.3)
    made = coated_gloss(dark, F0, ALPHA)
    e8 = albedo(math.cos(math.radians(MEASUREMENT_ANGLE_DEG)))
    assert made.diffuse.values[0] == 0.0
    assert made.f0.values[0] < 0.6 * F0
    assert made.f0.values[2] == F0
    assert e8 == pytest.approx(0.04, abs=0.001)


# --------------------------------------------------------------------------- scene documents


def spectral(values: np.ndarray | list[float]) -> dict[str, Any]:
    return {
        "type": "tabulated",
        "wavelength_nm": [float(w) for w in WL],
        "values": [float(v) for v in values],
    }


def document(coat: dict[str, Any] | None = None, **box: Any) -> dict[str, Any]:
    paint: dict[str, Any] = {"reflectance": spectral(PAINT)}
    if coat is not None:
        paint["coat"] = coat
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": SUN_DEG, "solar_azimuth_deg": 180.0},
        "ground": {"material": "paint"},
        "materials": {"paint": paint, "mud": {"reflectance": spectral([0.2, 0.2, 0.2])}},
        "objects": {
            "slab": {
                "geometry": {"type": "box", "size_m": [1.0, 1.0, 0.1]},
                "transform": {"translation_m": [40.0, 0.0, 0.05]},
                "material": "paint",
                "semantic_class": "vehicle",
                "instance_id": 1,
                **box,
            }
        },
    }


def test_cr1_1_a_coat_compiles_to_the_renderers_gloss_and_its_absence_to_lambert():
    spec = SceneSpec.model_validate(document({}))
    assert spec.materials["paint"].model_dump()["coat"] == {
        "normal_reflectance": F0,
        "roughness": ALPHA,
    }
    table = compile_scene(spec).materials
    assert any(isinstance(m, Gloss) for m in table.materials)
    assert table.has_coat
    bare = SceneSpec.model_validate(document())
    assert "coat" not in bare.model_dump()["materials"]["paint"]
    assert "coat" not in bare.model_dump_json()
    plain = compile_scene(bare).materials
    assert not plain.has_coat
    assert not any(isinstance(m, Gloss) for m in plain.materials)


def test_cr1_1_surface_reflectance_of_coated_paint_is_its_spectrum():
    scene = compile_scene(SceneSpec.model_validate(document({})))
    renderer = Renderer(
        scene,
        small_camera(),
        SUN_DEG,
        180.0,
        settings=settings(surface_reflectance=True),
    )
    (tile,) = renderer.tiles()
    np.testing.assert_allclose(
        tile.surface_reflectance(WL), np.broadcast_to(PAINT, (8, 8, 3)), rtol=1e-5
    )


def test_cr1_1_dirt_takes_the_gloss_off_its_share_and_keeps_the_mixed_reflectance():
    amount = 0.4
    spec = SceneSpec.model_validate(document({}, dirt={"material": "mud", "amount": amount}))
    table = compile_scene(spec).materials
    (made,) = [m for m in table.materials if isinstance(m, Gloss) and m.clear < 1]
    assert made.clear == pytest.approx(1 - amount)
    assert made.albedo is not None
    mixed = (1 - amount) * PAINT + amount * 0.2
    np.testing.assert_allclose(made.albedo.evaluate(WL), mixed, rtol=1e-12)
    e8 = albedo(math.cos(math.radians(MEASUREMENT_ANGLE_DEG)))
    np.testing.assert_allclose(
        made.diffuse.evaluate(WL), (mixed - (1 - amount) * e8) / (1 - e8), atol=1.5e-3
    )


def test_cr1_1_a_coat_on_a_layer_of_a_surface_is_gloss_too():
    doc = document({})
    doc["materials"]["worn"] = {
        "type": "layered",
        "base": {"material": "paint"},
        "layers": [{"type": "noise", "material": "mud", "coverage": 0.3, "scales_m": [0.5]}],
    }
    doc["ground"] = {"material": "worn"}
    table = compile_scene(SceneSpec.model_validate(doc)).materials
    assert table.has_coat
    assert any(isinstance(m, Lambertian) for m in table.materials)


def test_cr1_1_a_coat_too_bright_for_the_spectrum_is_said():
    doc = document({"normal_reflectance": 0.08})
    issues = compile_scene(SceneSpec.model_validate(doc)).issues
    assert any("darker than the reflection" in note for note in issues)


@pytest.mark.parametrize(
    "coat",
    [{"normal_reflectance": 0.5}, {"roughness": 0.001}, {"thickness_um": 40}],
)
def test_cr1_1_the_document_refuses_a_coat_out_of_range(coat):
    with pytest.raises(ValueError, match="coat"):
        SceneSpec.model_validate(document(coat))


def test_constant_coat_is_not_a_new_spectrum():
    made = coated_gloss(constant_curve(0.5), F0, ALPHA)
    assert made.f0.same_values(constant_curve(F0))
