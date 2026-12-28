"""CR-1: paint under a clear coat against an integral of the GGX lobe written here."""

import math
from typing import Any

import numpy as np
import pytest
from tests.render import test_detail
from tests.render.render_helpers import WL, curve, parts_scene, plane, settings, small_camera

from orss.render import tracer
from orss.render.camera import direction_vector
from orss.render.coat import MEASUREMENT_ANGLE_DEG, coated_gloss
from orss.render.materials import Gloss, Lambertian, MaterialTable, constant_curve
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


def e8() -> float:
    return albedo(math.cos(math.radians(MEASUREMENT_ANGLE_DEG)))


def test_cr1_1_a_paint_darker_than_its_coat_keeps_the_coat_and_has_nothing_under_it():
    """A clear coat is neutral: it is not weakened at the wavelengths where the paint is dark."""
    made = coated_gloss(curve("dark", 0.02, 0.04, 0.3), F0, ALPHA)
    assert made.f0.same_values(constant_curve(F0))
    assert made.diffuse.values[0] == 0.0
    assert made.albedo is not None
    assert made.albedo.values[0] == pytest.approx(e8(), abs=2e-4)  # brighter than the spectrum
    np.testing.assert_allclose(made.albedo.values[2], 0.3, rtol=1e-12)


def test_cr1_1_dirt_keeps_its_own_colour_over_a_dark_paint():
    """The coat is taken out of the clean paint, and the dirt is mixed in after."""
    paint, soil = curve("dark", 0.01, 0.01, 0.01), curve("soil", 0.1, 0.3, 0.6)
    made = coated_gloss(paint, F0, ALPHA, cover=0.5, dirt=soil)
    assert made.albedo is not None
    np.testing.assert_allclose(made.albedo.values, 0.5 * e8() + 0.5 * soil.values, rtol=3e-3)
    g8 = 1 - e8()
    np.testing.assert_allclose(made.diffuse.values, 0.5 * soil.values / g8, atol=1.5e-3)


def test_cr1_1_a_spectrum_read_without_the_reflection_has_it_added():
    made = coated_gloss(curve("paint", *PAINT), F0, ALPHA, in_spectrum=False)
    assert made.albedo is not None
    np.testing.assert_allclose(made.albedo.values, PAINT + e8(), rtol=3e-3)
    np.testing.assert_allclose(made.diffuse.values, PAINT / (1 - e8()), atol=2e-3)


@pytest.mark.parametrize("view", [(30.0, 0.0), (45.0, 180.0)])
def test_cr1_2_dirt_takes_the_lobe_off_its_share_of_sun_and_sky(view):
    """Black paint under black dirt on half: only half a coat's reflection is left, from the
    sun (light sampling) and from the sky (the surface's own sampling)."""
    black = curve("black", 0.0, 0.0, 0.0)
    material = coated_gloss(black, F0, ALPHA, cover=0.5, dirt=curve("soot", 0.0, 0.0, 0.0))
    scene = parts_scene([(*plane(200.0, 0.01), [0])], [material])
    camera = small_camera(
        8, 8, view_zenith_deg=view[0], view_azimuth_deg=view[1], projection="orthographic"
    )
    found = [
        terms(
            Renderer(
                scene,
                camera,
                SUN_DEG,
                180.0,
                settings=settings(samples_per_pixel=256, seed=int(seed)),
            )
        )
        for seed in np.random.SeedSequence([204, int(view[0])]).generate_state(8)
    ]
    wo = direction_vector(*view)
    sun = 0.5 * lobe(wo, direction_vector(SUN_DEG, 180.0), F0, ALPHA) * COS_SUN
    k_dir = np.array([a for a, _ in found]).mean(0)
    np.testing.assert_allclose(k_dir, sun, rtol=3e-3)
    k_sky = np.array([b for _, b in found])
    error = k_sky.std(0, ddof=1) / math.sqrt(len(k_sky))
    assert np.all(np.abs(k_sky.mean(0) - 0.5 * albedo(float(wo[2]))) <= 5 * error + 3e-4)


def test_cr1_1_a_coat_smoother_than_a_tenth_has_a_twin_of_a_tenth():
    table = MaterialTable([coated_gloss(curve("paint", *PAINT), F0, ALPHA)])
    twin = int(table.caustic_twin[0])
    assert twin != 0
    assert table.alpha[twin] == pytest.approx(0.1)
    rough = MaterialTable([coated_gloss(curve("paint", *PAINT), F0, 0.3)])
    assert list(rough.caustic_twin) == [0]


def test_cr1_1_a_narrow_reflection_in_a_coat_counts_as_a_mirrors(monkeypatch):
    """What a car mirrors is not traced as after a diffuse bounce."""
    seen: list[tuple[np.ndarray, np.ndarray]] = []
    real = tracer._scatter

    def spy(*args: Any, **kwargs: Any) -> Any:
        out = real(*args, **kwargs)
        seen.append((out.diffused.copy(), out.narrow.copy()))
        return out

    monkeypatch.setattr(tracer, "_scatter", spy)
    terms(plate(1, PAINT, (0.0, 0.0), samples=64))
    diffused, narrow = seen[0]
    assert narrow.any()
    assert not narrow.all()
    np.testing.assert_array_equal(diffused, ~narrow)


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
        "in_spectrum": True,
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
    np.testing.assert_allclose(made.albedo.evaluate(WL), mixed, rtol=1e-3)
    clean = (PAINT - e8()) / (1 - e8())
    np.testing.assert_allclose(
        made.diffuse.evaluate(WL),
        (1 - amount) * clean + amount * 0.2 / (1 - e8()),
        atol=1.5e-3,
    )


def reflectance_of(doc: dict[str, Any]) -> np.ndarray:
    renderer = Renderer(
        compile_scene(SceneSpec.model_validate(doc)),
        small_camera(),
        SUN_DEG,
        180.0,
        settings=settings(surface_reflectance=True),
    )
    (tile,) = renderer.tiles()
    return np.asarray(tile.surface_reflectance(WL))


def test_cr1_1_surface_reflectance_of_a_coat_under_layers_is_its_spectrum():
    def layered(coat: dict[str, Any] | None) -> dict[str, Any]:
        doc = document(coat)
        doc["materials"]["worn"] = {
            "type": "layered",
            "base": {"material": "paint"},
            "layers": [{"type": "noise", "material": "mud", "coverage": 0.3, "scales_m": [0.5]}],
        }
        doc["ground"] = {"material": "worn"}
        return doc

    np.testing.assert_allclose(reflectance_of(layered({})), reflectance_of(layered(None)), 1e-4)


@pytest.mark.parametrize("dirty", [False, True])
def test_cr1_1_a_map_under_a_coat_scales_the_paint_and_not_the_lobe(tmp_path, dirty):
    more = {"dirt": {"material": "grime", "amount": 0.4}} if dirty else {}
    shade = test_detail.png(np.full((4, 4), 230))
    spec = test_detail.scene(tmp_path, shade, {"brightness": 0.3}, **more)
    doc = spec.model_dump(mode="json", exclude_none=True)
    _, plain = test_detail.render(tmp_path, spec)
    doc["materials"]["slot"]["coat"] = {}
    built, coated = test_detail.render(tmp_path, SceneSpec.model_validate(doc))

    cover = 0.4 if dirty else 0.0
    mixed = (1 - cover) * np.array(test_detail.SLOT) + cover * np.array(test_detail.DIRT)
    bare = plain.surface_reflectance(test_detail.WL)[4, 4]
    factor = bare / mixed
    assert abs(factor[0] - 1) > 0.1  # the map does something
    lobe_part = (1 - cover) * e8()
    np.testing.assert_allclose(
        coated.surface_reflectance(test_detail.WL)[4, 4],
        factor * (mixed - lobe_part) + lobe_part,
        rtol=2e-3,
    )
    (made,) = [m for m in built.materials.materials if isinstance(m, Gloss) and m.scale is not None]
    assert made.clear == pytest.approx(1 - cover)


def test_cr1_1_roughening_reaches_a_coat_after_a_diffuse_bounce():
    doc = document(
        {},
        geometry={"type": "box", "size_m": [1.0, 1.0, 1.0]},
        transform={"translation_m": [0.5, 0.0, 0.5]},
    )
    doc["ground"] = {"material": "mud"}
    scene = compile_scene(SceneSpec.model_validate(doc))

    def sky(roughening: bool) -> np.ndarray:
        renderer = Renderer(
            scene,
            small_camera(),
            SUN_DEG,
            180.0,
            settings=settings(caustic_roughening=roughening, samples_per_pixel=64),
        )
        return terms(renderer)[0]

    assert not np.array_equal(sky(True), sky(False))


def test_cr1_1_a_coated_water_bottom_is_refused():
    doc = document({})
    doc["water"] = {"bottom": {"material": "paint", "depth": 2.0}}
    with pytest.raises(ValueError, match="coated bottoms are not there yet"):
        SceneSpec.model_validate(doc)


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


def test_cr1_1_a_surface_brighter_than_its_spectrum_is_said():
    doc = document({"normal_reflectance": 0.08})
    issues = compile_scene(SceneSpec.model_validate(doc)).issues
    assert any("brighter than the spectrum, by up to 0.0" in note for note in issues)
    bright = document({"normal_reflectance": 0.02})
    assert not compile_scene(SceneSpec.model_validate(bright)).issues


@pytest.mark.parametrize(
    "coat",
    [{"normal_reflectance": 0.5}, {"roughness": 0.01}, {"thickness_um": 40}],
)
def test_cr1_1_the_document_refuses_a_coat_out_of_range(coat):
    with pytest.raises(ValueError, match="coat"):
        SceneSpec.model_validate(document(coat))


def test_constant_coat_is_not_a_new_spectrum():
    made = coated_gloss(constant_curve(0.5), F0, ALPHA)
    assert made.f0.same_values(constant_curve(F0))
