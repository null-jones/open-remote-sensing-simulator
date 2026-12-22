"""The renderer-independent checks, and proof that the cases catch wrong renderers.

``CAUGHT`` is the table in ``validation/README.md``: each fault is a renderer that differs from
the truth in one way, with the cases that must reject it and some that cannot.
"""

import math
from dataclasses import replace

import numpy as np
import pytest
from validation.l1 import cases
from validation.l1.checks import (
    Transfer,
    check_reciprocity,
    check_reflectance_linearity,
    check_sky_from_sun,
    check_sky_superposition,
    run_case,
    summary,
    with_sun,
)
from validation.l1.geometry import View
from validation.l1.radiometry import SkyShape, gradient_sky, lobe_sky
from validation.l1.reference import TracerRenderer

from orss.scene.spec import SceneSpec

SAMPLES = 100_000


_KEPT = {}


def _once(function, case):
    """``function(case)``, computed once. The case is kept, so its id stays its own."""
    key = (function, id(case))
    if key not in _KEPT:
        _KEPT[key] = (case, function(case))
    return _KEPT[key][1]


def truthful(case, seed):
    """The oracle with a little noise: a stand-in for a correct renderer, and fast."""
    oracle = _once(cases.Case.oracle, case)
    rng = np.random.default_rng(seed)
    images = []
    for image in (np.nan_to_num(oracle.k_dir_per_sr), oracle.k_sky):
        images.append(image + rng.normal(scale=1e-3 * max(image.max(), 1e-9), size=image.shape))
    return Transfer(images[0], images[1], SAMPLES)


def _on_case(change):
    return lambda case, seed: truthful(_once(change, case), seed)


def _on_images(k_dir=lambda k, case: k, k_sky=lambda k, case: k):
    def render(case, seed):
        t = truthful(case, seed)
        return Transfer(k_dir(t.k_dir_per_sr, case), k_sky(t.k_sky, case), t.samples)

    return render


def _cos_sun(case):
    return math.cos(math.radians(case.scene.sun.solar_zenith_deg))


def _mirror_sky(case):
    def flip(shape):
        return SkyShape(shape.name, lambda s: shape.along(s * np.array([-1.0, 1.0, 1.0])))

    return replace(case, sky=(case.sky[0], *(flip(s) for s in case.sky[1:])))


def _mirror_sun(case):
    sun = case.scene.sun
    scene = with_sun(case.scene, sun.solar_zenith_deg, -sun.solar_azimuth_deg)
    return replace(case, scene=scene)


def _isotropic_only(case):
    return replace(case, sky=(case.sky[0],) * len(case.sky))


def _no_wall(case):
    data = case.scene.model_dump()
    data["objects"] = {k: v for k, v in data["objects"].items() if v["geometry"]["type"] != "box"}
    return replace(case, scene=SceneSpec.model_validate(data))


def _ninths(case):
    view = case.view
    fine = replace(
        view, rows=9 * view.rows, columns=9 * view.columns, nadir_gsd_m=view.nadir_gsd_m / 9
    )
    return case.with_view(fine)


def _pixel_centres(case, seed):
    """The middle ninth of each pixel instead of an average over the pixel."""
    t = truthful(_once(_ninths, case), seed)
    return Transfer(t.k_dir_per_sr[4::9, 4::9], t.k_sky[:, 4::9, 4::9], SAMPLES)


def _shift_half(case):
    x, y, z = case.view.target_m
    return case.with_view(replace(case.view, target_m=(x + 0.5 * case.view.nadir_gsd_m, y, z)))


FAULTS = {
    "K_dir per unit horizontal irradiance": _on_images(k_dir=lambda k, c: k / _cos_sun(c)),
    "K_sky per unit irradiance": _on_images(k_sky=lambda k, c: k / math.pi),
    "sun azimuth counter-clockwise": _on_case(_mirror_sun),
    "sky azimuth counter-clockwise": _on_case(_mirror_sky),
    "anisotropic sky treated as isotropic": _on_case(_isotropic_only),
    "sky factor of a slope left out": _on_images(
        k_sky=lambda k, c: k / ((1 + math.cos(math.radians(30))) / 2)
    ),
    "sun and sky pass through objects": _on_case(_no_wall),
    "one reflection only": _on_case(lambda c: c.with_vertices(1)),
    "eight reflections compared with all": _on_case(lambda c: c.with_vertices(8)),
    "channels reversed": _on_images(lambda k, c: k[..., ::-1], lambda k, c: k[..., ::-1]),
    "image transposed": _on_images(
        lambda k, c: np.swapaxes(k, 0, 1), lambda k, c: np.swapaxes(k, 1, 2)
    ),
    "half-pixel shift": _on_case(_shift_half),
    "pixel centres only": _pixel_centres,
    "0.5% too bright": _on_images(lambda k, c: 1.005 * k, lambda k, c: 1.005 * k),
}
PLATE, SLOPE = cases.horizontal_plate(), cases.tilted_plate()
RECEIVER = cases.sloped_receiver()
LIT_RECEIVER = cases.sloped_receiver(solar_azimuth_deg=90.0)
MOSAIC, DIAGONAL = cases.panel_mosaic(), cases.diagonal_mixture()
SLANT = cases.diagonal_mixture(28.0)
BOX, EDGE = cases.oblique_box("box"), cases.shadow_edge()
SPHERE, PLATES = cases.ported_sphere(), cases.perpendicular_plates()
SHADE = cases.coloured_shadow()
CAUGHT = {  # fault: (cases that reject it, cases that cannot see it)
    "K_dir per unit horizontal irradiance": ([PLATE, SLOPE, MOSAIC], [RECEIVER]),
    "K_sky per unit irradiance": ([PLATE, SLOPE, RECEIVER, EDGE], []),
    "sun azimuth counter-clockwise": ([SLOPE, EDGE, BOX], [PLATE, MOSAIC]),
    "sky azimuth counter-clockwise": ([SLOPE, RECEIVER, BOX], [PLATE, EDGE, SPHERE]),
    "anisotropic sky treated as isotropic": ([SLOPE, RECEIVER, PLATE], [EDGE, SPHERE]),
    "sky factor of a slope left out": ([RECEIVER], []),
    "sun and sky pass through objects": ([RECEIVER, EDGE], [PLATE]),
    "one reflection only": ([SPHERE, PLATES, SHADE], [PLATE, SLOPE, EDGE, BOX, RECEIVER]),
    "eight reflections compared with all": ([SPHERE], [PLATES]),
    "channels reversed": ([PLATE, SLOPE, PLATES, SPHERE], []),
    "image transposed": ([MOSAIC, EDGE, BOX], [PLATE]),
    "half-pixel shift": ([MOSAIC, DIAGONAL, EDGE, BOX], [PLATE]),
    "pixel centres only": ([MOSAIC, SLANT, BOX], [PLATE]),
    "0.5% too bright": ([PLATE, SLOPE, MOSAIC, PLATES, SPHERE], []),
}


def _passes(render, case):
    results = run_case(render, case, np.random.SeedSequence([9, 9]))
    return all(r.passed for r in results), summary(results)


@pytest.mark.parametrize("case", [PLATE, SLOPE, RECEIVER, LIT_RECEIVER, DIAGONAL, SPHERE])
def test_a_correct_renderer_passes(case):
    passed, text = _passes(truthful, case)
    assert passed, text


@pytest.mark.parametrize(
    ("fault", "case", "caught"),
    [
        pytest.param(
            fault,
            case,
            caught,
            id=f"{fault}-{case.name}-{'caught' if caught else 'missed'}",
        )
        for fault, (catchers, blind) in CAUGHT.items()
        for caught, group in ((True, catchers), (False, blind))
        for case in group
    ],
)
def test_faults_are_caught_where_the_table_says(fault, case, caught):
    passed, text = _passes(FAULTS[fault], case)
    assert passed != caught, text


def test_truth_layers_are_compared_when_given():
    def render(case, seed, flaw=0.0):
        oracle = _once(cases.Case.oracle, case)
        layers = {name: layer + flaw for name, layer in oracle.abundance.items()}
        shadow = None if oracle.shadow_fraction is None else oracle.shadow_fraction + 2 * flaw
        return replace(truthful(case, seed), abundance=layers, shadow_fraction=shadow)

    good = run_case(render, EDGE, np.random.SeedSequence(1))
    assert all(r.passed for r in good), summary(good)
    assert sum("abundance" in r.name for r in good) == 4  # ground and slab, twice each
    bad = run_case(lambda c, s: render(c, s, 1e-3), EDGE, np.random.SeedSequence(1))
    assert {r.name.split(", ")[1] for r in bad if not r.passed} == {
        "abundance of black",
        "abundance of ground",
        "shadow fraction",
    }


def test_wrong_shapes_are_named():
    def transposed(case, seed):
        t = truthful(case, seed)
        return replace(t, k_dir_per_sr=np.swapaxes(t.k_dir_per_sr, 0, 1))

    with pytest.raises(ValueError, match=r"K_dir must have shape \(12, 14, 3\)"):
        run_case(transposed, cases.perpendicular_plates().with_view(View(12, 14, 0.1, 50.0)), SEED)


def test_a_noisy_renderer_does_not_pass_by_being_noisy():
    def noisy(case, seed):
        t = truthful(case, seed)
        noise = np.random.default_rng(seed).normal(size=t.k_dir_per_sr.shape)
        return Transfer(t.k_dir_per_sr * (1 + noise), t.k_sky, t.samples)

    passed, text = _passes(noisy, PLATE)
    assert not passed
    assert "too noisy" in text


TRACER = TracerRenderer(samples=40, vertices=6)
SEED = np.random.SeedSequence([20, 26])
# The two plates fill the view from both directions used below.
SMALL_PLATES = PLATES.with_view(replace(PLATES.view, rows=24, columns=24))
SKY_PAIR = (gradient_sky(90), lobe_sky(40, 200))


def test_superposition_of_skies():
    result = check_sky_superposition(TRACER, SMALL_PLATES, *SKY_PAIR, SEED)
    assert result.passed, result

    def offset(case, seed):
        t = TRACER(case, seed)
        return Transfer(t.k_dir_per_sr, t.k_sky + 0.01, t.samples)

    assert not check_sky_superposition(offset, SMALL_PLATES, *SKY_PAIR, SEED).passed


def test_linearity_in_reflectance_holds_only_without_interreflection():
    single = check_reflectance_linearity(TRACER, SLOPE, SEED)
    assert all(r.passed for r in single), summary(single)
    tracer = TracerRenderer(samples=150, vertices=6)
    multiple = check_reflectance_linearity(tracer, SMALL_PLATES, SEED)
    assert not any(r.passed for r in multiple)


@pytest.mark.parametrize("projection", ["orthographic", "perspective"])
def test_reciprocity(projection):
    case = replace(SMALL_PLATES, view=replace(SMALL_PLATES.view, projection=projection))
    tracer = TracerRenderer(samples=100, vertices=6)
    result = check_reciprocity(tracer, case, (25.0, 60.0), SEED)
    assert result.passed, result


def test_reciprocity_finds_a_missing_cosine():
    """A surface as bright at grazing as at normal incidence is not reciprocal."""

    def wrong(case, seed):
        t = TRACER(case, seed)
        return Transfer(t.k_dir_per_sr / _cos_sun(case), t.k_sky, t.samples)

    plate = replace(
        cases.tilted_plate(0.0), view=View(24, 24, 0.5, target_m=(0, 0, 4)).orthographic()
    )
    assert check_reciprocity(TRACER, plate, (50.0, 90.0), SEED).passed
    assert not check_reciprocity(wrong, plate, (50.0, 90.0), SEED).passed


def test_the_sky_is_a_sum_of_suns():
    case = replace(SMALL_PLATES, view=replace(SMALL_PLATES.view, rows=8, columns=8))
    case = replace(case, sky=cases.SKIES)
    results = check_sky_from_sun(TRACER, case, SEED, suns=256)
    assert all(r.passed for r in results), summary(results)

    def per_irradiance(case, seed):
        t = TRACER(case, seed)
        return Transfer(t.k_dir_per_sr, t.k_sky / math.pi, t.samples)

    assert not any(r.passed for r in check_sky_from_sun(per_irradiance, case, SEED, suns=256))
