"""WP-1.13p-1: the layer kind ``ramp`` (docs/development/design/open-ground.md)."""

import math
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from orss.errors import InvalidSurfaceParameterError
from orss.scene.layered import CompiledScene, compile_scene, layer_seed
from orss.scene.spec.models import SceneSpec
from orss.scene.spec.surface_checks import (
    estimate_seconds_per_million,
    surface_warnings,
)
from orss.scene.spec.surface_cost import charge
from orss.scene.surface import Ramp, derive_seed, ramp_mean_weights, ramp_weights
from orss.services.geometry.plan import ground_shapes
from orss.services.specs.documents import check_data

SHARES = (0.55, 0.33, 0.11, 0.01)
MIXES = (0.02, 0.35, 1.0)
NAMES = ("lush", "thin", "dry", "soil")
REFLECTANCE = {"lush": 0.05, "thin": 0.12, "dry": 0.22, "soil": 0.3}


def seeds(count: int, entropy: int) -> list[int]:
    return [int(s) for s in np.random.SeedSequence(entropy).generate_state(count, np.uint64)]


def points(n: int, extent: float, seed: int) -> npt.NDArray[np.float64]:
    return np.random.default_rng(seed).uniform(0.0, extent, (n, 2))


# --------------------------------------------------------------------------- the closed form


@pytest.mark.parametrize("mix", [*MIXES, 0.7])
@pytest.mark.parametrize("shares", [SHARES, (0.5, 0.5), (0.001, 0.998, 0.001), (0.125,) * 8])
def test_weights_are_not_negative_and_sum_to_one(shares: tuple[float, ...], mix: float) -> None:
    """WP-1.13p-1: weights at least 0 with sum 1 within 1e-12."""
    u = np.concatenate([np.linspace(0.0, 1.0, 100_001), np.cumsum(shares).clip(0, 1)])
    w = ramp_weights(u, shares, mix)
    assert w.min() >= 0.0
    assert np.abs(w.sum(axis=1) - 1.0).max() < 1e-12


@pytest.mark.parametrize("mix", [*MIXES, 0.7])
def test_the_mean_over_the_ramp_is_the_share(mix: float) -> None:
    """WP-1.13p-1: mean shares are exact for every ``mix`` (midpoint rule on 10^6 places)."""
    u = (np.arange(1_000_000) + 0.5) / 1_000_000
    assert ramp_weights(u, SHARES, mix).mean(axis=0) == pytest.approx(SHARES, abs=1e-8)


@pytest.mark.parametrize("part", [(0.0, 1.0), (0.1, 0.4), (0.62, 0.99)])
@pytest.mark.parametrize("mix", MIXES)
def test_the_mean_over_a_part_is_the_closed_form(mix: float, part: tuple[float, float]) -> None:
    """WP-1.13p-1: the mean over one part of the ramp, against quadrature of the weights."""
    start, stop = part
    u = start + (stop - start) * (np.arange(1_000_000) + 0.5) / 1_000_000
    expected = ramp_weights(u, SHARES, mix).mean(axis=0)
    assert ramp_mean_weights(SHARES, mix, start, stop) == pytest.approx(expected, abs=1e-8)


def test_a_part_of_no_width_is_the_weights_at_that_place() -> None:
    assert ramp_mean_weights(SHARES, 0.35, 0.4, 0.4) == pytest.approx(
        ramp_weights([0.4], SHARES, 0.35)[0], abs=1e-12
    )


def test_the_ends_of_the_ramp_are_not_flat() -> None:
    """WP-1.13p-1: a window sliding along the ramp gives two flat tones (its greenest weight is
    the same at u 0 and 0.1, and at 0.9 and 1). The design's own numbers at mix 0.35."""
    green = ramp_weights([0.0, 0.1, 0.9, 1.0], SHARES, 0.35)[:, 0]
    assert green[0] - green[1] > 0.02
    assert green[2] - green[3] > 0.02
    assert green[0] - green[1] == pytest.approx(0.029, abs=5e-4)
    assert green[2] - green[3] == pytest.approx(0.047, abs=5e-4)


def test_a_small_mix_gives_patches_of_one_stop_in_order() -> None:
    """The middle of each stop's part of the ramp holds that stop."""
    summed = np.concatenate([[0.0], np.cumsum(SHARES)])
    middles = (summed[:-1] + summed[1:]) / 2
    w = ramp_weights(middles, SHARES, 0.02)
    assert np.diag(w)[:3].min() > 0.98
    assert w[3, 3] > 0.5  # a part of 0.01 is as narrow as the mixing


@pytest.mark.parametrize(
    ("u", "shares", "mix"),
    [([-0.1], SHARES, 0.5), ([0.5], (0.5, 0.6), 0.5), ([0.5], SHARES, 0.0), ([0.5], (1.0,), 0.5)],
)
def test_bad_arguments_are_refused(u: list[float], shares: tuple[float, ...], mix: float) -> None:
    with pytest.raises(InvalidSurfaceParameterError):
        ramp_weights(u, shares, mix)


# --------------------------------------------------------------------------- over the ground


def test_shares_over_a_square_kilometre_are_those_asked_for() -> None:
    """WP-1.13p-1: |z| < 5 against the standard error of one 1 km² estimate (from 20 seeds), for
    three seeds and three mixes. The mean of the twenty is held to 0.003: the noise's measured
    distribution function, which makes it uniform, is good to about 0.002. A small share is held
    to a part of itself: the noise's own limit is about 2 % of a share of 0.01."""
    places = {
        seed: Ramp(seed, SHARES).places(points(60_000, 1000.0, i))
        for i, seed in enumerate(seeds(23, 1801))
    }
    every = list(places.values())
    for mix in MIXES:
        means = np.array([ramp_weights(u, SHARES, mix).mean(axis=0) for u in every])
        spread = means[3:].std(axis=0, ddof=1)
        # at mix 1 the shares are the same everywhere and nothing spreads
        assert np.all(np.abs(means[:3] - SHARES) < 5 * spread + 1e-12)
        error = np.abs(means[3:].mean(axis=0) - SHARES)
        assert error.max() < 0.003
        assert np.all(error < 0.06 * np.array(SHARES))


@pytest.mark.parametrize("direction", [25.0, 115.0])
def test_patches_are_longer_along_the_direction(direction: float) -> None:
    """WP-1.13p-1: places 8 m apart resemble each other more along ``direction_deg`` than
    across it (stretch 4), and alike in both without stretch."""
    at = points(200_000, 600.0, 2)
    turn = math.radians(direction)
    along = 8.0 * np.array([math.cos(turn), math.sin(turn)])
    across = np.array([-along[1], along[0]])

    def alike(ramp: Ramp, step: npt.NDArray[np.float64]) -> float:
        return float(np.corrcoef(ramp.places(at), ramp.places(at + step))[0, 1])

    long = Ramp(5, SHARES, (16.0, 5.0), stretch=4.0, direction_deg=direction)
    assert alike(long, along) - alike(long, across) > 0.25
    round_ = Ramp(5, SHARES, (16.0, 5.0), direction_deg=direction)
    assert abs(alike(round_, along) - alike(round_, across)) < 0.08


def square(x: float, y: float, side: float) -> tuple[tuple[float, float], ...]:
    return ((x, y), (x + side, y), (x + side, y + side), (x, y + side))


PARTS = ((0.0, 0.4), (0.3, 1.0), (0.7, 0.7))


def test_each_area_has_the_shares_of_its_part() -> None:
    """WP-1.13p-1: each outline's mean shares equal the closed-form integral over its part,
    |z| < 5 against the spread of 20 seeds."""
    areas = tuple(((square(400.0 * i, 0.0, 300.0), ()), a, b) for i, (a, b) in enumerate(PARTS))
    means = []
    for number, seed in enumerate(seeds(20, 1802)):
        ramp = Ramp(seed, SHARES, areas=areas)
        means.append(
            [
                ramp.weights(points(20_000, 300.0, number) + np.array([400.0 * i, 0.0])).mean(
                    axis=0
                )
                for i in range(len(PARTS))
            ]
        )
    found = np.array(means)  # (seeds, areas, stops)
    for i, (start, stop) in enumerate(PARTS):
        expected = ramp_mean_weights(SHARES, 0.35, start, stop)
        error = found[:, i].std(axis=0, ddof=1) / math.sqrt(len(found))
        difference = found[:, i].mean(axis=0) - expected
        # a part of no width has no spread: its weights are the same everywhere
        assert np.all(np.abs(difference) < 5 * error + 1e-12), (i, difference / error)


def test_the_last_of_overlapping_areas_counts_and_outside_is_the_whole_ramp() -> None:
    areas = (((square(0, 0, 100), ()), 0.0, 0.0), ((square(50, 0, 100), ()), 1.0, 1.0))
    places = Ramp(7, SHARES, areas=areas).places([[25.0, 25.0], [75.0, 25.0], [125.0, 25.0]])
    assert places.tolist() == [0.0, 1.0, 1.0]
    outside = [[300.0, 25.0], [310.0, 40.0]]
    assert Ramp(7, SHARES, areas=areas).places(outside) == pytest.approx(
        Ramp(7, SHARES).places(outside), abs=0
    )


def test_a_hole_is_outside_its_area() -> None:
    area = ((square(0, 0, 100), (square(40, 40, 20),)), 0.0, 0.0)
    ramp = Ramp(7, SHARES, areas=(area,))
    inside, hole = ramp.places([[10.0, 10.0], [50.0, 50.0]])
    assert inside == 0.0
    assert hole == pytest.approx(Ramp(7, SHARES).places([[50.0, 50.0]])[0], abs=0)


# --------------------------------------------------------------------------- in the document


def stops(**extra: Any) -> list[dict[str, Any]]:
    return [
        {"material": name, "share": share, **extra}
        for name, share in zip(NAMES, SHARES, strict=True)
    ]


def scene(base: dict[str, Any], layers: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 180},
        "ground": {"material": "lot", "semantic_class": "ground"},
        "materials": {
            **{name: {"reflectance": value} for name, value in REFLECTANCE.items()},
            "lot": {"type": "layered", "base": base, "layers": layers or []},
        },
    }


RAMP = {"type": "ramp", "stops": stops()}


def compiled(document: dict[str, Any]) -> CompiledScene:
    return compile_scene(SceneSpec.model_validate(document))


@pytest.mark.parametrize(
    "document",
    [
        scene(RAMP),
        scene(
            {"material": "soil"},
            [{**RAMP, "coverage": 0.7, "mix": 0.1, "stretch": 3, "direction_deg": 20}],
        ),
        scene(
            {
                "type": "ramp",
                "stops": stops(brightness={"cv": 0.3}),
                "areas": [{"outer_m": [[0, 0], [20, 0], [20, 20]], "from": 0.2, "to": 0.6}],
            },
        ),
    ],
    ids=["base", "layer", "brightness and areas"],
)
def test_a_surface_never_reflects_more_than_its_brightest_material(
    document: dict[str, Any],
) -> None:
    """WP-1.13p-1: weights sum to 1 within 1e-6 and the mixture stays below the largest
    reflectance of the materials (brightness copies included)."""
    made = compiled(document)
    surface = made.surface(0)
    values = np.array(
        [
            REFLECTANCE[made.materials[i].material_id] * made.materials[i].factor
            for i in surface.indices
        ]
    )
    w = surface.weights(points(50_000, 40.0, 3))
    assert w.min() >= 0.0
    assert np.abs(w.sum(axis=0) - 1.0).max() < 1e-6
    assert (values @ w).max() <= values.max() * (1 + 1e-12)
    assert surface.has_ramp


def test_a_surface_without_a_ramp_says_so() -> None:
    assert not compiled(scene({"material": "soil"})).surface(0).has_ramp


def test_a_stop_has_its_label_and_a_layer_gives_the_others_theirs() -> None:
    """WP-1.13p-1: labels follow the stops; soil is soil, not the grass around it."""
    labelled = stops(semantic_class="vegetation")
    labelled[3]["semantic_class"] = "soil"
    labelled[2].pop("semantic_class")
    made = compiled(
        scene({"material": "soil"}, [{"type": "ramp", "stops": labelled, "semantic_class": "lawn"}])
    )
    surface = made.surface(0)
    by_material = {
        made.materials[i].material_id: label
        for i, label in zip(surface.indices, surface.row_classes, strict=True)
        if label is not None
    }
    assert by_material == {
        "lush": "vegetation",
        "thin": "vegetation",
        "dry": "lawn",
        "soil": "soil",
    }


def test_a_label_of_a_stop_does_not_move_the_pattern() -> None:
    at = points(2000, 100.0, 4)
    plain = compiled(scene({"material": "soil"}, [RAMP])).surface(0).weights(at)
    named = {"type": "ramp", "stops": stops(semantic_class="vegetation")}
    other = compiled(scene({"material": "soil"}, [named])).surface(0).weights(at)
    assert other.shape[0] == plain.shape[0] + 1  # the base's soil has no label of its own
    assert other[1:].sum(axis=0) == pytest.approx(plain[0:-1].sum(axis=0) + plain[-1], abs=1e-12)
    assert other[1] == pytest.approx(plain[1], abs=1e-12)


def problems(document: dict[str, Any]) -> list[tuple[str, str]]:
    report = check_data(document, "scene")
    return [(issue.path, issue.message) for issue in report.errors]


@pytest.mark.parametrize(
    ("change", "path", "words"),
    [
        ({"stops": stops()[:2]}, "/materials/lot/base/stops", "add to 1"),
        ({"stops": stops()[:1]}, "/materials/lot/base/stops", "2"),
        ({"mix": 0.01}, "/materials/lot/base/mix", "0.02"),
        ({"stretch": 0.5}, "/materials/lot/base/stretch", "1"),
        ({"sharpness": 2}, "/materials/lot/base/sharpness", "stops"),
        (
            {"areas": [{"outer_m": [[0, 0], [1, 0], [1, 1]], "from": 0.6, "to": 0.2}]},
            "/materials/lot/base/areas/0/to",
            "from",
        ),
        (
            {"areas": [{"outer_m": [[0, 0], [1, 0], [1, 1]], "to": 0.2}]},
            "/materials/lot/base/areas/0/from",
            "",
        ),
    ],
)
def test_errors_name_the_field(change: dict[str, Any], path: str, words: str) -> None:
    found = problems(scene({**RAMP, **change}))
    assert [p for p, _ in found] == [path], found
    assert words in found[0][1]


def test_too_many_corners_are_refused() -> None:
    ring = [[math.cos(i / 1000), math.sin(i / 1000)] for i in range(5001)]
    areas = [{"outer_m": ring, "from": 0, "to": 1}] * 5
    assert [p for p, _ in problems(scene({**RAMP, "areas": areas}))] == [
        "/materials/lot/base/areas"
    ]


def test_ragged_areas_that_cost_too_much_or_cross_themselves_are_reported() -> None:
    comb = [[i * 0.001, (i % 2) * 10.0] for i in range(3000)] + [[3.0, -1.0], [0.0, -1.0]]
    areas = [{"outer_m": comb, "from": 0, "to": 1}]
    found = problems(scene({**RAMP, "areas": areas}))
    assert "/materials/lot/base/areas" in [p for p, _ in found], found
    bow = [{"outer_m": [[0, 0], [1, 1], [1, 0], [0, 1]], "from": 0, "to": 1}]
    warned = surface_warnings(SceneSpec.model_validate(scene(RAMP, [{**RAMP, "areas": bow}])))
    assert [w.path[:5] for w in warned] == [("materials", "lot", "layers", 0, "areas")]


def test_a_stop_too_bright_names_its_place() -> None:
    bright = stops()
    bright[1]["brightness"] = {"cv": 0.3}
    document = scene({"material": "soil"}, [{"type": "ramp", "stops": bright}])
    document["materials"]["thin"] = {"reflectance": 0.9}
    assert [p for p, _ in problems(document)] == ["/materials/lot/layers/0/stops/1/brightness/cv"]


def test_a_ramp_that_covers_everything_hides_what_is_below() -> None:
    low = {"type": "noise", "material": "soil", "coverage": 0.5}
    found = problems(scene({"material": "soil"}, [low, RAMP]))
    assert [p for p, _ in found] == ["/materials/lot/layers/0"]
    assert problems(scene({"material": "soil"}, [low, {**RAMP, "coverage": 0.9}])) == []


def test_an_unknown_material_of_a_stop_is_named() -> None:
    wrong = stops()
    wrong[2]["material"] = "straw"
    found = problems(scene({"type": "ramp", "stops": wrong}))
    assert [p for p, _ in found] == ["/materials/lot/base/stops/2/material"]


def test_the_cost_check_counts_scales_and_areas() -> None:
    """0.15 per scale plus 0.1 (the design); areas cost as an edge test does."""
    plain = SceneSpec.model_validate(scene(RAMP)).materials["lot"]
    assert estimate_seconds_per_million(plain) == pytest.approx(0.85)
    areas = [{"outer_m": [[0, 0], [10, 0], [10, 10], [0, 10]], "from": 0, "to": 1}]
    with_areas = SceneSpec.model_validate(
        scene({"material": "soil"}, [{**RAMP, "areas": areas, "scales_m": [5.0]}])
    ).materials["lot"]
    assert 0.35 < estimate_seconds_per_million(with_areas) < 0.6


def test_brightness_of_a_stop_does_not_move_the_pattern_of_an_unnamed_layer() -> None:
    """WP-1.13p-1 review M1. The lush weight of an unnamed ramp layer before and after the
    thin stop gets a brightness is the same pattern (it was uncorrelated)."""
    at = points(4000, 100.0, 5)
    ground = {"material": "soil"}
    plain = compiled(scene(ground, [RAMP])).surface(0)
    brighter = stops()
    brighter[1]["brightness"] = {"cv": 0.1}
    other = compiled(scene(ground, [{**RAMP, "stops": brighter}])).surface(0)
    assert other.weights(at)[1] == pytest.approx(plain.weights(at)[1], abs=1e-12)


# --------------------------------------------------------------------------- document to pattern

_AREAS = [
    {"outer_m": [[0, 0], [40, 0], [40, 40], [0, 40]], "from": 0.2, "to": 0.6},
    {"outer_m": [[5, 5], [30, 5], [17, 30]], "from": 0.9, "to": 1.0},
]
_SHAPE = {"scales_m": [20.0, 3.0], "mix": 0.1, "stretch": 3.0, "direction_deg": 40.0}


def _by_hand(seed: int) -> Ramp:
    areas = tuple(
        ((tuple(map(tuple, a["outer_m"])), ()), a["from"], a["to"])  # type: ignore[arg-type]
        for a in _AREAS
    )
    return Ramp(derive_seed(seed, 800), SHARES, (20.0, 3.0), 0.1, 3.0, 40.0, areas)


def test_a_base_of_a_document_is_the_ramp_its_fields_describe() -> None:
    """WP-1.13p-1 review H1: every field reaches the pattern, and the scene seed does."""
    at = points(5000, 60.0, 1)
    ramp = {**RAMP, **_SHAPE, "areas": _AREAS}
    for seed in (0, 1):
        document = {**scene(ramp), "seed": seed}
        found = compiled(document).surface(0).weights(at)
        expected = _by_hand(layer_seed(seed, "lot", "base")).weights(at).T
        assert found == pytest.approx(expected, abs=1e-12)


def test_a_layer_of_a_document_is_the_ramp_its_fields_describe() -> None:
    """WP-1.13p-1 review H1: and the coverage of the layer, with the layer's own seed."""
    at = points(5000, 60.0, 1)
    layer = {**RAMP, **_SHAPE, "areas": _AREAS, "coverage": 0.7, "name": "g", "seed": 9}
    found = compiled(scene({"material": "soil"}, [layer])).surface(0).weights(at)
    expected = 0.7 * _by_hand(9).weights(at).T
    assert found[1:] == pytest.approx(expected[:3], abs=1e-12)
    assert found[0] == pytest.approx(0.3 + expected[3], abs=1e-12)  # the base is soil too


def test_the_seed_of_a_ramp_is_not_that_of_a_brightness() -> None:
    bright = [{**s, "brightness": {"cv": 0.1}} for s in stops()]
    paint = compiled(scene({**RAMP, "stops": bright})).surface(0)._paints[0]
    assert paint.ramp is not None
    assert paint.ramp.seed not in {split.seed for split in paint.split if split is not None}


def test_a_dropped_area_does_not_move_the_part_of_the_next() -> None:
    """An outline with no sloped edge holds nothing; the parts keep their numbers."""
    flat = (((0.0, 0.0), (5.0, 0.0), (9.0, 0.0)), ())
    real = (((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)), ())
    ramp = Ramp(7, SHARES, areas=((flat, 0.0, 0.1), (real, 0.9, 1.0)))
    assert ramp.places([[5.0, 5.0]])[0] >= 0.9


def test_the_cost_check_counts_the_brightness_of_stops() -> None:
    bright = [{**s, "brightness": {"cv": 0.1}} for s in stops()]
    found = SceneSpec.model_validate(scene({**RAMP, "stops": bright})).materials["lot"]
    assert estimate_seconds_per_million(found) == pytest.approx(0.85 + 4 * 0.2)


@pytest.mark.parametrize(
    ("area", "path", "words"),
    [
        ({"from": 0, "to": 1.5}, "areas/0/to", "between 0 and 1"),
        ({"from": 0, "to": 1, "zzz": 1}, "areas/0/zzz", "valid fields are outer_m, holes_m"),
    ],
)
@pytest.mark.parametrize("where", ["base", "layer"])
def test_errors_inside_an_area_name_the_remedy(
    area: dict[str, Any], path: str, words: str, where: str
) -> None:
    """WP-1.13p-1 review M2: under a base too."""
    ramp = {**RAMP, "areas": [{"outer_m": [[0, 0], [10, 0], [10, 10]], **area}]}
    document = scene(ramp) if where == "base" else scene({"material": "soil"}, [ramp])
    ((found, message),) = problems(document)
    place = "base" if where == "base" else "layers/0"
    assert found == f"/materials/lot/{place}/{path}"
    assert words in message


def test_the_cost_check_charges_overlapping_outlines_what_they_cost() -> None:
    """WP-1.13p-1 review L6: 40 octagons one on another measured 20 s per million points."""
    angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    ring = [[float(350 + 340 * math.cos(a)), float(350 + 340 * math.sin(a))] for a in angles]
    areas = [{"outer_m": ring, "from": 0, "to": 1}] * 40
    ground = scene({**RAMP, "scales_m": [48.0], "areas": areas})
    surface = SceneSpec.model_validate(ground).materials["lot"]
    assert 20.0 < charge(surface).seconds < 30.0  # type: ignore[arg-type]


@pytest.mark.parametrize("where", ["base", "layer"])
def test_a_label_of_a_stop_alone_is_listed_in_the_plan_view(where: str) -> None:
    """WP-1.13p-1 review L5: where the stop lies cannot be drawn, so it is named as not drawn."""
    labelled = stops()
    labelled[3]["semantic_class"] = "soil"
    ramp = {"type": "ramp", "stops": labelled}
    document = scene(ramp) if where == "base" else scene({"material": "dry"}, [ramp])
    (found,) = ground_shapes(SceneSpec.model_validate(document))
    assert (found.semantic_class, found.masks) == ("soil", None)
