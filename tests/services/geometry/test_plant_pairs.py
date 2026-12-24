"""WP-2.11f, part 1: pairs of plants are dropped before they are compared, and the report is
the same."""

from typing import Any

import numpy as np
import pytest

from orss.scene.spec.models import SceneSpec
from orss.services.geometry import checks, pairs
from orss.services.geometry.checks import check_geometry
from orss.services.geometry.instances import instances_of
from orss.services.specs.documents import check_data


def wood(seed: int) -> SceneSpec:
    """Trees that touch and overlap, some in the air or sunk, among boxes: every way a plant
    can matter to the report."""
    rng = np.random.default_rng(seed)
    objects: dict[str, Any] = {}
    for k in range(160):
        x, y = (float(v) for v in rng.uniform(-15, 15, 2).round(2))
        tree = k < 110
        z = 1.0 if not tree or k % 9 else float(rng.choice([4.0, 2.5, 1.0]))
        objects[f"{'tree' if tree else 'box'}-{k:03d}"] = {
            "geometry": {"type": "box", "size_m": [2.0, 2.0, 2.0]},
            "transform": {"translation_m": [x, y, z]},
            "material": "soil",
            "semantic_class": "tree" if tree else "shed",
            "instance_id": k + 1,
        }
    # away from the rest: a box and two touching trees in the air, a tree high over a grounded
    # one, and a box carried by a tree that stands
    for name, kind, place in (
        ("lone", "shed", (40, 40, 9)),
        ("kite", "tree", (50, 40, 12)),
        ("tail", "tree", (51.5, 40, 12)),
        ("low", "tree", (60, 40, 1)),
        ("high", "tree", (60.5, 40, 11)),
        ("trunk", "tree", (70, 40, 1)),
        ("nest", "shed", (70, 40, 3)),
    ):
        objects[name] = {
            "geometry": {"type": "box", "size_m": [2.0, 2.0, 2.0]},
            "transform": {"translation_m": list(place)},
            "material": "soil",
            "semantic_class": kind,
            "instance_id": len(objects) + 1,
        }
    result = check_data(
        {
            "kind": "scene",
            "schema_version": 0,
            "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 135},
            "ground": {"material": "soil"},
            "materials": {"soil": {"reflectance": {"type": "constant", "value": 0.2}}},
            "objects": objects,
        },
        "scene",
    )
    assert isinstance(result.spec, SceneSpec), result.errors
    return result.spec


@pytest.mark.parametrize("trees_apart_from", [pairs.PLANT_TREES_FROM, 0])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_wp_2_11f_skipping_pairs_of_plants_leaves_the_report_as_it_was(
    monkeypatch: pytest.MonkeyPatch, seed: int, trees_apart_from: int
) -> None:
    scene = wood(seed)
    with monkeypatch.context() as patch:
        patch.setattr(checks, "_plants_apart", lambda items, wet, level: np.zeros(len(items), bool))
        before = check_geometry(scene)
    assert {"floating", "objects_overlap"} <= {p.code for p in before.problems}
    monkeypatch.setattr(pairs, "PLANT_TREES_FROM", trees_apart_from)
    after = check_geometry(scene)
    if trees_apart_from:  # the order of the pairs, and so of equal examples, is unchanged
        assert after == before
    else:  # trees of their own: the same problems about the same things, in any order
        assert after.counts == before.counts
        assert [(p.code, p.count) for p in after.problems] == [
            (p.code, p.count) for p in before.problems
        ]
        assert sorted(after.flagged) == sorted(before.flagged)


@pytest.mark.parametrize("trees_apart_from", [pairs.PLANT_TREES_FROM, 0])
def test_wp_2_11f_no_pair_of_grounded_plants_is_found_and_every_other_pair_is(
    monkeypatch: pytest.MonkeyPatch, trees_apart_from: int
) -> None:
    items = instances_of(wood(4), {})
    wet = np.zeros(len(items), bool)
    skip = checks._plants_apart(items, wet, 0.0)
    assert 80 < skip.sum() < 113  # the trees in the air are not left out
    everything = pairs.near_pairs(items, 0.05)
    monkeypatch.setattr(pairs, "PLANT_TREES_FROM", trees_apart_from)
    found = pairs.near_pairs(items, 0.05, skip)

    def named(i: np.ndarray, j: np.ndarray) -> set[frozenset[int]]:
        return {frozenset((int(a), int(b))) for a, b in zip(i, j, strict=True)}

    wanted = {p for p in named(*everything[:2]) if not all(skip[k] for k in p)}
    assert named(*found[:2]) == wanted
    assert len(found[0]) == len(wanted) < len(everything[0])
    compared: list[int] = []
    real = pairs.depths
    monkeypatch.setattr(checks, "depths", lambda *a: compared.append(len(a[1])) or real(*a))
    check_geometry(wood(4))
    assert compared == [len(wanted)]
