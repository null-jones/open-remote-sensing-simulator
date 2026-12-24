"""WP-2.11c: what its review asked for (limits, hiding layers, messages and missed faults)."""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.scene.test_scatter_contact import area, document, rect

from orss.errors import SpecValidationError
from orss.scene import scatter
from orss.scene.scatter import expand_scatter, scatter_problems
from orss.scene.scatter_ground import GroundRule, ground_rules
from orss.scene.spec.models import SceneSpec
from orss.scene.tables import PlaceRow
from orss.services.specs.crosscheck import expand_scene
from orss.specs.codes import Severity

LAWN = area("lawn", -30, -20, 30, 20)


def tuft(radius_m: float = 0.1, semantic_class: str = "t") -> dict[str, Any]:
    return {
        "geometry": {"type": "cylinder", "radius_m": radius_m, "height_m": 1},
        "material": "m",
        "semantic_class": semantic_class,
    }


def scene(
    entries: dict[str, dict[str, Any]],
    layers: list[dict[str, Any]],
    objects: dict[str, Any] | None = None,
) -> SceneSpec:
    base = document({"count": 1, "choices": [tuft()]}, [])
    found = json.loads(base.model_dump_json(exclude_none=True, by_alias=True))
    found["materials"]["yard"]["layers"] = layers
    found["objects"] = objects or {}
    found["scatter"] = {
        name: {
            "region": {"type": "rectangle", "center_m": [0, 0], "size_m": [60, 40]},
            "choices": [tuft()],
            **entry,
        }
        for name, entry in entries.items()
    }
    return SceneSpec.model_validate_json(json.dumps(found))


def feet(found: SceneSpec, entry: str = "e") -> np.ndarray:
    return np.array(
        [
            o.transform.translation_m[:2]
            for name, o in found.objects.items()
            if name.startswith(f"{entry}-")
        ]
    ).reshape(-1, 2)


def messages(spec: SceneSpec, severity: Severity = Severity.ERROR) -> list[tuple[str, str]]:
    return [
        (".".join(map(str, p.path)), p.message)
        for p in scatter_problems(spec)
        if p.severity is severity
    ]


def noise(name: str, coverage: float = 1e-9) -> dict[str, Any]:
    return {"type": "noise", "name": name, "material": "m", "coverage": coverage}


class Meter:
    def __init__(self) -> None:
        self.ground_ns = 10**15

    @property
    def spent_ns(self) -> int:
        return 10**15 - self.ground_ns


# ---------------------------------------------------------------- H1: the limits bound the work


def test_wp_2_11c_h1_each_layer_evaluated_at_each_point_is_charged() -> None:
    square = np.array([[0.0, 0.0, 9.0, 9.0, 0.0, 1.0, 0.0]])
    spent = []
    for count in (1, 10):
        layers = [noise(f"n{i}") for i in range(count)]
        spec = scene({"e": {"count": 1, "not_on": [n["name"] for n in layers]}}, layers)
        meter = Meter()
        assert ground_rules(spec)[0]["e"].allows(square, meter).all()
        spent.append(meter.spent_ns)
    assert spent[1] == pytest.approx(10 * spent[0], rel=0.1, abs=0)


@pytest.mark.parametrize("key", ["on", "not_on"])
def test_wp_2_11c_h1_too_much_ground_work_is_refused_naming_the_field(
    key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(scatter, "MAX_GROUND_NS", 10**6)
    spec = scene({"e": {"count": 500, "min_spacing_m": 0.1, key: ["lawn"]}}, [LAWN])
    [(path, message)] = messages(spec)
    assert path == f"scatter.e.{key}"
    assert "of work" in message
    assert "fewer layers" in message


def test_wp_2_11c_h1_rows_look_at_the_ground_only_for_free_places(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[int] = []
    real = GroundRule.allows

    def allows(self: GroundRule, given: Any, meter: Any) -> Any:
        asked.append(len(given))
        return real(self, given, meter)

    monkeypatch.setattr(GroundRule, "allows", allows)
    rows = {"type": "rows", "spacing_along_m": 1, "spacing_between_m": 1}
    spec = scene({"e": {"layout": rows, "not_on": ["n"]}}, [noise("n")], {"slab": slab(200)})
    [(_, message)] = messages(spec)
    assert asked == []
    assert "blocked" in message


def slab(size_m: float) -> dict[str, Any]:
    return {
        "geometry": {"type": "box", "size_m": [size_m, size_m, 1]},
        "material": "m",
        "semantic_class": "h",
        "instance_id": 1,
    }


def test_wp_2_11c_h1_comparisons_of_places_looked_at_ahead_are_charged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made: list[int] = []
    left: list[scatter._Placer] = []
    real = scatter._Placer

    class Counting(real):  # type: ignore[misc, valid-type]
        def __post_init__(self) -> None:
            real.__post_init__(self)
            left.append(self)

        def apart(self, x: float, y: float, spacing: float) -> bool:
            before = self.checks
            found = real.apart(self, x, y, spacing)
            made.append(before - self.checks)
            return found

    monkeypatch.setattr(scatter, "_Placer", Counting)
    expand_scatter(scene({"e": {"count": 400, "min_spacing_m": 1.5, "on": ["lawn"]}}, [LAWN]))
    assert sum(made) > 0
    assert scatter.MAX_CHECKS - left[-1].checks >= sum(made)


# ---------------------------------------------------------------- M1: layers that hide others


def stain(classes: list[str], name: str | None = "worn") -> dict[str, Any]:
    layer = area("worn", -30, -20, 30, 20)
    layer["masks"] = [
        {"type": "near_objects", "semantic_classes": classes, "distance_m": 4, "fade_m": 0}
    ]
    if name is None:
        del layer["name"]
    return layer


HOUSE = {
    "geometry": {"type": "box", "size_m": [10, 10, 4]},
    "material": "m",
    "semantic_class": "building",
    "instance_id": 1,
    "transform": {"translation_m": [0, 0, 2]},
}


@pytest.mark.parametrize("name", ["worn", None])
def test_wp_2_11c_m1_a_layer_around_objects_hides_and_a_later_entry_changes_nothing(
    name: str | None,
) -> None:
    trees = {"count": 150, "min_spacing_m": 0.5, "on": ["lawn"]}
    layers = [LAWN, stain(["building"], name)]
    alone = scene({"e": trees}, layers, {"house": HOUSE})
    later = scene(
        {
            "e": trees,
            "z": {
                "count": 1,
                "region": {"type": "rectangle", "center_m": [300, 300], "size_m": [10, 10]},
                "choices": [tuft(1, "building")],
            },
        },
        layers,
        {"house": HOUSE},
    )
    at = feet(expand_scatter(alone))
    assert (at == feet(expand_scatter(later))).all()
    from_house = np.hypot(*np.maximum(np.abs(at) - 5, 0).T)
    assert (from_house > 4).all()
    assert messages(alone, Severity.WARNING) == []
    [(path, message)] = messages(later, Severity.WARNING)
    assert path == "scatter.e.on"
    assert "not the copies" in message
    assert repr(name or 1) in message
    assert "building" in message


def test_wp_2_11c_m1_a_hiding_layer_that_cannot_be_built_is_refused_with_the_reason() -> None:
    polygon = {"type": "extruded_polygon", "outer_m": rect(-5, -5, 5, 5), "base_m": 0, "top_m": 3}
    house = {**HOUSE, "geometry": polygon, "transform": {}}
    spec = scene({"e": {"count": 5, "on": ["lawn"]}}, [LAWN, stain(["building"])], {"house": house})
    [(path, message)] = messages(spec)
    assert path == "scatter.e.on"
    assert "'worn'" in message
    assert "cannot" in message
    mesh = {**house, "geometry": {"type": "mesh", "path": "h.obj"}}
    with pytest.raises(ValueError, match="selects mesh objects"):
        scene({"e": {"count": 5, "on": ["lawn"]}}, [LAWN, stain(["building"])], {"house": mesh})


# ---------------------------------------------------------------- M2: ramps


def ramp(name: str, coverage: float) -> dict[str, Any]:
    stops = [{"material": "m", "share": 0.5}, {"material": "m", "share": 0.5}]
    return {"type": "ramp", "name": name, "stops": stops, "coverage": coverage}


def test_wp_2_11c_m2_a_ramp_below_half_cover_is_refused_naming_its_coverage() -> None:
    [(path, message)] = messages(scene({"e": {"count": 5, "on": ["r"]}}, [ramp("r", 0.4)]))
    assert path == "scatter.e.on.0"
    assert "layers.0.coverage is 0.4" in message
    assert "at most 0.4" in message


def test_wp_2_11c_m2_a_ramp_above_half_hides_the_layers_under_it() -> None:
    spec = scene({"e": {"count": 5, "on": ["lawn"]}}, [LAWN, ramp("r", 0.9)])
    [(_, message)] = messages(spec)
    assert "no allowed ground found" in message


# ---------------------------------------------------------------- M3: large regions


def test_wp_2_11c_m3_a_density_over_a_large_region_counts_the_copies_placed() -> None:
    entry = {
        "density_per_ha": 100.0,
        "on": ["lawn"],
        "region": {"type": "rectangle", "center_m": [0, 0], "size_m": [1500, 1500]},
    }
    at = feet(expand_scatter(scene({"e": entry}, [LAWN])))
    assert 0 < len(at) < 60  # 0.24 ha of lawn: 24 expected
    assert (np.abs(at) < [30, 20]).all()


def test_wp_2_11c_m3_too_many_placed_copies_are_still_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(scatter, "MAX_SCENE_OBJECTS", 20)
    spec = scene({"e": {"density_per_ha": 400.0, "min_spacing_m": 0.2, "on": ["lawn"]}}, [LAWN])
    [(path, message)] = messages(spec)
    assert path == "scatter"
    assert "at most 20" in message


# ---------------------------------------------------------------- lows


MARK = {
    "type": "markings",
    "name": "mark",
    "material": "m",
    "strokes": [{"type": "segment", "start_m": [-45, 0], "end_m": [45, 0], "width_m": 4}],
}
WIDE = {"type": "rectangle", "center_m": [0, 0], "size_m": [90, 40]}


def test_wp_2_11c_l1_a_drawn_layer_does_not_override_not_on_below_it() -> None:
    entry = {"count": 20, "min_spacing_m": 0.1, "region": WIDE, "on": ["mark"]}
    at = feet(expand_scatter(scene({"e": {**entry, "not_on": ["lawn"]}}, [LAWN, MARK])))
    assert len(at) == 20
    assert (np.abs(at[:, 0]) > 30).all()
    assert (np.abs(at[:, 1]) < 2).all()
    at = feet(expand_scatter(scene({"e": entry}, [LAWN, MARK])))
    assert (np.abs(at[:, 1]) < 2).all()
    assert (np.abs(at[:, 0]) < 30).any()


def test_wp_2_11c_l2_a_density_too_high_says_how_many_were_due_and_what_to_lower() -> None:
    spec = scene({"e": {"density_per_ha": 3000.0, "min_spacing_m": 2.5, "on": ["lawn"]}}, [LAWN])
    [(_, message)] = messages(spec)
    assert "due on it" in message
    assert "density_per_ha or min_spacing_m" in message
    due = int(message.split("of about ")[1].split()[0])
    assert due == pytest.approx(3000 * 0.24, rel=0.2, abs=0)


@pytest.mark.parametrize(
    "entry",
    [{"count": 3}, {"layout": {"type": "rows", "spacing_along_m": 3, "spacing_between_m": 3}}],
    ids=["count", "rows"],
)
def test_wp_2_11c_l3_no_allowed_ground_is_said_as_such(entry: dict[str, Any]) -> None:
    island = area("isle", 500, 500, 501, 501)
    [(_, message)] = messages(scene({"e": {**entry, "on": ["isle"]}}, [island]))
    assert "no allowed ground found" in message


# ---------------------------------------------------------------- the faults the tests missed


def test_wp_2_11c_a_layer_covering_exactly_half_shows() -> None:
    half = {**area("half", -30, -20, 0, 20), "coverage": 0.5}
    at = feet(expand_scatter(scene({"e": {"count": 30, "not_on": ["half"]}}, [half])))
    assert (at[:, 0] > 0).all()


def test_wp_2_11c_every_copy_past_a_block_is_placed() -> None:
    entry = {"count": scatter.GROUND_BLOCK + 76, "min_spacing_m": 0.1, "on": ["lawn"]}
    found = expand_scatter(scene({"e": entry}, [LAWN]))
    assert sorted(found.objects) == [f"e-{n + 1:04d}" for n in range(scatter.GROUND_BLOCK + 76)]


@pytest.mark.parametrize(
    "region",
    [
        {"type": "polygon", "vertices_m": [[-20, -15], [20, -15], [-20, 15]]},
        {"type": "rectangle", "center_m": [0, 0], "size_m": [36, 4], "rotation_deg": 90},
    ],
    ids=["polygon", "turned"],
)
def test_wp_2_11c_copies_on_ground_keep_to_their_region(region: dict[str, Any]) -> None:
    entry = {"count": 40, "min_spacing_m": 0.1, "region": region, "on": ["lawn"]}
    x, y = feet(expand_scatter(scene({"e": entry}, [LAWN]))).T
    if region["type"] == "polygon":
        assert len(x) == 40
        assert (x >= -20).all()
        assert (y >= -15).all()
        assert (0.75 * (x + 20) + (y + 15) <= 30 + 1e-6).all()
    else:
        assert len(x) == 40
        assert (np.abs(x) <= 2 + 1e-6).all()
        assert np.ptp(y) > 20


def test_wp_2_11c_a_changed_table_row_is_placed_again() -> None:
    table = {
        "layout": {"type": "table", "path": "t.csv", "sha256": "0" * 64},
        "choices": [{**slab(10), "name": "b"}],
    }
    del table["choices"][0]["instance_id"]
    found = json.loads(
        scene({"e": {"count": 60, "on": ["lawn"]}}, [LAWN]).model_dump_json(
            exclude_none=True, by_alias=True
        )
    )
    found["scatter"]["t"] = table
    spec = SceneSpec.model_validate_json(json.dumps(found))
    for x in (0.0, 15.0):
        rows = {"t": [PlaceRow(2, "a", "b", x, 0.0, 0.0)]}
        at = feet(expand_scatter(spec, {}, rows))
        assert (np.abs(at - [x, 0]).max(axis=1) > 5).all()


def test_wp_2_11c_a_mesh_of_new_extent_is_placed_again() -> None:
    house = {**HOUSE, "geometry": {"type": "mesh", "path": "h.obj"}, "transform": {}}
    spec = scene({"e": {"count": 60, "on": ["lawn"]}}, [LAWN], {"house": house})
    for half in (1.0, 8.0):
        bounds = {"h.obj": ((-half, -half, 0.0), (half, half, 2.0))}
        at = feet(expand_scatter(spec, bounds))
        assert (np.abs(at).max(axis=1) >= half).all()


def test_wp_2_11c_a_vertex_no_face_uses_is_no_part_of_the_outline(tmp_path: Path) -> None:
    square = ["v -0.2 -0.2 0", "v 0.2 -0.2 0", "v 0.2 0.2 0.3", "v -0.2 0.2 0.3", "v 500 0 0"]
    (tmp_path / "post.obj").write_text("\n".join([*square, "f 1 2 3 4"]) + "\n", encoding="utf-8")
    entry = {
        "count": 10,
        "min_spacing_m": 0.5,
        "on": ["lawn"],
        "choices": [
            {
                "geometry": {"type": "mesh", "path": "post.obj"},
                "material": "m",
                "semantic_class": "t",
            }
        ],
    }
    spec = scene({"e": entry}, [LAWN])
    try:
        found = expand_scene(spec, tmp_path)
    except SpecValidationError as exc:
        pytest.fail(str(exc))
    at = feet(found)
    assert len(at) == 10
    assert (np.abs(at) <= [29.8, 19.8]).all()
    assert math.isfinite(at.sum())
