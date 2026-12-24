"""WP-2.11f, part 1: the copies of scatter entries as arrays. What the checks read from the
arrays is what the adapter's objects say; names, limits, determinism and cost."""

import hashlib
import json
import os
import re
import subprocess
import sys
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.scene.test_placement import terrain_of

from orss.errors import SpecValidationError
from orss.scene import copies as copies_module
from orss.scene import scatter as scatter_module
from orss.scene.copies import CopyList
from orss.scene.placement import seat_scene
from orss.scene.scatter import expand_copies, expand_scatter
from orss.scene.spec.models import MAX_SCENE_OBJECTS, Mesh, SceneSpec
from orss.services.geometry.checks import check_geometry
from orss.services.geometry.instances import instances_of
from orss.services.specs.crosscheck import map_pixels_of, read_mesh_extents
from orss.services.specs.documents import check_data, check_text
from orss.services.specs.tables import read_tables
from orss.specs.base import ID_PATTERN
from orss.specs.codes import IssueCode

ROOT = Path(__file__).parents[2]
EXAMPLES = [
    "examples/scenes/car_park.yaml",
    "examples/scenes/car_park_demo.yaml",
    "examples/scenes/orchard.yaml",
    "tests/fixtures/car_park/scenes/car_park.yaml",
]
SENSOR = ROOT / "examples/sensors/aerial_rgbn.yaml"
VAN = {"type": "box", "size_m": [5.0, 2.0, 2.2]}
BALL = {"type": "sphere", "radius_m": 1.2}
TREE = {"type": "mesh", "path": "tree.obj"}
BOUNDS = ((-2.2, -0.9, 0.0), (2.3, 0.9, 1.5))


def mixed(ground: str = "soil", count: int = 120) -> dict[str, Any]:
    """Every layout that needs no file, with drawn materials and dirt, two choices, an
    explicit object that sorts among the copies, and layers to keep to."""
    return {
        "kind": "scene",
        "schema_version": 0,
        "seed": 11,
        "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 135},
        "ground": {"material": ground, "semantic_class": "soil"},
        "materials": {
            name: {"reflectance": {"type": "constant", "value": value}}
            for name, value in (("soil", 0.2), ("paint", 0.5), ("grit", 0.3))
        },
        "objects": {
            "beta-shed": {
                "geometry": {"type": "box", "size_m": [4, 4, 3]},
                "transform": {"translation_m": [3, 3, 1.5]},
                "material": "paint",
                "semantic_class": "building",
                "instance_id": 7,
            }
        },
        "scatter": {
            "bushes": {
                "count": count,
                "min_spacing_m": 1.0,
                "region": {"type": "rectangle", "center_m": [0, 0], "size_m": [60, 60]},
                "scale": [0.6, 1.3],
                "choices": [
                    {"geometry": BALL, "material": "grit", "semantic_class": "bush"},
                    {
                        "geometry": TREE,
                        "weight": 2,
                        "materials": [
                            {"material": "paint", "weight": 1},
                            {"material": "grit", "weight": 3},
                        ],
                        "dirt": {"material": "soil", "amount": [0.1, 0.4]},
                        "semantic_class": "tree",
                        "seat": "centre",
                    },
                ],
            },
            "cars": {
                "layout": {"type": "rows", "spacing_along_m": 6.0, "spacing_between_m": 3.0,
                           "jitter_m": 0.2, "jitter_deg": 4.0, "empty_fraction": 0.2},
                "region": {"type": "rectangle", "center_m": [30, -5], "size_m": [30, 24]},
                "choices": [{"geometry": VAN, "material": "paint", "semantic_class": "vehicle"}],
            },
        },
    }  # fmt: skip


def spec_of(data: dict[str, Any]) -> SceneSpec:
    result = check_data(data, "scene")
    assert isinstance(result.spec, SceneSpec), result.errors
    return result.spec


def meshes_of(scene: SceneSpec) -> dict[str, Any]:
    shapes = [o.geometry for o in scene.objects.values()]
    shapes += [c.geometry for e in scene.scatter.values() for c in e.choices]
    return {g.path: BOUNDS for g in shapes if isinstance(g, Mesh)}


def scenes() -> list[tuple[str, SceneSpec]]:
    found = []
    for path in EXAMPLES:
        spec = check_text((ROOT / path).read_text(encoding="utf-8"), kind="scene").spec
        assert isinstance(spec, SceneSpec)
        assert spec.scatter
        found.append((path, spec))
    return [*found, ("mixed", spec_of(mixed()))]


def same_arrays(one: Any, two: Any) -> None:
    assert (one.names, one.classes, one.things) == (two.names, two.classes, two.things)
    for field in ("kind", "center", "rotation", "half", "extent", "round_radius", "translation"):
        assert getattr(one, field).tobytes() == getattr(two, field).tobytes(), field
    assert one.outlines.keys() == two.outlines.keys()


@pytest.mark.parametrize(("name", "scene"), scenes(), ids=[*EXAMPLES, "mixed"])
def test_wp_2_11f_the_arrays_say_what_the_adapter_says(name: str, scene: SceneSpec) -> None:
    meshes = meshes_of(scene)
    expansion = expand_copies(scene, meshes)
    spec = expansion.spec()
    assert spec == expand_scatter(scene, meshes)
    assert expansion.names == tuple(spec.objects)
    assert len(expansion) == len(spec.objects)
    # instance numbers: after the largest listed one, entry by entry, in copy order
    first = 1 + max((o.instance_id for o in scene.objects.values()), default=0)
    for entry in expansion.entries:
        numbers = [spec.objects[entry.name(k)].instance_id for k in range(len(entry))]
        assert numbers == list(range(first, first + len(entry)))
        first += len(entry)
    for key, posed in expansion.objects.items():
        real = spec.objects[key]
        assert (posed.geometry, posed.semantic_class, posed.seat, posed.group) == (
            real.geometry,
            real.semantic_class,
            real.seat,
            real.group,
        )
        for field in ("translation_m", "rotation_deg", "scale"):
            assert getattr(posed.transform, field) == getattr(real.transform, field), key
    same_arrays(instances_of(expansion, meshes), instances_of(spec, meshes))
    ids = tuple(scene.scatter)
    sensor = check_text(SENSOR.read_text(encoding="utf-8"), kind="sensor").spec
    reports = [
        check_geometry(given, sensor=sensor, mesh_bounds=meshes, scatter_ids=ids)
        for given in (expansion, spec)
    ]
    assert reports[0] == reports[1]  # problems with their order, names and counts
    assert reports[0] == check_geometry(scene, sensor=sensor, mesh_bounds=meshes)


def test_wp_2_11f_terrain_seats_and_problems_are_the_same_from_arrays() -> None:
    scene = spec_of(mixed())
    meshes = meshes_of(scene)
    expansion = expand_copies(scene, meshes)
    spec = expansion.spec()
    surface = terrain_of(lambda x, y: 0.2 * x + 3 * np.sin(y / 7), half=80.0)
    one = seat_scene(expansion, surface, meshes)
    two = seat_scene(spec, terrain_of(lambda x, y: 0.2 * x + 3 * np.sin(y / 7), half=80.0), meshes)
    assert list(one) == list(two)
    for name, seat in one.items():
        other = two[name]
        assert (seat.seat, seat.top_m, seat.ground_low_m, seat.ground_high_m) == (
            other.seat,
            other.top_m,
            other.ground_low_m,
            other.ground_high_m,
        )
        assert seat.pivot.tobytes() == other.pivot.tobytes()
    reports = [
        check_geometry(given, mesh_bounds=meshes, scatter_ids=tuple(scene.scatter), terrain=surface)
        for given in (expansion, spec)
    ]
    assert reports[0] == reports[1]
    assert {p.code for p in reports[0].problems} & {"sinks_into_terrain", "floats_over_terrain"}


def test_wp_2_11f_table_copies_and_files_are_the_same_from_arrays(tmp_path: Path) -> None:
    places = "id,choice,x_m,y_m,heading_deg\nz9,van,1,2,30\na1,van,-9,4,200\n"
    (tmp_path / "p.csv").write_bytes(places.encode())
    data = mixed()
    data["scatter"]["fleet"] = {
        "layout": {"type": "table", "path": "p.csv",
                   "sha256": hashlib.sha256(places.encode()).hexdigest()},
        "choices": [{"name": "van", "geometry": VAN, "material": "paint",
                     "semantic_class": "vehicle"}],
    }  # fmt: skip
    scene = spec_of(data)
    (tmp_path / "tree.obj").write_text("v -1 -1 0\nv 1 1 2\nv 1 -1 0\nf 1 2 3\n")
    tables, issues = read_tables(scene, tmp_path)
    assert not issues
    bounds, _ = read_mesh_extents(scene, tmp_path)
    expansion = expand_copies(scene, bounds, tables)
    spec = expansion.spec()
    assert spec == expand_scatter(scene, bounds, tables)
    assert {"fleet-z9", "fleet-a1"} <= set(spec.objects)
    assert read_mesh_extents(expansion, tmp_path) == read_mesh_extents(spec, tmp_path)
    assert map_pixels_of(expansion, tmp_path, "") == map_pixels_of(spec, tmp_path, "")
    (tmp_path / "tree.obj").unlink()  # the issue names the same object either way
    assert read_mesh_extents(expansion, tmp_path) == read_mesh_extents(spec, tmp_path)


def test_wp_2_11f_names_stay_ids_above_99999_copies() -> None:
    entry = spec_of(mixed()).scatter["cars"]
    made = CopyList("e" * 57, entry.choices, 0, 0)
    for _ in range(100_001):
        made.add(0, 0.0, 0.0, 0.0, 1.0)
    copies = made.arrays(1)
    last = [copies.name(k) for k in (0, 99_998, 99_999, 100_000)]
    assert [n.rpartition("-")[2] for n in last] == ["0001", "99999", "100000", "100001"]
    assert all(re.fullmatch(ID_PATTERN, n) for n in last)


def test_wp_2_11f_an_id_too_long_for_its_copy_numbers_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(scatter_module, "ID_MAX_LENGTH", 10)  # "cars-0001" has 9
    with pytest.raises(SpecValidationError) as caught:
        expand_scatter(spec_of(mixed(count=20)), {"tree.obj": BOUNDS})
    [issue] = caught.value.issues
    assert (issue.path, issue.code) == ("/scatter/bushes", IssueCode.INVALID_ID)
    assert "at most 5 characters" in issue.message


def test_wp_2_11f_at_most_250000_copies_and_the_refusal_names_the_field() -> None:
    assert MAX_SCENE_OBJECTS == 250_000
    data = mixed()
    data["scatter"]["bushes"]["count"] = MAX_SCENE_OBJECTS + 1
    [error] = [e for e in check_data(data, "scene").errors if e.path.endswith("count")]
    assert error.path == "/scatter/bushes/count"
    assert str(MAX_SCENE_OBJECTS) in error.message
    data["scatter"]["bushes"]["count"] = MAX_SCENE_OBJECTS  # with the shed: one too many
    [error] = [e for e in check_data(data, "scene").errors if e.code == IssueCode.TOO_MANY]
    assert error.path == "/scatter"
    assert f"at most {MAX_SCENE_OBJECTS}" in error.message


DIGEST = """
import hashlib, json, sys
from orss.scene.scatter import expand_copies
from orss.scene.spec.models import SceneSpec
from tests.scene.test_copies import BOUNDS, mixed, spec_of
expansion = expand_copies(spec_of(mixed()), {"tree.obj": BOUNDS})
found = hashlib.sha256(repr(expansion.names).encode())
for entry in expansion.entries:
    for field in ("choice", "x_m", "y_m", "z_m", "heading_deg", "scale", "material",
                  "dirt_amount"):
        found.update(getattr(entry, field).tobytes())
    found.update(str(entry.first_instance_id).encode())
print(found.hexdigest())
"""


def test_wp_2_11f_the_same_seed_gives_the_same_arrays_whatever_the_hash_seed() -> None:
    digests = set()
    for hash_seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(ROOT)}
        done = subprocess.run(
            [sys.executable, "-c", DIGEST], capture_output=True, text=True, env=env, check=True
        )
        digests.add(done.stdout.strip())
    assert len(digests) == 1


def forest(count: int) -> dict[str, Any]:
    side = (count * 70.0) ** 0.5
    data = mixed()
    del data["objects"]
    data["scatter"] = {
        "wood": {
            "count": count,
            "min_spacing_m": 5.0,
            "region": {"type": "rectangle", "center_m": [0, 0], "size_m": [side, side]},
            "choices": [{"geometry": TREE, "material": "grit", "semantic_class": "tree"}],
        }
    }
    return data


def peak_bytes(work: Any) -> int:
    tracemalloc.start()
    try:
        work()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_wp_2_11f_20000_copies_are_checked_without_an_object_for_any(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene = spec_of(forest(20_000))
    meshes = {"tree.obj": ((-2.4, -2.4, 0.0), (2.4, 2.4, 8.0))}
    sensor = check_text(SENSOR.read_text(encoding="utf-8"), kind="sensor").spec
    made: list[None] = []
    real = copies_module.copy_object

    def counted(*args: Any) -> Any:
        made.append(None)
        return real(*args)

    monkeypatch.setattr(copies_module, "copy_object", counted)
    reports: list[Any] = []
    arrays = peak_bytes(
        lambda: reports.append(check_geometry(scene, sensor=sensor, mesh_bounds=meshes))
    )
    assert made == []
    assert reports[0].counts.total == 20_000
    # against the objects the adapter makes of the same copies: the checks on arrays need less
    # than their making alone (measured 0.4 of it)
    objects = peak_bytes(lambda: expand_scatter(scene, meshes))
    assert made
    assert arrays < 0.75 * objects
    assert arrays < 20_000 * 4_000  # 4 kB a copy, a third of which is measured


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="no resource module")
def test_wp_2_11f_200000_copies_expand_and_check_within_900_mb(tmp_path: Path) -> None:
    script = tmp_path / "run.py"
    script.write_text(
        "import json, resource, sys, time\n"
        "from orss.services.geometry.checks import check_geometry\n"
        "from tests.scene.test_copies import SENSOR, forest, spec_of\n"
        "from orss.services.specs.documents import check_text\n"
        "scene = spec_of(forest(200_000))\n"
        "meshes = {'tree.obj': ((-2.4, -2.4, 0.0), (2.4, 2.4, 8.0))}\n"
        "sensor = check_text(SENSOR.read_text(encoding='utf-8'), kind='sensor').spec\n"
        "start = time.process_time()\n"
        "report = check_geometry(scene, sensor=sensor, mesh_bounds=meshes)\n"
        "used = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "if sys.platform != 'darwin':\n"
        "    used *= 1024\n"
        "print(json.dumps([report.counts.total, used, time.process_time() - start]))\n",
        encoding="utf-8",
    )
    done = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        check=True,
    )
    total, peak, seconds = json.loads(done.stdout.splitlines()[-1])
    assert total == 200_000
    assert peak < 900e6
    assert seconds < 180  # a hang, not a benchmark
