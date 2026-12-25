"""WP-1.13p-3 end to end: a scene's elevation file reaches its ground's cover."""

import copy
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.geo.tiff_writer import GeoTiff
from tests.scene.test_terrain_document import LAT, LON, STEP_DEG, document

import orss.scene.terrain
from orss.errors import ElevationLimitError, SpecValidationError
from orss.render.scene import compile_scene
from orss.scene.scatter import expand_scatter, scatter_problems
from orss.scene.spec.models import SceneSpec
from orss.scene.surface import TerrainFields
from orss.scene.terrain import follow_memory_bytes, load_terrain, scatter_heights
from orss.services.specs.crosscheck import expand_scene

STOPS = [{"material": "lush", "share": 0.5}, {"material": "dry", "share": 0.5}]


def write_dem(folder: Path) -> str:
    """121 by 61 posts (not square) with a valley running north; its SHA-256."""
    cols, rows = 121, 61
    east = (np.arange(cols) - cols // 2)[None, :]
    north = (rows // 2 - np.arange(rows))[:, None]
    values = (100 + 0.002 * east**2 + 0.05 * north).astype(np.float32)
    values = np.broadcast_to(values, (rows, cols)).copy()
    origin = (LON - (cols // 2) * STEP_DEG, LAT + (rows // 2) * STEP_DEG)
    data = GeoTiff(values, scale=(STEP_DEG, STEP_DEG), origin=origin, raster_type=2).bytes()
    (folder / "dem.tif").write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def scene(sha: str, follow: str | None) -> SceneSpec:
    data: dict[str, Any] = document(sha)
    base: dict[str, Any] = {"type": "ramp", "stops": STOPS, "scales_m": [8.0, 2.0]}
    if follow is not None:
        base["follow"] = {"type": "terrain", "quantity": follow, "strength": 0.8}
    data["materials"] = {
        "lush": {"reflectance": 0.1},
        "dry": {"reflectance": 0.4},
        "m": {"type": "layered", "base": base},
        "wall": {"reflectance": 0.2},
    }
    data["objects"]["hut"]["material"] = "wall"
    return SceneSpec.model_validate(data)


def dry_share(spec: SceneSpec, folder: Path, x_m: float) -> float:
    terrain = load_terrain(spec, folder)
    compiled = compile_scene(spec, terrain=terrain)
    assert compiled.layered is not None
    surface = compiled.layered.entries[0].surface
    y = np.linspace(-500, 500, 4000)
    return float(surface.weights(np.column_stack([np.full_like(y, x_m), y]))[1].mean())


def test_the_valley_of_the_file_is_lusher_than_its_sides(tmp_path: Path) -> None:
    """WP-1.13p-3: from the GeoTIFF to the weights of the compiled surface; the model is 121 by
    61 posts, so swapped rows and columns would put the valley elsewhere."""
    pytest.importorskip("embreex")
    sha = write_dem(tmp_path)
    spec = scene(sha, "wetness")
    valley = dry_share(spec, tmp_path, 0.0)
    side = dry_share(spec, tmp_path, 700.0)
    assert valley < side - 0.15
    plain = scene(sha, None)
    assert abs(dry_share(plain, tmp_path, 0.0) - dry_share(plain, tmp_path, 700.0)) < 0.1


def test_the_grid_is_read_only_when_asked_for(tmp_path: Path) -> None:
    sha = write_dem(tmp_path)
    assert load_terrain(scene(sha, None), tmp_path).heights is None
    assert load_terrain(scene(sha, "slope"), tmp_path).heights is not None


def test_the_grid_does_not_depend_on_what_the_run_has_to_cover(tmp_path: Path) -> None:
    """The cover stays where it is when the camera changes."""
    spec = scene(write_dem(tmp_path), "wetness")
    one = load_terrain(spec, tmp_path, cover_m=(-50, -50, 50, 50)).heights
    two = load_terrain(spec, tmp_path, cover_m=(-700, -500, 700, 500), pixel_m=0.5).heights
    assert one is not None
    assert two is not None
    assert np.array_equal(one.elevation_m, two.elevation_m)
    assert (one.x0_m, one.y0_m, one.cell_m) == (two.x0_m, two.y0_m, two.cell_m)


def test_a_file_too_large_to_follow_names_extent_m(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.13p-3: reading stays within the limits; the whole file is read only up to
    ``MAX_POSTS`` posts of 4 bytes."""
    spec = scene(write_dem(tmp_path), "wetness")
    monkeypatch.setattr(orss.scene.terrain, "MAX_POSTS", 1000)
    monkeypatch.setattr(orss.scene.terrain, "FOLLOW_MARGIN_M", 30.0)
    with pytest.raises(ElevationLimitError, match=r"ground\.elevation\.extent_m"):
        load_terrain(spec, tmp_path)
    data = copy.deepcopy(spec.model_dump(mode="json", by_alias=True, exclude_defaults=True))
    data["ground"]["elevation"]["extent_m"] = [-50, -50, 50, 50]
    data["ground"]["elevation"]["sha256"] = spec.ground.elevation.sha256  # type: ignore[union-attr]
    small = load_terrain(SceneSpec.model_validate(data), tmp_path).heights
    assert small is not None
    assert small.elevation_m.size < 1000


# The child reads the file and works out the grid, and reports the rise of its peak resident
# memory. Linux's ru_maxrss is inherited from the parent, VmHWM is the process's own.
MEASURE = """
import resource, sys
from pathlib import Path
import scipy.sparse.linalg
from orss.scene.surface.follow import TerrainFields
from orss.scene.terrain import follow_memory_bytes, load_terrain, scatter_heights
from orss.services.specs.crosscheck import expand_scene
from orss.scene.spec.models import SceneSpec

def peak():
    if sys.platform == "darwin":
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    status = Path("/proc/self/status").read_text()
    return int(status.split("VmHWM:")[1].split()[0]) * 1024

from orss.scene.terrain import _heights
from tests.scene.test_terrain_document import LAT, LON
path, sha = sys.argv[1:]
before = peak()
heights = _heights(path, sha, "m", "NAVD88", None, (LAT, LON), None)
TerrainFields(heights).quantity("wetness").varies
print(peak() - before)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="no resource module")
@pytest.mark.parametrize("side", [700, 1500])
def test_the_memory_estimate_holds_the_wetness_grid(tmp_path: Path, side: int) -> None:
    """WP-1.13p-3: the estimate is not below the measured peak, and at most 1.5 times it on
    macOS, whose allocator keeps freed blocks. Linux keeps none and took 0.44 and 0.53 of the
    estimate in CI, so there the bound is 3 times."""
    y, x = np.mgrid[0:side, 0:side]
    values = 500 + 100 * np.sin(x / 90) * np.cos(y / 70) + 5 * np.sin(x / 7) * np.sin(y / 9)
    origin = (LON - side // 2 * STEP_DEG, LAT + side // 2 * STEP_DEG)
    data = GeoTiff(
        values.astype(np.float32), scale=(STEP_DEG, STEP_DEG), origin=origin, raster_type=2
    ).bytes()
    (tmp_path / "dem.tif").write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    root = Path(__file__).resolve().parents[2]
    # as a program of a user starts: macOS keeps large freed blocks there, which the estimate
    # holds; the tests' own processes keep none (tests/conftest.py)
    env = {k: v for k, v in os.environ.items() if k != "MallocLargeCache"}
    done = subprocess.run(
        [sys.executable, "-c", MEASURE, str(tmp_path / "dem.tif"), sha],
        capture_output=True,
        text=True,
        check=True,
        cwd=root,
        env=env,
    )
    measured = int(done.stdout.split()[-1])
    estimate = follow_memory_bytes(scene(sha, "wetness"), tmp_path)
    most = 1.5 if sys.platform == "darwin" else 3.0
    assert measured <= estimate <= most * measured, (measured, estimate)


def test_only_wetness_is_counted_and_an_unread_file_at_the_cap(tmp_path: Path) -> None:
    sha = write_dem(tmp_path)
    assert follow_memory_bytes(scene(sha, None), tmp_path) == 0
    assert follow_memory_bytes(scene(sha, "slope"), tmp_path) == 0
    small = follow_memory_bytes(scene(sha, "wetness"), tmp_path)
    assert follow_memory_bytes(scene(sha, "wetness"), None) > small + 500_000_000


def test_missing_posts_marked_by_the_documents_nodata_have_no_height(tmp_path: Path) -> None:
    cols, rows = 121, 61
    values = np.full((rows, cols), 100.0, np.float32)
    values[:, :] += np.arange(cols)[None, :]
    values[20:40, 30:60] = -32768.0
    origin = (LON - (cols // 2) * STEP_DEG, LAT + (rows // 2) * STEP_DEG)
    data = GeoTiff(values, scale=(STEP_DEG, STEP_DEG), origin=origin, raster_type=2).bytes()
    (tmp_path / "dem.tif").write_bytes(data)
    spec = scene(hashlib.sha256(data).hexdigest(), "slope").model_dump(mode="json")
    elevation = SceneSpec.model_validate(spec).ground.elevation  # type: ignore[union-attr]
    heights = orss.scene.terrain._heights(
        str(tmp_path / "dem.tif"), elevation.sha256, "m", elevation.vertical_datum,
        -32768.0, (LAT, LON), None,
    )  # fmt: skip
    assert np.isnan(heights.elevation_m).any()
    assert np.nanmin(heights.elevation_m) >= 100.0


def with_trees(sha: str, on: dict[str, list[str]]) -> SceneSpec:
    """Scree (all of the ground steeper than the valley floor) over grass, and trees."""
    data = scene(sha, None).model_dump(mode="json", exclude_none=True)
    steep = {"type": "terrain", "quantity": "slope", "from_deg": 0.4, "to_deg": 0.4}
    data["materials"]["m"]["layers"] = [
        {"type": "noise", "material": "lush", "coverage": 1, "name": "grass"},
        {"type": "noise", "material": "dry", "coverage": 1, "name": "scree", "masks": [steep]},
    ]
    data["objects"] = {}
    data["scatter"] = {
        "trees": {
            "region": {"type": "rectangle", "size_m": [1600, 600]},
            "count": 60,
            "choices": [
                {
                    "geometry": {"type": "box", "size_m": [2, 2, 3]},
                    "material": "wall",
                    "semantic_class": "tree",
                    "weight": 1,
                }
            ],
            **on,
        }
    }
    return SceneSpec.model_validate(data)


@pytest.mark.parametrize(
    ("on", "steep"),
    [({"on": ["grass"]}, False), ({"on": ["scree"]}, True), ({"not_on": ["scree"]}, False)],
)
def test_scattered_trees_keep_to_a_layer_under_a_terrain_mask(
    tmp_path: Path, on: dict[str, list[str]], steep: bool
) -> None:
    """WP-1.13p-3 review: the elevation model reaches the expansion, and each tree stands where
    the layer shows."""
    sha = write_dem(tmp_path)
    spec = with_trees(sha, on)
    assert scatter_problems(spec) == []  # the document alone, no file opened
    with pytest.raises(SpecValidationError, match="elevation"):
        expand_scatter(spec)
    expanded = expand_scene(spec, tmp_path)
    heights = scatter_heights(spec, tmp_path)
    assert heights is not None
    at = np.array([o.transform.translation_m[:2] for o in expanded.objects.values()])
    assert len(at) == 60
    slope = TerrainFields(heights).quantity("slope").at(at)
    assert ((slope >= 0.4) == steep).all()
    assert scatter_heights(scene(sha, "wetness"), tmp_path) is None
