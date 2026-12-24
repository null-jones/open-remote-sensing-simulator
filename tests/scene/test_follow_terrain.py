"""WP-1.13p-3 end to end: a scene's elevation file reaches its ground's cover."""

import copy
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.geo.tiff_writer import GeoTiff
from tests.scene.test_terrain_document import LAT, LON, STEP_DEG, document

import orss.scene.terrain
from orss.errors import ElevationLimitError
from orss.render.scene import compile_scene
from orss.scene.spec.models import SceneSpec
from orss.scene.terrain import load_terrain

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
    with pytest.raises(ElevationLimitError, match=r"ground\.elevation\.extent_m"):
        load_terrain(spec, tmp_path)
    data = copy.deepcopy(spec.model_dump(mode="json", by_alias=True, exclude_defaults=True))
    data["ground"]["elevation"]["extent_m"] = [-50, -50, 50, 50]
    data["ground"]["elevation"]["sha256"] = spec.ground.elevation.sha256  # type: ignore[union-attr]
    small = load_terrain(SceneSpec.model_validate(data), tmp_path).heights
    assert small is not None
    assert small.elevation_m.size < 1000
