"""Terrain in scene documents (WP-2.9b-5): the fields, loading, and what is refused."""

import copy
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from tests.geo.tiff_writer import GeoTiff

from orss.errors import (
    ElevationFileError,
    ElevationHashError,
    OutsideTerrainError,
    TerrainError,
    TerrainUnsupportedError,
)
from orss.render.scene import compile_scene
from orss.scene.spec.models import SceneSpec, TerrainGround
from orss.scene.terrain import load_terrain, post_spacing_m, refuse_terrain
from orss.specs.codes import IssueCode

LAT, LON, STEP_DEG = 45.0, -3.0, 0.0002


def write_dem(folder: Path) -> str:
    """A 101 x 101 elevation file round (LAT, LON) rising to the east; its SHA-256."""
    values = (100.0 + np.arange(101)[None, :] * 0.5 + np.zeros((101, 1))).astype(np.float32)
    origin = (LON - 50 * STEP_DEG, LAT + 50 * STEP_DEG)
    data = GeoTiff(values, scale=(STEP_DEG, STEP_DEG), origin=origin, raster_type=2).bytes()
    (folder / "dem.tif").write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def document(sha: str = "0" * 64, **elevation: Any) -> dict[str, Any]:
    return {
        "kind": "scene",
        "schema_version": 0,
        "origin": {"latitude_deg": LAT, "longitude_deg": LON},
        "sun": {"type": "angles", "solar_zenith_deg": 30.0, "solar_azimuth_deg": 100.0},
        "ground": {
            "type": "terrain",
            "material": "m",
            "elevation": {
                "path": "dem.tif",
                "sha256": sha,
                "vertical_datum": "EGM2008",
                "unit": "m",
                "credit": "Somebody",
                **elevation,
            },
        },
        "materials": {"m": {"reflectance": 0.2}},
        "objects": {
            "hut": {
                "geometry": {"type": "box", "size_m": [4, 4, 3]},
                "transform": {"translation_m": [20, 10, 1.5]},
                "material": "m",
                "semantic_class": "building",
                "instance_id": 1,
            }
        },
    }


def problems(data: dict[str, Any]) -> str:
    with pytest.raises(ValidationError) as raised:
        SceneSpec.model_validate(data)
    return str(raised.value)


def test_flat_ground_stays_the_default() -> None:
    data = document()
    data["ground"] = {"material": "m"}
    spec = SceneSpec.model_validate(data)
    assert spec.ground.type == "flat"
    assert spec.spec_warnings() == []


def test_terrain_needs_an_origin_without_a_height() -> None:
    data = document()
    del data["origin"]
    assert "is required with ground.type 'terrain'" in problems(data)
    data = document()
    data["origin"]["height_m"] = 12.0
    assert "heights come from the elevation file" in problems(data)
    data["origin"] = {"latitude_deg": 86.0, "longitude_deg": 0.0}
    assert "within 85 degrees" in problems(data)


@pytest.mark.parametrize(
    "change",
    [{"sha256": "abc"}, {"path": "../dem.tif"}, {"path": "dem.png"}, {"extent_m": [5, 0, 1, 1]}],
)
def test_bad_elevation_fields_are_refused(change: dict[str, Any]) -> None:
    data = document()
    data["ground"]["elevation"].update(change)
    problems(data)


def test_level_with_names_an_outline_without_chains() -> None:
    def outline(x: float, **extra: Any) -> dict[str, Any]:
        return {
            "geometry": {
                "type": "extruded_polygon",
                "outer_m": [[x, 0], [x + 2, 0], [x + 1, 2]],
                "top_m": 3,
            },
            "material": "m",
            "semantic_class": "building",
            **extra,
        }

    base = document()
    base["objects"]["a"] = outline(0, instance_id=2)
    base["objects"]["b"] = outline(5, instance_id=3, level_with="a")
    SceneSpec.model_validate(base)
    cases = [
        ({"level_with": "nobody"}, "name one of the extruded polygons: 'a'"),
        ({"level_with": "hut"}, "is not an extruded polygon"),
        ({"level_with": "b"}, "no chains"),
        ({"level_with": "a", "seat": "centre"}, "seat must be 'lowest'"),
    ]
    for extra, said in cases:
        data = copy.deepcopy(base)
        data["objects"]["c"] = outline(9, instance_id=4, **extra)
        assert said in problems(data), extra
    # a gabled part of a building: a group that stands level with the rest
    data = copy.deepcopy(base)
    data["objects"]["c"] = outline(9, instance_id=4, level_with="a", group="c")
    SceneSpec.model_validate(data)


def test_a_missing_credit_and_a_surface_model_are_warnings() -> None:
    data = document()
    del data["ground"]["elevation"]["credit"]
    (found,) = SceneSpec.model_validate(data).spec_warnings()
    assert found.code == IssueCode.MISSING_CREDIT
    (found,) = SceneSpec.model_validate(document(credit="copernicus-glo-30")).spec_warnings()
    assert found.code == IssueCode.SURFACE_MODEL


def test_load_and_compile_seat_the_objects(tmp_path: Path) -> None:
    sha = write_dem(tmp_path)
    spec = SceneSpec.model_validate(document(sha))
    terrain = load_terrain(spec, tmp_path)
    compiled = compile_scene(spec, terrain=terrain)
    assert compiled.terrain is terrain
    assert compiled.files == {"dem.tif": sha}
    matrix = compiled.instances[0].matrix
    base = matrix[2, 3] - matrix[2, 2] / 2
    # the file rises 0.5 m a post (15.7 m) to the east: the hut's west side is lowest
    assert base == pytest.approx(float(terrain.height(18.0, 10.0)), abs=1e-6)
    assert base == pytest.approx(18.0 * 0.5 / 15.73, abs=5e-3)


def test_loading_refuses_what_it_cannot_vouch_for(tmp_path: Path) -> None:
    sha = write_dem(tmp_path)
    with pytest.raises(ElevationHashError):
        load_terrain(SceneSpec.model_validate(document()), tmp_path)
    with pytest.raises(TerrainError, match="vertical_datum is required"):
        load_terrain(SceneSpec.model_validate(document(sha, vertical_datum=None)), tmp_path)
    with pytest.raises(TerrainError, match="no file"):
        load_terrain(SceneSpec.model_validate(document(sha, path="other.tif")), tmp_path)
    (tmp_path / "link").symlink_to(tmp_path)
    with pytest.raises(TerrainError, match="symbolic link"):
        load_terrain(SceneSpec.model_validate(document(sha, path="link/dem.tif")), tmp_path)


def test_flat_and_terrain_are_not_mixed_and_runs_are_told_what_is_missing() -> None:
    spec = SceneSpec.model_validate(document())
    assert isinstance(spec.ground, TerrainGround)
    with pytest.raises(Exception, match="load_terrain"):
        compile_scene(spec)
    with pytest.raises(TerrainUnsupportedError, match="The scene document is valid"):
        refuse_terrain(spec, "a run")


def test_wp29b6_smooth_where_pixels_are_fine_and_facets_when_chosen(tmp_path: Path) -> None:
    sha = write_dem(tmp_path)  # posts 15.7 m by 22.2 m apart
    plain = load_terrain(SceneSpec.model_validate(document(sha)), tmp_path)
    smooth = load_terrain(SceneSpec.model_validate(document(sha)), tmp_path, pixel_m=1.0)
    assert smooth.subdivision == 12  # 22.2 m into steps of at most 2 m
    assert post_spacing_m(smooth) == pytest.approx(post_spacing_m(plain), rel=1e-3, abs=0)
    coarse = load_terrain(SceneSpec.model_validate(document(sha)), tmp_path, pixel_m=12.0)
    assert coarse.subdivision == 1
    chosen = SceneSpec.model_validate(document(sha, surface="facets"))
    facets = load_terrain(chosen, tmp_path, pixel_m=1.0)
    assert np.array_equal(facets.vertices_m, plain.vertices_m)
    # within max_triangles: four times the posts' 2 x 4 x 4 triangles at least
    limit = SceneSpec.model_validate(document(sha, max_triangles=5 * plain.triangle_count))
    assert load_terrain(limit, tmp_path, pixel_m=0.1).subdivision == 2


def test_s6_what_the_document_says_about_the_file_reaches_the_reader(tmp_path: Path) -> None:
    values = np.full((101, 101), 100.0, np.float32)
    values[50, 51:53] = -9999.0  # beside the origin
    origin = (LON - 50 * STEP_DEG, LAT + 50 * STEP_DEG)
    data = GeoTiff(values, scale=(STEP_DEG, STEP_DEG), origin=origin, raster_type=2).bytes()
    (tmp_path / "dem.tif").write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()

    def load(**elevation: Any) -> Any:
        doc = SceneSpec.model_validate(document(sha, **elevation))
        return load_terrain(doc, tmp_path)

    with pytest.raises(ElevationFileError, match="-9999"):
        load()
    with pytest.raises(TerrainError, match="missing"):
        load(nodata=-9999)
    assert load(nodata=-9999, fill_holes_m=100.0).filled_posts == 2

    near = load(nodata=-9999, fill_holes_m=100.0)
    with pytest.raises(OutsideTerrainError):
        near.height(350.0, 0.0)
    far = load(nodata=-9999, fill_holes_m=100.0, extent_m=[-400, -400, 400, 400])
    assert float(far.height(390.0, 0.0)) == pytest.approx(0.0, abs=0.1)
