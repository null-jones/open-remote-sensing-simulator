"""WP-2.7 P3: fixed class and surface ids, silhouettes and vehicle annotations."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from orss.errors import OrssError
from orss.factory import labels
from orss.render.camera import Camera
from orss.scene.spec.models import SceneSpec

# 100 x 100 pixels of 0.1 m at nadir: the image spans x and y from -5 to 5 m, row 0 north.
CAMERA = Camera(100, 100, 0.1, 100.0)


def _scene(*objects: tuple[str, str, int, dict[str, Any], tuple[float, float, float]]) -> SceneSpec:
    return SceneSpec.model_validate(
        {
            "kind": "scene",
            "schema_version": 0,
            "materials": {"m": {"reflectance": {"type": "constant", "value": 0.2}}},
            "sun": {"type": "angles", "solar_zenith_deg": 30.0, "solar_azimuth_deg": 180.0},
            "ground": {"material": "m", "semantic_class": "ground"},
            "objects": {
                name: {
                    "semantic_class": cls,
                    "instance_id": instance,
                    "material": "m",
                    "geometry": geometry,
                    "transform": {"translation_m": list(at)},
                }
                for name, cls, instance, geometry, at in objects
            },
        }
    )


FLAT = {"type": "plane", "size_m": [2.0, 2.0]}


def test_wp27_p3_projection_inverts_the_camera_rays() -> None:
    camera = Camera(64, 80, 0.2, 120.0, 17.0, 231.0, heading_deg=75.0, target_m=(3.0, -2.0, 0.0))
    u, v = np.array([1.5, 40.0, 79.0]), np.array([0.5, 33.0, 63.0])
    origins, directions = camera.rays(u, v)
    points = origins + directions * (-origins[:, 2] / directions[:, 2])[:, None]
    assert labels.project(camera, points) == pytest.approx(np.stack([u, v], axis=1), abs=1e-6)


def test_wp27_p3_silhouettes_match_hand_geometry(tmp_path: Path) -> None:
    box = {"type": "box", "size_m": [4.0, 2.0, 1.0]}
    scene = _scene(
        ("inside", "vehicle", 1, FLAT, (0.0, 0.0, 0.001)),
        ("edge", "vehicle", 2, FLAT, (5.0, 0.0, 0.001)),
        ("tall", "vehicle", 3, box, (0.0, 0.0, 0.5)),
    )
    found = labels.silhouettes(scene, tmp_path, CAMERA, [1, 2, 3])
    # 2 m square = 20 x 20 px; filling at 4x resolution adds at most a quarter pixel per side
    assert found[1].full_px == pytest.approx(400.0, rel=0.03, abs=0)
    assert found[1].inside_px == pytest.approx(400.0, rel=0.03, abs=0)
    assert found[2].inside_px / found[2].full_px == pytest.approx(0.5, abs=0.02)
    # the top face at 1 m is magnified by 100 / 99
    assert found[3].full_px == pytest.approx(40 * 20 * (100 / 99) ** 2, rel=0.03, abs=0)


def test_wp27_p3_only_vehicles_that_show_are_annotated(tmp_path: Path) -> None:
    scene = _scene(
        ("whole", "vehicle", 1, FLAT, (0.0, 0.0, 0.001)),
        ("cut", "vehicle", 2, FLAT, (5.0, 0.0, 0.001)),
        ("away", "vehicle", 3, FLAT, (30.0, 0.0, 0.001)),
        ("tiny", "vehicle", 4, FLAT, (0.0, 3.0, 0.001)),
        ("hut", "building", 5, FLAT, (-3.0, 0.0, 0.001)),
    )
    mask = np.zeros((100, 100), np.uint16)
    mask[40:60, 40:60] = 1
    mask[40:60, 90:100] = 2
    mask[20:21, 50:53] = 4
    mask[40:60, 10:30] = 5
    found = {v.name: v for v in labels.vehicle_labels(mask, scene, tmp_path, CAMERA)}
    assert sorted(found) == ["cut", "tiny", "whole"]
    whole, cut, tiny = found["whole"], found["cut"], found["tiny"]
    assert whole.bbox == (40, 40, 20, 20)
    assert (whole.visible_px, whole.truncated, whole.iscrowd) == (400, False, False)
    assert whole.visible_fraction == pytest.approx(1.0, abs=0.03)
    assert cut.truncated
    assert cut.inside_fraction == pytest.approx(0.5, abs=0.02)
    assert cut.visible_fraction == pytest.approx(0.5, abs=0.02)
    assert (tiny.visible_px, tiny.iscrowd) == (3, True)
    assert tiny.visible_fraction < 0.02


@pytest.mark.parametrize(
    "rows",
    [
        [[0, 0], [0, 0]],
        [[1, 1], [1, 1]],
        [[1, 0], [0, 1]],
        [[0, 1], [1, 1]],
    ],
)
def test_wp27_p3_rle_is_column_major_and_starts_with_zeros(rows: list[list[int]]) -> None:
    mask = np.array(rows, bool)
    encoded = labels.uncompressed_rle(mask)
    values = np.concatenate([np.full(n, i % 2 == 1) for i, n in enumerate(encoded["counts"])])
    assert encoded["size"] == [2, 2]
    assert np.array_equal(values.reshape(2, 2, order="F"), mask)


def test_wp27_p3_classes_get_fixed_ids() -> None:
    mask = np.array([[0, 1, 2, -1]], np.int16)
    out = labels.class_map(mask, {"0": "tree", "1": "ground", "2": "vehicle"})
    assert out.tolist() == [[4, 0, 2, 255]]
    with pytest.raises(OrssError, match="'boat' is not one of"):
        labels.class_map(mask, {"0": "boat"})


def test_wp27_p3_abundances_are_summed_by_surface() -> None:
    names = ["illustrative_asphalt", "grass_dry", "thatch"]
    abundance = np.array([[[0.6, 0.3, 0.1], [0.2, 0.3, 0.5], [0.0, 0.0, 0.0]]], np.float32)
    grouped = labels.surface_abundance(abundance, names)
    asphalt, grass = labels.SURFACES.index("asphalt"), labels.SURFACES.index("grass")
    assert grouped[0, :, asphalt] == pytest.approx([0.6, 0.2, 0.0])
    assert grouped[0, :, grass] == pytest.approx([0.4, 0.8, 0.0])
    assert labels.surface_map(grouped).tolist() == [[asphalt, grass, labels.NO_LABEL]]
    with pytest.raises(OrssError, match="no surface group"):
        labels.surface_abundance(abundance[:, :, :1], ["cheese"])


def test_wp27_p3_round_shapes_and_mesh_files_have_silhouettes(tmp_path: Path) -> None:
    (tmp_path / "square.obj").write_text("v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nf 1 2 3 4\n")
    scene = _scene(
        ("ball", "vehicle", 1, {"type": "sphere", "radius_m": 1.0}, (0.0, 0.0, 1.0)),
        ("drum", "vehicle", 2, {"type": "cylinder", "radius_m": 1.0, "height_m": 0.01}, (0, 0, 0)),
        ("card", "vehicle", 3, {"type": "mesh", "path": "square.obj"}, (0.0, 0.0, 0.001)),
    )
    found = labels.silhouettes(scene, tmp_path, CAMERA, [1, 2, 3])
    # a disc of 10 px radius; the sphere is a little larger seen from 100 m
    assert found[1].full_px == pytest.approx(np.pi * 100, rel=0.05, abs=0)
    assert found[2].full_px == pytest.approx(np.pi * 100, rel=0.03, abs=0)
    assert found[3].full_px == pytest.approx(400.0, rel=0.03, abs=0)
    with pytest.raises(OrssError, match="instance id 9"):
        labels.silhouettes(scene, tmp_path, CAMERA, [9])
