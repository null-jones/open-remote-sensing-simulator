"""WP-2.3b: position, size, rotation and handedness of what the view draws."""

import math

import numpy as np
import pytest
from view_helpers import Glb, box, scene_of

from orss.services.scene3d.gltf import quaternion, to_gltf
from orss.services.scene3d.view import view_of

FAR = 10_000.0
MM = 1e-3


def rotation(degrees: tuple[float, float, float]) -> np.ndarray:
    """Rz Ry Rx, written out here: the oracle is the convention of docs/guides/specs.md."""
    rx, ry, rz = (math.radians(v) for v in degrees)

    def turn(angle: float, axis: int) -> np.ndarray:
        i, j = [(1, 2), (2, 0), (0, 1)][axis]
        m = np.eye(3)
        m[i, i] = m[j, j] = math.cos(angle)
        m[j, i] = math.sin(angle)
        m[i, j] = -math.sin(angle)
        return m

    return turn(rz, 2) @ turn(ry, 1) @ turn(rx, 0)


def corners(centre, size, degrees=(0, 0, 0), scale=(1, 1, 1)) -> np.ndarray:
    half = np.array(size) * np.array(scale) / 2
    signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
    return (signs * half) @ rotation(degrees).T + np.array(centre)


def same_points(found: np.ndarray, wanted: np.ndarray, tolerance: float) -> None:
    for point in wanted:
        assert np.linalg.norm(found - point, axis=1).min() < tolerance, point
    for point in found:
        assert np.linalg.norm(wanted - point, axis=1).min() < tolerance, point


# An L of different boxes, 10 km east and north of the origin, one turned 30 degrees.
L_BOXES = {
    "long_arm": ((FAR + 5, FAR, 1.0), (10.0, 2.0, 2.0), (0, 0, 0), (1, 1, 1)),
    "short_arm": ((FAR, FAR + 4, 1.5), (2.0, 6.0, 3.0), (0, 0, 0), (1, 1, 1)),
    "turned": ((FAR + 8, FAR + 7, 0.5), (4.0, 1.0, 1.0), (0, 0, 30), (1, 1, 1)),
    "tipped_scaled": ((FAR + 3, FAR + 9, 2.0), (1.0, 2.0, 3.0), (20, -35, 110), (2.0, 0.5, 1.5)),
}


@pytest.fixture(scope="module")
def l_view() -> Glb:
    objects = {
        name: box(*c, list(size), i + 1, transform={"rotation_deg": list(r), "scale": list(s)})
        for i, (name, (c, size, r, s)) in enumerate(L_BOXES.items())
    }
    view = view_of(scene_of(objects), name="l", run=None, revision="r", mesh_bounds={})
    return Glb(view.glb)


@pytest.mark.parametrize("name", L_BOXES)
def test_corners_equal_the_scenes_within_1_mm_at_10_km(l_view: Glb, name: str) -> None:
    centre, size, degrees, scale = L_BOXES[name]
    same_points(l_view.placed(name), corners(centre, size, degrees, scale), MM)


def test_positions_are_small_numbers_about_a_local_origin(l_view: Glb) -> None:
    assert np.abs(l_view.origin[:2] - FAR).max() < 20
    translations = [np.array(n["translation"]) for n in l_view.json["nodes"] if "translation" in n]
    assert np.abs(np.array(translations)).max() < 20


def test_east_is_x_and_north_is_minus_z_so_the_view_from_above_is_not_mirrored() -> None:
    east, north, up = to_gltf(np.eye(3))
    assert east.tolist() == [1, 0, 0]
    assert north.tolist() == [0, 0, -1]
    assert up.tolist() == [0, 1, 0]
    assert np.linalg.det(to_gltf(np.eye(3))) == pytest.approx(1)


def test_quaternions_give_back_their_rotations() -> None:
    rng = np.random.default_rng(np.random.SeedSequence(5))
    turns = [(0, 0, 0), (180, 0, 0), (0, 180, 0), (0, 0, 180), (90, 90, 0)]
    turns += [tuple(rng.uniform(-360, 360, 3)) for _ in range(200)]
    matrices = np.array([rotation(t) for t in turns])
    for q, expected in zip(quaternion(matrices), matrices, strict=True):
        x, y, z, w = q
        u = np.array([x, y, z])
        v = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        found = (w * w - u @ u) * np.eye(3) + 2 * np.outer(u, u) + 2 * w * v
        np.testing.assert_allclose(found, expected, atol=1e-9)


def test_every_primitive_has_the_size_the_document_gives() -> None:
    common = {"material": "paint", "semantic_class": "thing"}
    objects = {
        "ball": {"geometry": {"type": "sphere", "radius_m": 2}, "instance_id": 1,
                 "transform": {"translation_m": [1, 2, 3]}, **common},
        "tank": {"geometry": {"type": "cylinder", "radius_m": 1.5, "height_m": 7}, "instance_id": 2,
                 "transform": {"translation_m": [20, 0, 1.5], "rotation_deg": [90, 0, 0]},
                 **common},
        "mat": {"geometry": {"type": "plane", "size_m": [3, 8]}, "instance_id": 3,
                "transform": {"translation_m": [0, 30, 0.01]}, **common},
    }  # fmt: skip
    view = view_of(scene_of(objects), name="p", run=None, revision="r", mesh_bounds={})
    glb = Glb(view.glb)
    # The renderer's round shapes are polyhedra of the same area as the circle or sphere, so
    # their corners stand outside it: by up to 1 % of the radius for the icosphere.
    for name, centre, extent, tolerance in (
        ("ball", (1, 2, 3), (4, 4, 4), 0.04),
        ("tank", (20, 0, 1.5), (3, 7, 3), 2 * MM),  # lying on its side: its axis runs north
        ("mat", (0, 30, 0.01), (3, 8, 0), MM),
    ):
        points = glb.placed(name)
        np.testing.assert_allclose((points.min(0) + points.max(0)) / 2, centre, atol=MM)
        np.testing.assert_allclose(points.max(0) - points.min(0), extent, atol=tolerance)
    info = {o.id: o for o in view.info.objects}
    assert info["tank"].height_m == pytest.approx(3)
    assert info["tank"].base_m == pytest.approx(0)
    assert info["ball"].size_m == pytest.approx((4, 4, 4))


def test_scattered_copies_stand_where_the_simulator_puts_them() -> None:
    scatter = {
        "cars": {
            "count": 60,
            "region": {"type": "rectangle", "center_m": [FAR, -FAR], "size_m": [80, 60]},
            "seed": 3,
            "choices": [
                {"geometry": {"type": "box", "size_m": [4.5, 1.8, 1.5]}, "material": "paint",
                 "semantic_class": "vehicle"}
            ],
        }
    }  # fmt: skip
    from orss.scene.scatter import expand_scatter

    expanded = expand_scatter(scene_of({}, scatter=scatter))
    view = view_of(
        expanded, name="s", run=None, revision="r", mesh_bounds={}, scatter_ids=("cars",)
    )
    glb = Glb(view.glb)
    # One mesh, instanced, however many copies.
    assert len(glb.json["meshes"]) == 2  # the cars' and the ground's
    assert glb.json["extensionsRequired"] == ["EXT_mesh_gpu_instancing"]
    for name, obj in expanded.objects.items():
        t = obj.transform
        wanted = corners(t.translation_m, obj.geometry.size_m, t.rotation_deg, t.scale)
        same_points(glb.placed(name), wanted, MM)
    assert {o.scatter for o in view.info.objects} == {"cars"}


def test_nodes_carry_what_is_needed_for_picking(l_view: Glb) -> None:
    extras = {e["id"]: e for e, _, _ in l_view.copies()}
    assert extras["turned"] == {
        "id": "turned",
        "group": None,
        "instance_id": 3,
        "class": "building",
        "material": "paint",
    }
    assert extras["ground"]["instance_id"] == 0
