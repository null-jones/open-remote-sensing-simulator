"""Conventions and polygon arithmetic of the L1 cases, against hand-worked coordinates."""

import math

import numpy as np
import pytest
from validation.l1 import geometry as g
from validation.l1.cases import make_scene, tilt_rotation

from orss.scene.spec import Transform

BLACK = {"black": {"reflectance": {"type": "constant", "value": 0.0}}}
SQUARE = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])


@pytest.mark.parametrize(
    ("zenith", "azimuth", "expected"),
    [(0, 77, (0, 0, 1)), (90, 0, (0, 1, 0)), (90, 90, (1, 0, 0)), (45, 180, (0, -1, 1))],
)
def test_azimuth_is_clockwise_from_north(zenith, azimuth, expected):
    expected = np.array(expected) / np.linalg.norm(expected)
    assert g.direction(zenith, azimuth) == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize("projection", ["perspective", "orthographic"])
def test_nadir_image_is_north_up_and_not_mirrored(projection):
    view = g.View(10, 20, 0.5, projection=projection)
    # 3 m east and 1 m north of the centre is 6 columns right and 2 rows up.
    assert view.project([3.0, 1.0, 0.0]) == pytest.approx([16.0, 3.0], abs=1e-9)


def test_heading_turns_the_top_of_the_image_to_that_azimuth():
    view = g.View(10, 10, 1.0, heading_deg=90)
    assert view.project([3.0, 0.0, 0.0]) == pytest.approx([5.0, 2.0], abs=1e-9)  # east is up
    assert view.project([0.0, 3.0, 0.0]) == pytest.approx([2.0, 5.0], abs=1e-9)  # north is left


def test_camera_position_follows_the_sensor_document():
    view = g.View(4, 4, 1.0, altitude_m=100, view_zenith_deg=45, view_azimuth_deg=90)
    assert view.position_m == pytest.approx([100, 0, 100], abs=1e-9)
    assert view.pixel_area_m2 == pytest.approx(2.0, rel=1e-12)
    assert view.orthographic().pixel_area_m2 == 1.0


@pytest.mark.parametrize("projection", ["perspective", "orthographic"])
def test_projection_inverts_the_rays(projection):
    view = g.View(12, 8, 0.7, 60.0, 35, 200, 40, (1.0, 2.0, 0.0), projection)
    uv = np.random.default_rng(0).uniform(0, 8, (50, 2))
    assert view.project(view.to_plane(uv, [0, 0, 1.0], [0, 0, 1.0])) == pytest.approx(uv, abs=1e-9)


def test_points_behind_the_camera_are_refused():
    with pytest.raises(ValueError, match="behind"):
        g.View(4, 4, 1.0, altitude_m=10).project([0, 0, 20.0])


def test_clipping_against_hand_areas():
    shifted = SQUARE + 1
    assert abs(g.polygon_area(g.intersect(SQUARE, shifted))) == pytest.approx(1.0, rel=1e-12)
    # Reversed winding of the clip polygon must not matter.
    assert abs(g.polygon_area(g.intersect(SQUARE, shifted[::-1]))) == pytest.approx(1, rel=1e-12)
    assert len(g.intersect(SQUARE, SQUARE + 5)) == 0
    assert g.subtract(SQUARE, SQUARE) == []


def test_intersection_and_difference_partition_random_polygons():
    rng = np.random.default_rng(1)
    for _ in range(200):
        a, b = (g.convex_hull(rng.uniform(0, 1, (6, 2))) for _ in range(2))
        inside = abs(g.polygon_area(g.intersect(a, b)))
        outside = sum(abs(g.polygon_area(p)) for p in g.subtract(a, b))
        assert inside + outside == pytest.approx(g.polygon_area(a), rel=1e-9)
        points = rng.uniform(0, 1, (4000, 2))

        def within(poly, points=points):
            edge = np.roll(poly, -1, 0) - poly
            rel = points[:, None] - poly
            return np.all(edge[:, 0] * rel[..., 1] - edge[:, 1] * rel[..., 0] > 0, axis=1)

        hits = np.mean(within(a) & within(b))
        assert abs(hits - inside) < 5 * math.sqrt(0.25 / 4000)


def test_transform_order_and_senses_from_the_scene_document():
    # Scale (2, 1, 1), then +90 about x (y to z), then +90 about z (east to north), then move.
    t = Transform(
        scale=(2.0, 1.0, 1.0), rotation_deg=(90.0, 0.0, 90.0), translation_m=(10.0, 0.0, 0.0)
    )
    assert g.place([[1.0, 0, 0]], t)[0] == pytest.approx([10, 2, 0], abs=1e-12)
    assert g.place([[0, 1.0, 0]], t)[0] == pytest.approx([10, 0, 1], abs=1e-12)


@pytest.mark.parametrize(("tilt", "azimuth"), [(30, 0), (35, 70), (70, 200), (90, 90)])
def test_tilt_rotation_leans_the_normal_towards_the_azimuth(tilt, azimuth):
    normal = g.rotation_matrix(tilt_rotation(tilt, azimuth)) @ [0, 0, 1]
    assert normal == pytest.approx(g.direction(tilt, azimuth), abs=1e-12)


def test_box_faces_point_outwards_and_close_the_box():
    transform = {"translation_m": [1.0, 2.0, 3.0], "rotation_deg": [10.0, 20.0, 30.0]}
    box = {"type": "box", "size_m": [1.0, 2.0, 3.0]}
    scene = make_scene((0, 0), "black", BLACK, {"b": (box, transform, "black")})
    faces = g.object_faces(scene, "b")
    assert len(faces) == 6
    areas = [np.linalg.norm(np.cross(*(np.diff(f.vertices_m[:3], axis=0)))) for f in faces]
    # Divergence theorem: sum of area vectors is zero, sum of (centre . n) area / 3 is the volume.
    assert sum(a * f.normal for a, f in zip(areas, faces, strict=True)) == pytest.approx(
        np.zeros(3), abs=1e-12
    )
    volume = sum(a * f.vertices_m.mean(0) @ f.normal / 3 for a, f in zip(areas, faces, strict=True))
    assert volume == pytest.approx(6.0, rel=1e-12)


def test_only_flat_objects_have_faces():
    ball = {"type": "sphere", "radius_m": 1.0}
    scene = make_scene((0, 0), "black", BLACK, {"b": (ball, {}, "black")})
    with pytest.raises(TypeError, match="boxes and planes"):
        g.object_faces(scene, "b")
