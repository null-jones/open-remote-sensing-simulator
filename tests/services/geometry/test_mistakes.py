"""Plausible layout mistakes: each is found, named, measured and given a fix."""

import pytest
from helpers import at, box, check, codes, cylinder, message, plane, scene, sensor, sphere

from orss.services.geometry import check_geometry
from orss.services.geometry.models import ObjectCounts


def test_camera_below_a_rooftop() -> None:
    report = check(
        {
            "tower": (box(20, 20, 150), at(30, 0, 75), "building"),
            "car": (box(4.5, 1.8, 1.5), at(0, 0, 0.75), "vehicle"),
        }
    )
    assert "object_above_camera" in codes(report)
    text = message(report, "object_above_camera")
    assert "camera is 120 m" in text
    assert "tower" in text
    assert "150 m" in text


def test_camera_inside_a_building() -> None:
    report = check({"hangar": (box(60, 60, 200), at(0, 0, 100), "building")})
    assert "camera_inside_object" in codes(report)
    assert "hangar" in message(report, "camera_inside_object")


@pytest.mark.parametrize(
    "shape",
    [sphere(5), cylinder(5, 10)],
)
def test_camera_inside_round_shapes_is_exact(shape: dict[str, object]) -> None:
    inside = check({"o": (shape, at(0, 0, 120), "thing")})
    assert "camera_inside_object" in codes(inside)
    # Inside the bounding box but outside the shape.
    outside = check({"o": (shape, at(4.5, 4.5, 120), "thing")})
    assert "camera_inside_object" not in codes(outside)


def test_box_at_z_zero_is_half_buried_and_told_the_height() -> None:
    report = check({"shed": (box(8, 6, 5), at(0, 0, 0), "building")})
    assert codes(report) == ["partly_below_ground"]
    text = message(report, "partly_below_ground")
    assert "2.5 m below" in text
    assert "translation_m z = 2.5" in text


def test_a_sign_error_puts_an_object_wholly_underground() -> None:
    report = check({"tank": (cylinder(2, 4), at(0, 0, -2), "tank")})
    assert codes(report) == ["below_ground"]
    assert "translation_m z = 2" in message(report, "below_ground")


def test_z_equal_to_the_height_floats() -> None:
    report = check({"car": (box(4.5, 1.8, 1.5), at(0, 0, 1.5), "vehicle")})
    assert codes(report) == ["floating"]
    assert "0.75 m above the ground" in message(report, "floating")


def test_a_floating_stack_is_reported_once_with_the_gap_under_it() -> None:
    report = check(
        {
            "low": (box(2, 2, 2), at(0, 0, 4), "container"),
            "top": (box(2, 2, 2), at(0, 0, 6), "container"),
            "base": (box(2, 2, 1), at(0, 0, 0.5), "container"),
        }
    )
    assert codes(report) == ["floating"]
    assert report.problems[0].count == 2
    text = message(report, "floating")
    assert "low at (east 0, north 0) hangs 2 m above what is under it" in text
    assert "1 other object on it" in text


def test_two_cars_in_one_place_overlap() -> None:
    car = box(4.5, 1.8, 1.5)
    report = check(
        {"a": (car, at(0, 0, 0.75), "vehicle"), "b": (car, at(0.5, 0.4, 0.75), "vehicle")}
    )
    assert codes(report) == ["objects_overlap"]
    text = message(report, "objects_overlap")
    assert "a and b" in text
    assert "1.4 m" in text  # 1.8 - 0.4 sideways is the least move


def test_an_object_far_outside_the_image() -> None:
    report = check(
        {
            "near": (box(4, 4, 2), at(0, 0, 1), "vehicle"),
            "far": (box(4, 4, 2), at(300, 0, 1), "vehicle"),
        }
    )
    assert codes(report) == ["out_of_view"]
    text = message(report, "out_of_view")
    assert "far at (east 300, north 0)" in text
    assert "east -50 to 50" in text
    assert report.counts == ObjectCounts(total=2, in_view=1, partly_in_view=0, out_of_view=1)


def test_the_whole_scene_offset_from_the_camera() -> None:
    report = check({"car": (box(4, 2, 2), at(400, 300, 1), "vehicle")})
    assert codes(report) == ["nothing_in_view"]
    assert "scene_centre_offset_m to [400, 300]" in message(report, "nothing_in_view")


def test_an_object_across_the_edge_is_partly_in_view_and_not_reported() -> None:
    report = check({"road": (plane(300, 8), at(0, 0, 0.01), "road")})
    assert codes(report) == []
    assert report.counts.partly_in_view == 1


def test_positions_in_the_wrong_unit_spread_the_scene() -> None:
    cars = {
        f"car_{k}": (box(4, 2, 2), at(k * 400.0, 0, 1), "vehicle") for k in range(-2, 3)
    }
    report = check(cars)
    assert set(codes(report)) == {"out_of_view", "scene_much_larger_than_image"}


def test_a_scene_far_smaller_than_the_footprint() -> None:
    report = check({"toy": (box(1, 1, 1), at(0, 0, 0.5), "thing")}, gsd_m=0.5, swath_m=1000)
    assert codes(report) == ["scene_much_smaller_than_image"]


def test_an_object_smaller_than_a_pixel() -> None:
    report = check(
        {
            "car": (box(4, 2, 2), at(0, 0, 1), "vehicle"),
            "bolt": (sphere(0.02), at(5, 5, 0.02), "debris"),
        }
    )
    assert codes(report) == ["smaller_than_a_pixel"]
    assert "0.17 pixel" in message(report, "smaller_than_a_pixel")


def test_a_low_sun_shadow_crosses_the_image() -> None:
    objects = {"mast": (box(2, 2, 40), at(45, 0, 20), "building")}
    # Sun 10 degrees up in the east: a 40 m mast casts 40 tan(80) = 227 m westwards.
    report = check(objects, sun=(80.0, 90.0))
    assert codes(report) == ["shadow_across_image"]
    text = message(report, "shadow_across_image")
    assert "226.85 m towards azimuth 270" in text
    assert codes(check(objects, sun=(40.0, 90.0))) == []


def test_planes_at_the_ground_height_would_speckle() -> None:
    report = check({"paint": (plane(3, 3), at(0, 0, 0), "marking")})
    assert codes(report) == ["coplanar_with_ground"]
    assert "0.01" in message(report, "coplanar_with_ground")


def test_a_view_to_the_horizon() -> None:
    report = check({"car": (box(4, 2, 2), at(0, 0, 1), "vehicle")}, view_zenith_deg=85)
    assert "horizon_in_view" in codes(report)


def test_the_sun_below_the_horizon() -> None:
    night = scene(
        {},
        origin={"latitude_deg": 51.5, "longitude_deg": 0.0},
    ).model_dump(mode="json", exclude_none=True)
    night["sun"] = {"type": "time", "time_utc": "2024-06-21T00:00:00Z"}
    built = type(scene({})).model_validate(night)
    assert codes(check_geometry(built, sensor=sensor())) == ["sun_below_horizon"]


def test_without_a_sensor_only_the_scene_is_checked() -> None:
    report = check_geometry(scene({"a": (box(2, 2, 2), at(900, 0, 0), "thing")}))
    assert codes(report) == ["partly_below_ground"]
    assert report.counts == ObjectCounts(total=1)
    assert report.extent is not None
    assert report.extent.max_m == (901.0, 1.0, 1.0)


def test_messages_name_a_few_and_count_the_rest() -> None:
    boxes = {f"b{k:02d}": (box(2, 2, 2), at(k * 5.0 - 40, 0, 0), "thing") for k in range(16)}
    report = check(boxes)
    (problem,) = report.problems
    assert problem.count == 16
    assert len(problem.objects) == 10
    assert "and 13 more" in problem.message
    assert set(report.flagged) == set(boxes)
    assert "flagged" not in report.model_dump(mode="json")
