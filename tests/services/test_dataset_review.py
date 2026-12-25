"""What the review of WP-2.4g3 and g4 found: the time of an image on another computer (M2),
whose number is proposed (M3), one rule for "few" (M4), and where things are counted."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from orss._net import LOCAL_ONLY
from orss.factory.draws import draw_scene
from orss.render.camera import Camera
from orss.services import dataset_forecast as forecast
from orss.services.data import _open, load_catalogue
from orss.services.dataset_kinds import dataset_document, dataset_kinds, few_of, kind_of
from orss.services.dataset_timing import (
    CHIP_FIXED_S,
    CHIP_S_PER_PIXEL_SAMPLE,
    Timing,
    estimate_time,
    note_timing,
    read_timings,
)

# (fixed, per sample) factors of invented computers against the one the model was measured on
MACHINES = (
    (0.3, 2.0),
    (0.3, 0.5),
    (1.0, 1.0),
    (2.0, 0.5),
    (0.5, 1.0),
    (1.5, 1.5),
    (0.25, 1.0),
    (2.0, 2.0),
    (1.0, 0.4),
    (0.6, 1.6),
)


def seconds(machine: tuple[float, float], px: int, spp: int) -> float:
    return machine[0] * CHIP_FIXED_S + machine[1] * CHIP_S_PER_PIXEL_SAMPLE * px**2 * spp


def car_parks(px: int = 256, **lawn: float) -> Any:
    spec = dataset_document("car-parks", 1, 12)
    return spec.model_copy(
        update={
            "sensor": spec.sensor.model_copy(update={"chip_px": px}),
            "lawn": spec.lawn.model_copy(update={"share": lawn.get("share", 0.0)}),
        }
    )


@pytest.mark.parametrize("px", [64, 256])
def test_wp24g3_m2_the_truth_of_invented_computers_is_in_the_range(px: int) -> None:
    spec = car_parks(px)
    inside = 0
    for machine in MACHINES:
        previews = [
            Timing("car_park", px, 16, seconds(machine, px, 16), preview=True) for _ in range(4)
        ]
        truth = 12 * seconds(machine, px, 96)
        said = estimate_time(spec, range(12), previews)
        inside += said.low_s <= truth <= said.high_s
        assert not said.measured_here or said.high_s <= 6 * said.low_s
        # two images of a build, and the previews no longer count
        built = previews + [Timing("car_park", px, 96, seconds(machine, px, 96))] * 2
        said = estimate_time(spec, range(12), built)
        assert said.measured_here
        assert said.low_s <= truth <= said.high_s
        assert said.central_s == pytest.approx(truth, rel=1e-9, abs=0)
        assert said.high_s <= 6 * said.low_s
    assert inside >= 8


def test_wp24g3_m2_timings_of_two_shares_of_work_give_both_factors() -> None:
    machine = (0.4, 1.8)
    spec = car_parks()
    timed = [Timing("car_park", 256, spp, seconds(machine, 256, spp)) for spp in (16, 16, 64, 64)]
    said = estimate_time(spec, range(12), timed)
    assert said.central_s == pytest.approx(12 * seconds(machine, 256, 96), rel=1e-6, abs=0)
    assert said.measured_here


def test_wp24g3_m2_the_range_holds_the_spread_but_not_one_slow_image_of_many() -> None:
    spec = car_parks()
    usual = seconds((1.0, 1.0), 256, 96)
    few = [Timing("car_park", 256, 96, usual * f) for f in (1.0, 1.0, 2.5)]
    said = estimate_time(spec, range(12), few)
    assert said.low_s <= 12 * usual <= 12 * usual * 2.5 <= said.high_s * 1.0001
    many = [Timing("car_park", 256, 96, usual)] * 39 + [Timing("car_park", 256, 96, usual * 30)]
    said = estimate_time(spec, range(12), many)
    assert said.high_s <= 12 * usual * 1.6


def test_wp24g3_m2_each_kind_of_scene_has_its_own_speed_and_other_sizes_widen() -> None:
    lawns = car_parks(share=1.0).model_copy(
        update={"splits": dataset_document("lawns", 1).splits, "held_out_assets": ()}
    )
    lawn = 12 if draw_scene(lawns, 0).recipe == "lawn" else 0
    assert lawn
    model = seconds((1.0, 1.0), 256, 32)
    timed = [Timing("lawn", 256, 32, model * 0.5)] * 3
    timed += [Timing("car_park", 256, 96, seconds((2.0, 2.0), 256, 96))] * 3
    said = estimate_time(lawns, range(12), timed)
    assert said.central_s == pytest.approx(12 * model * 0.5, rel=0.01, abs=0)
    same = estimate_time(car_parks(), range(4), [Timing("car_park", 256, 96, 100.0)] * 2)
    other = estimate_time(car_parks(), range(4), [Timing("car_park", 128, 96, 100.0)] * 2)
    assert other.high_s / other.central_s > same.high_s / same.central_s


def test_wp24g3_m2_without_timings_the_model_is_given_with_a_wide_range() -> None:
    said = estimate_time(car_parks(), range(4), [Timing("car_park", 256, 96, 50.0)])
    assert not said.measured_here
    assert said.central_s == pytest.approx(4 * seconds((1.0, 1.0), 256, 96), abs=1e-6)
    assert (said.low_s, said.high_s) == pytest.approx(
        (0.7 * said.central_s, 2.0 * said.central_s), abs=1e-6
    )


def test_wp24g3_m2_the_computers_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "timings.jsonl"
    monkeypatch.setenv("ORSS_TIMINGS", str(path))
    assert read_timings() == []
    note_timing(Timing("lawn", 64, 16, 2.0, preview=True))
    with path.open("a") as handle:
        handle.write('not json\n{"recipe": "lawn"}\n')
    assert read_timings() == [Timing("lawn", 64, 16, 2.0, preview=True)]
    for _ in range(3000):
        note_timing(Timing("lawn", 64, 16, 3.0))
    assert path.stat().st_size < 300_000
    assert len(read_timings()) == 200
    monkeypatch.setenv("ORSS_TIMINGS", "off")
    note_timing(Timing("lawn", 64, 16, 2.0))
    assert read_timings() == []


def test_wp24g3_m3_each_kind_has_one_main_class_and_terminals_are_a_kind() -> None:
    kinds = {k.id: k for k in dataset_kinds()}
    assert {i: k.main_class for i, k in kinds.items()} == {
        "car-parks": "vehicle",
        "lawns": None,
        "terminals": "container",
    }
    assert kind_of(dataset_document("terminals", 1)) == "terminals"
    assert {"container", "ship", "truck"} <= {c.id for c in kinds["terminals"].classes if c.boxes}


@pytest.mark.parametrize("kind", ["car-parks", "terminals"])
def test_wp24g3_m3_only_the_main_class_is_judged_and_given_a_number(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn: list[int] = []
    main = "vehicle" if kind == "car-parks" else "container"

    def seen(spec: Any, draw: Any, library: Any) -> dict[str, int]:
        drawn.append(draw.index)
        return {main: 10, "ground": 1}

    monkeypatch.setattr(forecast, "_seen", seen)
    spec = dataset_document(kind, 1, 20)
    _, classes = forecast.class_forecast(spec, None)
    by_id = {c.id: c for c in classes}
    needed = by_id[main].images_needed
    assert needed is None or (needed % 20 == 0 and 20 < needed <= 1000)
    for c in classes:
        if c.id != main:
            assert c.images_needed is None
            if c.boxes:
                assert (c.few, c.objects is not None) == (None, True)
    # beyond the set itself only scenes of the splits that are judged are drawn
    assert len(drawn) < 60


def test_wp24g3_m3_a_class_rarer_than_a_thousand_images_get_no_number(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(forecast, "_seen", lambda *a: {"ground": 1})
    _, classes = forecast.class_forecast(dataset_document("car-parks", 1, 20), None)
    vehicle = next(c for c in classes if c.id == "vehicle")
    assert (vehicle.few, vehicle.images_needed) == ("test", None)


def test_wp24g3_m4_one_rule_for_few() -> None:
    enough = {"train": 30, "test": 25}
    assert few_of(main=True, boxes=True, objects={"test": 99}, images=enough, test=True) == "test"
    assert few_of(main=True, boxes=True, objects={}, images=enough, test=False) is None
    assert few_of(main=False, boxes=True, objects={}, images={}, test=True) is None
    assert few_of(main=False, boxes=False, objects={}, images={"train": 30}, test=True) == "test"
    assert few_of(main=False, boxes=False, objects={}, images={"train": 30}, test=False) is None
    assert few_of(main=False, boxes=False, objects={}, images={}, test=False) == "train"


def test_wp24g3_the_camera_looks_where_the_scene_is_offset() -> None:
    spec = dataset_document("car-parks", 1)
    draw = draw_scene(spec, 0)
    run = {
        "acquisition": {
            "scene_centre_offset_m": [30.0, -12.0],
            "view_zenith_deg": 20.0,
            "view_azimuth_deg": 135.0,
            "image_top_azimuth_deg": 40.0,
        }
    }
    camera = forecast._camera(spec, draw, run)
    pixels, _ = camera.project(np.array([[30.0, -12.0, 0.0]]))
    assert pixels[0] == pytest.approx((camera.cols / 2, camera.rows / 2), abs=1.0)


def test_wp24g3_only_objects_inside_the_frame_are_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = dataset_document("car-parks", 1)
    draw = draw_scene(spec, 0)
    camera = Camera(100, 100, 1.0, 1000.0, 0.0, 0.0, heading_deg=0.0, target_m=(0.0, 0.0, 0.0))
    monkeypatch.setattr(forecast, "_camera", lambda *a: camera)
    # 0.7 m above ground at these places: just inside and just outside every edge
    places = [(45, 0), (55, 0), (-45, 0), (-55, 0), (0, 45), (0, 55), (0, -45), (0, -55)]
    objects = {
        f"car{i}": {
            "semantic_class": "vehicle",
            "instance_id": i + 1,
            "transform": {"translation_m": [x, y, 0.0]},
        }
        for i, (x, y) in enumerate(places)
    }
    monkeypatch.setattr(
        forecast,
        "scene_documents",
        lambda *a: SimpleNamespace(scene={"objects": objects}, run={}),
    )
    assert forecast._seen(spec, draw, None)["vehicle"] == 4


def test_downloads_from_elsewhere_are_refused_in_tests() -> None:
    catalogue = load_catalogue()
    url = next(iter(catalogue.datasets)).files[0].url
    with pytest.raises(Exception, match=LOCAL_ONLY):
        _open(catalogue, url, 0, 1.0)


def test_wp24g3_m2_estimate_of_nothing_left() -> None:
    said = estimate_time(car_parks(), [], [Timing("car_park", 256, 96, 50.0)] * 3)
    assert (said.low_s, said.central_s, said.high_s) == (0, 0, 0)


@pytest.mark.parametrize("px", [64, 256])
def test_wp24g6_previews_bound_the_time_of_the_build_and_say_so(px: int) -> None:
    spec = car_parks(px)
    spp = spec.samples_per_pixel.car_park
    for machine in MACHINES:
        one = seconds(machine, px, 16)
        previews = [Timing("car_park", px, 16, one, preview=True) for _ in range(4)]
        said = estimate_time(spec, range(12), previews)
        assert said.basis == "preview"
        assert said.low_s <= 12 * seconds(machine, px, spp) <= said.high_s
        # no image is slower than in proportion to its samples, with a quarter to spare
        assert said.high_s <= max(said.central_s, 1.25 * 12 * one * spp / 16) * (1 + 1e-9)
        built = previews + [Timing("car_park", px, spp, seconds(machine, px, spp))] * 2
        assert estimate_time(spec, range(12), built).basis == "images"
    assert estimate_time(spec, range(12), []).basis == "guess"
