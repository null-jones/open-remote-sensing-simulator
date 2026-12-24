"""WP-8.3b: the top-down plan shows the water, its holes left out, and its depths."""

import io
from pathlib import Path

import numpy as np
from PIL import Image

from orss.scene.spec.water import WaterBody
from orss.services.geometry import check_run_file, plan

EXAMPLES = Path(__file__).parents[3] / "examples"
SQUARE = [[-6, -6], [6, -6], [6, 6], [-6, 6]]


def body() -> WaterBody:
    hole = [[2, 2], [4, 2], [4, 4], [2, 4]]
    west = [[-6, -6], [-2, -6], [-2, 6], [-6, 6]]
    return WaterBody.model_validate(
        {
            "preset": "pure_water",
            "outline": {"areas": [{"outer_m": SQUARE, "holes_m": [hole]}]},
            "bottom": {"depth": 10.0, "zones": [{"depth_m": 1.0, "areas": [{"outer_m": west}]}]},
        }
    )


def test_the_fill_is_the_outline_without_its_holes() -> None:
    to = plan._Map(np.array([-8.0, -8.0]), np.array([8.0, 8.0]))
    fill = np.asarray(plan._water_fill(body(), to))
    for east, north, wet in [(0, 0, True), (-5, 0, True), (3, 3, False), (7, 0, False)]:
        x, y = to(east, north)
        assert bool(fill[int(y), int(x)]) is wet, (east, north)


def test_each_depth_is_written_on_its_own_water() -> None:
    to = plan._Map(np.array([-8.0, -8.0]), np.array([8.0, 8.0]))
    fill = np.asarray(plan._water_fill(body(), to))
    places = {words: at for at, words in plan._depth_places(body(), to)}
    assert set(places) == {"1 m deep", "10 m deep"}
    for x, y in places.values():
        assert fill[int(y), int(x)]
    assert places["1 m deep"][0] < to(-2.0, 0.0)[0] < places["10 m deep"][0]


def test_the_pool_is_drawn_on_its_plan() -> None:
    picture = Image.open(io.BytesIO(check_run_file(EXAMPLES / "pool.run.yaml").plan_png()))
    pixels = np.asarray(picture.convert("RGB"))[:, : plan._MAP].astype(int)
    water = np.abs(pixels - np.array(plan._WATER_AREA)).sum(axis=2) < 12
    # the 12 m pool in a picture of about 26 x 20 m, less what is drawn over it
    assert water.mean() > 0.05


def test_the_check_says_the_water() -> None:
    check = check_run_file(EXAMPLES / "pool.run.yaml")
    said = "water, level at 0 m inside its outline, 1, 3 and 10 m deep"
    assert said in check.geometry.notes
