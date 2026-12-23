"""``ball_trees`` holds for the drawn layouts as it does for straight rows."""

from typing import Any

import pytest

from orss.scene.recipes import car_park


def _spheres(document: dict[str, Any]) -> int:
    return sum(o["geometry"]["type"] == "sphere" for o in document["objects"].values())


@pytest.mark.parametrize("layout", ["blocks", "strip"])
def test_wp23g_drawn_layouts_leave_out_ball_trees_when_asked(layout: str) -> None:
    drawn = [car_park(layout=layout, seed=seed) for seed in range(3)]
    bare = [car_park(layout=layout, seed=seed, ball_trees=False) for seed in range(3)]
    assert sum(map(_spheres, drawn)) > 0  # otherwise the next line proves nothing
    assert sum(map(_spheres, bare)) == 0
    assert all("there are no trees" in d["metadata"]["description"] for d in bare)
