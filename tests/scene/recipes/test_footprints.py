"""No two vehicles overlap and none leaves its bay sideways, with real models of awkward sizes."""

import itertools
import math

import numpy as np
import pytest
from tests.scene.recipes.fake_library import add_asset

from orss.scene.recipes import car_park
from orss.scene.recipes.assets import AssetLibrary
from orss.scene.recipes.car_park import STANDARDS, CarParkParams, layout

# length, width: just inside and just outside what each standard's bay takes
SIZES = {
    "hatchback_city": (2.5, 1.5),
    "hatchback_compact": (4.79, 2.37),
    "saloon_compact": (5.49, 2.38),
    "saloon_midsize": (5.5, 1.6),
    "estate_midsize": (4.0, 2.39),  # too wide for a 2.4 m bay
    "suv_compact": (6.19, 2.72),
    "suv_large": (5.0, 2.73),  # too wide for a 2.74 m bay
    "van_full_size": (6.18, 2.7),
    "van_panel_large": (6.3, 2.0),  # too long for either
    "pickup_extended_cab": (5.45, 2.3),
}
OVERHANG_M = 0.7 + 0.2  # and what a few degrees add to a footprint's length


@pytest.fixture(scope="module")
def library(tmp_path_factory: pytest.TempPathFactory) -> AssetLibrary:
    root = tmp_path_factory.mktemp("awkward")
    for asset_id, (length, width) in SIZES.items():
        add_asset(root, "vehicles", asset_id, (length, width, 1.5), None,
                  [{"name": "body", "material_class": "metal"}])  # fmt: skip
    return AssetLibrary.open([root])


def corners(x: float, y: float, heading_deg: float, length: float, width: float) -> np.ndarray:
    turn = math.radians(heading_deg)
    ahead = np.array([math.cos(turn), math.sin(turn)]) * length / 2
    aside = np.array([-math.sin(turn), math.cos(turn)]) * width / 2
    centre = np.array([x, y])
    return np.array([centre + ahead + aside, centre + ahead - aside,
                     centre - ahead - aside, centre - ahead + aside])  # fmt: skip


def overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Separating axis test for two convex quadrilaterals."""
    for shape in (a, b):
        for edge in np.roll(shape, -1, axis=0) - shape:
            axis = np.array([-edge[1], edge[0]])
            pa, pb = a @ axis, b @ axis
            # cars back to back may touch: 2 mm of rounding in the positions, times the axis
            touch = 0.002 * float(np.linalg.norm(axis))
            if pa.max() <= pb.min() + touch or pb.max() <= pa.min() + touch:
                return False
    return True


@pytest.mark.parametrize("standard", ["uk", "us"])
def test_footprints_of_real_models_never_overlap(library: AssetLibrary, standard: str) -> None:
    width_m = STANDARDS[standard].bay_width_m
    seen: set[str] = set()
    for seed in range(50):
        values = {"bays": 24, "occupancy": 1.0, "seed": seed, "standard": standard}
        document = car_park(library, **values)
        plan = layout(CarParkParams.model_validate(values))
        cars = []
        for entry in document["objects"].values():
            if entry["semantic_class"] != "vehicle":
                continue
            asset_id = entry["geometry"]["path"].split("/")[2].partition(".")[0]
            seen.add(asset_id)
            length, width = SIZES[asset_id]
            x, y, _ = entry["transform"]["translation_m"]
            box = corners(x, y, entry["transform"]["rotation_deg"][2], length, width)
            bay = min(plan.bays, key=lambda b: math.hypot(
                (b.x0 + b.x1) / 2 - x, (b.y_open + b.y_back) / 2 - y))  # fmt: skip
            assert box[:, 0].min() >= bay.x0 - 0.002, (seed, asset_id)
            assert box[:, 0].max() <= bay.x1 + 0.002, (seed, asset_id)
            towards_open = math.copysign(1.0, bay.y_open - bay.y_back)
            assert ((box[:, 1] - bay.y_back) * towards_open).min() >= -0.1, (seed, asset_id)
            assert ((box[:, 1] - bay.y_open) * towards_open).max() <= OVERHANG_M, (seed, asset_id)
            cars.append(box)
        assert len(cars) == 24
        for first, second in itertools.combinations(cars, 2):
            assert not overlap(first, second), seed
    assert "van_panel_large" not in seen
    assert ("estate_midsize" in seen) == (width_m > 2.4)
    assert "suv_large" not in seen
    assert len(seen) >= 4
