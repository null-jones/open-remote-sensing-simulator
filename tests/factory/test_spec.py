"""WP-2.7 P2: reading the dataset document; errors name the field and what is valid."""

from __future__ import annotations

from typing import Any

import pytest
import yaml

from orss.errors import SpecLoadError, SpecValidationError
from orss.services.datasets import load_dataset

MINIMAL = {"kind": "dataset", "schema_version": 0, "seed": 1}


def test_wp27_p2_a_minimal_document_has_the_stated_defaults() -> None:
    spec = load_dataset(yaml.safe_dump(MINIMAL))
    assert spec.count == 100
    assert spec.samples_per_pixel.car_park == 96
    assert spec.sensor.chip_px == 256
    assert len(spec.held_out_assets) == 9
    assert [b.id for b in spec.sensor.bands.items] == ["blue", "green", "red", "red_edge", "nir"]


@pytest.mark.parametrize(
    ("change", "path", "says"),
    [
        ({"colour": "red"}, "/colour", "colour"),
        ({"schema_version": 1}, "/schema_version", "0"),
        ({"count": 0}, "/count", "1"),
        ({"car_park": {"bays": {"min": 30, "max": 20}}}, "/car_park/bays/min", "max"),
        ({"car_park": {"bays": {"min": 16, "max": 18}}}, "/car_park/bays", "widen"),
        ({"car_park": {"occupancy": {"min": 0, "max": 2}}}, "/car_park/occupancy", "0 to 1"),
        ({"lawn": {"width_m": {"min": 5, "max": 20}}}, "/lawn/width_m", "12 to 200"),
        ({"splits": {"train": 0, "val": 0, "test": 0, "test_assets": 0}}, "/splits", "above 0"),
        ({"held_out_assets": ["a", "a"]}, "/held_out_assets", "once"),
        ({"held_out_assets": []}, "/held_out_assets", "test_assets"),
        ({"air": {"urban_share": 0.9}}, "/air/continental_share", "add to 1"),
        ({"sun": {"latitude_deg": {"min": 60, "max": 65}, "max_zenith_deg": 30}},
         "/sun/max_zenith_deg", "latitude"),
    ],
)  # fmt: skip
def test_wp27_p2_a_wrong_field_is_named(change: dict[str, Any], path: str, says: str) -> None:
    with pytest.raises(SpecValidationError) as caught:
        load_dataset(yaml.safe_dump({**MINIMAL, **change}))
    found = [(i.path, i.message) for i in caught.value.issues]
    assert any(p.startswith(path) and says in m for p, m in found), found


def test_wp27_p2_unreadable_text_is_a_load_error() -> None:
    with pytest.raises(SpecLoadError):
        load_dataset("kind: [")


def test_wp27_p2_all_lawns_need_no_bay_counts() -> None:
    document = {**MINIMAL, "lawn": {"share": 1.0}, "car_park": {"bays": {"min": 4, "max": 4}}}
    document["splits"] = {"test_assets": 0}
    assert load_dataset(yaml.safe_dump(document)).lawn.share == 1.0
