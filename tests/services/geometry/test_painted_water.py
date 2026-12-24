"""WP-2.17j: a hull below z = 0 is meant where the ground is painted as water."""

from typing import Any

import pytest

from orss.scene.spec.models import SceneSpec
from orss.services.geometry.checks import check_geometry


def area(west: float, east: float) -> dict[str, Any]:
    return {"outer_m": [[west, -10], [east, -10], [east, 10], [west, 10]]}


def layer(name: str, label: str, west: float, east: float) -> dict[str, Any]:
    return {
        "type": "noise",
        "name": name,
        "material": "m",
        "semantic_class": label,
        "coverage": 1.0,
        "scales_m": [1.0],
        "masks": [{"type": "inside_areas", "areas": [area(west, east)]}],
    }


def codes(x_m: float, label: str = "ship", z_m: float = 0.0) -> list[str]:
    """A hull 4 m high whose middle is at ``x_m``: water from 0 to 40, a quay over 30 to 40."""
    scene = SceneSpec.model_validate(
        {
            "kind": "scene",
            "schema_version": 0,
            "sun": {"type": "angles", "solar_zenith_deg": 30.0, "solar_azimuth_deg": 180.0},
            "ground": {"material": "yard"},
            "materials": {
                "m": {"reflectance": 0.3},
                "yard": {
                    "type": "layered",
                    "base": {"material": "m"},
                    "layers": [layer("harbour", "water", 0, 40), layer("quay", "road", 30, 40)],
                },
            },
            "objects": {
                "hull": {
                    "geometry": {"type": "box", "size_m": [8.0, 4.0, 4.0]},
                    "transform": {"translation_m": [x_m, 0.0, z_m]},
                    "material": "m",
                    "semantic_class": label,
                    "instance_id": 1,
                }
            },
        }
    )
    return [p.code for p in check_geometry(scene).problems]


def test_a_hull_under_the_waterline_on_painted_water_is_meant() -> None:
    assert "partly_below_ground" not in codes(15.0)


@pytest.mark.parametrize("x_m", [-15.0, 35.0])  # beside the water; on the quay laid over it
def test_a_hull_on_land_is_still_reported_whatever_its_class(x_m: float) -> None:
    assert "partly_below_ground" in codes(x_m)


def test_what_painted_water_hides_completely_is_still_reported() -> None:
    assert "below_ground" in codes(15.0, z_m=-5.0)
