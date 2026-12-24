"""A small saved scene and the dataset document that draws chips of it."""

from pathlib import Path
from typing import Any

from orss.factory.spec import DatasetSpec
from orss.services.specs.serialization import dump_yaml


def scene_data(width_m: float = 120.0, depth_m: float = 100.0, **changes: Any) -> dict[str, Any]:
    """A house, a car and scattered trees over ``width_m`` x ``depth_m``."""

    def box(size: list[float], at: list[float], material: str, label: str, number: int) -> Any:
        return {
            "geometry": {"type": "box", "size_m": size},
            "transform": {"translation_m": at},
            "material": material,
            "semantic_class": label,
            "instance_id": number,
        }

    scene = {
        "kind": "scene",
        "schema_version": 0,
        "origin": {"latitude_deg": 52.0, "longitude_deg": 5.0},
        "sun": {"type": "time", "time_utc": "2024-06-01T10:00:00Z"},
        "ground": {"type": "flat", "material": "grass_green"},
        "materials": {
            name: {"reflectance": {"type": "constant", "value": value}}
            for name, value in (("grass_green", 0.2), ("roof", 0.3), ("paint", 0.4))
        },
        "objects": {
            "house": box([8.0, 6.0, 5.0], [0.0, 0.0, 2.5], "roof", "building", 1),
            "car": box([4.5, 1.8, 1.5], [12.0, -8.0, 0.75], "paint", "vehicle", 2),
        },
        "scatter": {
            "trees": {
                "count": 30,
                "region": {
                    "type": "rectangle",
                    "center_m": [0.0, 0.0],
                    "size_m": [width_m, depth_m],
                },
                "choices": [
                    {
                        "geometry": {"type": "sphere", "radius_m": 1.5},
                        "material": "paint",
                        "semantic_class": "tree",
                    }
                ],
                "seed": 4,
            }
        },
    }
    return scene | changes


def site_data(count: int = 20, site: dict[str, Any] | None = None, **fields: Any) -> dict[str, Any]:
    """A site dataset of tiny chips of ``scenes/town.yaml``."""
    return {
        "kind": "dataset",
        "schema_version": 0,
        "seed": 7,
        "count": count,
        "recipe": "site",
        "site": {"scene": "scenes/town.yaml", "samples_per_pixel": 4} | (site or {}),
        "sensor": {"chip_px": 32},
        "view": {"gsd_m": {"min": 0.4, "max": 0.5}},
    } | fields


def site_spec(count: int = 20, site: dict[str, Any] | None = None, **fields: Any) -> DatasetSpec:
    return DatasetSpec.model_validate(site_data(count, site, **fields))


def write_scene(folder: Path, scene: dict[str, Any] | None = None) -> Path:
    """``folder/scenes/town.yaml``; returns ``folder``."""
    (folder / "scenes").mkdir(parents=True, exist_ok=True)
    (folder / "scenes" / "town.yaml").write_text(dump_yaml(scene or scene_data()), encoding="utf-8")
    return folder
