"""Made-up scenes and a stopwatch for the measurements."""

import json
import math
import resource
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

SEED = 20261222


def peak_mb() -> float:
    """Highest resident memory of this process so far, MB (it never falls)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 2**10)


class Watch:
    """Processor and wall seconds of named steps, and the memory peak after each."""

    def __init__(self, **facts: Any) -> None:
        self.record: dict[str, Any] = {**facts, "start_mb": round(peak_mb()), "steps": {}}

    @contextmanager
    def step(self, name: str) -> Iterator[None]:
        wall, cpu = time.perf_counter(), time.process_time()
        try:
            yield
        finally:
            self.record["steps"][name] = {
                "cpu_s": round(time.process_time() - cpu, 3),
                "wall_s": round(time.perf_counter() - wall, 3),
                "peak_mb": round(peak_mb()),
            }

    def show(self) -> None:
        sys.stdout.write(json.dumps(self.record) + "\n")


def head(name: str) -> dict[str, Any]:
    return {
        "kind": "scene",
        "schema_version": 0,
        "metadata": {"name": name},
        "sun": {"type": "angles", "solar_zenith_deg": 40.0, "solar_azimuth_deg": 160.0},
        "ground": {"material": "asphalt"},
        "materials": {
            "asphalt": {"reflectance": 0.1},
            "brick": {"reflectance": 0.25},
            "white": {"reflectance": 0.7},
            "leaves": {"reflectance": 0.3},
        },
    }


def places(count: int, spacing_m: float) -> np.ndarray:
    """A jittered square grid: neighbours stay apart, as in a real, tidy scene."""
    side = math.ceil(math.sqrt(count))
    rng = np.random.default_rng(np.random.SeedSequence([SEED, count]))
    k = np.arange(count)
    grid = np.stack([k % side, k // side], axis=1) - side / 2
    return np.round(grid * spacing_m + rng.uniform(-0.5, 0.5, (count, 2)), 3)


def boxes(count: int) -> dict[str, Any]:
    """Vehicle-sized boxes, 9 m apart."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, count, 1]))
    turns = np.round(rng.uniform(0, 360, count), 2)
    scene = head(f"{count} boxes")
    scene["objects"] = {
        f"car_{k + 1:06d}": {
            "geometry": {"type": "box", "size_m": [4.5, 1.8, 1.5]},
            "transform": {
                "translation_m": [float(x), float(y), 0.75],
                "rotation_deg": [0, 0, float(turns[k])],
            },
            "material": "white",
            "semantic_class": "vehicle",
            "instance_id": k + 1,
        }
        for k, (x, y) in enumerate(places(count, 9.0))
    }
    return scene


def houses(count: int) -> dict[str, Any]:
    """Plain houses: four-corner extruded polygons in scene coordinates, as the map builder
    writes them, 18 m apart."""
    scene = head(f"{count} houses")
    scene["objects"] = {
        f"building_{k + 1:06d}": {
            "geometry": {
                "type": "extruded_polygon",
                "outer_m": [
                    [round(float(x) + a, 3), round(float(y) + b, 3)]
                    for a, b in ((0, 0), (10, 0), (10, 8), (0, 8))
                ],
                "top_m": 6.0,
            },
            "material": "brick",
            "slots": {"roof": "white"},
            "semantic_class": "building",
            "instance_id": k + 1,
        }
        for k, (x, y) in enumerate(places(count, 18.0))
    }
    return scene


def scattered(count: int, layout: str, obstacles: int = 0) -> dict[str, Any]:
    """One scatter entry of ``count`` trees 6 m apart, or containers in rows."""
    scene = houses(obstacles) if obstacles else head(f"{count} scattered")
    if layout == "random":
        side = max(math.sqrt(count * 100.0), 18.0 * math.sqrt(obstacles))  # 100 trees a hectare
        entry: dict[str, Any] = {
            "count": count,
            "region": {"type": "rectangle", "center_m": [0, 0], "size_m": [side, side]},
            "min_spacing_m": 6.0,
            "choices": [
                {
                    "geometry": {"type": "sphere", "radius_m": 2.5},
                    "material": "leaves",
                    "semantic_class": "tree",
                }
            ],
        }
    else:
        side = math.ceil(math.sqrt(count))
        entry = {
            "region": {
                "type": "rectangle",
                "center_m": [0, 0],
                "size_m": [side * 13.0, side * 3.0],
            },
            "layout": {"type": "rows", "spacing_along_m": 13.0, "spacing_between_m": 3.0},
            "choices": [
                {
                    "geometry": {"type": "box", "size_m": [12.2, 2.4, 2.6]},
                    "material": "white",
                    "semantic_class": "container",
                }
            ],
        }
    scene["scatter"] = {"entry": entry}
    return scene
