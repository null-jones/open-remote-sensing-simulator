"""Measure what layered grounds cost to evaluate, beside what the scene check charges.

    mise exec -- uv run --extra render python scripts/ground_cost.py

For every ground it prints the flat sum and the check's charge (seconds per million points) and
the CPU time
of ``CompiledSurface.weights``: the mean over 32 windows of 16 m spread over the ground, and
the dearest of those windows. Grounds take turns over five repeats and the median is reported.
Tiles of random shapes are dropped before each repeat, so building them is counted. Run it on a
quiet machine if you can: CPU time rises under load (the load is printed). About two minutes
on an Apple M2; ``--only name ...`` measures some grounds. An asset library is not used.

The figures behind the constants of ``orss.scene.spec.surface_cost`` come from here.
"""

# ruff: noqa: T201 - a script prints

import argparse
import math
import os
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from orss.osm import parse_osm
from orss.scene.layered import compile_scene
from orss.scene.recipes._common import Materials, RecipeParams
from orss.scene.recipes.car_park import car_park
from orss.scene.recipes.ground import Kind, open_ground
from orss.scene.recipes.lawn import lawn
from orss.scene.recipes.terminal import container_terminal
from orss.scene.spec.models import SceneSpec
from orss.scene.spec.surface_checks import estimate_seconds_per_million
from orss.scene.spec.surface_cost import charge
from orss.scene.spec.surfaces import LayeredMaterial
from orss.scene.surface._scatter import STORE
from orss.services.osm_scene import scene_from_extract

Document = dict[str, Any]
Box = tuple[float, float, float, float]

ROOT = Path(__file__).resolve().parents[1]
WINDOWS, WINDOW_M, POINTS_PER_WINDOW, REPEATS = 32, 16.0, 4096, 5
SPAN: Box = (-50.0, -50.0, 50.0, 50.0)


def scene_of(ground: Document) -> Document:
    """A scene whose ground is ``ground``, made of one grey material ``m``."""
    return {
        "kind": "scene",
        "schema_version": 0,
        "seed": 1,
        "sun": {"type": "angles", "solar_zenith_deg": 30.0, "solar_azimuth_deg": 180.0},
        "materials": {"m": {"reflectance": 0.2}, "ground": {"type": "layered", **ground}},
        "ground": {"material": "ground", "semantic_class": "ground"},
    }


def surface(*layers: Document, base: Document | None = None) -> Document:
    return {
        "base": base or {"material": "m"},
        "layers": list(layers),
        "area": {"type": "rectangle", "center_m": [0.0, 0.0], "size_m": [100.0, 100.0]},
    }


def layer(kind: str, **values: Any) -> Document:
    return {"type": kind, "material": "m", **values}


def blend_parts(count: int, **extra: Any) -> list[Document]:
    return [{"material": "m", "share": 1.0 / count, **extra} for _ in range(count)]


def _points(rng: np.random.Generator, count: int, half: float = 45.0) -> list[list[float]]:
    return np.round(rng.uniform(-half, half, (count, 2)), 2).tolist()


def _lines(rng: np.random.Generator, count: int, length_m: float = 8.0) -> list[list[Any]]:
    start = rng.uniform(-45.0, 45.0, (count, 2))
    end = start + rng.uniform(-length_m, length_m, (count, 2))
    return [[a, b] for a, b in zip(start.round(2).tolist(), end.round(2).tolist(), strict=True)]


def _ragged(corners: int, radius: float) -> list[list[float]]:
    angle = np.linspace(0.0, 2.0 * np.pi, corners, endpoint=False)
    r = radius * (1.0 + 0.02 * (-1.0) ** np.arange(corners))
    return np.round(np.column_stack([r * np.cos(angle), r * np.sin(angle)]), 3).tolist()


def _square(x: float, y: float, side: float) -> list[list[float]]:
    return [[x, y], [x + side, y], [x + side, y + side], [x, y + side]]


def synthetic() -> dict[str, Document]:
    """One ground for each kind of layer, mask and count."""
    rng = np.random.default_rng(np.random.SeedSequence(113))
    full = (8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.12, 0.06)
    rich = {
        "scales_m": list(full),
        "warp": {"amplitude_m": 0.5, "scale_m": 2.0},
        "cluster": {"scale_m": 10.0},
        "modulation": {"scale_m": 12.0},
        "grain_m": 0.05,
    }
    strokes = [
        {"type": "segment", "start_m": a, "end_m": b, "width_m": 0.12} for a, b in _lines(rng, 1000)
    ]
    boxes = [
        {"center_m": p, "size_m": [4.5, 1.9], "rotation_deg": 30.0} for p in _points(rng, 2000)
    ]
    squares = [{"outer_m": _square(x, y, 1.0)} for x, y in _points(rng, 5000)]
    stops = [{"material": "m", "share": 0.125} for _ in range(8)]
    bright = [{**stop, "brightness": {"cv": 0.1}} for stop in stops]
    found: dict[str, Document] = {
        "plain_base": surface(),
        "ramp_2": surface(base={"type": "ramp", "stops": [{"material": "m", "share": 0.5}] * 2}),
        "ramp_8_bright": surface(base={"type": "ramp", "stops": bright}),
        "ramp_areas": surface(
            {
                "type": "ramp",
                "stops": stops,
                "areas": [
                    {"outer_m": _square(x, y, 8.0), "from": 0.0, "to": 0.5}
                    for x, y in _points(rng, 200)
                ],
            }
        ),
        "base_blend8": surface(
            base={"blend": blend_parts(8, brightness={"cv": 0.1})},
        ),
        "noise_1": surface(layer("noise", coverage=0.5, scales_m=[1.0])),
        "noise_rich_4": surface(*(layer("noise", coverage=0.5, **rich) for _ in range(4))),
        "noise_48": surface(*(layer("noise", coverage=0.1) for _ in range(48))),
        "blend_1x2": surface({"type": "blend", "blend": blend_parts(2), "coverage": 0.5}),
        "blend_8x8": surface(
            *({"type": "blend", "blend": blend_parts(8), "coverage": 0.3} for _ in range(8))
        ),
        "brightness_16": surface(
            *(layer("noise", coverage=0.2, brightness={"cv": 0.1}) for _ in range(16))
        ),
        "patches_sparse": surface(layer("patches", coverage=0.1)),
        "patches_dense": surface(
            *(
                layer(
                    "patches",
                    coverage=0.9,
                    size_m=[0.3, 1.0],
                    shape="irregular",
                    edge_m=0.1,
                    seam={"material": "m"},
                )
                for _ in range(3)
            )
        ),
        "cracks_wide": surface(layer("cracks", spacing_m=8.0)),
        "cracks_dense": surface(layer("cracks", spacing_m=0.5, width_m=0.01)),
        "cracks_block": surface(layer("cracks", pattern="block", spacing_m=0.3, area_fraction=0.9)),
        "markings_10": surface(layer("markings", strokes=strokes[:10])),
        "markings_3000_worn": surface(
            *(layer("markings", strokes=strokes, wear=0.5) for _ in range(3))
        ),
        "paths_2": surface(layer("paths", polylines_m=_lines(rng, 2, 40.0))),
        "paths_1000x6": surface(
            *(
                layer(
                    "paths", polylines_m=_lines(rng, 1000, 4.0), gauge_m=1.8, vary=0.5, fade_m=2.0
                )
                for _ in range(6)
            )
        ),
        "spots_sparse": surface(layer("spots", density_per_m2=0.05)),
        "spots_dense": surface(
            layer("spots", density_per_m2=3.0, diameter_m=[0.1, 0.8], droplets=8)
        ),
        "spots_listed": surface(layer("spots", centers_m=_points(rng, 5000), droplets=10)),
        "mask_polygon_16": surface(
            *(
                layer(
                    "noise",
                    coverage=0.1,
                    masks=[{"type": "inside_polygon", "polygon_m": _ragged(100, 40.0)}],
                )
                for _ in range(16)
            )
        ),
        "mask_lines_16": surface(
            *(
                layer(
                    "noise",
                    coverage=0.1,
                    masks=[
                        {
                            "type": "near_polyline",
                            "polylines_m": _lines(rng, 300),
                            "distance_m": 1.0,
                        }
                    ],
                )
                for _ in range(16)
            )
        ),
        "mask_boxes_8": surface(
            *(
                layer(
                    "noise",
                    coverage=0.1,
                    masks=[{"type": "near_footprints", "footprints": boxes, "distance_m": 0.5}],
                )
                for _ in range(8)
            )
        ),
        "areas_ragged_8000": surface(
            layer(
                "noise",
                coverage=0.5,
                masks=[{"type": "inside_areas", "areas": [{"outer_m": _ragged(8_000, 45.0)}]}],
            )
        ),
        "areas_5000": surface(
            layer("noise", coverage=0.5, masks=[{"type": "inside_areas", "areas": squares}])
        ),
        "areas_apart_36": surface(
            *(
                layer(
                    "noise",
                    coverage=1.0,
                    masks=[
                        {
                            "type": "inside_areas",
                            "areas": [
                                {
                                    "outer_m": _square(
                                        -48.0 + 16.0 * (n % 6), -48.0 + 16.0 * (n // 6), 12.0
                                    )
                                }
                            ],
                        }
                    ],
                )
                for n in range(36)
            )
        ),
        "half_covers_16": surface(*(layer("noise", coverage=0.5) for _ in range(16))),
        "inverted_16": surface(
            *(
                layer(
                    "noise",
                    coverage=0.1,
                    masks=[
                        {
                            "type": "inside_polygon",
                            "polygon_m": _square(0.0, 0.0, 1.0),
                            "invert": True,
                        }
                    ],
                )
                for _ in range(16)
            )
        ),
    }
    return {name: scene_of(ground) for name, ground in found.items()}


def open_grounds() -> dict[str, tuple[Document, str]]:
    """The ramp, structure and leaves of each kind of ``open_ground``, over 100 m."""
    found = {}
    kinds: tuple[Kind, ...] = ("lawn", "meadow", "verge")
    for kind in kinds:
        use = Materials(RecipeParams(seed=1))
        ground = open_ground(use, kind, 0.5, seed=1)
        layers = [*ground.details(), ground.grain("leaves")]
        document = scene_of(surface(*layers, base=ground.ramp))
        document["materials"].update(use.table)
        found[f"open_{kind}"] = (document, "ground")
    return found


def recipes() -> dict[str, tuple[Document, str]]:
    """The real grounds: ``(scene document, id of the layered material)``."""
    hamlet = scene_from_extract(
        parse_osm((ROOT / "tests" / "fixtures" / "hamlet.osm").read_bytes()),
        (44.999, -30.002, 45.002, -29.998),
        1,
    )
    return {
        "lawn": (lawn(condition=0.8), "lawn"),
        "car_park_60_worn": (car_park(bays=60, condition=1.0), "pavement"),
        "car_park_400_worn": (car_park(bays=400, condition=1.0), "pavement"),
        "terminal": (container_terminal(), "terminal_ground"),
        "terminal_700m": (container_terminal(surroundings_m=700.0), "terminal_ground"),
        "osm_hamlet": (hamlet.document, hamlet.document["ground"]["material"]),
    }


def grounds() -> dict[str, tuple[Document, str]]:
    plain = {n: (d, "ground") for n, d in synthetic().items()}
    return {**plain, **open_grounds(), **recipes()}


def _extent(material: LayeredMaterial) -> Box:
    area = material.area
    if area is None:
        return SPAN
    if area.type == "polygon":
        xs, ys = zip(*area.vertices_m, strict=True)
        return (min(xs), min(ys), max(xs), max(ys))
    x, y = area.center_m
    half_x, half_y = area.size_m[0] / 2.0, area.size_m[1] / 2.0
    return (x - half_x, y - half_y, x + half_x, y + half_y)


def windows(box: Box) -> list[npt.NDArray[np.float64]]:
    """The same points in every run: windows spread over the box."""
    rng = np.random.default_rng(np.random.SeedSequence(1131))
    low = np.array(box[:2])
    room = np.maximum(np.array(box[2:]) - low - WINDOW_M, 0.0)
    return [
        low + rng.uniform(0.0, 1.0, 2) * room + rng.uniform(0.0, WINDOW_M, (POINTS_PER_WINDOW, 2))
        for _ in range(WINDOWS)
    ]


def measurer(
    document: Document, name: str
) -> tuple[tuple[float, float], Callable[[], list[float]]]:
    """The check's estimate, and a function that times each window once."""
    spec = SceneSpec.model_validate(document)
    material = spec.materials[name]
    assert isinstance(material, LayeredMaterial)  # noqa: S101 - a script's own grounds
    compiled = compile_scene(spec)
    found = compiled.surface(0) if spec.ground.material == name else None
    assert found is not None  # noqa: S101 - every ground here is the scene's ground
    batches = windows(_extent(material))
    found.weights(batches[0][:16])  # build the indexes once

    def once() -> list[float]:
        STORE._kept.clear()  # not __init__: tile serials must stay unique
        STORE.bytes = 0
        times = []
        for batch in batches:
            start = time.process_time()
            found.weights(batch)
            times.append(time.process_time() - start)
        return times

    return (estimate_seconds_per_million(material), charge(material).seconds), once


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", help="names of grounds")
    args = parser.parse_args()
    print(f"load averages before: {os.getloadavg()}, {os.cpu_count()} cores")
    every = grounds()
    chosen = {n: measurer(*every[n]) for n in (args.only or every)}
    runs: dict[str, list[list[float]]] = {name: [] for name in chosen}
    for repeat in range(REPEATS):
        for name, (_, once) in chosen.items():
            runs[name].append(once())
        print(f"repeat {repeat + 1} of {REPEATS} done", flush=True)
    print(f"load averages after: {os.getloadavg()}")
    print(
        f"{'ground':22}{'flat sum':>9}{'charged':>9}{'measured':>10}"
        f"{'ratio':>7}{'dearest window':>16}"
    )
    low, high = math.inf, 0.0
    for name, ((flat, charged), _) in chosen.items():
        mean = statistics.median(sum(r) for r in runs[name])
        measured = mean / (WINDOWS * POINTS_PER_WINDOW) * 1e6
        worst = max(statistics.median(r[i] for r in runs[name]) for i in range(WINDOWS))
        dearest = worst / POINTS_PER_WINDOW * 1e6
        ratio = charged / measured
        low, high = min(low, ratio), max(high, ratio)
        print(f"{name:22}{flat:9.2f}{charged:9.2f}{measured:10.2f}{ratio:7.1f}{dearest:16.2f}")
    print(f"charged / measured from {low:.2f} to {high:.2f}")


if __name__ == "__main__":
    main()
