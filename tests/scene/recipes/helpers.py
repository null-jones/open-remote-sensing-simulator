"""What the recipe tests share."""

import math
from typing import Any

import numpy as np

from orss.scene.layered import compile_scene
from orss.scene.spec.models import SceneSpec
from orss.services.specs.documents import check_text
from orss.services.specs.serialization import dump_yaml

FloatArray = np.ndarray[Any, np.dtype[np.float64]]


def spec_of(document: dict[str, Any]) -> SceneSpec:
    result = check_text(dump_yaml(document), kind="scene")
    assert not result.errors, [f"{i.path}: {i.message}" for i in result.errors]
    assert isinstance(result.spec, SceneSpec)
    return result.spec


def surface_name(document: dict[str, Any]) -> str:
    return str(document["ground"]["material"])


def layers(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {x["name"]: x for x in document["materials"][surface_name(document)]["layers"]}


def only(document: dict[str, Any], *names: str) -> dict[str, Any]:
    """The document with the ground's other layers removed, to make sampling cheap."""
    name = surface_name(document)
    surface = dict(document["materials"][name])
    surface["layers"] = [x for x in surface["layers"] if x["name"] in names]
    return {**document, "materials": {**document["materials"], name: surface}, "objects": {}}


def coverage(document: dict[str, Any], name: str, points: FloatArray) -> FloatArray:
    """One layer's own coverage at the points (its pattern does not depend on the others)."""
    alone = only(document, name)
    surface = compile_scene(spec_of(alone)).surface(0)
    return np.asarray(surface.coverages(points)[list(surface.layer_names).index(name)])


def segment_points(
    strokes: list[dict[str, Any]], rng: np.random.Generator, count: int
) -> FloatArray:
    """Points spread evenly over the inside of the segment strokes (2 mm from their edges)."""
    segments = [s for s in strokes if s["type"] == "segment"]
    start = np.array([s["start_m"] for s in segments])
    end = np.array([s["end_m"] for s in segments])
    width = np.array([s["width_m"] for s in segments]) - 0.004
    length = np.hypot(*(end - start).T)
    chosen = rng.choice(len(segments), size=count, p=length * width / np.sum(length * width))
    along = (end - start)[chosen] / length[chosen, None]
    across = np.stack([-along[:, 1], along[:, 0]], axis=1)
    t = rng.uniform(0, 1, count) * length[chosen]
    s = rng.uniform(-0.5, 0.5, count) * width[chosen]
    return np.asarray(start[chosen] + along * t[:, None] + across * s[:, None])


def seeds(root: int, count: int) -> list[int]:
    """Independent document seeds (0 to 2**31) derived from one recorded seed."""
    children = np.random.SeedSequence(root).spawn(count)
    return [int(c.generate_state(1)[0] >> 1) for c in children]


def z_score(samples: list[float], expected: float) -> float:
    """The mean of independent estimates against ``expected``, in standard errors."""
    values = np.asarray(samples)
    error = float(values.std(ddof=1)) / math.sqrt(len(values))
    return (float(values.mean()) - expected) / max(error, 1e-12)
