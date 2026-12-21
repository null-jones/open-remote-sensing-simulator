"""50 000 instances stay quick (the scene format allows 5000; instancing will allow more)."""

import math
import time

import numpy as np
import pytest
from helpers import at, box, scene, sensor

from orss.scene.spec.models import SceneSpec, Transform
from orss.services.geometry import check_geometry


def many(count: int) -> SceneSpec:
    base = scene({"a": (box(4.5, 1.8, 1.5), at(0, 0, 0.75), "vehicle")})
    proto = base.objects["a"]
    rng = np.random.default_rng(np.random.SeedSequence(3))
    side = math.sqrt(count) * 6
    objects = {}
    for k in range(count):
        x, y = rng.uniform(-side / 2, side / 2, 2)
        transform = Transform(
            translation_m=(float(x), float(y), 0.75),
            rotation_deg=(0.0, 0.0, float(rng.uniform(0, 360))),
        )
        objects[f"o{k:05d}"] = proto.model_copy(
            update={"instance_id": k + 1, "transform": transform}
        )
    return base.model_copy(update={"objects": objects})


@pytest.mark.slow
def test_fifty_thousand_instances() -> None:
    built = many(50_000)
    start = time.perf_counter()
    report = check_geometry(built, sensor=sensor(altitude_m=3000, gsd_m=0.5, swath_m=2000))
    took = time.perf_counter() - start
    assert report.counts.total == 50_000
    assert report.notes == ()
    assert took < 10  # well under a second on a laptop; a shared runner is slower
