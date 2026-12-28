"""What a large lot has that a small one does not: trolley shelters and charging posts."""

import math

from orss.scene.recipes._common import Document, Materials, stream
from orss.scene.recipes._parking import CarParkParams
from orss.scene.recipes.parking.boxes import Box, inscribed
from orss.scene.recipes.parking.geometry import add, left_of
from orss.scene.recipes.parking.site import Site

_ROOF_M = 2.1
"""Height of a trolley shelter's roof (chosen)."""


def large_things(params: CarParkParams, site: Site, use: Materials) -> list[tuple[str, Document]]:
    """``(name, object)`` of every shelter and charging post. A shelter is a roof on four posts
    with rows of trolleys under it, its parts one instance; some have no roof, only rails."""
    rng = stream(params.seed, "shelters")
    out: list[tuple[str, Document]] = []
    for number, plot in enumerate(site.shelters, start=1):
        box = inscribed(plot)
        theta = math.radians(box.angle_deg)
        u = (math.cos(theta), math.sin(theta))
        n = left_of(u)
        long, wide = box.length_m - 0.1, box.width_m - 0.1
        roofed = rng.random() < 0.6
        metal = use("galvanised")
        roof = use("roof_metal" if rng.random() < 0.6 else "roof_membrane")
        parts = []

        def at(s: float, v: float) -> tuple[float, float]:
            return add(add((box.x, box.y), u, s), n, v)  # noqa: B023 - used in this pass

        for side in (-1.0, 1.0):
            x, y = at(0.0, side * wide / 2)
            parts.append(
                Box(x, y, long, 0.08, box.angle_deg).solid(0.08, metal, "other_object", 0.9)
            )
            for end in (-1.0, 1.0):
                x, y = at(end * long / 2, side * wide / 2)
                height = _ROOF_M if roofed else 0.95
                parts.append(
                    Box(x, y, 0.08, 0.08, box.angle_deg).solid(height, metal, "other_object")
                )
        for lane in (-0.22, 0.22):  # nested trolleys, a row on each side of the middle
            run = float(rng.uniform(0.3, 0.9)) * (long - 0.4)
            start = -long / 2 + 0.3
            for k in range(int(run // 0.32)):
                x, y = at(start + 0.32 * k + 0.3, lane * wide)
                parts.append(
                    Box(x, y, 0.28, 0.55, box.angle_deg).solid(0.12, metal, "other_object", 0.8)
                )
        if roofed:
            x, y = at(0.0, 0.0)
            parts.append(
                Box(x, y, long + 0.2, wide + 0.2, box.angle_deg).solid(
                    0.06, roof, "other_object", _ROOF_M
                )
            )
        for part in parts:
            part["group"] = f"shelter_{number}"
            out.append((f"shelter_{number}", part))
    for x, y in site.chargers:
        post = Box(x, y, 0.35, 0.22, 0.0).solid(1.4, use("white_paint"), "pole")
        out.append(("charger", post))
    return out
