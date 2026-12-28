"""The cars in the bays of a :class:`~.site.Site`, for any caller with materials of its own."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from orss.scene.recipes._common import Document, Materials, Point, curve, stream, xy
from orss.scene.recipes._parking import (
    CAR_TYPES,
    FLEET_MIX,
    FLEET_PAINTS,
    Standard,
    engine_at_back,
    model_shares,
    parked_car,
    vehicle_models,
)
from orss.scene.recipes.assets import Asset, AssetLibrary
from orss.scene.recipes.parking.geometry import (
    Occupied,
    Polygon,
    add,
    left_of,
    overlaps,
    segment_box,
    unit,
)
from orss.scene.recipes.parking.site import DIMS, Site

_PARALLEL_FIT_M = 2.2
"""Widest car in a parallel bay: its far mirror may reach over the footway (chosen)."""


@dataclass(frozen=True)
class ParkedCars:
    """What :func:`place_cars` puts on one site."""

    objects: tuple[tuple[str, Document], ...]
    """``(object id, scene object)``, in bay order; the caller gives each its ``instance_id``."""
    surfaces: dict[str, Document]
    """Layered surfaces the objects name, to go into the scene's materials."""
    stains: tuple[list[float], ...]
    """``[east, north]`` of the oil stains under where engines stand, used bay or not."""
    shapes: tuple[Polygon, ...] = ()
    """The footprints of the cars, in the order of ``objects``."""


def _car_shape(
    base: Point, across: Point, offset: float, car: tuple[float, float, float]
) -> tuple[Point, Polygon]:
    """``(middle, footprint)`` of a car ``(length, width, heading in degrees)``, moved
    ``offset`` along ``across`` from ``base``."""
    length, width, heading = car
    middle = add(base, across, offset)
    ahead = (math.cos(math.radians(heading)), math.sin(math.radians(heading)))
    a, b = add(middle, ahead, -length / 2), add(middle, ahead, length / 2)
    return middle, segment_box(a, b, width)


def place_cars(
    site: Site,
    use: Materials,
    library: AssetLibrary | None,
    *,
    seed: int,
    occupancy: float,
    condition: float = 0.5,
    pixel_m: float = 0.1,
    careless_share: float = 0.04,
    glazing: bool = False,
    car_dirt: float | None = None,
    oil_bay_share: float | None = None,
    prefix: str = "",
    weights: Sequence[float] | None = None,
) -> ParkedCars:
    """Cars in the bays of ``site``, and the places of its oil stains.

    ``round(occupancy * len(site.bays))`` bays are used, those nearer ``site.door`` sooner and
    accessible ones later. A car at 90 degrees stands nose in or out, on a one-way aisle it
    heads with the traffic, and a parallel one heads with its side of the road. No two cars of
    one site overlap. The same arguments give the same result.

    Args:
        site: bays, their aisles (``Bay.aisle`` indexes them), door and standard. Any outline.
        use: the materials table of the document; roles are added to it.
        library: vehicle models that fit the narrowest bay, else boxes.
        seed: give each site of a scene its own, or they park alike.
        occupancy: share of bays used, 0 to 1.
        condition: 0 new to 1 neglected; sets ``car_dirt`` and ``oil_bay_share`` if ``None``.
        pixel_m: the ground pixel in metres, for the level of detail of the models.
        careless_share: share of cars with a wheel over the line, 0 to 1.
        glazing: windows on box cars.
        car_dirt: most dirt on a car, 0 to 1.
        oil_bay_share: share of bays with a stain, 0 to 1.
        prefix: put before every object id, so that several sites fit in one scene.
        weights: per bay, above 1 to be used sooner and below 1 later.
    """
    n = len(site.bays)
    dims = DIMS[site.standard]
    standard = "uk" if site.standard == "nl" else site.standard
    rng = stream(seed, "cars")
    kinds = rng.choice(len(CAR_TYPES), size=n, p=[t.share for t in CAR_TYPES])
    paints = FLEET_PAINTS[standard]
    paint = rng.choice(len(paints), size=n, p=[s for _, s in paints])
    offsets = np.clip(rng.normal(0.0, (0.08, 0.12), size=(n, 2)), -0.25, 0.25)
    yaw = np.clip(rng.normal(0.0, 1.5, size=n), -4.0, 4.0)
    swapped = rng.random(n) < 0.1
    at_back = engine_at_back(seed, n) ^ swapped
    drawn = stream(seed, "models").random(n)
    soil = stream(seed, "car_dirt").random(n)
    careless = stream(seed, "careless").random(n) < careless_share  # over the line
    most = car_dirt if car_dirt is not None else curve(condition, 0.12, 0.3)

    narrow = min((b.width_m for b in site.bays if b.kind != "parallel"), default=_PARALLEL_FIT_M)
    fleets: dict[bool, tuple[list[Asset], npt.NDArray[np.float64]]] = {}
    mix = FLEET_MIX[standard]
    for parallel, width, depth in (
        (False, narrow, dims.bay_depth_m),
        (True, _PARALLEL_FIT_M, dims.parallel_m[0] - 0.7),
    ):
        fit = Standard(width, depth, 0.0, 0.0, dims.keeps_left)
        models = vehicle_models(library, fit, pixel_m)
        fleet = [a for found in models.values() for a in found]
        edges = np.asarray(np.cumsum(model_shares(models, mix) if fleet else []), np.float64)
        fleets[parallel] = (fleet, edges)

    keys = stream(seed, "occupancy").random(n)
    order = []
    for i, bay in enumerate(site.bays):
        weight = 0.25 + math.exp(-math.dist(bay.centre, site.door) / 20.0)
        if bay.kind == "accessible":
            weight *= 0.3
        if weights is not None:
            weight *= weights[i]
        order.append((-(keys[i] ** (1.0 / weight)), i))
    used = sorted(i for _, i in sorted(order)[: round(occupancy * n)])

    stain_share = oil_bay_share
    if stain_share is None:
        stain_share = curve(condition, 0.40, 0.70)
    stained = stream(seed, "oil").permutation(n)[: round(stain_share * n)]
    stains = []
    for i in sorted(int(s) for s in stained):
        bay = site.bays[i]
        theta = math.radians(bay.axis_deg)
        end = bay.length_m / 2 - 1.0
        sign = 1.0 if at_back[i] else -1.0
        stains.append(xy(*add(bay.centre, (math.cos(theta), math.sin(theta)), sign * end)))

    placed = Occupied()
    raised = Occupied()
    for island in site.islands:
        raised.add(island.polygon)
    for shelter in site.shelters:
        raised.add(shelter)
    shapes: list[Polygon] = []
    objects: list[tuple[str, Document]] = []
    surfaces: dict[str, Document] = {}
    for number, index in enumerate(used, start=1):
        bay = site.bays[index]
        kind = CAR_TYPES[kinds[index]]
        length, width, height = kind.size
        asset = None
        fleet, edges = fleets[bay.kind == "parallel"]
        if fleet:
            found = int(np.searchsorted(edges, drawn[index]))
            asset = fleet[min(found, len(fleet) - 1)]
            length, width, height = asset.length_m, asset.width_m, asset.height_m
        towards = bay.axis_deg
        u = (math.cos(math.radians(towards)), math.sin(math.radians(towards)))
        v = left_of(u)
        if bay.kind == "parallel":
            # with the traffic of its side of the road
            aisle = site.aisles[bay.aisle]
            t = unit(aisle.a, aisle.b)
            to_left = (bay.centre[0] - aisle.a[0]) * -t[1] + (bay.centre[1] - aisle.a[1]) * t[0]
            if not aisle.one_way and (to_left > 0) != dims.keeps_left:
                towards += 180.0
        elif not at_back[index] and not site.aisles[bay.aisle].one_way:
            towards += 180.0
        spare = max(0.0, bay.width_m - 0.02 - width)
        limit = max(0.0, math.degrees(math.asin(min(1.0, spare / length))) - 0.005)
        turn = float(np.clip(yaw[index], -limit, limit))
        cos, sin = abs(math.cos(math.radians(turn))), abs(math.sin(math.radians(turn)))
        reach_u = (length * cos + width * sin) / 2
        reach_v = (length * sin + width * cos) / 2
        slack_v = max(0.0, bay.width_m / 2 - reach_v - 0.001)
        slack_u = max(0.0, bay.length_m / 2 - reach_u - 0.001)
        across = float(np.clip(offsets[index, 0], -slack_v, slack_v))
        along = float(np.clip(offsets[index, 1], -slack_u, slack_u))
        if 2 * reach_u > bay.length_m and bay.kind != "parallel":  # out into the aisle
            along = bay.length_m / 2 - reach_u

        base = add(bay.centre, u, along)
        heading = towards + turn
        car = (length, width, heading)
        middle, shape = _car_shape(base, v, across, car)
        if careless[index]:  # a wheel over the line, if the neighbour leaves room
            wide = math.copysign(slack_v + 0.18, offsets[index, 0])
            other, over = _car_shape(base, v, wide, car)
            clear = bay.width_m + 0.3
            if (
                not placed.hits(over)
                and not raised.hits(over)
                and not any(
                    math.dist(other, site.bays[j].centre) < clear and j != index and j in used
                    for j in range(index + 1, n)
                )
            ):
                middle, shape = other, over
        placed.add(shape)
        shapes.append(shape)
        name = f"{prefix}car_{number:03d}"
        entry, glazed = parked_car(
            pixel_m,
            glazing,
            use,
            name,
            (middle[0], middle[1], round(heading % 360.0, 2)),
            kind.name,
            (length, width, height),
            asset,
            paints[paint[index]][0],
            round(float(most * soil[index]), 3),
        )
        surfaces |= glazed
        objects.append((name, entry))
    return ParkedCars(tuple(objects), surfaces, tuple(stains), tuple(shapes))


_DRIVING_SHARE = (0.01, 0.03)
"""Cars under way, as a share of the parked ones (chosen)."""


def driving_cars(
    site: Site,
    use: Materials,
    library: AssetLibrary | None,
    *,
    seed: int,
    parked: Sequence[Polygon],
    condition: float = 0.5,
    pixel_m: float = 0.1,
    car_dirt: float | None = None,
) -> tuple[tuple[tuple[str, Document], ...], dict[str, Document]]:
    """``(objects, surfaces)`` of a few cars under way in the lanes of a large lot, facing the
    way they travel. On a two-way lane a car keeps to its side (left for ``uk``), so half the
    lane stays open; none stands where lanes meet, on a crossing or on a parked car.
    ``parked`` are the footprints of the parked cars, a long one of which reaches into a
    lane."""
    rng = stream(seed, "driving")
    wanted = int(len(parked) * float(rng.uniform(*_DRIVING_SHARE)))  # never more than the share
    standard = "uk" if site.standard == "nl" else site.standard
    keeps_left = DIMS[site.standard].keeps_left
    fit = Standard(_PARALLEL_FIT_M, DIMS[site.standard].bay_depth_m, 0.0, 0.0, keeps_left)
    models = vehicle_models(library, fit, pixel_m)
    fleet = [a for found in models.values() for a in found]
    edges = np.asarray(np.cumsum(model_shares(models, FLEET_MIX[standard]) if fleet else []))
    paints = FLEET_PAINTS[standard]
    most = car_dirt if car_dirt is not None else curve(condition, 0.12, 0.3)
    lanes = [segment_box(a.a, a.b, a.width_m) for a in site.aisles]
    taken = Occupied()
    for polygon in (*site.crossings, *parked):
        taken.add(polygon)
    long = [i for i, a in enumerate(site.aisles) if math.dist(a.a, a.b) >= 20.0]
    objects: list[tuple[str, Document]] = []
    surfaces: dict[str, Document] = {}
    for _ in range(wanted * 20 if long else 0):
        if len(objects) >= wanted:
            break
        number = long[int(rng.integers(len(long)))]
        aisle = site.aisles[number]
        kind = CAR_TYPES[int(rng.choice(len(CAR_TYPES), p=[t.share for t in CAR_TYPES]))]
        length, width, height = kind.size
        asset = None
        if fleet:
            found = int(np.searchsorted(edges, rng.random()))
            asset = fleet[min(found, len(fleet) - 1)]
            length, width, height = asset.length_m, asset.width_m, asset.height_m
        t = unit(aisle.a, aisle.b)
        s = float(rng.uniform(8.0, math.dist(aisle.a, aisle.b) - 8.0))
        forward = aisle.one_way or bool(rng.random() < 0.5)
        ahead = t if forward else (-t[0], -t[1])
        side = 0.0
        if not aisle.one_way:
            side = aisle.width_m / 4 * (1.0 if keeps_left else -1.0)
        middle = add(add(aisle.a, t, s), left_of(ahead), side)
        shape = segment_box(add(middle, ahead, -length / 2), add(middle, ahead, length / 2), width)
        clear = segment_box(
            add(middle, ahead, -length), add(middle, ahead, length), width
        )  # with room before and behind
        if width > aisle.width_m / 2 or taken.hits(clear):
            continue
        if any(overlaps(shape, q) for i, q in enumerate(lanes) if i != number):
            continue
        taken.add(clear)
        name = f"driving_car_{len(objects) + 1:03d}"
        entry, glazed = parked_car(
            pixel_m,
            False,
            use,
            name,
            (middle[0], middle[1], round(math.degrees(math.atan2(ahead[1], ahead[0])) % 360.0, 2)),
            kind.name,
            (length, width, height),
            asset,
            paints[int(rng.choice(len(paints), p=[p for _, p in paints]))][0],
            round(float(most * rng.random()), 3),
        )
        surfaces |= glazed
        objects.append((name, entry))
    return tuple(objects), surfaces
