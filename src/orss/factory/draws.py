"""What each scene of a dataset is: every value that varies, drawn from the document.

Scene ``i`` draws from generators seeded with ``SeedSequence(seed, spawn_key=(0, i, purpose))``,
one per purpose, and its split from ``spawn_key=(1, block)``. Nothing else goes in, so a scene is
the same drawn alone, in any order and whatever the dataset's ``count``. Drawn numbers are
rounded to four decimals, so that the documents written from them do not depend on the last bit
of the platform's arithmetic.
"""

import calendar
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime, timedelta

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.sun import solar_position
from orss.errors import OrssError
from orss.factory.site import GAP_M, SiteFacts, overlaps, seen_offsets
from orss.factory.spec import SPLITS, DatasetSpec, Range, bay_sites, interleaved
from orss.scene.recipes.parking.large import LEAST_SIDE_M, MOST_SIDE_M
from orss.scene.recipes.terminal_plan import TERMINAL_SITES

__all__ = [
    "AirDraw",
    "SceneDraw",
    "SunDraw",
    "ViewDraw",
    "describe",
    "draw_facts",
    "draw_scene",
    "split_and_recipe",
    "split_of",
]

_SCENE, _SPLIT = 0, 1
_LAYOUT, _NUMBERS, _SUN, _AIR, _VIEW, _RECIPE_SEED, _RENDER_SEED, _RECIPE, _EMPTY, _SITE = range(10)
_PLACE, _SCATTER = 10, 11
_SUMMER = range(4, 10)  # north of the equator; the other months south of it
_TROPIC_DEG = 23.44
_SEASONS = ("winter", "spring", "summer", "autumn")
_SUN_TRIES = 10_000


@dataclass(frozen=True)
class SunDraw:
    """The time and place, and the sun they give."""

    time_utc: str
    latitude_deg: float
    solar_zenith_deg: float
    solar_azimuth_deg: float


@dataclass(frozen=True)
class AirDraw:
    """The atmosphere."""

    profile: str
    aerosol_type: str
    aod_550nm: float
    water_vapour_cm: float


@dataclass(frozen=True)
class ViewDraw:
    """The camera. ``offset_share`` is the move of the image's centre as shares of the paved
    area's (or lawn's) width (east) and depth (north)."""

    gsd_m: float
    off_nadir_deg: float
    view_azimuth_deg: float
    image_top_azimuth_deg: float
    offset_share: tuple[float, float]
    at_quay: bool = False
    """A terminal aimed at its berth: the centre moves by ``offset_share`` of the image's width
    from the ship (or the empty berth) at the quay edge."""


@dataclass(frozen=True)
class SceneDraw:
    """Scene ``index`` of a dataset. ``parameters`` are the recipe's (without ``pixel_m``,
    which is the ground pixel of ``view``), its own seed among them."""

    index: int
    split: str
    recipe: str
    season: str
    """Of the date and hemisphere (the calendar quarters shifted by a month). The sun and the
    air follow it; the plants and the ground do not."""
    parameters: Mapping[str, object]
    sun: SunDraw
    air: AirDraw
    view: ViewDraw
    samples_per_pixel: int
    render_seed: int


def _sequence(spec: DatasetSpec, *key: int) -> np.random.SeedSequence:
    return np.random.SeedSequence(spec.seed, spawn_key=key)


def _stream(spec: DatasetSpec, index: int, purpose: int) -> np.random.Generator:
    return np.random.default_rng(_sequence(spec, _SCENE, index, purpose))


def _seed(spec: DatasetSpec, index: int, purpose: int) -> int:
    """53 bits, as a recipe's seed may have."""
    word = _sequence(spec, _SCENE, index, purpose).generate_state(1, np.uint64)[0]
    return int(word) >> 11


def _uniform(rng: np.random.Generator, span: Range) -> float:
    return round(float(rng.uniform(span.min, span.max)), 4)


def _condition(rng: np.random.Generator, span: Range) -> float:
    """Two decimals. The car park recipe rounds the shares of its turf blend each on its own,
    and for many conditions with more decimals they add to 1.0001, which the scene document
    refuses; every hundredth from 0 to 1 is accepted."""
    return round(float(rng.uniform(span.min, span.max)), 2)


def _block(spec: DatasetSpec, index: int) -> tuple[int, int, list[str]]:
    """The number of the block of ``index``, its place in it and the block's splits in order."""
    labels = [name for name, n in zip(SPLITS, spec.splits.counts(), strict=True) for _ in range(n)]
    block, place = divmod(index, len(labels))
    order = np.random.default_rng(_sequence(spec, _SPLIT, block)).permutation(len(labels))
    return block, place, [labels[int(i)] for i in order]


def split_of(spec: DatasetSpec, index: int) -> str:
    """The split of scene ``index``: its place in a shuffle of its block of scene numbers."""
    _, place, labels = _block(spec, index)
    return labels[place]


def _at_quay(spec: DatasetSpec, index: int) -> bool:
    """Whether this is one of the ``terminal.quay_share`` of its split's scenes that look at
    the berth: counted along the split's scenes, so that the first is one."""
    block, place, labels = _block(spec, index)
    split = labels[place]
    rank = block * labels.count(split) + labels[:place].count(split)
    share = spec.terminal.quay_share
    return math.ceil((rank + 1) * share - 1e-9) > math.ceil(rank * share - 1e-9)


def _bay_counts(spec: DatasetSpec, split: str) -> list[int]:
    """The bay counts of the sites that only ``split`` uses."""
    pattern = interleaved(spec.splits.counts())
    sites = bay_sites(spec.car_park.bays.min, spec.car_park.bays.max)
    return [n for i, site in enumerate(sites) if pattern[i % len(pattern)] == split for n in site]


def _occupancy(spec: DatasetSpec, index: int, numbers: np.random.Generator) -> float:
    """Drawn, or 0 for ``empty_share`` of the car parks, so that asphalt does not mean cars."""
    drawn = _uniform(numbers, spec.car_park.occupancy)
    empty = float(_stream(spec, index, _EMPTY).random()) < spec.car_park.empty_share
    return 0.0 if empty else drawn


_FILL_SIDES = Range(min=1.05, max=1.35)
"""A car park that fills its image is this much wider and deeper than the image (chosen)."""


def _filling(spec: DatasetSpec, index: int, split: str) -> dict[str, object]:
    """A car park made to the size of its image."""
    layout, numbers = _stream(spec, index, _LAYOUT), _stream(spec, index, _NUMBERS)
    image_m = spec.sensor.chip_px * _view(spec, index).gsd_m
    width, depth = (
        round(min(max(image_m * _uniform(layout, _FILL_SIDES), LEAST_SIDE_M), MOST_SIDE_M), 2)
        for _ in range(2)
    )
    uk = float(layout.random()) < spec.car_park.uk_share
    return {
        "layout": "large",
        "lot_width_m": width,
        "lot_depth_m": depth,
        "standard": "uk" if uk and split != "test_assets" else "us",
        "occupancy": _occupancy(spec, index, numbers),
        "condition": _condition(numbers, spec.car_park.condition),
        "seed": _seed(spec, index, _RECIPE_SEED),
    }


def fill_warning(spec: DatasetSpec) -> str | None:
    """Why some car parks of ``fill_image`` will not fill their image: a lot is at most
    ``MOST_SIDE_M`` a side, and an image can show more ground than that. ``None`` if none."""
    if not spec.car_park.fill_image or spec.recipe == "site":
        return None
    named = spec.sensor.is_named()
    pixel = "the sensor's ground pixel" if named else "view.gsd_m.max"
    side_m = spec.sensor.chip_px * spec.gsd_range().max
    seen_m = side_m / math.cos(math.radians(spec.view.off_nadir_deg.max))
    if seen_m <= MOST_SIDE_M:
        return None
    return (
        f"car_park.fill_image cannot fill the largest images: a car park is at most "
        f"{MOST_SIDE_M:g} m a side, but sensor.chip_px x {pixel} is {side_m:.0f} m of "
        f"ground ({seen_m:.0f} m at view.off_nadir_deg.max). Open ground will show round it; "
        f"to avoid that, lower sensor.chip_px{'' if named else ' or view.gsd_m.max'}"
    )


def _car_park(spec: DatasetSpec, index: int, split: str) -> dict[str, object]:
    if spec.car_park.fill_image:
        return _filling(spec, index, split)
    layout, numbers = _stream(spec, index, _LAYOUT), _stream(spec, index, _NUMBERS)
    bays = _bay_counts(spec, split)
    count = bays[int(layout.integers(len(bays)))]
    uk = float(layout.random()) < spec.car_park.uk_share
    return {
        "bays": count,
        # UK bays take no full-size van, dual-rear-wheel pickup or truck: test_assets uses US
        # bays, which take every held-out model.
        "standard": "uk" if uk and split != "test_assets" else "us",
        "occupancy": _occupancy(spec, index, numbers),
        "condition": _condition(numbers, spec.car_park.condition),
        "seed": _seed(spec, index, _RECIPE_SEED),
    }


def _lawn(spec: DatasetSpec, index: int) -> dict[str, object]:
    layout, numbers = _stream(spec, index, _LAYOUT), _stream(spec, index, _NUMBERS)
    trees = spec.lawn.trees
    return {
        "width_m": _uniform(layout, spec.lawn.width_m),
        "depth_m": _uniform(layout, spec.lawn.depth_m),
        "trees": int(layout.integers(trees.min, trees.max + 1)),
        "condition": _condition(numbers, spec.lawn.condition),
        "seed": _seed(spec, index, _RECIPE_SEED),
    }


def _terminal_sites(spec: DatasetSpec, split: str) -> list[int]:
    """The block grids that only ``split`` uses."""
    pattern = interleaved(spec.splits.counts())
    return [i for i in range(len(TERMINAL_SITES)) if pattern[i % len(pattern)] == split]


def _terminal(spec: DatasetSpec, index: int, split: str) -> dict[str, object]:
    layout, numbers = _stream(spec, index, _LAYOUT), _stream(spec, index, _NUMBERS)
    t = spec.terminal
    sites = _terminal_sites(spec, split)
    return {
        "layout": "varied",
        "site": sites[int(_stream(spec, index, _SITE).integers(len(sites)))],
        "fill": _uniform(layout, t.fill),
        "max_tiers": int(layout.integers(t.max_tiers.min, t.max_tiers.max + 1)),
        "traffic": _uniform(layout, t.traffic),
        "ship": bool(layout.random() < t.ship_share)
        or (_at_quay(spec, index) and t.ship_share > 0),
        "surroundings_m": t.surroundings_m,
        "condition": _condition(numbers, t.condition),
        "seed": _seed(spec, index, _RECIPE_SEED),
    }


def _sun(spec: DatasetSpec, index: int) -> SunDraw:
    rng, sun = _stream(spec, index, _SUN), spec.sun
    days = 366 if calendar.isleap(sun.year) else 365
    start = datetime(sun.year, 1, 1, tzinfo=UTC)
    for _ in range(_SUN_TRIES):
        day = int(rng.integers(days))
        hour = float(rng.uniform(sun.hour_utc.min, sun.hour_utc.max))
        latitude = _uniform(rng, sun.latitude_deg)
        time = start + timedelta(days=day, seconds=round(hour * 3600))
        found = solar_position(time, latitude, 0.0, 0.0)
        zenith = round(float(found.solar_zenith_deg), 4)
        if zenith <= sun.max_zenith_deg:
            return SunDraw(
                time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                latitude,
                zenith,
                round(float(found.solar_azimuth_deg), 4),
            )
    raise OrssError(
        f"sun: no time within max_zenith_deg {sun.max_zenith_deg:g} in {_SUN_TRIES} draws; raise "
        "it, or widen sun.hour_utc"
    )


def _summer(time_utc: str, latitude_deg: float) -> bool:
    return (int(time_utc[5:7]) in _SUMMER) == (latitude_deg >= 0)


def _season(time_utc: str, latitude_deg: float) -> str:
    quarter = int(time_utc[5:7]) % 12 // 3  # December to February is 0
    return _SEASONS[(quarter + (0 if latitude_deg >= 0 else 2)) % 4]


def _air(spec: DatasetSpec, index: int, time_utc: str, latitude_deg: float) -> AirDraw:
    rng, air = _stream(spec, index, _AIR), spec.air
    tropical = abs(latitude_deg) <= _TROPIC_DEG
    summer = tropical or _summer(time_utc, latitude_deg)
    kinds = ("continental", "urban", "maritime")
    shares = np.array([air.continental_share, air.urban_share, air.maritime_share])
    aod = math.exp(math.log(air.aod_550nm_median) + air.aod_550nm_sigma_ln * rng.standard_normal())
    aod = min(max(aod, air.aod_550nm_limits.min), air.aod_550nm_limits.max)
    water = _uniform(rng, air.water_vapour_summer_cm if summer else air.water_vapour_winter_cm)
    return AirDraw(
        "tropical" if tropical else "midlatitude_summer" if summer else "midlatitude_winter",
        kinds[int(rng.choice(3, p=shares / shares.sum()))],
        round(aod, 4),
        water,
    )


def _view(spec: DatasetSpec, index: int) -> ViewDraw:
    rng, view = _stream(spec, index, _VIEW), spec.view
    share = Range(min=-view.offset_share, max=view.offset_share)
    compass = Range(min=0.0, max=360.0)
    return ViewDraw(
        _uniform(rng, spec.gsd_range()),
        _uniform(rng, view.off_nadir_deg),
        _uniform(rng, compass) % 360.0,
        _uniform(rng, compass) % 360.0,
        (_uniform(rng, share), _uniform(rng, share)),
    )


def _fixed_air(spec: DatasetSpec, latitude_deg: float) -> AirDraw:
    """The one atmosphere of a site whose air does not vary."""
    air = spec.air
    shares = {
        "continental": air.continental_share,
        "urban": air.urban_share,
        "maritime": air.maritime_share,
    }
    water = air.water_vapour_summer_cm
    return AirDraw(
        "tropical" if abs(latitude_deg) <= _TROPIC_DEG else "midlatitude_summer",
        max(shares, key=lambda kind: shares[kind]),
        air.aod_550nm_median,
        round((water.min + water.max) / 2, 4),
    )


def _site_sun(spec: DatasetSpec, index: int, facts: SiteFacts) -> SunDraw:
    """The sun at the site: its own, or a time drawn at its latitude. ``hour_utc`` is mean
    solar time, so the UTC time is the drawn one less the longitude's hours."""
    assert spec.site is not None  # noqa: S101 - a site draw
    latitude, longitude = facts.origin if facts.origin is not None else (None, 0.0)
    if not spec.site.vary_sun:
        time, zenith, azimuth = facts.written_sun
        return SunDraw(time, latitude or 0.0, zenith, azimuth)
    if latitude is None:
        return _sun(spec, index)
    rng, sun = _stream(spec, index, _SUN), spec.sun
    days = 366 if calendar.isleap(sun.year) else 365
    start = datetime(sun.year, 1, 1, tzinfo=UTC)
    for _ in range(_SUN_TRIES):
        day = int(rng.integers(days))
        hour = float(rng.uniform(sun.hour_utc.min, sun.hour_utc.max)) - longitude / 15.0
        when = start + timedelta(days=day, seconds=round(hour * 3600))
        found = solar_position(when, latitude, longitude, 0.0)
        zenith = round(float(found.solar_zenith_deg), 4)
        if zenith <= sun.max_zenith_deg:
            return SunDraw(
                when.strftime("%Y-%m-%dT%H:%M:%SZ"),
                latitude,
                zenith,
                round(float(found.solar_azimuth_deg), 4),
            )
    raise OrssError(
        f"sun: at the site's latitude {latitude:g} no time is within max_zenith_deg "
        f"{sun.max_zenith_deg:g} in {_SUN_TRIES} draws; raise it, or widen sun.hour_utc"
    )


def _inside(rng: np.random.Generator, low: float, high: float) -> float:
    """A place from ``low`` to ``high``, to 1 mm, never outside them."""
    drawn = round(float(rng.uniform(low, high)), 3)
    return min(max(drawn, math.ceil(low * 1000) / 1000), math.floor(high * 1000) / 1000)


def _placed_seen(facts: SiteFacts, ground: NDArray[np.float64]) -> list[str]:
    """The hand-placed objects whose footprint lies in what a chip sees."""
    low, high = ground.min(axis=0), ground.max(axis=0)
    found = []
    for name, _, shape in facts.placed:
        points = np.asarray(shape)
        near = (points.max(axis=0) > low).all() and (points.min(axis=0) < high).all()
        if near and overlaps(shape, ground.tolist()):
            found.append(name)
    return found


def _site_scene(spec: DatasetSpec, index: int, facts: SiteFacts) -> SceneDraw:
    plan = spec.site
    assert plan is not None  # noqa: S101 - a site draw
    split = split_of(spec, index)
    view = _view(spec, index)
    view = replace(view, offset_share=(0.0, 0.0))
    seen = seen_offsets(
        spec.sensor.chip_px,
        view.gsd_m,
        spec.altitude_m(),
        view.off_nadir_deg,
        view.view_azimuth_deg,
        view.image_top_azimuth_deg,
        facts.top_m,
        facts.margin_px,
    )
    rng = _stream(spec, index, _PLACE)
    blocks = [rect for name, rect in facts.blocks if name == split]
    west, south, east, north = blocks[int(rng.integers(len(blocks)))]
    centre = (
        _inside(rng, west + GAP_M - seen[:, 0].min(), east - GAP_M - seen[:, 0].max()),
        _inside(rng, south + GAP_M - seen[:, 1].min(), north - GAP_M - seen[:, 1].max()),
    )
    seeds = {}
    if plan.vary_scatter:
        entries = _stream(spec, index, _SCATTER)
        seeds = {name: int(entries.integers(2**53)) for name in facts.scatter_ids}
    sun = _site_sun(spec, index, facts)
    time = sun.time_utc or "2000-07-01T12:00:00Z"
    ground = seen + centre
    return SceneDraw(
        index,
        split,
        "site",
        _season(time, sun.latitude_deg),
        {
            "centre_m": list(centre),
            "seen_m": [[round(float(x), 3), round(float(y), 3)] for x, y in ground],
            "placed_seen": _placed_seen(facts, ground),
            "scatter_seeds": seeds,
            "drawn": [
                name
                for name, on in (
                    ("place", True),
                    ("view", True),
                    ("sun", plan.vary_sun),
                    ("scatter", bool(seeds)),
                    ("air", plan.vary_air),
                )
                if on
            ],
            "seed": _seed(spec, index, _RECIPE_SEED),
        },
        sun,
        _air(spec, index, time, sun.latitude_deg)
        if plan.vary_air
        else _fixed_air(spec, sun.latitude_deg),
        view,
        plan.samples_per_pixel,
        _seed(spec, index, _RENDER_SEED),
    )


def split_and_recipe(spec: DatasetSpec, index: int) -> tuple[str, str]:
    """The split and recipe of scene ``index``, without the site's scene."""
    if spec.recipe == "site":
        return split_of(spec, index), "site"
    draw = draw_scene(spec, index)
    return draw.split, draw.recipe


def draw_scene(spec: DatasetSpec, index: int, site: SiteFacts | None = None) -> SceneDraw:
    """Scene ``index`` (from 0) of the dataset; ``spec.count`` does not matter to it. A
    ``site`` dataset needs what is known of its site."""
    if index < 0:
        raise OrssError(f"a scene's number is 0 or more; got {index}")
    if spec.recipe == "site":
        if site is None:
            raise OrssError("a site dataset is drawn with its saved scene; give its folder")
        return _site_scene(spec, index, site)
    split = split_of(spec, index)
    recipe = "car_park"
    if split != "test_assets":
        pick = float(_stream(spec, index, _RECIPE).random())
        if pick < spec.lawn.share:
            recipe = "lawn"
        elif pick < spec.lawn.share + spec.terminal.share:
            recipe = "terminal"
    sun = _sun(spec, index)
    return SceneDraw(
        index,
        split,
        recipe,
        _season(sun.time_utc, sun.latitude_deg),
        _lawn(spec, index)
        if recipe == "lawn"
        else _terminal(spec, index, split)
        if recipe == "terminal"
        else _car_park(spec, index, split),
        sun,
        _air(spec, index, sun.time_utc, sun.latitude_deg),
        replace(_view(spec, index), at_quay=True)
        if recipe == "terminal" and _at_quay(spec, index)
        else _view(spec, index),
        getattr(spec.samples_per_pixel, recipe),
        _seed(spec, index, _RENDER_SEED),
    )


def draw_facts(spec: DatasetSpec, draw: SceneDraw) -> dict[str, object]:
    """Everything drawn for a scene, as plain data, with the dataset's seed."""
    facts = asdict(replace(draw, parameters=dict(draw.parameters)))
    facts["scene"] = facts.pop("index")
    facts["dataset_seed"] = spec.seed
    return facts


def describe(draw: SceneDraw) -> str:
    """One scene in a few lines of text."""
    numbers = ", ".join(
        f"{k} {v}" for k, v in draw.parameters.items() if k not in ("seed", "seen_m")
    )
    sun, air, view = draw.sun, draw.air, draw.view
    return "\n".join(
        [
            f"scene {draw.index}: {draw.split}, {draw.recipe}",
            f"  {numbers}",
            f"  {sun.time_utc} ({draw.season}) at {abs(sun.latitude_deg)} "
            f"{'N' if sun.latitude_deg >= 0 else 'S'}: sun zenith {sun.solar_zenith_deg}, "
            f"azimuth {sun.solar_azimuth_deg}",
            f"  {air.profile}, {air.aerosol_type}, AOD550 {air.aod_550nm}, water vapour "
            f"{air.water_vapour_cm} cm",
            f"  pixel {view.gsd_m} m, off nadir {view.off_nadir_deg} from azimuth "
            f"{view.view_azimuth_deg}, image top {view.image_top_azimuth_deg}, centre moved "
            f"{view.offset_share}" + (" at the quay" if view.at_quay else ""),
            f"  seeds: recipe {draw.parameters['seed']}, render {draw.render_seed}; "
            f"{draw.samples_per_pixel} samples",
        ]
    )
