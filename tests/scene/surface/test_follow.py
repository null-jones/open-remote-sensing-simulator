"""WP-1.13p-3: cover follows terrain (docs/science/physics/terrain-cover.md).

Oracles are closed forms written here (planes and cones), ranks computed with SciPy and the
document's own words; nothing is pinned from the implementation's output except the hashes of
a document without ``follow``, taken before this work.
"""

import hashlib
import json
import math
from dataclasses import replace
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import ValidationError
from scipy.stats import rankdata

from orss.errors import InvalidSurfaceParameterError
from orss.geo import ElevationGrid, GridCrs, HeightGrid, LocalFrame, regular_heights, to_utm
from orss.scene.layered import _layer_keys, compile_scene, layer_seed
from orss.scene.recipes._common import Materials, RecipeParams
from orss.scene.recipes.ground import open_ground
from orss.scene.spec.models import SceneSpec
from orss.scene.spec.surface_cost import charge
from orss.scene.surface import (
    Follow,
    Ramp,
    TerrainBand,
    TerrainFields,
    derive_seed,
    mix_uniform,
    mixing_weight,
    quantity_grid,
    specific_area_m,
    wetness_grid,
)
from orss.specs.hashing import INPUT_HASH, hashed_form

FloatArray = npt.NDArray[np.float64]
SHARES = (0.55, 0.33, 0.11, 0.01)
SCALES = (12.0, 4.0, 1.2)


def seeds(count: int, entropy: int) -> list[int]:
    return [int(s) for s in np.random.SeedSequence(entropy).generate_state(count, np.uint64)]


def heights(z: FloatArray, cell: float = 2.0) -> HeightGrid:
    return HeightGrid(0.0, 0.0, cell, np.asarray(z, np.float64))


def cells(rows: int, cols: int, cell: float) -> tuple[FloatArray, FloatArray]:
    """``(x, y)`` of the cells of a grid from (0, 0)."""
    x, y = np.meshgrid(np.arange(cols) * cell, np.arange(rows) * cell)
    return x, y


def hills(rows: int = 301, cols: int = 401, cell: float = 2.0) -> HeightGrid:
    """A not square model with ridges and valleys running across each other."""
    x, y = cells(rows, cols, cell)
    z = 14 * np.sin(x / 90) * np.cos(y / 70) + 6 * np.sin((x + 2 * y) / 45) + 0.03 * x
    return heights(z, cell)


def inside(grid: HeightGrid, n: int, seed: int) -> FloatArray:
    rows, cols = grid.elevation_m.shape
    high = np.array([cols - 1, rows - 1]) * grid.cell_m
    return np.random.default_rng(seed).uniform(0.0, 1.0, (n, 2)) * high


# --------------------------------------------------------------------------- the index


@pytest.mark.parametrize("along_rows", [True, False])
@pytest.mark.parametrize("uphill_first", [True, False])
def test_the_wetness_index_on_a_plane_is_ln_a_over_tan(
    along_rows: bool, uphill_first: bool
) -> None:
    """WP-1.13p-3: ln(a / tan beta) on a plane, relative 1e-9. With flow shared between lower
    neighbours, the k-th row from the top of a plane that falls along an axis holds a = (k + 1)
    cells where the side edges cannot reach it (k < the distance in cells to a side edge)."""
    cell, grade, length, width = 2.5, 0.1, 30, 81
    sign = -1.0 if uphill_first else 1.0
    z = np.tile(sign * grade * cell * np.arange(length)[:, None], (1, width))
    z = z if along_rows else z.T
    found = wetness_grid(z, cell)
    found = found if along_rows else found.T
    checked = 0
    for row in range(length):
        k = row if uphill_first else length - 1 - row
        columns = slice(k + 1, width - k - 1)  # not yet reached from the sides
        expected = math.log((k + 1) * cell / grade)
        assert found[row, columns] == pytest.approx(expected, rel=1e-9, abs=0)
        checked += found[row, columns].size
    assert checked > 1000


def test_on_a_cone_the_specific_area_is_half_the_radius_within_20_percent() -> None:
    """WP-1.13p-3: a = r / 2 on a cone (the area of a sector over its arc), within 20 % from 15
    cells off the apex. Flow sent only to the steepest neighbour gathers into lines, so that
    cells are many times or a fraction of that (this test fails then)."""
    cell, n = 2.0, 121
    x, y = cells(n, n, cell)
    r = np.hypot(x - x[0, n // 2], y - y[n // 2, 0])
    a = specific_area_m(-0.3 * r, cell)
    ring = (r > 15 * cell) & (r <= r[n // 2, -1])
    assert ring.sum() > 5000
    assert np.abs(a[ring] / (r[ring] / 2) - 1).max() < 0.2


def test_slope_and_height_of_a_plane_are_the_closed_forms() -> None:
    """WP-1.13p-3: a tilted plane z = 0.2 x - 0.35 y on a grid of 40 by 90 cells."""
    cell = 3.0
    x, y = cells(40, 90, cell)
    plane = heights(100 + 0.2 * x - 0.35 * y, cell)
    slope = math.degrees(math.atan(math.hypot(0.2, 0.35)))
    assert quantity_grid(plane, "slope") == pytest.approx(slope, rel=1e-12, abs=0)
    fields = TerrainFields(plane)
    points = inside(plane, 5000, 1)
    expected = 100 + 0.2 * points[:, 0] - 0.35 * points[:, 1]
    assert fields.quantity("height").at(points) == pytest.approx(expected, rel=1e-12, abs=0)


def utm_grid(
    cols: int, rows: int, dx: float, dy: float, z: Any
) -> tuple[ElevationGrid, LocalFrame]:
    """A UTM file on zone 30's central meridian, where the frame's axes are the grid's."""
    frame = LocalFrame(45.0, -3.0)
    east, north = (float(v) for v in to_utm(45.0, -3.0, zone=30)[:2])
    k0 = 0.9996
    x = (np.arange(cols) - (cols - 1) / 2) * dx
    y = ((rows - 1) / 2 - np.arange(rows)) * dy
    grid = ElevationGrid(
        elevation_m=np.asarray(z(*np.meshgrid(x, y)), np.float64),
        x_first=east + k0 * x[0],
        y_first=north + k0 * y[0],
        x_step=k0 * dx,
        y_step=k0 * dy,
        crs=GridCrs(32630, "WGS 84", 30, False),
        registration="point",
        vertical_datum="EGM2008",
        vertical_datum_from_file=True,
        sha256="0" * 64,
        window=(0, 0),
    )
    return grid, frame


def test_the_grid_of_a_file_keeps_rows_and_columns_apart() -> None:
    """WP-1.13p-3: a model of 121 by 61 posts, 2 m by 5 m, whose heights rise east and fall
    north by different grades; swapping rows and columns anywhere gives other heights."""
    plane = lambda x, y: 300 + 0.1 * x - 0.3 * y  # noqa: E731
    grid, frame = utm_grid(121, 61, 2.0, 5.0, plane)
    found = regular_heights(grid, frame)
    assert found.cell_m == pytest.approx(math.sqrt(10.0), rel=2e-3)
    rows, cols = found.elevation_m.shape
    assert (rows - 1) * found.cell_m == pytest.approx(300, abs=5)
    assert (cols - 1) * found.cell_m == pytest.approx(240, abs=5)
    points = np.random.default_rng(3).uniform((-110, -140), (110, 140), (2000, 2))
    height = TerrainFields(found).quantity("height").at(points)
    # the frame is not exactly the UTM grid: a few millimetres
    assert height == pytest.approx(plane(points[:, 0], points[:, 1]), abs=0.02)


def test_a_large_file_is_averaged_down() -> None:
    grid, frame = utm_grid(400, 200, 1.0, 1.0, lambda x, y: 0.5 * x)
    found = regular_heights(grid, frame, max_cells=2500)
    assert found.elevation_m.size <= 2500
    assert found.cell_m == pytest.approx(math.sqrt(400 * 200 / 2500), rel=0.05)
    points = np.array([[0.0, 0.0], [50.0, 20.0]])
    assert TerrainFields(found).quantity("height").at(points) == pytest.approx([0, 25], abs=0.05)


# --------------------------------------------------------------------------- where there is none


def test_pits_flats_missing_cells_and_the_edge_have_the_stated_behaviour() -> None:
    """WP-1.13p-3: a closed hollow takes the largest index; level ground is finite; a missing
    cell has no value and does not spoil its neighbours; outside the grid the edge counts."""
    cell = 2.0
    x, _ = cells(30, 40, cell)
    z = 0.1 * x
    z[15, 20] -= 5.0  # a closed hollow
    z[3:8, 3:8] = 0.5  # level
    z[22, 30] = np.nan
    index = wetness_grid(z, cell)
    assert index[15, 20] == np.nanmax(index)
    assert np.isfinite(index[3:8, 3:8]).all()
    assert np.isnan(index[22, 30])
    assert np.isnan(index).sum() == 1
    slope = quantity_grid(heights(z, cell), "slope")
    assert np.isfinite(slope[22, 29])
    assert np.isnan(slope[22, 30])
    assert slope[22, 29] == pytest.approx(math.degrees(math.atan(0.1)), rel=1e-9)

    quantity = TerrainFields(heights(z, cell)).quantity("height")
    beyond = np.array([[1000.0, 10.0], [-50.0, -50.0]])
    edge = np.array([[78.0, 10.0], [0.0, 0.0]])
    assert quantity.at(beyond) == pytest.approx(quantity.at(edge), abs=1e-12)
    hole = np.array([[60.0, 44.0]])
    assert np.isnan(quantity.at(hole)[0])
    # a mask is 0 there, and follow leaves the noise as it was
    assert TerrainBand(quantity, "height", -100, -50).evaluate(hole)[0] == 0.0
    follow = Follow(quantity, "height", 0.8, 5, SCALES)
    assert follow.places(hole, np.array([0.3]))[0] == 0.3


def test_ground_of_one_value_spreads_over_its_ranks() -> None:
    """Half the ground is level at one height: its share of the ranks is shared out, so that
    the places stay uniform."""
    x, _ = cells(101, 201, 1.0)
    z = np.where(x < 100, 5.0, 5.0 + 0.1 * (x - 100))
    quantity = TerrainFields(heights(z, 1.0)).quantity("height")
    points = inside(heights(z, 1.0), 200_000, 4)
    u = np.random.default_rng(5).random(len(points))
    places = Follow(quantity, "height", 0.8, 7, SCALES).places(points, u)
    assert np.quantile(places, [0.1, 0.25, 0.5, 0.75, 0.9]) == pytest.approx(
        [0.1, 0.25, 0.5, 0.75, 0.9], abs=0.02
    )


# --------------------------------------------------------------------------- the mixing


@pytest.mark.parametrize("strength", [0.05, 0.2, 0.45, 0.7, 0.75, 0.8])
def test_mixing_gives_the_correlation_asked_and_a_uniform_value(strength: float) -> None:
    """The closed forms L - 3 L^2 / 10 and 1 - L^2 / 2 + L^3 / 5, against a million draws."""
    rng = np.random.default_rng(int(strength * 100))
    r, u = rng.random((2, 1_000_000))
    v = mix_uniform(u, r, mixing_weight(strength))
    assert np.corrcoef(v, r)[0, 1] == pytest.approx(strength, abs=0.003)
    assert np.quantile(v, np.linspace(0.05, 0.95, 19)) == pytest.approx(
        np.linspace(0.05, 0.95, 19), abs=0.003
    )


def test_strength_out_of_range_is_refused() -> None:
    with pytest.raises(InvalidSurfaceParameterError, match=r"0 to 0\.8"):
        mixing_weight(0.81)


# --------------------------------------------------------------------------- over the ground


@pytest.mark.parametrize("quantity", ["wetness", "slope", "height"])
@pytest.mark.parametrize("strength", [0.2, 0.45, 0.8])
def test_the_places_correlate_with_the_rank_by_strength(quantity: str, strength: float) -> None:
    """WP-1.13p-3: within 0.05 of 'strength', with the rank taken by SciPy from the values at
    the points; wet goes to the low places (reversed, the sign would be wrong), steep and high
    to the high ones."""
    grid = hills()
    values = TerrainFields(grid).quantity(quantity)
    points = inside(grid, 60_000, 11)
    ramp = Ramp(seeds(1, 77)[0], SHARES, SCALES)
    follow = Follow(values, quantity, strength, derive_seed(ramp.seed, 0), SCALES)
    places = Ramp(ramp.seed, SHARES, SCALES, follow=follow).places(points)
    rank = rankdata(values.at(points)) / len(points)
    if quantity == "wetness":
        rank = 1 - rank
    assert np.corrcoef(places, rank)[0, 1] == pytest.approx(strength, abs=0.05)


@pytest.mark.parametrize("quantity", ["wetness", "slope", "height"])
def test_shares_with_and_without_follow_agree(quantity: str) -> None:
    """WP-1.13p-3: |z| < 5 for the mean share of each stop over twelve seeds with and without
    follow (strength 0.8), against the standard errors of the two means. The seeds come from
    numpy.random.SeedSequence(1313) and (1314). Without the mapping back of the rank, the shares
    of the end stops would be far off."""
    grid = hills()
    values = TerrainFields(grid).quantity(quantity)
    plain, followed = [], []
    for i, (a, b) in enumerate(zip(seeds(12, 1313), seeds(12, 1314), strict=True)):
        points = inside(grid, 60_000, i)
        plain.append(Ramp(a, SHARES, SCALES).weights(points).mean(axis=0))
        follow = Follow(values, quantity, 0.8, derive_seed(b, 800), SCALES)
        followed.append(Ramp(b, SHARES, SCALES, follow=follow).weights(points).mean(axis=0))
    one, two = np.array(plain), np.array(followed)
    error = np.sqrt((one.var(axis=0, ddof=1) + two.var(axis=0, ddof=1)) / len(one))
    z = (two.mean(axis=0) - one.mean(axis=0)) / error
    assert np.abs(z).max() < 5, z
    assert two.mean(axis=0) == pytest.approx(SHARES, abs=0.005)


def test_wet_hollows_are_greener_and_steep_ground_barer() -> None:
    """WP-1.13p-3: the direction, on a V-shaped valley: its floor gets more of the first stop
    than its sides (wetness), and its sides more of the last stops than the floor (slope)."""
    x, y = cells(120, 200, 2.0)
    valley = heights(np.where(np.abs(y - 120) < 30, 0.0, np.abs(y - 120) - 30) * 0.3 + 0.02 * x)
    points = inside(valley, 100_000, 8)
    floor = np.abs(points[:, 1] - 120) < 10
    side = np.abs(points[:, 1] - 120) > 60
    for quantity in ("wetness", "slope"):
        values = TerrainFields(valley).quantity(quantity)
        follow = Follow(values, quantity, 0.8, 3, SCALES)
        green = Ramp(9, SHARES, SCALES, follow=follow).weights(points)[:, 0]
        assert green[floor].mean() > green[side].mean() + 0.2, quantity


# --------------------------------------------------------------------------- the document


STOPS = [{"material": "a", "share": 0.6}, {"material": "b", "share": 0.4}]
TERRAIN_GROUND = {
    "type": "terrain",
    "material": "g",
    "elevation": {"path": "dem.tif", "sha256": "0" * 64, "credit": "x"},
}


def document(
    base: dict[str, Any], layers: list[Any] | None = None, **ground: Any
) -> dict[str, Any]:
    return {
        "kind": "scene",
        "schema_version": 0,
        "seed": 7,
        "origin": {"latitude_deg": 45.0, "longitude_deg": -3.0},
        "sun": {"type": "angles", "solar_zenith_deg": 30.0, "solar_azimuth_deg": 120.0},
        "materials": {
            "a": {"reflectance": 0.1},
            "b": {"reflectance": 0.3},
            "g": {"type": "layered", "base": base, "layers": layers or []},
        },
        "ground": ground or TERRAIN_GROUND,
    }


FOLLOW = {"type": "terrain", "quantity": "wetness", "strength": 0.45}
RAMP = {"type": "ramp", "stops": STOPS}
SCREE = {"type": "terrain", "quantity": "slope", "from_deg": 30, "to_deg": 40}
NOISE = {"type": "noise", "material": "b", "coverage": 0.5, "masks": [SCREE]}


def refusal(data: dict[str, Any]) -> str:
    with pytest.raises(ValidationError) as raised:
        SceneSpec.model_validate(data)
    return str(raised.value)


@pytest.mark.parametrize(
    ("data", "where"),
    [
        (document(RAMP | {"follow": FOLLOW}, material="g"), "/materials/g/base/follow"),
        (document(RAMP, [NOISE], material="g"), "/materials/g/layers/0/masks/0"),
        (
            document(RAMP, [RAMP | {"follow": FOLLOW, "name": "r"}], material="g"),
            "/materials/g/layers/0/follow",
        ),
    ],
)
def test_flat_ground_is_refused_with_the_field_and_what_is_valid(
    data: dict[str, Any], where: str
) -> None:
    """WP-1.13p-3."""
    said = refusal(data)
    assert where in said
    assert "ground.type is 'flat'" in said
    assert "'terrain'" in said


def test_a_surface_that_is_not_the_grounds_is_refused() -> None:
    """WP-1.13p-3: an object cannot follow the terrain under it."""
    data = document(RAMP | {"follow": FOLLOW})
    data["materials"]["m"] = {"reflectance": 0.2}
    data["objects"] = {
        "roof": {
            "geometry": {"type": "box", "size_m": [4, 4, 3]},
            "transform": {"translation_m": [0, 0, 1.5]},
            "material": "g",
            "semantic_class": "building",
            "instance_id": 1,
        }
    }
    said = refusal(data)
    assert "/materials/g/base/follow" in said
    assert "object 'roof' wears this material" in said


@pytest.mark.parametrize(
    ("mask", "field", "words"),
    [
        ({"quantity": "slope", "from_deg": 30}, "to_deg", "is required for quantity 'slope'"),
        ({"quantity": "height", "from_m": 1, "to_m": 2, "from_deg": 3}, "from_deg", "'slope' only"),
        ({"quantity": "wetness", "from_rank": 0.5, "to_rank": 2}, "to_rank", "less than or equal"),
    ],
)
def test_a_mask_takes_the_pair_of_its_quantity(
    mask: dict[str, Any], field: str, words: str
) -> None:
    said = refusal(document(RAMP, [NOISE | {"masks": [{"type": "terrain"} | mask]}]))
    assert field in said
    assert words in said


@pytest.mark.parametrize("z", [np.zeros((20, 30)), 0.1 * cells(20, 30, 2.0)[0]])
def test_level_ground_and_a_bare_plane_say_there_is_nothing_to_follow(z: FloatArray) -> None:
    """WP-1.13p-3: a terrain that is level, or one plane for slope."""
    follow = FOLLOW | {"quantity": "slope"}
    spec = SceneSpec.model_validate(document(RAMP | {"follow": follow}))
    with pytest.raises(InvalidSurfaceParameterError, match=r"follow.*same slope everywhere"):
        compile_scene(spec, heights=heights(z))


def test_compiling_without_the_elevation_model_says_so() -> None:
    spec = SceneSpec.model_validate(document(RAMP | {"follow": FOLLOW}))
    with pytest.raises(InvalidSurfaceParameterError, match="elevation model"):
        compile_scene(spec)


def test_the_compiled_surface_follows_and_keeps_its_labels_and_the_scree() -> None:
    """The compiled base is the ramp with follow (same seed and noise), and the mask covers only
    what is steeper than 'from_deg'."""
    grid = hills()
    spec = SceneSpec.model_validate(document(RAMP | {"follow": FOLLOW}, [NOISE | {"coverage": 1}]))
    compiled = compile_scene(spec, heights=grid).surfaces[0]
    points = inside(grid, 20_000, 9)
    weights = compiled.weights(points)
    assert weights.sum(axis=0) == pytest.approx(1, abs=1e-12)
    mask = TerrainBand(TerrainFields(grid).quantity("slope"), "slope", 30, 40).evaluate(points)
    seed = derive_seed(layer_seed(7, "g", "base"), 800)
    follow = Follow(TerrainFields(grid).quantity("wetness"), "wetness", 0.45, seed, RAMP_SCALES)
    ramp = Ramp(seed, (0.6, 0.4), follow=follow).weights(points)
    # material a is the first row (the base's first stop); the noise layer paints b where steep
    assert weights[0] == pytest.approx(ramp[:, 0] * (1 - mask), abs=1e-12)


RAMP_SCALES = (48.0, 16.0, 5.0, 1.6, 0.5)


def test_without_follow_the_hashes_are_those_of_before() -> None:
    """WP-1.13p-3: these were taken before the change. A document without 'follow' keeps its
    input hash and the keys its layers' patterns are seeded from, and follow does not move the
    key of the layer it is on."""
    layers = [
        {"type": "ramp", "coverage": 0.5, "stops": [{"material": "a", "share": 0.5},
                                                    {"material": "b", "share": 0.5}]},
        {"type": "noise", "material": "b", "coverage": 0.2},
    ]  # fmt: skip
    data = document(RAMP, layers, material="g")
    del data["origin"]
    spec = SceneSpec.model_validate(data)
    dumped = json.dumps(hashed_form(spec, INPUT_HASH), sort_keys=True).encode()
    assert hashlib.sha256(dumped).hexdigest() == (
        "ba33fca51cdc3b3ace874385080e4e1fea1f3308081b5f978560602539aa6766"
    )
    keys = ["ramp:ad7aa144ae5e044e:0", "noise:b92b9b6f9652f03a:0"]
    assert list(_layer_keys(spec.materials["g"].layers)) == keys  # type: ignore[union-attr]
    followed = SceneSpec.model_validate(document(RAMP, [layers[0] | {"follow": FOLLOW}]))
    assert list(_layer_keys(followed.materials["g"].layers)) == keys[:1]  # type: ignore[union-attr]


def test_follow_costs_in_the_check() -> None:
    plain = SceneSpec.model_validate(document(RAMP)).materials["g"]
    followed = SceneSpec.model_validate(document(RAMP | {"follow": FOLLOW})).materials["g"]
    assert charge(followed).seconds == pytest.approx(charge(plain).seconds + 0.5)  # type: ignore[arg-type]


def test_follow_works_with_the_warp_and_brightness_of_the_grass() -> None:
    """WP-1.13p-3 with WP-1.13p-2b: the lawn recipe's ramp (bent, stretched, light and shade)
    with 'follow'. The noise is read at the bent positions, the terrain where the point is."""
    use = Materials(RecipeParams(seed=3))
    ground = open_ground(use, "pasture", 0.5, seed=3)
    assert {"warp", "brightness", "stretch"} <= set(ground.ramp)
    data = document(ground.ramp | {"follow": FOLLOW | {"strength": 0.8}})
    data["materials"] = {**use.table, "g": data["materials"]["g"]}
    grid = hills()
    compiled = compile_scene(SceneSpec.model_validate(data), heights=grid).surfaces[0]
    paint = compiled._paints[0]
    ramp = paint.ramp
    assert ramp is not None
    assert ramp.follow is not None
    assert ramp.warps
    assert all(split is not None for split in paint.split)

    points = inside(grid, 40_000, 11)
    plain = replace(ramp, follow=None)
    u = plain.places(points)
    places = ramp.places(points)
    assert places == pytest.approx(ramp.follow.places(points, u), abs=1e-12)
    below, upto = ramp.follow.terrain.ranks(ramp.follow.terrain.at(points))
    wet = 0.5 * (below + upto)
    assert np.corrcoef(places, 1 - wet)[0, 1] == pytest.approx(0.8, abs=0.05)
    assert abs(np.corrcoef(u, 1 - wet)[0, 1]) < 0.2
    assert compiled.weights(points).sum(axis=0) == pytest.approx(1, abs=1e-12)
