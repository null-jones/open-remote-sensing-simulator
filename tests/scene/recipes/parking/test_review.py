"""Review of WP-1.13k/m: faults that the other tests let through."""

import copy
import itertools
import math
from typing import Any

import numpy as np
import pytest
from tests.scene.recipes.fake_library import add_asset, make_library
from tests.scene.recipes.helpers import spec_of
from tests.scene.recipes.parking.checks import drawn_kerbs
from tests.scene.recipes.parking.geometry import shared_area

from orss.errors import InvalidRecipeParameterError
from orss.materials.starter import load_starter_definition
from orss.scene.layered import compile_scene
from orss.scene.recipes import car_park
from orss.scene.recipes._common import FOLIAGE, TILE_SPECTRA
from orss.scene.recipes.assets import AssetLibrary
from orss.scene.recipes.parking.boxes import inscribed, polygon_of
from orss.scene.recipes.parking.build import make_site
from orss.scene.recipes.parking.geometry import contains_point, within
from orss.scene.recipes.parking.types import TYPES

_LAYOUTS = list(TYPES)
_CROWNS = {"broadleaf_tree_island": (4.7, 4.8), "conifer_fir": (4.0, 4.0)}


@pytest.fixture(scope="module")
def library(tmp_path_factory: pytest.TempPathFactory) -> AssetLibrary:
    root = make_library(tmp_path_factory.mktemp("lib"))
    add_asset(
        root, "vegetation", "conifer_fir", (4.0, 4.0, 8.0), 0.05,
        [{"name": "leaves", "material_class": "vegetation.leaf_needle"}],
    )  # fmt: skip
    return AssetLibrary.open([root])


def _trees(document: dict[str, Any]) -> list[dict[str, Any]]:
    return [o for o in document["objects"].values() if o["semantic_class"] == "tree"]


def _layer(document: dict[str, Any], name: str) -> list[dict[str, Any]]:
    layers = document["materials"]["pavement"]["layers"]
    return [layer for layer in layers if layer["name"] == name]


def _under_trees(document: dict[str, Any]) -> list[dict[str, Any]]:
    layers = document["materials"]["pavement"]["layers"]
    return [layer for layer in layers if layer["name"].startswith("tree_")]


@pytest.mark.parametrize("layout", ["blocks", "roadside"])
def test_review_b1_the_ground_under_the_trees_lies_under_them_and_off_the_paving(
    layout: str, library: AssetLibrary
) -> None:
    for kwargs in ({}, {"library": library}):
        document = car_park(layout=layout, bays=30, seed=3, **kwargs)
        spec_of(document)
        layers = _under_trees(document)
        assert {layer["type"] for layer in layers} == {"noise", "spots"}
        (verge,) = _layer(document, "verge")
        (leaves,) = [layer for layer in layers if layer["type"] == "spots"]
        assert leaves["masks"] == verge["masks"]
        under, reaches = [], []
        for layer in layers:
            if layer["type"] != "noise":
                continue
            near, *off = layer["masks"]
            assert off == verge["masks"]
            assert near["fade_m"] == near["distance_m"]  # densest at the trunk
            if layer["name"].startswith("tree_shade"):
                under += [f["center_m"] for f in near["footprints"]]
                reaches += [near["distance_m"] + f["size_m"][0] / 2 for f in near["footprints"]]
        trees = [o["transform"]["translation_m"][:2] for o in _trees(document)]
        assert sorted(under) == sorted(trees)
        # every leaf is under some tree
        assert all(min(math.dist(c, t) for t in trees) <= max(reaches) for c in leaves["centers_m"])


# means at 560 nm of the starter pack's classes, built from OpenSpecLib v0.3.0 (2026-12-23)
_MEASURED_560 = {
    "grass_lush": 0.085, "grass_thin": 0.091, "grass_dry": 0.129, "thatch": 0.183, "soil": 0.163,
}  # fmt: skip


@pytest.mark.parametrize("spectra", ["natural", "illustrative"])
def test_review_litter_is_no_brighter_than_the_lawn_and_leaves_no_ring(
    spectra: str, library: AssetLibrary
) -> None:
    document = car_park(library, layout="roadside", bays=30, seed=3, spectra=spectra)
    bare = copy.deepcopy(document)
    pavement = bare["materials"]["pavement"]
    pavement["layers"] = [x for x in pavement["layers"] if not x["name"].startswith("tree_")]
    ground = [compile_scene(spec_of(d)) for d in (document, bare)]
    site = make_site("roadside", 30, "uk", 3)
    rng = np.random.default_rng(np.random.SeedSequence([1133, 1]))
    under, beyond = [], []
    for tree in _trees(document):
        x, y = tree["transform"]["translation_m"][:2]
        model = tree["geometry"]["path"].split("/")[2].split(".")[0]
        crown = max(_CROWNS[model]) * tree["transform"].get("scale", [1.0])[0] / 2
        if contains_point(site.outline, (x, y)):
            continue
        for found, low, high in ((under, 0.0, 0.85), (beyond, 1.0, 1.4)):
            angle = rng.uniform(0.0, 2 * math.pi, 1500)
            r = np.sqrt(rng.uniform(low**2, high**2, 1500)) * crown
            found.append(np.column_stack([x + r * np.cos(angle), y + r * np.sin(angle)]))
    points = np.concatenate(under)
    assert len(points) >= 6000  # enough trees in the grass

    def albedo(material_id: str) -> float:
        entry = document["materials"][material_id]["reflectance"]
        if entry["type"] == "tabulated":
            return float(np.interp(560.0, entry["wavelength_nm"], entry["values"]))
        return _MEASURED_560.get(material_id, 0.2)

    means = []
    for compiled in ground:
        surface = compiled.surface(0)
        rows = [compiled.materials[n] for n in surface.indices]
        values = np.array([albedo(m.material_id) * m.factor for m in rows])
        means.append(float(np.mean(values @ surface.weights(points))))
    # no brighter under the crowns than the same ground without the trees' layers, which is
    # the lawn
    assert means[0] <= means[1], means
    surface = ground[0].surface(0)
    mine = [i for i, name in enumerate(surface.layer_names) if name.startswith("tree_")]
    covered = surface.coverages(np.concatenate(beyond))[mine]
    # no ring: beyond its own crown a tree's layers are empty, but for a neighbour's
    assert float(np.mean(covered.max(axis=0) > 0.01)) < 0.03


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_review_b2_the_drawn_islands_stay_in_their_polygons(layout: str) -> None:
    problems = []
    cases = [(seed, TYPES[layout].least + seed) for seed in range(12)]
    cases += [(3, 27)] if layout == "angled" else []
    for seed, bays in cases:
        document = car_park(layout=layout, bays=bays, seed=seed, standard="us")
        site = make_site(layout, bays, "us", seed)
        shapes = []
        for name, entry in document["objects"].items():
            if name.startswith("kerbed_"):
                x, y, _ = entry["transform"]["translation_m"]
                length, width, _ = entry["geometry"]["size_m"]
                turn = entry["transform"]["rotation_deg"][2]
                made = {"center_m": [x, y], "size_m": [length, width], "rotation_deg": turn}
                shapes.append(list(polygon_of(made)))
        problems += [f"seed {seed}: {p}" for p in drawn_kerbs(site, shapes)]
        for polygon in [*site.buildings, *site.paths, *site.drives]:
            if not within(polygon_of(inscribed(polygon).footprint()), polygon, 0.01):
                problems.append(f"seed {seed}: a rectangle leaves its polygon")
    assert problems == []


def test_review_b2_a_rectangle_inside_a_slanted_shape_is_large() -> None:
    slanted = ((0.0, 0.0), (10.0, 0.0), (13.0, 2.0), (3.0, 2.0))
    box = inscribed(slanted)
    assert within(polygon_of(box.footprint()), slanted, 0.001)
    assert box.length_m * box.width_m > 0.6 * 20.0  # of the parallelogram's 20 m2


def _numbers(value: object) -> list[float]:
    if isinstance(value, dict):
        return [n for v in value.values() for n in _numbers(v)]
    if isinstance(value, list | tuple):
        return [n for v in value for n in _numbers(v)]
    return [value] if isinstance(value, float) else []


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_review_s1_every_number_of_a_document_is_rounded(
    layout: str, library: AssetLibrary
) -> None:
    # unrounded sines differ in their last bit between platforms, and the hash with them
    for seed in range(4):
        document = car_park(library, layout=layout, bays=40, seed=seed)
        assert [n for n in _numbers(document) if round(n, 6) != n] == []


def test_review_s2_no_tiled_roof_matches_the_one_before_it() -> None:
    seen = 0
    for seed in range(60):
        document = car_park(layout="roadside", bays=30, seed=seed)
        roofs = sorted(
            (int(n.rsplit("_", 1)[1]), m["base"]["material"])
            for n, m in document["materials"].items()
            if n.startswith("house_roof_") and m.get("type") == "layered"
        )
        for (_, one), (_, other) in itertools.pairwise(roofs):
            assert one != other, seed
            seen += 1
    assert seen > 20


def test_review_s2_no_tile_is_the_bright_new_red_and_grey_is_there() -> None:
    classes = load_starter_definition().classes
    named = {"roof_tile": classes["roof.clay_tile"], "roof_slab": classes["roof.concrete_tile"]}
    colours = []
    for role, spectra in TILE_SPECTRA.items():
        for spectrum in spectra:
            assert spectrum in named[role].ids
            about = named[role].attributes[spectrum]
            assert (about["state"], about["colour"]) != ("New", "Rustic red")
            colours.append((role, about["colour"]))
    assert ("roof_slab", "Slate grey") in colours


def test_review_s2_plants_have_measured_leaves_and_broadleaf_leads(
    library: AssetLibrary,
) -> None:
    broad = fir = 0
    for seed in range(40):
        document = car_park(library, layout="blocks", bays=60, seed=seed)
        for tree in _trees(document):
            is_fir = "conifer_fir" in tree["geometry"]["path"]
            fir, broad = fir + is_fir, broad + (not is_fir)
            material = document["materials"][tree["slots"]["leaves"]]["reflectance"]
            assert material["type"] == "library"
            assert set(material["spectrum_ids"]) <= set(FOLIAGE["needles" if is_fir else "leaves"])
    # 4 to 1: with some hundred trees the standard error of the share is about 0.03
    assert broad + fir > 150
    assert 0.68 < broad / (broad + fir) < 0.92


@pytest.mark.parametrize("layout", ["l_shape", "ring", "roadside"])
def test_review_s2_no_library_crown_reaches_over_a_building(
    layout: str, library: AssetLibrary
) -> None:
    for seed in range(40):
        bays = 40
        document = car_park(library, layout=layout, bays=bays, seed=seed)
        site = make_site(layout, bays, "uk", seed)
        for tree in _trees(document):
            x, y, _ = tree["transform"]["translation_m"]
            model = tree["geometry"]["path"].split("/")[2].split(".")[0]
            half = max(_CROWNS[model]) * tree["transform"].get("scale", [1.0])[0] / 2
            square = [(x - half, y - half), (x + half, y - half),
                      (x + half, y + half), (x - half, y + half)]  # fmt: skip
            for building in site.buildings:
                assert shared_area(square, list(building)) <= 0.05, (seed, model)


def test_review_s5_a_blocks_lot_has_at_least_24_bays() -> None:
    with pytest.raises(InvalidRecipeParameterError, match="'blocks' layout takes 24 to 400"):
        car_park(layout="blocks", bays=12)
    assert all(math.isfinite(v) for v in make_site("blocks", 24, "uk", 0).extent)
