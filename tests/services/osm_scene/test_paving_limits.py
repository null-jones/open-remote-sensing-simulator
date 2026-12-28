"""WP-2.10q: a dense town keeps within the ground's 64 layers, and the drawn surfaces are
labelled, lie and wear as their family."""

import itertools
import json

import pytest

from orss.factory.labels import SURFACES, surface_index
from orss.scene import paving
from orss.scene.spec.surfaces import MAX_LAYERS
from orss.services.osm_scene import BuilderOptions
from orss.services.osm_scene.materials import DRAWN

from .test_rules import Map, built, layers

_SURFACES = ("asphalt", "concrete", "paving_stones", "bricks", "sett", "")
_GROUP = {
    "asphalt": "asphalt", "concrete": "concrete", "concrete_paver": "concrete",
    "brick_paver": "other", "cobble": "other", "soil": "soil", "loam": "soil",
}  # fmt: skip


def _town(half_m: float) -> Map:
    """Named streets and paths of every surface on the ground and on bridges, and car parks."""
    made = Map()
    step = 2 * (half_m - 10) / 200
    for i in range(200):
        y = -half_m + 10 + i * step
        tags = {"highway": "residential" if i % 2 else "footway", "name": f"street {i}"}
        if surface := _SURFACES[(i // 2) % len(_SURFACES)]:
            tags["surface"] = surface
        if i % 5 == 0:
            tags |= {"bridge": "yes", "layer": "1"}
        made.way([(-half_m + 10, y), (half_m - 10, y)], **tags)
    for i in range(30):
        x = -half_m + 20 + i * 20
        surface = _SURFACES[i % 5]
        made.box(x, -8, x + 12, 8, amenity="parking", surface=surface)
    return made


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_dense_town_of_800_m_stays_within_the_layers_of_a_surface(seed: int) -> None:
    scene = built(_town(400), half_m=400, seed=seed)
    assert len(layers(scene)) <= MAX_LAYERS
    assert any("ground layers" in line for line in scene.report)
    used = [n for n in scene.document["materials"] if n in paving.SPECTRA]
    # several variants still differ: merging is no return to one surface a family
    assert len([n for n in used if paving.family_of(n) == "asphalt"]) > 1
    again = built(_town(400), half_m=400, seed=seed)
    assert json.dumps(again.document) == json.dumps(scene.document)


def test_fewer_merges_the_least_painted_into_the_most_painted_of_a_family() -> None:
    used = {"asphalt_a006": (3, 500.0), "asphalt_a008": (2, 10.0), "asphalt_a009": (1, 20.0),
            "soil_brown": (1, 1.0)}  # fmt: skip
    assert paving.fewer(used, 2) == {"asphalt_a008": "asphalt_a006"}
    assert paving.fewer(used, 99) == {"asphalt_a008": "asphalt_a006",
                                      "asphalt_a009": "asphalt_a006"}  # fmt: skip
    assert paving.fewer({"soil_brown": (1, 1.0)}, 5) == {}
    assert paving.fewer(used, 0) == {}


@pytest.mark.parametrize("variant", sorted([*paving.SPECTRA, *paving.FAMILIES]))
def test_every_drawn_surface_has_the_surface_label_of_its_family(variant: str) -> None:
    assert surface_index(variant) == SURFACES.index(_GROUP[paving.family_of(variant)])


def test_the_rim_of_a_pond_is_darker_than_its_water_at_every_wavelength() -> None:
    assert all(
        edge < open_ for edge, open_ in zip(DRAWN["water_edge"], DRAWN["water"], strict=True)
    )
    assert surface_index("illustrative_water_edge") == SURFACES.index("water")
    made = Map()
    made.box(-30, -30, 30, 30, natural="water")
    rim = [x for x in layers(built(made)) if x["name"].startswith("water_rim")]
    assert [x["material"] for x in rim] == ["illustrative_water_edge"]


@pytest.mark.parametrize(
    ("family", "name"),
    [("concrete_paver", "slum:B003_sw"), ("soil", "slum:S001_sw"), ("cobble", "slum:C002_sw"),
     ("gravel", "slum:B003_sw")],
)  # fmt: skip
def test_a_named_surface_of_any_family_is_used_and_not_called_hand_drawn(
    family: str, name: str
) -> None:
    made = Map()
    for i in range(12):
        surface = {"concrete_paver": "paving_stones", "soil": "dirt", "cobble": "sett",
                   "gravel": "gravel"}[family]  # fmt: skip
        made.way([(-90, -80 + i * 14), (90, -80 + i * 14)], highway="residential",
                 surface=surface)  # fmt: skip
    scene = built(made, BuilderOptions(wear=0, materials={family: name}))
    materials = scene.document["materials"]
    assert materials[family]["reflectance"]["spectrum_ids"] == [name]
    assert f"illustrative_{family}" not in materials
    assert not [n for n in materials if paving.family_of(n) == family and n != family]


def _lines(layer: dict[str, object]) -> int:
    return sum(len(m.get("lines", [])) for m in layer["masks"])  # type: ignore[attr-defined]


def test_wear_lies_once_over_all_the_asphalt_of_a_level_and_above_it() -> None:
    made = Map()
    for i in range(20):
        made.way([(-90, -90 + i * 9), (90, -90 + i * 9)], highway="residential", name=f"s{i}")
    scene = built(made, BuilderOptions(wear=0.6, pixel_m=0.05))
    found = layers(scene)
    asphalt = [i for i, x in enumerate(found) if x["name"].startswith("road_asphalt")]
    assert len(asphalt) > 2
    for kind in ("patches", "cracks"):
        wear = [i for i, x in enumerate(found) if x["name"].startswith(kind)]
        assert len(wear) == 1
        assert wear[0] > max(asphalt)
        lines = sum(len(m.get("lines", [])) for m in found[wear[0]]["masks"])
        assert lines == sum(_lines(found[i]) for i in asphalt) == 20


def test_pavements_are_labelled_pavement_and_drawn_street_by_street() -> None:
    made = Map()
    for i in range(14):
        made.way([(-90, -90 + i * 13), (90, -90 + i * 13)], highway="residential",
                 name=f"s{i}", sidewalk="both")  # fmt: skip
    paved = [x for x in layers(built(made)) if x["name"].startswith("pavements")]
    assert len(paved) > 1
    assert {x["semantic_class"] for x in paved} == {"pavement"}


def test_each_mapped_area_draws_its_own_surface() -> None:
    made = Map()
    for i in range(12):
        x = -95 + i * 16
        made.box(x, -10, x + 10, 10, amenity="parking", surface="asphalt")
    found = [x["material"] for x in layers(built(made)) if x["name"].startswith("parking")]
    assert len(set(found)) > 1


def test_setts_are_four_parts_stone_and_one_part_joint() -> None:
    made = Map()
    made.way([(-90, 0), (90, 0)], highway="residential", surface="sett")
    road = next(x for x in layers(built(made)) if x["name"].startswith("road_cobble"))
    assert [p["share"] for p in road["blend"]] == pytest.approx([0.8, 0.2], abs=1e-9)


@pytest.mark.parametrize("shape", ["road", "area"])
def test_a_drawn_variant_still_counts_as_paving(shape: str) -> None:
    """A kerb lies where mapped grass meets paving: only if the paving is known by family."""
    for seed in (1, 2, 3):
        made = Map()
        made.box(-40, 3, 40, 30, landuse="grass")
        if shape == "road":
            made.way([(-40, 0), (40, 0)], highway="residential", surface="asphalt", width="6")
        else:
            made.box(-40, -20, 40, 3, amenity="parking", surface="asphalt")
        scene = built(made, seed=seed)
        assert any(x["name"].startswith("kerbs") for x in layers(scene))


def test_a_street_split_into_ways_keeps_one_surface_and_a_junction_ends_the_run() -> None:
    made = Map()
    corners = [-90, -60, -30, 0, 30, 60, 90]
    for a, b in itertools.pairwise(corners):
        made.way([(a, 0), (b, 0)], highway="residential")
    for seed in (1, 2, 3, 4):
        found = [x for x in layers(built(made, seed=seed)) if x["name"].startswith("road_")]
        assert len(found) == 1
