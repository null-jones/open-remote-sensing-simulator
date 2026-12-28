"""WP-1.13j, review finding B2b: a labelled dataset needs a surface group for every material a
recipe can write."""

from pathlib import Path

import pytest
from tests.scene.recipes.fake_library import make_library

from orss.factory.labels import SURFACES, surface_index
from orss.scene.recipes import _common, car_park, container_terminal, lawn
from orss.scene.recipes.assets import AssetLibrary

LAYOUTS = ("blocks", "angled", "l_shape", "ring", "strip", "roadside")


@pytest.fixture(scope="module")
def library(tmp_path_factory: pytest.TempPathFactory) -> AssetLibrary:
    return AssetLibrary.open([make_library(tmp_path_factory.mktemp("lib") / "lib")])


def _materials(document: dict) -> set[str]:  # type: ignore[type-arg]
    return {n for n, m in document["materials"].items() if m.get("type") != "layered"}


@pytest.mark.parametrize("spectra", ["natural", "illustrative", "measured"])
def test_wp113j_b2b_every_material_of_every_recipe_has_a_surface_group(
    spectra: str, library: AssetLibrary, tmp_path: Path
) -> None:
    names: set[str] = set()
    for seed in (1, 2, 3):
        for given in (None, library):
            common = {"spectra": spectra, "seed": seed, "condition": 1.0, "glossy": seed == 2}
            names |= _materials(lawn(given, **common))
            names |= _materials(car_park(given, bays=20, **common))
            names |= _materials(car_park(given, bays=20, car_paint="coated", **common))
            for layout in LAYOUTS:
                names |= _materials(car_park(given, layout=layout, bays=40, **common))
    ungrouped = []
    for name in sorted(names):
        try:
            surface_index(name)
        except Exception:
            ungrouped.append(name)
    assert ungrouped == []


@pytest.mark.parametrize("spectra", ["natural", "illustrative"])
def test_cr1_coated_materials_count_as_the_paint_they_coat(
    spectra: str, library: AssetLibrary
) -> None:
    documents = [
        car_park(library, bays=20, spectra=spectra, car_paint="coated", seed=1),
        container_terminal(library, spectra=spectra, car_paint="coated", seed=1),
    ]
    coated = {n for d in documents for n in _materials(d) if n.endswith("_coated")}
    assert coated
    for name in sorted(coated):
        assert surface_index(name) == surface_index(name.removesuffix("_coated")), name


def test_wp113j_b2b_every_role_a_class_can_be_named_for_has_a_surface_group() -> None:
    # with ``classes`` the material takes the role's own name
    for role in {*_common._ILLUSTRATIVE, *_common._MATTE, *_common.GLOSSY}:
        assert SURFACES[surface_index(role)]


@pytest.mark.parametrize(
    ("name", "surface"),
    [
        ("illustrative_asphalt_binder", "asphalt"),
        ("asphalt_dark", "asphalt"),
        ("illustrative_footway_concrete", "concrete"),
        ("illustrative_slab_darker", "concrete"),
        ("illustrative_turf_pale", "grass"),
        ("house_roof_tile_2", "roof"),
        ("illustrative_roof_bitumenpatch_asphalt", "roof"),
        ("home_wall_3", "other"),
        ("plant_needles", "foliage"),
    ],
)
def test_wp113j_b2b_names_count_as_what_they_are(name: str, surface: str) -> None:
    assert SURFACES[surface_index(name)] == surface
