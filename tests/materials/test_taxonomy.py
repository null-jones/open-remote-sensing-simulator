"""The shipped taxonomy and class rules (WP-2.0b): structure, and the states each rule refuses."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from tests.materials.synthetic import write_collection

from orss.core import SpectralGrid
from orss.errors import InvalidBuildRequestError, InvalidSelectionError, UnknownMaterialClassError
from orss.materials import (
    ClassRule,
    SpectrumFacts,
    assign_class,
    build_pack,
    load_class_rules,
    load_taxonomy,
)
from orss.materials.taxonomy import parse_class_rules, parse_taxonomy

SOLID = "A rock. Original ASTER Spectral Library name was x.rock.igneous.felsic.solid.g.txt"
POWDER = "Powder. Original ASTER Spectral Library name was x.rock.igneous.felsic.fine.g.txt"


def bound(category: str, material: str, **facts: Any) -> str:
    return assign_class(load_class_rules(), SpectrumFacts(category, material, **facts))


def test_taxonomy_scales_and_physical_models() -> None:
    classes = load_taxonomy().classes
    surfaces = [n for n in classes if n.startswith("surface.")]
    assert surfaces
    assert all(classes[n].scale == "canopy" for n in surfaces)
    assert all(c.scale == "sample" for n, c in classes.items() if n not in surfaces)
    assert classes["water.clear"].model == "water"
    assert classes["glass.window"].model == "glass"
    assert classes["vegetation.leaf_grass"].transmittance_required


def test_no_rule_binds_a_physical_class() -> None:
    taxonomy = load_taxonomy()
    for rule in load_class_rules():
        assert taxonomy.classes[rule.class_name].model == "reflectance"


@pytest.mark.parametrize(
    ("category", "material", "facts", "expected"),
    [
        # canopy and image pixels go to surface classes, samples do not
        ("vegetation", "Lawn", {"scale": "canopy"}, "surface.lawn"),
        ("vegetation", "Lawn", {"scale": "sample"}, "vegetation"),
        (
            "vegetation",
            "Corn",
            {"collection_id": "ghisa", "extra": {"growth_stage": "Late"}},
            "surface.crop_field.corn",
        ),
        (
            "vegetation",
            "Corn",
            {"collection_id": "ghisa", "extra": {"growth_stage": "Harvest"}},
            "vegetation",
        ),
        # leaf clip is a leaf; a piled spectrometer target (USGS) is not
        (
            "vegetation",
            "avocado",
            {"collection_id": "ecosis", "measurement_foreoptic": "leaf clip"},
            "vegetation.leaf_broadleaf",
        ),
        ("vegetation", "Quercus rubra", {"collection_id": "usgs_splib07"}, "vegetation"),
        # ground litter (benchtop probe) is not litter
        (
            "npv",
            "Quercus alba",
            {"collection_id": "ecosis", "measurement_foreoptic": "benchtop reflectance probe"},
            "npv",
        ),
        # powder is not rock
        (
            "rock",
            "Granite",
            {"collection_id": "ecostress", "sample_description": SOLID},
            "rock.granite",
        ),
        (
            "rock",
            "Granite",
            {"collection_id": "ecostress", "sample_description": POWDER},
            "rock",
        ),
        ("soil", "Brown interior moist sandy loam", {"collection_id": "ecostress"}, "soil"),
        ("soil", "White gypsum dune sand.", {"collection_id": "ecostress"}, "soil"),
        ("soil", "Brown sandy loam", {"collection_id": "ecostress"}, "soil.dry.sandy_loam"),
        ("soil", "Brown clay loam", {"collection_id": "ecostress"}, "soil.dry.clay"),
        # glossy: biconical collections only
        ("man_made", "Metal with paint", {"collection_id": "slum"}, "metal.painted"),
        ("man_made", "Metal with paint", {"collection_id": "ecostress"}, "man_made"),
        # WP-2.0d: the state the name gives decides; other states are left unbound
        (
            "man_made",
            "Wood Beam",
            {"collection_id": "usgs_splib07", "name": "Wood Beam GDS363_Nw_Pine_2X4"},
            "timber.new",
        ),
        (
            "man_made",
            "Cedar Shake",
            {"collection_id": "usgs_splib07", "name": "Cedar Shake GDS357_Fresh"},
            "timber.new",
        ),
        (
            "man_made",
            "Cedar Shake",
            {"collection_id": "usgs_splib07", "name": "Cedar Shake GDS361_HiWeather"},
            "timber.weathered",
        ),
        (
            "man_made",
            "Cedar Shake",
            {"collection_id": "usgs_splib07", "name": "Cedar Shake GDS360_H_Weamoss"},
            "man_made",
        ),
        (
            "soil",
            "Sand",
            {"collection_id": "usgs_splib07", "name": "Sand DWO-3-DEL2ar1_no_oil"},
            "sand.dry",
        ),
        (
            "soil",
            "Sand",
            {"collection_id": "usgs_splib07", "name": "Sand DWO-3-DEL2ar2_wet_noOil"},
            "sand.wet",
        ),
        (
            "soil",
            "Sand",
            {"collection_id": "usgs_splib07", "name": "Sand GrndIsle1_no_oil"},
            "soil",
        ),
        (
            "snow_ice",
            "Melting snow",
            {"collection_id": "usgs_splib07", "name": "Melting snow mSnw09_(slush)"},
            "snow.slush",
        ),
        (
            "snow_ice",
            "Melting snow",
            {"collection_id": "usgs_splib07", "name": "Melting snow mSnw01a"},
            "snow.aged",
        ),
        (
            "mixture",
            "Melting snow",
            {"collection_id": "usgs_splib07", "name": "Melting snow mSnw01a+0.5_veg"},
            "mixture",
        ),
        (
            "snow_ice",
            "Melting snow",
            {"collection_id": "usgs_splib07", "name": "Melting snow mSnw16_(slush)"},
            "snow_ice",
        ),
        (
            "man_made",
            "Plastic Pipe",
            {"collection_id": "usgs_splib07", "name": "Plastic Pipe GDS342_Black"},
            "polymer.black_plastic",
        ),
        (
            "man_made",
            "Plastic Pipe",
            {"collection_id": "usgs_splib07", "name": "Plastic Pipe GDS344_Blue"},
            "man_made",
        ),
        (
            "man_made",
            "Fiberglass",
            {"collection_id": "usgs_splib07", "name": "Fiberglass GDS335_Wh_Roofing"},
            "polymer.grp_white",
        ),
        (
            "man_made",
            "Fiberglass",
            {"collection_id": "usgs_splib07", "name": "Fiberglass GDS336_Grn_Roofng"},
            "man_made",
        ),
        (
            "man_made",
            "Iron",
            {"collection_id": "slum", "sample_description": "Metal: Iron. Colour: Black."},
            "metal.black_iron",
        ),
        ("man_made", "Iron", {"collection_id": "slum"}, "man_made"),
        # bare metals are physical models: nothing is bound to them
        ("man_made", "Aluminium", {"collection_id": "slum"}, "man_made"),
        # a needle or grass leaf is an integrating-sphere measurement, not a leaf clip
        (
            "vegetation",
            "Pinus strobus",
            {"collection_id": "ecosis", "measurement_foreoptic": "integrating sphere"},
            "vegetation.leaf_needle",
        ),
        ("vegetation", "Pinus strobus", {"collection_id": "ecostress"}, "vegetation"),
        # ground cover
        (
            "vegetation",
            "kikuyugrass",
            {"collection_id": "ecosis", "scale": "canopy"},
            "surface.lawn",
        ),
        # HDPE: dry and covering the view
        (
            "man_made",
            "HDPE manufactured plate",
            {
                "collection_id": "madlib",
                "extra": {
                    "polymer_type": "HDPE",
                    "aqueous_state": "Dry",
                    "object_type": "ManufacturedPlate",
                },
            },
            "polymer.hdpe",
        ),
        (
            "man_made",
            "HDPE manufactured plate",
            {
                "collection_id": "madlib",
                "extra": {
                    "polymer_type": "HDPE",
                    "aqueous_state": "Submerged",
                    "object_type": "ManufacturedPlate",
                },
            },
            "man_made",
        ),
        (
            "man_made",
            "Plastic HDPE",
            {"collection_id": "usgs_splib07", "name": "Plastic HDPE GDS400_WhTrnslu"},
            "man_made",
        ),
    ],
)
def test_rules_assign_and_refuse(
    category: str, material: str, facts: dict[str, Any], expected: str
) -> None:
    assert bound(category, material, **facts) == expected


def _rules(**override: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "schema_version": "1.0.0",
        "version": 1,
        "rules": [{"class_name": "rock.granite", "name_patterns": ["x"]}],
    }
    data.update(override)
    return data


@pytest.mark.parametrize(
    ("override", "field"),
    [
        ({"version": 2}, "version"),
        ({"rules": [{"class_name": "rock.marble", "name_patterns": ["x"]}]}, "class_name"),
        ({"rules": [{"class_name": "water.clear", "name_patterns": ["x"]}]}, "physical water"),
        ({"rules": [{"class_name": "rock.granite", "nmae": ["x"]}]}, "nmae"),
    ],
)
def test_bad_rule_file_names_the_problem(override: dict[str, Any], field: str) -> None:
    with pytest.raises(InvalidBuildRequestError, match=field):
        parse_class_rules(_rules(**override), load_taxonomy())


def test_bad_taxonomy_names_the_field() -> None:
    data = yaml.safe_load("{schema_version: '1.0.0', version: 1, classes: {a: {description: d}}}")
    with pytest.raises(InvalidBuildRequestError, match="transmittance_required"):
        parse_taxonomy(data)


def test_bare_metals_are_physical_models_that_cannot_be_a_diffuse_albedo(tmp_path: Path) -> None:
    classes = load_taxonomy().classes
    for name in ("metal.bare_aluminium", "metal.galvanised_steel", "roof.metal_sheet"):
        assert classes[name].model == "metal"
        assert classes[name].glossy
    path = write_collection(tmp_path / "synth.parquet")
    grid = SpectralGrid.regular(400.0, 2500.0, 50.0)
    rule = ClassRule("metal.bare_aluminium", name_patterns=("*",))
    with pytest.raises(InvalidSelectionError, match="optical constants"):
        build_pack([path], grid, class_rules=[rule])
    with pytest.raises(UnknownMaterialClassError, match="physical metal model"):
        build_pack([path], grid).members("metal.bare_aluminium")
