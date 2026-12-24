"""WP-1.13j, review finding B1: no recipe may brighten a measured spectrum past reflectance 1.

A run draws one spectrum of a class by its seed, and refuses the scene if the brightest point
of its mottle takes it above 1. So every spectrum of every class the recipes draw must fit.
"""

from collections.abc import Iterator

import numpy as np
import pytest
from tests.scene.recipes.helpers import spec_of

from orss.scene.layered import compile_scene
from orss.scene.recipes import car_park, lawn
from orss.scene.scatter import expand_scatter

MOST = 0.95
"""The margin left under reflectance 1."""

# The largest reflectance at any wavelength of any spectrum of each class or listed spectrum,
# from the starter pack of OpenSpecLib v0.3.0 (checked against it by the external test below).
LARGEST = {
    "metal.painted": 0.527,
    "pavement.concrete": 0.519,
    "roof.asphalt_shingle": 0.207,
    "soil.dry.loam": 0.541,
    "soil.dry.sandy_loam": 0.529,
    "surface.dry_grassland": 0.482,
    "surface.lawn": 0.481,
    "surface.pasture": 0.497,
    "vegetation.dry_litter": 0.683,
    "vegetation.leaf_broadleaf": 0.495,
    "wall.brick": 0.705,
    "ecostress:soil.mollisol.argiustoll.none.all.90p128s.jhu.becknic": 0.509,
    "slum:A001_sw": 0.259,
    "slum:A002_sw": 0.202,
    "slum:A004_sw": 0.252,
    "slum:A005_sw": 0.241,
    "slum:A006_sw": 0.163,
    "slum:A008_sw": 0.159,
    "slum:A009_sw": 0.112,
    "slum:A010_sw": 0.132,
    "slum:R006_sw": 0.148,
    "slum:R012_sw": 0.217,
    "slum:R013_sw": 0.238,
    # the spectra of the sets of open_ground (WP-1.13p-2)
    "ecosis:5b9931c0a78fc802388fd418": 0.426,
    "ecosis:5b9931c0a78fc802388fd41a": 0.482,
    "ecosis:5b9931c0a78fc802388fd41b": 0.449,
    "ecosis:5b9931c9a78fc802388fd4f2": 0.393,
    "ecosis:5b9931c9a78fc802388fd4f4": 0.385,
    "ecosis:5b9931cda78fc802388fd556": 0.352,
    "ecosis:5b9931cda78fc802388fd558": 0.357,
    "ecosis:5b9931cda78fc802388fd559": 0.370,
    "ecosis:5b9931cda78fc802388fd55a": 0.346,
    "ecosis:5b9931cea78fc802388fd577": 0.363,
    "ecosis:5b9931cea78fc802388fd578": 0.431,
    "ecosis:5b9931d5a78fc802388fd614": 0.453,
    "ecosis:5b9931d6a78fc802388fd617": 0.461,
    "ecosis:5b9931dba78fc802388fd699": 0.419,
    "ecosis:5b9931dba78fc802388fd69b": 0.425,
    "ecosis:5b9931dba78fc802388fd69d": 0.481,
    "ecosis:5b9931dba78fc802388fd69e": 0.373,
    "ecosis:651b4b729dbf0368356163e1": 0.472,
    "ecostress:nonphotosyntheticvegetation.leaves.none.none.vswir.ll-2-89z.ucsb.asd": 0.628,
    "ecostress:soil.alfisol.haplustalf.none.all.87p3468.jhu.becknic": 0.472,
    "ecostress:soil.inceptisol.xerumbrept.none.all.87p325.jhu.becknic": 0.350,
    "ecostress:soil.mollisol.haplustall.none.all.85p4569.jhu.becknic": 0.470,
    "usgs_splib07:splib07a_Grass_AETR70_CA01-AETR-2_NPV_ASDFRa_AREF": 0.301,
    "usgs_splib07:splib07a_Grass_AETR95_CA01-AETR-1_NPV_ASDFRa_AREF": 0.307,
    "usgs_splib07:splib07a_Grass_CA01-TACA-1_meadow_NPV_ASDFRa_AREF": 0.482,
    "usgs_splib07:splib07a_Grass_Golden_Dry_GDS480_ASDFRa_AREF": 0.371,
}


def _drawn() -> Iterator[tuple[str, float]]:
    """``(class or spectrum id, brightness factor)`` of every library material of the recipes."""
    for condition in (0.0, 0.3, 0.5, 1.0):
        for spectra in ("natural", "measured"):
            common = {"condition": condition, "spectra": spectra}
            for document in (
                lawn(**common),
                car_park(bays=20, **common),
                car_park(bays=30, layout="blocks", **common),
                car_park(bays=20, layout="roadside", **common),
            ):
                for m in compile_scene(expand_scatter(spec_of(document))).materials:
                    if key := getattr(m.spectrum, "class_id", None):
                        yield key, m.factor
                    for spectrum in getattr(m.spectrum, "spectrum_ids", None) or ():
                        yield spectrum, m.factor


@pytest.fixture(scope="module")
def drawn() -> dict[str, float]:
    """The largest factor each class or spectrum is drawn with."""
    most: dict[str, float] = {}
    for key, factor in _drawn():
        most[key] = max(factor, most.get(key, 0.0))
    return most


def test_wp113j_b1_no_recipe_brightens_a_spectrum_past_one(drawn: dict[str, float]) -> None:
    over = {k: round(f * LARGEST[k], 3) for k, f in drawn.items() if f * LARGEST[k] > MOST}
    assert over == {}


@pytest.mark.external
def test_wp113j_b1_the_largest_reflectances_are_those_of_the_pack(
    drawn: dict[str, float],
) -> None:
    from orss.services.pack_cache import cached_starter_pack

    pack = cached_starter_pack()
    for key, factor in drawn.items():
        largest = max(
            float(np.nanmax(values))
            for record, values in zip(pack.records, pack.values, strict=True)
            if key in (record.spectrum_id, record.class_name)
            or record.class_name.startswith(f"{key}.")
        )
        assert largest <= LARGEST[key] + 0.0006, key  # recorded to three places
        assert factor * largest <= MOST, key
