"""Which measured spectrum each road, pavement and paved or bare area of a map scene has.

A surface *family* (asphalt, concrete, concrete_paver, ...) is a set of measured spectra of the
starter pack with a share each, standing for the ages and conditions of surfaces in use. One is
drawn per road (by its name, else its way id), per mapped area and per layer of assumed ground,
from the scene seed. The shares and what they rest on are in
``docs/science/paving-survey.md``; ``tests/services/osm_scene/test_paving_external.py``
recomputes the figures there from the pack.

A person can name a family's material instead (``BuilderOptions.materials``).
"""

import hashlib
from collections import Counter
from collections.abc import Mapping
from typing import NamedTuple

import numpy as np


class Variant(NamedTuple):
    spectrum_id: str
    share: float
    state: str


_SLUM = "slum:"
_USGS = "usgs_splib07:splib07a_"
_ECO = "ecostress:"
_GRANITE_H1 = "rock.igneous.felsic.solid.all.granite_h1.jhu.becknic"
_LIME = "rock.sedimentary.limestone.solid.vswir.ward{}.jpl.perkin"
_SOIL = "soil.{}.none.all.{}.jhu.becknic"

FAMILIES: dict[str, dict[str, Variant]] = {
    # new 15 %, worn 65 %, old 20 %: no spectrum of new road asphalt exists, the darkest stands in
    "asphalt": {
        "asphalt_a009": Variant(f"{_SLUM}A009_sw", 0.15, "new (darkest measured)"),
        "asphalt_a006": Variant(f"{_SLUM}A006_sw", 0.1625, "worn"),
        "asphalt_a008": Variant(f"{_SLUM}A008_sw", 0.1625, "worn"),
        "asphalt_a010": Variant(f"{_SLUM}A010_sw", 0.1625, "worn"),
        "asphalt_gds376": Variant(f"{_USGS}Asphalt_GDS376_Blck_Road_old_ASDFRa_AREF", 0.1625,
                                  "worn"),
        "asphalt_a002": Variant(f"{_SLUM}A002_sw", 0.2 / 3, "old, stone showing"),
        "asphalt_a004": Variant(f"{_SLUM}A004_sw", 0.2 / 3, "old, stone showing"),
        "asphalt_a005": Variant(f"{_SLUM}A005_sw", 0.2 / 3, "old, stone showing"),
    },
    "concrete": {
        "concrete_c002": Variant(f"{_SLUM}C002_sw", 0.5, "new"),
        "concrete_c008": Variant(f"{_SLUM}C008_sw", 0.5, "weathered, rough"),
    },
    # paving stones of concrete and fired brick, as laid in towns
    "concrete_paver": {
        "paver_c008": Variant(f"{_SLUM}C008_sw", 0.35, "weathered slab"),
        "paver_c002": Variant(f"{_SLUM}C002_sw", 0.15, "new slab"),
        "paver_b005": Variant(f"{_SLUM}B005_sw", 0.2, "weathered red block"),
        "paver_dark_brick": Variant(f"{_USGS}Brick_GDS355_Paving_Dk_Gry_ASDFRa_AREF", 0.15,
                                    "dark grey paving brick"),
        "paver_brown_brick": Variant(f"{_USGS}Brick_GDS348_Pave_DkBrwngrey_ASDFRa_AREF", 0.15,
                                     "dark brown paving brick"),
    },
    "brick_paver": {
        f"brick_paver_{name}": Variant(f"{_USGS}Brick_{suffix}_ASDFRa_AREF", 0.25, "paving brick")
        for name, suffix in (
            ("tan", "GDS347_Paving_Tan"), ("brown", "GDS348_Pave_DkBrwngrey"),
            ("red", "GDS349_Paving_Red"), ("grey", "GDS355_Paving_Dk_Gry"),
        )
    },
    # setts: dark to middle grey stone, never the pale granites; a fifth of each is joint dirt
    "cobble": {
        "cobble_granite": Variant(f"{_ECO}{_GRANITE_H1}", 0.25, "grey granite"),
        "cobble_ward13": Variant(f"{_ECO}rock.igneous.felsic.solid.vswir.ward13.jpl.perkin",
                                 0.25, "grey granite"),
        "cobble_lime69": Variant(f"{_ECO}{_LIME.format(69)}", 0.25, "dark grey stone"),
        "cobble_lime71": Variant(f"{_ECO}{_LIME.format(71)}", 0.25, "grey stone"),
    },
    # soil in use is darker than most dry laboratory samples: only the darkest is near it
    "soil": {
        "soil_brown": Variant(f"{_ECO}{_SOIL.format('inceptisol.xerumbrept', '87p325')}", 1.0,
                              "dry, brown"),
    },
    "loam": {
        "loam_grey": Variant(f"{_ECO}{_SOIL.format('mollisol.argiustoll', '90p128s')}", 0.5,
                             "dry"),
        "loam_dark": Variant(f"{_ECO}{_SOIL.format('mollisol.haplustall', '85p4569')}", 0.5,
                             "dry, dark"),
    },
}  # fmt: skip

SPECTRA: dict[str, str] = {
    name: variant.spectrum_id for family in FAMILIES.values() for name, variant in family.items()
}
_FAMILY_OF = {name: family for family, variants in FAMILIES.items() for name in variants}
JOINTED = "cobble"
"""The family whose surface is stones with dirt in the joints."""
JOINT_SHARE = 0.2
_STREAM = 0x50A7E


def family_of(role: str) -> str:
    """The family a variant belongs to; any other role is its own."""
    return _FAMILY_OF.get(role, role)


def draw(seed: int, family: str, key: str) -> str:
    """The variant of ``family`` for the surface called ``key``; other roles as they are.

    The same seed, family and key give the same variant, whatever else the scene holds.
    """
    variants = FAMILIES.get(family)
    if variants is None:
        return family
    digest = hashlib.sha256(f"{family}\0{key}".encode()).digest()
    words = [int.from_bytes(digest[i : i + 4], "little") for i in range(0, 16, 4)]
    rng = np.random.default_rng(np.random.SeedSequence([seed, _STREAM, *words]))
    shares = np.array([v.share for v in variants.values()])
    return str(rng.choice(list(variants), p=shares / shares.sum()))


def fewer(used: Mapping[str, tuple[int, float]], over: int) -> dict[str, str]:
    """Which variants to merge away so that about ``over`` layers are saved: the least painted
    first, each into the most painted of its family, never the last of a family.

    ``used`` gives each variant of a scene's ground as ``(layers painted with it, painted
    m2)``. Returns ``{merged variant: the variant it is painted as}``, empty when nothing is
    left to merge. A tie is settled by the name, so the answer depends on nothing else.
    """
    left = Counter(family_of(name) for name in used)
    gone: list[str] = []
    for name in sorted(used, key=lambda n: (used[n][1], n)):
        if over <= 0:
            break
        family = family_of(name)
        if left[family] > 1:
            left[family] -= 1
            gone.append(name)
            over -= used[name][0]
    kept = sorted(set(used) - set(gone), key=lambda n: (-used[n][1], n))
    most = {family_of(name): name for name in reversed(kept)}
    return {name: most[family_of(name)] for name in gone}
