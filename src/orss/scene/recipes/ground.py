"""``open_ground``: grass as one ramp of measured spectra with a grain of single leaves.

Lawns, meadows and verges are one pattern (docs/development/design/open-ground.md): a ``ramp``
from the greenest grass through thin and dry grass to bare soil, and over it single green
leaves. Five settings say how it looks: ``kind``, ``condition``, ``wetness``, ``mowing`` and
``season``; the seed picks the set of spectra and the pattern.

**Sets of spectra.** A ramp needs spectra that belong together: two draws of one class can
make the "thin" grass greener than the "lush" one beside it. So each (kind, season) has three
named sets of spectra of the starter pack, the pack every installation has, and each set keeps
to :data:`SET_RULES` (checked against the pack in ``tests/scene/recipes/test_open_ground.py``).
A scene whose pack lacks one of them is refused naming it, so a set is never replaced by a
flat surface in silence. ``spectra='illustrative'`` uses the hand-drawn spectra instead, and a
role bound with ``classes`` takes its class.

The shares, scales and the sets are the author's choice, fitted to nothing: the bounds they
keep are the design note's.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from orss.scene.recipes._common import Document, Materials, curve, stream

Kind = Literal["lawn", "meadow", "verge"]
Season = Literal["spring", "summer", "drought", "autumn"]
Mowing = Literal["none", "meadow", "lawn"]

SET_RULES: Mapping[str, float] = MappingProxyType(
    {
        "lush_thin_ndvi": 0.07,  # NDVI of lush above thin by at least this
        "thin_dry_ndvi": 0.25,  # and of thin above either dry spectrum
        "thin_red": 1.4,  # red of thin over lush, at least this ratio
        "dry_red": 1.35,  # red of either dry spectrum over thin
        "dry_pair_red": 1.1,  # the two dry spectra differ in red by this ratio
        "nir_slack": 0.02,  # no dry spectrum brighter in NIR than lush plus this
    }
)
"""How much the spectra of a set differ. Red is the mean reflectance over 640 to 680 nm, NIR
over 830 to 880 nm."""


@dataclass(frozen=True)
class SpectrumSet:
    """The spectra of one ramp, ids of the starter pack."""

    lush: str
    thin: str
    dry: str
    thatch: str
    """A second dry spectrum: dry places are not of one hue. ``dry`` is a dull brown-grey grass and
    ``thatch`` a golden one, in most sets."""
    soil: str


def _field(name: str) -> str:
    return f"ecosis:{name}"


_USGS = "usgs_splib07:splib07a_Grass_"
# lush, vivid (NDVI 0.81 to 0.85)
_L1 = _field("5b9931c0a78fc802388fd418")
_L2 = _field("5b9931c0a78fc802388fd41a")
_L3 = _field("5b9931c0a78fc802388fd41b")
# lush, medium (NDVI 0.70 to 0.77)
_M1 = _field("5b9931dba78fc802388fd69d")
_M2 = _field("5b9931dba78fc802388fd699")
_M3 = _field("5b9931dba78fc802388fd69b")
_M4 = _field("5b9931d6a78fc802388fd617")
_M5 = _field("5b9931dba78fc802388fd69e")
# thin (NDVI 0.53 to 0.67)
_T1 = _field("5b9931cea78fc802388fd577")
_T2 = _field("5b9931cea78fc802388fd578")
_T3 = _field("5b9931d5a78fc802388fd614")
_T4 = _field("5b9931cda78fc802388fd558")
_T5 = _field("5b9931cda78fc802388fd559")
_T6 = _field("5b9931cda78fc802388fd55a")
_T7 = _field("5b9931c9a78fc802388fd4f2")
_T8 = _field("5b9931c9a78fc802388fd4f4")
_T9 = _field("5b9931cda78fc802388fd556")
# dry grass and litter
_STRAW = f"{_USGS}CA01-TACA-1_meadow_NPV_ASDFRa_AREF"
_GOLD = f"{_USGS}Golden_Dry_GDS480_ASDFRa_AREF"
_BROWN = f"{_USGS}AETR70_CA01-AETR-2_NPV_ASDFRa_AREF"
_DULL = f"{_USGS}AETR95_CA01-AETR-1_NPV_ASDFRa_AREF"
_LEAVES = "ecostress:nonphotosyntheticvegetation.leaves.none.none.vswir.ll-2-89z.ucsb.asd"
# soils
_SOIL1 = "ecostress:soil.mollisol.argiustoll.none.all.90p128s.jhu.becknic"
_SOIL2 = "ecostress:soil.mollisol.haplustall.none.all.85p4569.jhu.becknic"
_SOIL3 = "ecostress:soil.inceptisol.xerumbrept.none.all.87p325.jhu.becknic"
_SOIL4 = "ecostress:soil.alfisol.haplustalf.none.all.87p3468.jhu.becknic"

GRAIN_LEAF = "ecosis:651b4b729dbf0368356163e1"
"""The single green leaves over the ramp (a grass leaf, CABO): they change green and red and
hardly near-infrared."""


def _sets(*rows: tuple[str, str, str, str, str]) -> tuple[SpectrumSet, ...]:
    return tuple(SpectrumSet(*row) for row in rows)


SETS: Mapping[tuple[str, str], tuple[SpectrumSet, ...]] = MappingProxyType(
    {
        ("lawn", "spring"): _sets(
            (_L1, _T1, _DULL, _STRAW, _SOIL1),
            (_L2, _T3, _BROWN, _GOLD, _SOIL2),
            (_L3, _T2, _BROWN, _STRAW, _SOIL3),
        ),
        ("lawn", "summer"): _sets(
            (_M3, _T7, _DULL, _STRAW, _SOIL1),
            (_M2, _T9, _BROWN, _GOLD, _SOIL2),
            (_M1, _T7, _BROWN, _STRAW, _SOIL4),
        ),
        ("lawn", "drought"): _sets(
            (_M4, _T7, _DULL, _STRAW, _SOIL4),
            (_M3, _T8, _BROWN, _STRAW, _SOIL1),
            (_M2, _T9, _BROWN, _GOLD, _SOIL2),
        ),
        ("lawn", "autumn"): _sets(
            (_M4, _T7, _BROWN, _GOLD, _SOIL2),
            (_M1, _T3, _LEAVES, _GOLD, _SOIL3),
            (_M2, _T9, _DULL, _STRAW, _SOIL1),
        ),
        ("meadow", "spring"): _sets(
            (_M1, _T8, _DULL, _STRAW, _SOIL1),
            (_M2, _T3, _BROWN, _GOLD, _SOIL3),
            (_L2, _T2, _BROWN, _STRAW, _SOIL2),
        ),
        ("meadow", "summer"): _sets(
            (_M1, _T7, _DULL, _STRAW, _SOIL1),
            (_M2, _T9, _BROWN, _GOLD, _SOIL2),
            (_M3, _T8, _BROWN, _STRAW, _SOIL4),
        ),
        ("meadow", "drought"): _sets(
            (_M5, _T5, _BROWN, _GOLD, _SOIL4),
            (_M3, _T7, _DULL, _STRAW, _SOIL1),
            (_M4, _T7, _BROWN, _GOLD, _SOIL2),
        ),
        ("meadow", "autumn"): _sets(
            (_M2, _T7, _BROWN, _GOLD, _SOIL3),
            (_M3, _T8, _DULL, _STRAW, _SOIL1),
            (_M4, _T7, _BROWN, _GOLD, _SOIL2),
        ),
        ("verge", "spring"): _sets(
            (_L3, _T3, _BROWN, _STRAW, _SOIL1),
            (_M1, _T7, _BROWN, _GOLD, _SOIL2),
            (_L1, _T4, _DULL, _STRAW, _SOIL4),
        ),
        ("verge", "summer"): _sets(
            (_M3, _T8, _DULL, _STRAW, _SOIL1),
            (_M1, _T3, _BROWN, _GOLD, _SOIL2),
            (_M2, _T9, _BROWN, _STRAW, _SOIL3),
        ),
        ("verge", "drought"): _sets(
            (_M2, _T8, _DULL, _STRAW, _SOIL4),
            (_M4, _T7, _BROWN, _GOLD, _SOIL1),
            (_M5, _T6, _BROWN, _GOLD, _SOIL2),
        ),
        ("verge", "autumn"): _sets(
            (_M4, _T7, _BROWN, _STRAW, _SOIL2),
            (_M1, _T3, _LEAVES, _GOLD, _SOIL1),
            (_M2, _T9, _BROWN, _GOLD, _SOIL3),
        ),
    }
)
"""Three sets for each kind and season."""

_SCALES_M: Mapping[str, list[float]] = MappingProxyType(
    {
        "lawn": [48.0, 16.0, 0.5],
        "meadow": [64.0, 20.0, 6.0, 2.0, 0.6],
        "verge": [44.0, 13.0, 1.0, 0.3],
    }
)
_STRETCH: Mapping[str, float] = MappingProxyType({"lawn": 4.0, "meadow": 2.5, "none": 1.2})
_LEAF_SHARE: Mapping[str, float] = MappingProxyType({"lawn": 0.12, "meadow": 0.3, "none": 0.3})
_MOWING: Mapping[str, Mowing] = MappingProxyType(
    {"lawn": "lawn", "meadow": "meadow", "verge": "meadow"}
)
# the dry share of the season, against summer
_DRY_SEASON: Mapping[str, float] = MappingProxyType(
    {"spring": 0.4, "summer": 1.0, "drought": 2.2, "autumn": 1.3}
)
_MOST_DRY = 0.75
# the light and shade of the whole ground, one hue (the ramp's brightness): a lawn has broad,
# even tone; rough grass shade between tufts, from a hand's breadth to some metres
_SHADE_SCALES_M: Mapping[str, list[float]] = MappingProxyType(
    {
        "lawn": [41.0, 13.0, 4.3, 1.5, 0.45],
        "meadow": [0.9, 0.45, 0.2, 0.15],
        "verge": [0.9, 0.45, 0.2, 0.15],
    }
)
# The shares at condition 0.5, 1 and 0 of dry grass, thatch, bare soil and thin grass (in the
# green). A lawn is kept: at 0.5 it looks tired, as aerial photographs of pitches do. A meadow and
# a verge are grazed or cut ground, with the spread between pixels of pasture.
_SHARES: Mapping[bool, Mapping[str, tuple[float, float, float]]] = MappingProxyType(
    {
        True: {
            "dry": (0.09, 0.45, 0.0),
            "thatch": (0.03, 0.1, 0.0),
            "soil": (0.02, 0.15, 0.0),
            "thin": (0.3, 0.6, 0.08),
        },
        False: {
            "dry": (0.2, 0.45, 0.0),
            "thatch": (0.05, 0.1, 0.0),
            "soil": (0.04, 0.15, 0.0),
            "thin": (0.4, 0.6, 0.25),
        },
    }
)
_MIX: Mapping[str, tuple[float, float, float]] = MappingProxyType(
    {"lawn": (0.55, 0.4, 0.6), "meadow": (0.55, 0.4, 0.75), "verge": (0.55, 0.4, 0.8)}
)
# how far the patches of a kind wander: (amplitude, size) of the warping, metres. The direction
# of patches and streaks then drifts over the ground instead of ruling it
_DRIFT: Mapping[str, tuple[float, float]] = MappingProxyType(
    {"lawn": (1.0, 40.0), "meadow": (16.0, 190.0), "verge": (13.0, 170.0)}
)
# The structure of rough grass over the ramp, smallest last: (name, role, factor, mean cover,
# scales_m, stretch, strength, spread). A spread gives continuous cover: the broad layers, which
# carry the variation over tens of metres, have no edges. The fine ones are what a picture at
# 0.1 m shows. Tussocks come as a shaded side and, moved towards the sun, a lit top (see
# _details)
_Rough = tuple[str, str, float | None, float, tuple[float, ...], float, float, float]
# tussocks, stems and streaks are mostly light and shade (the ramp's brightness); what they
# change of the mix is little
_TUSSOCKS: tuple[_Rough, ...] = (
    ("tussock_shade", "grass_lush", 0.65, 0.1, (0.8, 0.4, 0.18), 1.0, 0.35, 1.5),
    ("tussocks", "grass_thin", None, 0.1, (0.8, 0.4, 0.18), 1.0, 0.25, 1.5),
    ("stems", "thatch", None, 0.03, (0.45, 0.2), 4.0, 0.3, 1.5),
)
_DRIFTS: tuple[_Rough, ...] = (
    ("drifts", "grass_dry", None, 0.4, (44.0, 17.0), 3.0, 1.0, 0.4),
    ("drifts_soft", "grass_dry", None, 0.4, (44.0, 17.0), 3.0, 0.5, 2.0),
    ("drifts_pale", "thatch", None, 0.08, (61.0, 23.0), 1.6, 0.8, 1.2),
)
_ROUGH: Mapping[str, tuple[_Rough, ...]] = MappingProxyType(
    {
        "meadow": (
            *_DRIFTS,
            ("herbs", "grass_herb", None, 0.4, (55.0, 22.0), 2.5, 0.7, 2.0),
            ("swathes", "thatch", None, 0.18, (4.0, 1.4), 5.0, 0.3, 1.5),
            ("streaks", "grass_lush", 0.72, 0.2, (1.1, 0.45), 7.0, 0.3, 1.5),
            *_TUSSOCKS,
        ),
        "verge": (
            *_DRIFTS,
            ("herbs", "grass_herb", 0.85, 0.3, (55.0, 22.0), 2.5, 0.7, 2.0),
            ("swathes", "thatch", None, 0.14, (4.0, 1.4), 6.0, 0.35, 1.5),
            *_TUSSOCKS,
        ),
    }
)
_BAND_SOFT_M = 5.0
_DENSITY_VARIES = ("herbs",)
_DENSITY_SCALE_M = 40.0
_SHADE_OFFSET_M = (-0.18, 0.32)
"""Where the shaded side of a tussock lies from its top: away from a southern sun."""
_GREY = (0.16, 0.2, 0.11)
_GREY_PASTURE = (0.23, 0.26, 0.18)
"""The variation of brightness (cv) at condition 0.5, 1 and 0."""
_LEAF_SPREAD = 0.7
_ROUGH_LEAF_SHARE = 0.06
_LEAF_SCALES_M = [0.53, 0.23, 0.1]
_ROLES = ("grass_lush", "grass_thin", "grass_dry", "thatch", "soil")


_LARGEST_M = 130.0


def scales_of(kind: Kind, size_m: float | None = None) -> list[float]:
    """The lattice spacings of the ramp for a place whose shorter side is ``size_m``, metres.

    A ramp has its shares only over ground several times its largest spacing, so a small place
    gets a quarter of its side (a 20 m lawn asked for 55 % of lush would otherwise have 23 %,
    standard deviation 0.12 between seeds). Ground of 400 m and more gets a spacing above
    100 m, because real grass still varies at those distances. Measured over 100 seeds with the
    lawn's spacings, the standard deviation of the lush share is 0.007 at 20 m and 50 m and
    0.006 at 200 m. ``None`` is the kind's own spacings, for ground of unknown size.
    """
    base = _SCALES_M[kind]
    if size_m is None:
        return list(base)
    most = base[0] if size_m < 400.0 else min(size_m / 4.0, _LARGEST_M)
    top = round(min(size_m / 4.0, most), 2)
    return [top, *(s for s in base if s < top / 1.5)][:8]


@dataclass(frozen=True)
class OpenGround:
    """What :func:`open_ground` writes.

    Attributes:
        ramp: a ``ramp`` base; add ``name`` and ``masks`` for a layer.
        leaves: a ``noise`` layer of single leaves over it, without masks.
        structure: ``noise`` layers of rough grass (swathes, tussocks, another mix, dry
            stems) that lie between the ramp and the leaves; none for a lawn.
        shares: the mean share of each role in the ramp.
        spectra: the set drawn.
    """

    ramp: Document
    leaves: Document
    shares: Mapping[str, float]
    spectra: SpectrumSet
    structure: tuple[Document, ...] = ()

    def layer(self, name: str, masks: list[Document] | None = None) -> Document:
        """The ramp as a layer of a layered surface."""
        layer = {**self.ramp, "name": name}
        if masks:
            layer["masks"] = masks
        return layer

    def details(
        self,
        prefix: str = "",
        masks: list[Document] | None = None,
        only: tuple[str, ...] | None = None,
    ) -> list[Document]:
        """The structure of rough grass as layers, each named ``prefix`` plus its own name;
        ``only`` those of these names, where a ground cannot afford them all."""
        out = []
        for found in self.structure:
            if only is not None and found["name"] not in only:
                continue
            layer = {**found, "name": prefix + str(found["name"])}
            if masks:
                layer["masks"] = masks
            out.append(layer)
        return out

    def grain(self, name: str, masks: list[Document] | None = None) -> Document:
        """The leaves as a layer."""
        layer = {**self.leaves, "name": name}
        if masks:
            layer["masks"] = masks
        return layer


def shares_of(
    condition: float,
    wetness: float = 0.5,
    season: Season = "summer",
    *,
    thin_share: float | None = None,
    dry: float | None = None,
    thatch: float | None = None,
    soil: float | None = None,
    kind: Kind = "lawn",
) -> dict[str, float]:
    """The mean share of each role in the ramp; the shares add to 1.

    ``dry`` and ``thatch`` (two dry spectra) and ``soil`` are shares of the whole ground;
    ``thin_share`` is the share of thin grass in the rest, the green. Where one is not given it
    follows ``condition``; dry matter and soil also follow ``season`` and ``wetness``. At
    wetness 0.5 in summer, at condition 0.5 and 1: dry 0.20 and 0.45 and thatch 0.05 and 0.10
    (docs/science/research/surface-variation.md, section 4), soil 0.05 and 0.15 (chosen), all
    nothing at condition 0.
    """
    c = condition
    of = _SHARES[kind == "lawn"]

    def at(name: str) -> float:
        at_half, at_one, new = of[name]
        return curve(c, at_half, at_one, new=new)

    wet = 1.6 - 1.2 * wetness
    season_dry = _DRY_SEASON[season] * wet
    a = at("dry") * season_dry if dry is None else dry
    b = at("thatch") * season_dry if thatch is None else thatch
    if dry is None and thatch is None and a + b > _MOST_DRY:
        a, b = a * _MOST_DRY / (a + b), b * _MOST_DRY / (a + b)
    bare = soil
    if bare is None:
        bare = at("soil") * min(season_dry, 1.6)
    bare = min(bare, 0.6)
    over = a + b + bare
    if over > 0.99:
        a, b, bare = (value * 0.99 / over for value in (a, b, bare))
    green = 1.0 - a - b - bare
    thin = at("thin") if thin_share is None else thin_share
    values = (green * (1.0 - thin), green * thin, a, b, bare)
    return dict(zip(_ROLES, values, strict=True))


def _rounded(shares: list[float]) -> list[float]:
    """Four decimals that add to 1: the largest takes what rounding left."""
    out = [round(s / sum(shares), 4) for s in shares]
    largest = out.index(max(out))
    out[largest] = round(1.0 - (sum(out) - out[largest]), 4)
    return out


def _bind(use: Materials, role: str, spectrum_id: str) -> str:
    """The material of a role: the set's spectrum, the hand-drawn one, or a named class."""
    if use.drawn or use.named(role):
        return use(role)
    return use.bind(role, spectrum_id)


def _grey(kind: Kind, condition: float) -> float:
    """The variation of brightness (cv) of a ground."""
    at_half, at_one, new = _GREY if kind == "lawn" else _GREY_PASTURE
    return curve(condition, at_half, at_one, new=new)


def _details(
    use: Materials,
    kind: Kind,
    condition: float,
    seed: int,
    direction_deg: float,
    options: tuple[SpectrumSet, ...],
    chosen: SpectrumSet,
) -> tuple[Document, ...]:
    """The layers of :data:`_ROUGH` for a kind, streaks and stems along ``direction_deg``."""
    out: list[Document] = []
    drift_m, drift_scale_m = _DRIFT[kind]
    shared = int(stream(seed, "tussocks").integers(2**63))
    for name, role, factor, cover, scales, stretch, strength, spread in _ROUGH.get(kind, ()):
        if role == "grass_herb":  # another mix of species: the lush grass of the next set
            other = options[(options.index(chosen) + 1) % len(options)].lush
            material = _bind(use, role, other) if not use.drawn else use("grass_thin")
        else:
            material = use(role)
        # neglect makes rough grass rougher
        layer: Document = {
            "type": "noise",
            "name": name,
            "material": material,
            "coverage": round(cover * curve(condition, 1.0, 1.4, new=0.6), 4),
            "scales_m": list(scales),
            "softness": 0.6,
            "strength": strength,
        }
        if spread:
            layer["spread"] = spread
        if factor is not None:
            layer["factor"] = factor
        if max(scales) > 2.0:  # it lies over the ramp: the same light and shade on it
            layer["brightness"] = {
                "cv": round(_grey(kind, condition), 4),
                "scales_m": _SHADE_SCALES_M[kind],
            }
            # the broad patches of another mix also differ in how dense they stand, which
            # moves near infrared with red over tens of metres, as in the photographs
            if name in _DENSITY_VARIES:
                layer["brightness"] = {
                    "cv": round(_grey(kind, condition) * 0.8, 4),
                    "scales_m": [_DENSITY_SCALE_M, *_SHADE_SCALES_M[kind]],
                }
        if stretch > 1.0:
            layer["stretch"] = stretch
            layer["direction_deg"] = round(direction_deg, 2)
            layer["warp"] = {"amplitude_m": drift_m, "scale_m": drift_scale_m}
        if name.startswith("drifts") and name != "drifts_pale":
            # one band, and a fainter, wider copy moved aside: soft on one side
            layer["seed"] = shared + 1
            if name == "drifts_soft":
                across = math.radians(direction_deg + 90.0)
                layer["offset_m"] = [
                    round(_BAND_SOFT_M * math.cos(across), 2),
                    round(_BAND_SOFT_M * math.sin(across), 2),
                ]
        if name.startswith("tussock"):
            layer["seed"] = shared
            if name == "tussock_shade":
                layer["offset_m"] = list(_SHADE_OFFSET_M)
        out.append(layer)
    return tuple(out)


def open_ground(
    use: Materials,
    kind: Kind,
    condition: float = 0.3,
    wetness: float = 0.5,
    mowing: Mowing | None = None,
    season: Season = "summer",
    *,
    seed: int = 0,
    direction_deg: float | None = None,
    thin_share: float | None = None,
    dry: float | None = None,
    thatch: float | None = None,
    soil: float | None = None,
    soil_class: str | None = None,
    size_m: float | None = None,
) -> OpenGround:
    """A ramp of matched spectra and a grain of leaves, for grass.

    The materials are registered in ``use`` under the roles ``grass_lush``, ``grass_thin``,
    ``grass_dry``, ``thatch`` (a second dry spectrum) and ``soil``, so that later layers that
    ask for a role get the set's spectrum; call this before those layers.

    Args:
        use: the materials of the document.
        kind: decides the sets and the sizes of the patches.
        condition: 0 kept to 1 neglected: more thin, dry and bare, and sharper patches.
        wetness: 0 dry to 1 wet ground: more lush than dry.
        mowing: how much patches are stretched and how many single leaves lie on top; by
            default by ``kind``.
        season: the sets, and how much of the grass is dry.
        seed: picks the set.
        direction_deg: the way patches are stretched, by default drawn from the seed.
        thin_share: share of thin grass in the green; ``None`` follows ``condition``.
        dry: share of the first dry spectrum in the whole ground.
        thatch: share of the second dry spectrum.
        soil: share of bare soil.
        soil_class: the ``semantic_class`` of the soil stop.
        size_m: the shorter side of the place, which sets the largest patches
            (:func:`scales_of`), so that the shares ``condition`` asks for are there.

    Returns:
        :class:`OpenGround`. A stop with no share is left out.
    """
    cut = _MOWING[kind] if mowing is None else mowing
    # the vivid sets are single canopies: only a spring lawn that nobody walks on is so green
    options = SETS[(kind, "summer" if season == "spring" and condition >= 0.15 else season)]
    chosen = options[int(stream(seed, "ground_set").integers(len(options)))]
    shares = shares_of(
        condition,
        wetness,
        season,
        thin_share=thin_share,
        dry=dry,
        thatch=thatch,
        soil=soil,
        kind=kind,
    )
    ids = (chosen.lush, chosen.thin, chosen.dry, chosen.thatch, chosen.soil)
    materials = {role: _bind(use, role, i) for role, i in zip(_ROLES, ids, strict=True)}
    used = [role for role in _ROLES if shares[role] > 1e-4]
    if len(used) < 2:  # a ramp has two stops or more
        used, shares = ["grass_lush", "grass_thin"], {"grass_lush": 0.5, "grass_thin": 0.5}
    parts = _rounded([shares[role] for role in used])
    grey = _grey(kind, condition)
    stops: list[Document] = []
    for role, share in zip(used, parts, strict=True):
        stop: Document = {"material": materials[role], "share": share}
        if role == "soil" and soil_class:
            stop["semantic_class"] = soil_class
        stops.append(stop)
    direction = (
        float(stream(seed, "ground_direction").uniform(0.0, 180.0))
        if direction_deg is None
        else direction_deg
    )
    ramp: Document = {
        "type": "ramp",
        "stops": stops,
        "scales_m": scales_of(kind, size_m),
        "mix": round(curve(condition, *_MIX[kind][:2], new=_MIX[kind][2]), 4),
        "stretch": _STRETCH[cut],
        "direction_deg": round(direction, 2),
        "brightness": {"cv": round(grey, 4), "scales_m": _SHADE_SCALES_M[kind]},
    }
    drift_m, drift_scale_m = _DRIFT[kind]
    ramp["warp"] = {"amplitude_m": drift_m, "scale_m": drift_scale_m}
    structure = _details(use, kind, condition, seed, direction, options, chosen)
    leaf = (
        use("leaves") if use.drawn or use.named("leaves") else use.listed("grass_leaf", GRAIN_LEAF)
    )
    leaves: Document = {
        "type": "noise",
        "name": "leaves",
        "material": leaf,
        # rough grass has its grain from the ramp's light and shade: many green dots would set
        # near infrared against red
        "coverage": _LEAF_SHARE[cut] if kind == "lawn" else _ROUGH_LEAF_SHARE,
        "scales_m": _LEAF_SCALES_M,
        "spread": _LEAF_SPREAD,
    }
    return OpenGround(ramp, leaves, MappingProxyType(shares), chosen, structure)
