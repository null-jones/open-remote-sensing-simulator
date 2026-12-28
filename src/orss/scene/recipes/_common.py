"""What the recipes share: parameters, condition curves, random streams and spectra.

Every amount follows ``condition``, from 0 (new) through 0.5 (worn) to 1 (neglected), as a
straight line between those three anchors. The anchors come from the presets of
``docs/science/research/surface-variation.md`` (section 4) unless a recipe says "chosen"; at 0 every
degradation is exactly zero (chosen: the report's "new" column keeps a little dirt and oil).
"""

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from orss.errors import InvalidRecipeParameterError

Document = dict[str, Any]
Point = tuple[float, float]

WAVELENGTHS_NM = (350.0, 450.0, 550.0, 650.0, 850.0, 1650.0, 2200.0, 2500.0, 2600.0)
"""Where the illustrative spectra are tabulated (green vegetation at more points): far
enough for the widest shipped sensor, whose last band reads to 2510 nm (full support 2515 nm),
with a margin."""


def curve(condition: float, worn: float, neglected: float, new: float = 0.0) -> float:
    """The amount at ``condition``: linear from ``new`` (0) to ``worn`` (0.5) to ``neglected``."""
    if condition <= 0.5:
        return float(new + (worn - new) * condition / 0.5)
    return float(worn + (neglected - worn) * (condition - 0.5) / 0.5)


def pick(
    override: float | None, condition: float, worn: float, neglected: float, new: float = 0.0
) -> float:
    """``override`` if given, else the curve of ``condition``."""
    return round(curve(condition, worn, neglected, new=new) if override is None else override, 4)


def stream(seed: int, effect: str) -> np.random.Generator:
    """A generator for one effect, so that changing one effect leaves the others' draws alone."""
    digest = hashlib.sha256(effect.encode()).digest()
    return np.random.default_rng(
        np.random.SeedSequence([seed, int.from_bytes(digest[:8], "little")])
    )


def mm(value: float) -> float:
    """Round to a millimetre, so that documents are readable and the same everywhere."""
    return round(float(value), 3) + 0.0


def xy(x: float, y: float) -> list[float]:
    return [mm(x), mm(y)]


class RecipeParams(BaseModel):
    """What every recipe takes."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    condition: float = Field(
        default=0.5, ge=0, le=1, description="0 new, 0.5 worn, 1 neglected; drives every effect."
    )
    seed: int = Field(default=0, ge=0, le=2**53, description="Same seed, same document.")
    pixel_m: float = Field(
        default=0.1,
        ge=0.01,
        le=10,
        description="The ground pixel the scene is meant for: it chooses the level of detail of "
        "library assets and leaves out those whose shape does not pass at it.",
    )
    spectra: Literal["natural", "illustrative", "measured"] = Field(
        default="natural",
        description="'natural': measured classes for soil and vegetation, hand-drawn for "
        "the rest. 'illustrative': spectra written into the document, drawn by hand, not "
        "measured. 'measured': material classes and ids of the material pack where one "
        "exists; the rest stays illustrative.",
    )
    maps: bool = Field(
        default=True,
        description="Write the surface maps of library assets into the scene's 'details'.",
    )
    map_max_side: int | None = Field(
        default=None,
        ge=16,
        le=4096,
        description="Scale library maps down to this many pixels on their longer side "
        "(a large scene can otherwise hold more map pixels than the renderer takes).",
    )
    glossy: bool = Field(
        default=False,
        description="Glass windows that reflect sun and sky, from tables of optical constants. "
        "Slower; off, they are matte.",
    )
    car_paint: Literal["matte", "coated"] = Field(
        default="matte",
        description="'coated': the paint of vehicles shines under a clear coat (glints and sky "
        "reflections). Slower; off, it is matt.",
    )
    classes: dict[str, str] | None = Field(
        default=None,
        description="With spectra='measured': bind a role to another material class "
        "('pavement.concrete') or spectral-library id ('slum:A002_sw').",
    )


def parse[P: BaseModel](model: type[P], values: Mapping[str, object]) -> P:
    """Validate parameters.

    Raises:
        InvalidRecipeParameterError: naming the first bad parameter and what is valid; the
            message lists every bad one.
    """
    try:
        return model.model_validate(dict(values))
    except ValidationError as exc:
        found: list[tuple[str, str]] = []
        for error in exc.errors():
            name = ".".join(str(part) for part in error["loc"]) or "parameters"
            text = error["msg"]
            if error["type"] == "extra_forbidden":
                text = f"is not a parameter; the parameters are {', '.join(model.model_fields)}"
            found.append((name, text))
        name, text = found[0]
        rest = "".join(f"; {n}: {t}" for n, t in found[1:])
        raise InvalidRecipeParameterError(name, text + rest) from None


# --------------------------------------------------------------------------- spectra

_DRAWN: dict[str, tuple[float, ...]] = {
    # Drawn by hand (350 ... 2500 nm, see WAVELENGTHS_NM), guided by the values at
    # 450-2200 nm in docs/science/research/surface-variation.md, section 1. Not measurements.
    "asphalt_dark": (0.052, 0.063, 0.071, 0.078, 0.089, 0.110, 0.106, 0.095),
    "asphalt_aged": (0.130, 0.152, 0.173, 0.187, 0.197, 0.206, 0.182, 0.165),
    "concrete": (0.135, 0.165, 0.200, 0.222, 0.245, 0.300, 0.270, 0.245),
    "concrete_new": (0.150, 0.185, 0.222, 0.244, 0.262, 0.305, 0.275, 0.250),
    "sealant": (0.035, 0.040, 0.042, 0.042, 0.044, 0.060, 0.074, 0.070),
    "crack": (0.025, 0.028, 0.030, 0.032, 0.035, 0.045, 0.045, 0.040),
    "white_paint": (0.24, 0.38, 0.43, 0.45, 0.47, 0.43, 0.34, 0.28),
    "yellow_paint": (0.08, 0.10, 0.42, 0.55, 0.60, 0.52, 0.40, 0.33),
    "oil": (0.035, 0.038, 0.042, 0.048, 0.062, 0.095, 0.090, 0.080),
    "dirt": (0.07, 0.10, 0.14, 0.19, 0.27, 0.38, 0.33, 0.29),
    "grime": (0.050, 0.065, 0.082, 0.100, 0.135, 0.185, 0.170, 0.150),
    "soil": (0.07, 0.10, 0.14, 0.17, 0.25, 0.36, 0.31, 0.27),
    "litter": (0.45, 0.62, 0.66, 0.68, 0.70, 0.55, 0.45, 0.40),
    "grass_lush": (0.03, 0.040, 0.085, 0.050, 0.48, 0.30, 0.17, 0.09),
    "grass_thin": (0.04, 0.060, 0.110, 0.080, 0.42, 0.33, 0.20, 0.12),
    "grass_dry": (0.06, 0.075, 0.135, 0.160, 0.38, 0.35, 0.21, 0.16),
    "thatch": (0.07, 0.09, 0.16, 0.23, 0.33, 0.38, 0.26, 0.21),
    "rubber": (0.03, 0.035, 0.038, 0.040, 0.042, 0.040, 0.040, 0.040),
    "plastic": (0.10, 0.20, 0.22, 0.24, 0.26, 0.22, 0.15, 0.12),
    "aluminium": (0.45, 0.55, 0.58, 0.58, 0.55, 0.65, 0.68, 0.68),
    "galvanised": (0.25, 0.30, 0.33, 0.34, 0.36, 0.45, 0.50, 0.50),
    "fabric": (0.04, 0.05, 0.05, 0.05, 0.20, 0.18, 0.10, 0.08),
    "bark": (0.04, 0.06, 0.09, 0.12, 0.25, 0.30, 0.20, 0.15),
    "needles": (0.02, 0.030, 0.060, 0.035, 0.38, 0.22, 0.12, 0.07),
    "car_brown": (0.04, 0.05, 0.065, 0.11, 0.18, 0.15, 0.10, 0.08),
    "car_yellow": (0.05, 0.08, 0.45, 0.55, 0.60, 0.40, 0.20, 0.15),
    "weeds": (0.03, 0.045, 0.095, 0.055, 0.45, 0.30, 0.17, 0.09),
    "leaves": (0.03, 0.045, 0.100, 0.055, 0.46, 0.30, 0.16, 0.08),
    "roof": (0.10, 0.13, 0.16, 0.19, 0.24, 0.28, 0.25, 0.22),
    "brick": (0.07, 0.08, 0.12, 0.24, 0.32, 0.42, 0.40, 0.34),
    "membrane": (0.06, 0.065, 0.07, 0.075, 0.08, 0.09, 0.09, 0.09),
    "metal": (0.20, 0.24, 0.26, 0.28, 0.30, 0.33, 0.32, 0.30),
    # roofs and walls, drawn by hand like the rest; measured classes where the pack has them
    "roof_shingle": (0.05, 0.06, 0.07, 0.08, 0.11, 0.14, 0.12, 0.10),
    "roof_tile": (0.05, 0.07, 0.11, 0.20, 0.30, 0.38, 0.30, 0.24),
    "roof_slab": (0.13, 0.16, 0.20, 0.23, 0.27, 0.33, 0.30, 0.27),
    "roof_bitumen": (0.035, 0.040, 0.045, 0.050, 0.065, 0.080, 0.075, 0.065),
    "roof_membrane": (0.30, 0.48, 0.55, 0.57, 0.58, 0.45, 0.30, 0.24),
    "roof_gravel": (0.12, 0.16, 0.21, 0.24, 0.28, 0.33, 0.28, 0.25),
    "roof_metal": (0.22, 0.28, 0.31, 0.32, 0.34, 0.38, 0.34, 0.30),
    "wall_brick": (0.05, 0.07, 0.11, 0.24, 0.34, 0.42, 0.34, 0.28),
    "wall_render": (0.30, 0.45, 0.55, 0.60, 0.62, 0.55, 0.40, 0.32),
    "wall_timber": (0.20, 0.35, 0.42, 0.46, 0.50, 0.45, 0.28, 0.22),
    "glass": (0.07, 0.085, 0.080, 0.070, 0.060, 0.045, 0.040, 0.035),
    "car_dirt": (0.08, 0.11, 0.15, 0.20, 0.27, 0.36, 0.31, 0.27),
    "car_white": (0.35, 0.58, 0.63, 0.64, 0.63, 0.40, 0.20, 0.15),
    "car_black": (0.030, 0.032, 0.032, 0.033, 0.040, 0.050, 0.050, 0.050),
    "car_grey": (0.14, 0.17, 0.18, 0.18, 0.20, 0.18, 0.12, 0.10),
    "car_silver": (0.35, 0.45, 0.47, 0.47, 0.46, 0.38, 0.22, 0.18),
    "car_blue": (0.08, 0.20, 0.09, 0.035, 0.12, 0.10, 0.08, 0.07),
    "car_red": (0.04, 0.040, 0.035, 0.28, 0.40, 0.30, 0.15, 0.10),
    "car_green": (0.04, 0.06, 0.15, 0.055, 0.14, 0.11, 0.08, 0.07),
}

_UNDER_COAT: dict[str, tuple[float, float]] = {
    # The hand-drawn black is darker than a coat's own reflection (about 0.04), which a coated
    # panel's reading includes. Drawn by hand again for under a coat: nearly flat, from the
    # first figure at 350 nm to the second at 2500 nm. Black gloss paints are measured at
    # 0.033 to 0.044.
    "car_black": (0.042, 0.044),
}

_RED_EDGE_NM = (680.0, 700.0, 750.0)
_GREEN: dict[str, tuple[float, float, float]] = {
    # Green vegetation also needs the chlorophyll absorption near 680 nm, the red edge and the
    # start of the near-infrared plateau: on a straight line from 650 to 850 nm, red (670 nm)
    # came out brighter than green and the plant looked brown. Drawn by hand after the shapes
    # of green lawn grass (GDS91) and conifer needles (ES-Needls-1, CA01-PISA-3, ANP92-14A,
    # DW92-5) in Kokaly et al., USGS Spectral Library Version 7, U.S. Geological Survey Data
    # Series 1035 (2017), https://doi.org/10.3133/ds1035. Not measurements.
    "grass_lush": (0.042, 0.080, 0.40),
    "grass_thin": (0.070, 0.110, 0.35),
    "needles": (0.030, 0.055, 0.33),
    "weeds": (0.048, 0.090, 0.40),
    "leaves": (0.048, 0.090, 0.42),
}
GREEN_ROLES = tuple(_GREEN)
"""The roles that are living, green vegetation."""


def _points(role: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Wavelengths and values of a hand-drawn spectrum; at 2600 nm it keeps its value at
    2500 nm (chosen)."""
    values = (*_DRAWN[role], _DRAWN[role][-1])
    points = dict(zip(WAVELENGTHS_NM, values, strict=True))
    if role in _GREEN:
        points.update(zip(_RED_EDGE_NM, _GREEN[role], strict=True))
    wavelengths = tuple(sorted(points))
    return wavelengths, tuple(points[w] for w in wavelengths)


_ILLUSTRATIVE = {role: _points(role) for role in _DRAWN}

MEASURED: dict[str, str] = {
    # Ids and classes of the starter pack (catalog/starter_pack.yaml); the asphalt ids are the
    # report's "new" and "neglected" choices.
    "asphalt_dark": "slum:A009_sw",
    "asphalt_aged": "slum:A002_sw",
    "concrete": "pavement.concrete",
    "brick": "wall.brick",
    "membrane": "roof.bitumen_membrane",
    "soil": "soil.dry.loam",
    "dirt": "soil.dry.sandy_loam",
    "grass_lush": "surface.lawn",
    "grass_thin": "surface.pasture",
    "grass_dry": "surface.dry_grassland",
    "thatch": "vegetation.dry_litter",
    "leaves": "vegetation.leaf_broadleaf",
    "roof_shingle": "roof.asphalt_shingle",
    "roof_tile": "roof.clay_tile",
    "roof_slab": "roof.concrete_tile",
    "roof_bitumen": "roof.bitumen_membrane",
    "roof_metal": "metal.painted",
    "wall_brick": "wall.brick",
}
"""Roles that have measured spectra; all others stay illustrative."""

_PICKED = {
    # One dark grassland soil, the greyest brown of the measured loams (red/green 1.37). Only
    # 'measured' names it: an id cannot be checked without a pack, and 'natural' is the
    # default, which has to check clean.
    "soil": "ecostress:soil.mollisol.argiustoll.none.all.90p128s.jhu.becknic",
}

NATURAL = (
    "soil", "dirt", "grass_lush", "grass_thin", "grass_dry", "thatch", "leaves",
    "roof_shingle", "roof_tile", "roof_slab", "roof_bitumen", "roof_metal", "wall_brick",
)  # fmt: skip
"""The roles drawn from measured classes by default: the illustrative greens look blue."""


FOLIAGE: dict[str, tuple[str, ...]] = {
    "needles": (
        # Abies balsamea, then Picea abies (CABO 2018-2019, in the starter pack)
        "ecosis:651b4b0f9dbf036835615b96",
        "ecosis:651b4b129dbf036835615be5",
        "ecosis:651b4aa29dbf036835614eb9",
        "ecosis:651b4b069dbf036835615a9a",
        "ecosis:651b4b069dbf036835615a95",
        "ecosis:651b4b059dbf036835615a75",
    ),
    "leaves": (
        # Betula papyrifera, Acer rubrum, Populus tremuloides
        "ecosis:651b4a889dbf036835614afe",
        "ecosis:651b4b059dbf036835615a7e",
        "ecosis:651b4a849dbf036835614a6e",
        "ecosis:651b4a989dbf036835614d56",
        "ecosis:651b4a9f9dbf036835614e45",
        "ecosis:651b4a959dbf036835614ce1",
    ),
}
"""Leaf spectra, each with a transmittance measured on the same leaf, that the trees and shrubs
of an asset library choose from: one per object, seeded. Needle spectra are per needle area, as
published; they are applied to the models' needle-shaped triangles without conversion."""


TILE_SPECTRA: dict[str, tuple[str, ...]] = {
    # clay, weathered: 0.10 to 0.17 reflectance at 650 nm
    "roof_tile": (
        "slum:R010_sw",
        "slum:R012_sw",
        "slum:R013_sw",
        "ecostress:manmade.roofingmaterial.tile.solid.all.0484uuupot.jhu.becknic",
    ),
    # concrete: slate grey and autumn red. The pack has them new only; its bright new rustic
    # red (R008, 0.30 at 650 nm) shows salmon-pink in the quicklook and is left out.
    "roof_slab": ("slum:R006_sw", "slum:R009_sw"),
}
"""The spectra a tiled pitched roof may have, by role."""


_USGS = "usgs_splib07:splib07a_"
HOME_PAINTS: dict[str, tuple[tuple[str, float], ...]] = {
    # (spectrum of the starter pack, share): light and neutral, dark green now and then
    "roof": (
        (f"{_USGS}Fiberglass_GDS335_Wh_Roofing_ASDFRa_AREF", 0.25),
        (f"{_USGS}Painted_Aluminum_GDS333_LgGr_ASDFRa_AREF", 0.3),
        ("slum:V002_sw", 0.2),  # light grey PVC
        ("slum:Z005_sw", 0.2),  # slate grey painted metal
        ("slum:Z003_sw", 0.05),  # dark green painted metal
    ),
    "wall": (
        (f"{_USGS}Plastic_PVC_GDS338_White_ASDFRa_AREF", 0.4),
        (f"{_USGS}Plastic_HDPE_GDS384_Wht_Opaq_ASDFRa_AREF", 0.2),
        (f"{_USGS}Painted_Aluminum_GDS333_LgGr_ASDFRa_AREF", 0.2),
        ("slum:V002_sw", 0.15),
        ("slum:Z003_sw", 0.05),
    ),
}
"""What the roof and walls of a mobile home can be."""


# Roughness is GGX alpha. Glass 0.01 is the sharpest the renderer takes beside a mirror: float
# glass is flat to about 1 mrad, far sharper still.
def _glass(tint: str, thickness_mm: float) -> Document:
    return {"type": "glass", "glass": tint, "thickness_mm": thickness_mm, "roughness": 0.01}


GLOSSY: dict[str, Document] = {
    # thicknesses are assumptions: 4 mm for windows, 5 mm (laminated) for windscreens; the
    # tint of car side windows (green) is the common one, not a measurement of a model
    "glass": _glass("clear", 4.0),
    "windscreen": _glass("clear", 5.0),
    "side_window": _glass("green", 4.0),
}
"""The roles that are glass with ``glossy``, unless ``classes`` names a class. No role is a
bare metal: galvanised, coated or weathered metal scatters diffusely through its oxide layer
and keeps its spectrum. Bare metal is used only where a document asks for it."""

_MATTE = {"windscreen": "glass", "side_window": "glass"}
"""Roles told apart only for ``glossy``: the matte role each is without it."""


class Materials:
    """The materials table of a document, filled as roles are used."""

    def __init__(self, params: RecipeParams) -> None:
        self.table: Document = {}
        self.illustrative: list[str] = []
        self.details: dict[str, Document] = {}  # one set of slot maps for each library model used
        self.maps = params.maps
        self.map_max_side = params.map_max_side
        self._ids: dict[str, str] = {}
        self._classes = params.classes or {}
        if params.classes and params.spectra == "illustrative":
            raise InvalidRecipeParameterError("classes", "needs spectra='natural' or 'measured'")
        roles = {*_ILLUSTRATIVE, *_MATTE}
        unknown = sorted(set(self._classes) - roles)
        if unknown:
            raise InvalidRecipeParameterError(
                "classes",
                f"has no role {unknown[0][:40]!r}; the roles are {', '.join(sorted(roles))}",
            )
        self._glossy = params.glossy
        self._coated = params.car_paint == "coated"
        self._measured = params.spectra == "measured"
        self._drawn = params.spectra == "illustrative"
        self._roles = {
            "measured": {**MEASURED, **_PICKED},
            "natural": {k: v for k, v in MEASURED.items() if k in NATURAL},
            "illustrative": {},
        }[params.spectra]

    @property
    def measured(self) -> bool:
        return self._measured

    @property
    def drawn(self) -> bool:
        """Whether the person asked for the hand-drawn spectra."""
        return self._drawn

    def bind(self, role: str, spectrum_id: str) -> str:
        """The material of ``role`` becomes one measured spectrum of the pack, also for whoever
        asks for the role later."""
        self._ids[role] = role
        return self.listed(role, spectrum_id)

    def named(self, role: str) -> bool:
        """Whether the person named a class for the role."""
        return role in self._classes

    def listed(self, name: str, spectrum_id: str) -> str:
        """A material ``name`` of one measured spectrum of the pack."""
        self.table[name] = {"reflectance": {"type": "library", "spectrum_ids": [spectrum_id]}}
        return name

    @staticmethod
    def drawn_at(role: str, wavelength_nm: float) -> float:
        """The reflectance of the hand-drawn spectrum of a role at a wavelength in nm."""
        return float(np.interp(wavelength_nm, *_ILLUSTRATIVE[role]))

    def tone(self, name: str, role: str, other: str | None = None, share: float = 0.0,
             factor: float = 1.0) -> str:  # fmt: skip
        """An illustrative material between the spectra of two roles: ``role`` moved ``share``
        of the way to ``other``, then times ``factor``."""
        key = f"illustrative_{name}"
        if key not in self.table:
            wavelengths = _ILLUSTRATIVE[role][0]
            if other is not None:
                wavelengths = tuple(sorted({*wavelengths, *_ILLUSTRATIVE[other][0]}))
            values = np.interp(wavelengths, *_ILLUSTRATIVE[role])
            if other is not None:
                values = values + share * (np.interp(wavelengths, *_ILLUSTRATIVE[other]) - values)
            self.table[key] = {
                "reflectance": {
                    "type": "tabulated",
                    "wavelength_nm": list(wavelengths),
                    "values": [round(float(v), 4) for v in np.clip(values * factor, 0.0, 1.0)],
                }
            }
            self.illustrative.append(key)
        return key

    def from_pack(self, role: str) -> bool:
        """Whether the role takes a measured spectrum, which this recipe does not know."""
        return self._classes.get(role, self._roles.get(role)) is not None

    def foliage(self, role: str) -> str:
        """The material of the leaves or needles of a modelled plant: :data:`FOLIAGE`, unless
        the parameters ask for hand-drawn spectra or name a class for the role."""
        if role in self._classes or self._drawn:
            return self(role)
        name = f"plant_{role}"
        self.table[name] = {"reflectance": {"type": "library", "spectrum_ids": list(FOLIAGE[role])}}
        return name

    def tile_roof(self, role: str, draw: float, avoid: str | None = None) -> str:
        """The material of one tiled pitched roof: one of :data:`TILE_SPECTRA` for the role,
        chosen by ``draw`` in [0, 1), but not the material ``avoid`` (the neighbour's). With
        hand-drawn spectra, or a class named for the role, the role's own material."""
        if role in self._classes or self._drawn:
            return self(role)
        spectra = TILE_SPECTRA[role]
        names = [f"house_{role}_{i}" for i in range(len(spectra))]
        choices = [i for i, name in enumerate(names) if name != avoid]
        number = choices[min(int(draw * len(choices)), len(choices) - 1)]
        self.table[names[number]] = {
            "reflectance": {"type": "library", "spectrum_ids": [spectra[number]]}
        }
        return names[number]

    def home_paint(self, part: str, draw: float) -> str | None:
        """The material of one mobile home's ``part`` (``roof`` or ``wall``), ``draw`` in
        [0, 1) choosing among :data:`HOME_PAINTS`; None with hand-drawn spectra."""
        if self._drawn:
            return None
        paints = HOME_PAINTS[part]
        upto = np.cumsum([share for _, share in paints])
        number = min(int(np.searchsorted(upto, draw, side="right")), len(paints) - 1)
        spectrum = paints[number][0]
        name = f"home_{part}_{number}"
        self.table[name] = {"reflectance": {"type": "library", "spectrum_ids": [spectrum]}}
        return name

    def __call__(self, role: str) -> str:
        """The id of the material of a role, adding it to the table."""
        if not self._glossy and role not in self._classes:
            role = _MATTE.get(role, role)
        if role in self._ids:
            return self._ids[role]
        if self._glossy and role in GLOSSY and role not in self._classes:
            self.table[role] = dict(GLOSSY[role])
            self._ids[role] = role
            return role
        return self._add(role, role)

    def car_paint(self, role: str) -> str:
        """The id of the material of a vehicle's body paint: that of ``role``, under a clear
        coat with ``car_paint='coated'``. The matt one stays for what else takes the role."""
        base = self(role)
        if not self._coated:
            return base
        name = f"{base}_coated"
        if name not in self.table:
            entry = {**self.table[base], "coat": {}}
            if base in self.illustrative and role in _UNDER_COAT:
                entry["reflectance"] = {
                    **entry["reflectance"],
                    "values": [
                        round(float(v), 4)
                        for v in np.interp(
                            entry["reflectance"]["wavelength_nm"],
                            (350.0, 2500.0),
                            _UNDER_COAT[role],
                        )
                    ],
                }
            self.table[name] = entry
            if base in self.illustrative:
                self.illustrative.append(name)
        return name

    def glazed(self, role: str) -> bool:
        """Whether the role's material is glass, which has no reflectance to map."""
        return self._glossy and role in GLOSSY and role not in self._classes

    def matte(self, role: str) -> str:
        """The id of a matte material of a role, for where a map mixes it in: a map has no
        glint, so windows drawn by one stay matte with ``glossy``."""
        if not self.glazed(role):
            return self(role)
        plain = _MATTE.get(role, role)
        key = f"matte_{plain}"
        return self._ids[key] if key in self._ids else self._add(plain, key)

    def _add(self, role: str, key: str) -> str:
        """Add the matte material of ``role`` to the table, remembered as ``key``."""
        source = self._classes.get(role, self._roles.get(role))
        if source is None:
            name = f"illustrative_{role}"
            self.illustrative.append(name)
            spectrum: Document = {
                "type": "tabulated",
                "wavelength_nm": list(_ILLUSTRATIVE[role][0]),
                "values": list(_ILLUSTRATIVE[role][1]),
            }
        else:
            name = key
            if ":" in source:
                spectrum = {"type": "library", "spectrum_ids": [source]}
            else:
                spectrum = {"type": "class", "class": source, "draw": "per_scene"}
        self.table[name] = {"reflectance": spectrum}
        self._ids[key] = name
        return name


def description(lines: Sequence[str], materials: Materials) -> str:
    """The document's description, naming every illustrative material."""
    note = (
        "Spectra of materials whose id starts with 'illustrative_' were drawn by hand: "
        "they are not measurements."
    )
    return "\n".join([*lines, note if materials.illustrative else "All spectra are measured."])


def illustrative_colour(role: str) -> tuple[float, float, float]:
    """Reflectance of a role at 650, 550 and 450 nm (for previews)."""
    red, green, blue = np.interp((650.0, 550.0, 450.0), *_ILLUSTRATIVE[role])
    return float(red), float(green), float(blue)
