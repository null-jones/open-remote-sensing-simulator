"""The materials a built scene uses: measured classes of the starter pack where one exists,
else spectra drawn by hand and named ``illustrative_``."""

from collections.abc import Mapping
from typing import Any

from orss.scene import paving

WAVELENGTHS_NM = (350.0, 450.0, 550.0, 650.0, 850.0, 1650.0, 2200.0, 2600.0)

CLASSES: dict[str, str] = {
    "lawn": "surface.lawn",
    "pasture": "surface.pasture",
    "dry_grass": "surface.dry_grassland",
    "litter": "vegetation.dry_litter",
    "leaves": "vegetation.leaf_broadleaf",
    "sand": "sand.dry",
    "aggregate": "rock.granite",
    "timber": "timber.weathered",
    "brick_wall": "wall.brick",
    "concrete_wall": "pavement.concrete",
    "clay_tile": "roof.clay_tile",
    "concrete_tile": "roof.concrete_tile",
    "shingle": "roof.asphalt_shingle",
    "bitumen": "roof.bitumen_membrane",
}

# Named spectra where a class holds colours that do not fit: the painted metal class has dark
# and blue paint. Paving, concrete, setts and soil are drawn from orss.scene.paving.
# Aggregate, the dust on painted metal roofs, is the most neutral granite, not the whole class.
SPECTRA: dict[str, tuple[str, ...]] = {
    # one colour of tile for a row of houses
    "clay_tile_r002": ("slum:R002_sw",),
    "clay_tile_r007": ("slum:R007_sw",),
    "clay_tile_r010": ("slum:R010_sw",),
    "clay_tile_r012": ("slum:R012_sw",),
    "concrete_tile_r006": ("slum:R006_sw",),
    "aggregate": ("ecostress:rock.igneous.felsic.solid.vswir.ward13.jpl.perkin",),
    "metal_light": ("usgs_splib07:splib07a_Painted_Aluminum_GDS333_LgGr_ASDFRa_AREF",),
    # of detailed buildings: one colour of brick, painted metal, painted trim; slate is drawn as
    # a slate-grey concrete tile, as the pack has no slate
    "brick_red": ("slum:B013_sw",),
    "brick_yellow": ("slum:B014_sw",),
    "brick_dark": ("usgs_splib07:splib07a_Brick_GDS350_Dk_Red_Building_ASDFRa_AREF",),
    "door_grey": ("slum:Z005_sw",),
    "door_green": ("slum:Z003_sw",),
    "trim": ("slum:V002_sw",),
    "slate": ("slum:R006_sw",),
    # a matt dark pane: a black plastic (PET) stands in for a window seen from above
    "window_pane": ("usgs_splib07:splib07a_Plastic_PETE_GDS382_Black_ASDFRa_AREF",),
}

# Drawn by hand, not measured: loose stone, cracks, sealant, oil, moss. Water is the median of
# the 183 lake pixels of the DLR German urban library (CC BY 4.0, airborne HyMap) at 450 to
# 2200 nm, with 350 and 2600 nm assumed; it holds the sky in the surface. Canals, rivers and
# lakes are painted alike. The darker edge of a pond is 0.7 of it (assumed).
_WATER = (0.018, 0.023, 0.044, 0.0235, 0.0155, 0.0085, 0.005, 0.004)
DRAWN: dict[str, tuple[float, ...]] = {
    "water": _WATER,
    "water_edge": tuple(round(0.7 * v, 4) for v in _WATER),
    "gravel": (0.10, 0.14, 0.18, 0.21, 0.25, 0.30, 0.27, 0.24),
    "crack": (0.025, 0.028, 0.030, 0.032, 0.035, 0.045, 0.045, 0.040),
    "sealant": (0.035, 0.040, 0.042, 0.042, 0.044, 0.060, 0.074, 0.070),
    "oil": (0.035, 0.038, 0.042, 0.048, 0.062, 0.095, 0.090, 0.080),
    "moss": (0.03, 0.045, 0.085, 0.060, 0.30, 0.22, 0.12, 0.08),
    "paint": (0.24, 0.38, 0.43, 0.45, 0.47, 0.43, 0.34, 0.28),
    "grime": (0.050, 0.065, 0.082, 0.100, 0.135, 0.185, 0.170, 0.150),
    "render": (0.20, 0.42, 0.58, 0.62, 0.66, 0.55, 0.42, 0.30),  # cream painted render
}


class Materials:
    """The materials table of a document, filled as roles are used.

    ``overrides`` binds a surface family (``orss.scene.paving``) to one material
    class or spectral-library id, in place of the draw by age.
    """

    def __init__(
        self,
        overrides: Mapping[str, str] | None = None,
        merged: Mapping[str, str] | None = None,
    ) -> None:
        self.table: dict[str, Any] = {}
        self.overrides = dict(overrides or {})
        self.merged = dict(merged or {})
        """Variants painted as another, so that the ground's layers fit (paving.fewer)."""
        self.swards: dict[str, str] = {}
        """The spectrum of a role of grass, in place of a draw from its class."""

    def variant(self, seed: int, role: str, key: str) -> str:
        """The role to paint the surface called ``key`` with: a draw from the family ``role``."""
        if role in self.overrides:
            return role
        drawn = paving.draw(seed, role, key)
        return self.merged.get(drawn, drawn)

    def sward(self, name: str, spectrum_id: str) -> str:
        """A material ``name`` of one measured spectrum, for the ramp of the mapped grass."""
        self.table[name] = {"reflectance": {"type": "library", "spectrum_ids": [spectrum_id]}}
        return name

    def __call__(self, role: str) -> str:
        # a surface a person named is no hand-drawn one, whatever its role
        key = f"illustrative_{role}" if role in DRAWN and role not in self.overrides else role
        if key not in self.table:
            spectrum: dict[str, Any]
            if role in self.overrides:
                named = self.overrides[role]
                spectrum = (
                    {"type": "library", "spectrum_ids": [named]}
                    if ":" in named
                    else {"type": "class", "class": named, "draw": "per_scene"}
                )
            elif role in DRAWN:
                spectrum = {
                    "type": "tabulated",
                    "wavelength_nm": list(WAVELENGTHS_NM),
                    "values": list(DRAWN[role]),
                }
            elif role in paving.SPECTRA:
                spectrum = {"type": "library", "spectrum_ids": [paving.SPECTRA[role]]}
            elif role in self.swards:
                spectrum = {"type": "library", "spectrum_ids": [self.swards[role]]}
            elif role in SPECTRA:
                spectrum = {"type": "library", "spectrum_ids": list(SPECTRA[role])}
            else:
                spectrum = {"type": "class", "class": CLASSES[role], "draw": "per_scene"}
            self.table[key] = {"reflectance": spectrum}
        return key

    @property
    def illustrative(self) -> tuple[str, ...]:
        return tuple(sorted(k for k in self.table if k.startswith("illustrative_")))
