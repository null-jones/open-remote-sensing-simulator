"""WP-1.13k: the ``rows`` layout writes the same bytes as before there were other layouts.

The hashes were made on main before WP-1.13k changed the recipe. A change of the recipe on
purpose changes them: run this file, check that only the intended documents differ, and paste
the new hashes. WP-2.9b-5b did: the only new lines are ``seat``, ``level_with`` and
``plinth_material``, which say how objects stand on terrain.

Taken again for WP-1.13j: new ground, asphalt, concrete and surroundings, and the layouts
take the same asphalt wear as the rows; then for the review's fixes (turf grain and tones,
measured asphalt tones).

WP-1.13p-2: the verge and the islands are ``open_ground`` (a ramp of named spectra and leaves).
"""

import hashlib
from pathlib import Path

import pytest
from tests.scene.recipes.fake_library import make_library

from orss.scene.recipes.assets import AssetLibrary
from orss.services.recipes import recipe_document

CASES: dict[str, tuple[dict[str, object], bool]] = {
    "default": ({}, False),
    "small_new": ({"bays": 12, "condition": 0.0, "seed": 3}, False),
    "us": ({"bays": 97, "standard": "us", "condition": 0.9, "seed": 11, "rows": 3}, False),
    "measured": ({"bays": 40, "spectra": "measured", "seed": 5}, False),
    "assets": ({"bays": 60, "seed": 7, "pixel_m": 0.1}, True),
}

GOLDEN: dict[str, str] = {
    "default": "a2161ffd3db7235b58ccb878ccfc39cdeeaa9cf8e61d8305d6d8edb510096b68",
    "small_new": "d21061098ad237d343f05a58a9c40da8d01d5e80df76c3f36d935404f443d869",
    "us": "f358279502ba34a4ada8dd0a529182ea0a5eceb9774de42660aa236de3b1b7bf",
    "measured": "b8710b536460c9135d83f5e2a54fc86fd7b043c0d76e08065217dc9c5741ebe0",
    "assets": "b06ac946485ebcdd2b60d62fe15c0f23ac7d2110822fc6fb50cb5e0bbb1a42f7",
}


@pytest.mark.parametrize("name", list(CASES))
def test_wp113k_rows_layout_is_byte_identical(name: str, tmp_path: Path) -> None:
    values, with_assets = CASES[name]
    library = AssetLibrary.open([make_library(tmp_path / "lib")]) if with_assets else None
    text = recipe_document("car_park", values, library).text
    assert hashlib.sha256(text.encode()).hexdigest() == GOLDEN[name]
