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
    "default": "8d3585741937be2e0b822612c316ff4e9f0916f01a77680e7b4ac5c423bf1c2b",
    "small_new": "6e85097c12677f38123b78b81fc7c99bb7e578871f0faaf5e431a4d7a1bded29",
    "us": "e9e27666dc04d12584079fcfc1231697cf9c90dd46ec8fe4ef3acc882fe8290b",
    "measured": "d532eb903d0a487972b248f87f537a22b33a9a1f3f938f28614200bfb46c6d00",
    "assets": "c6199841985da902447f366aa2fd412ac528b8358b4ce6b4b7d31f55928bc834",
}


@pytest.mark.parametrize("name", list(CASES))
def test_wp113k_rows_layout_is_byte_identical(name: str, tmp_path: Path) -> None:
    values, with_assets = CASES[name]
    library = AssetLibrary.open([make_library(tmp_path / "lib")]) if with_assets else None
    text = recipe_document("car_park", values, library).text
    assert hashlib.sha256(text.encode()).hexdigest() == GOLDEN[name]
