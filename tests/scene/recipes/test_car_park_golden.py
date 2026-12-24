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
    "default": "162dd89a10d7c9575dffa171270a90701f9528452b991cd69ba39f4e0c9862fa",
    "small_new": "08a7df32edb3694fead112bf52a7b04579da5e9688cd676af6aabe20cf27297a",
    "us": "6450fb05d8cfce5258bb04a0d4e95ac677a6fed0d569bbcc416c5b02e434c306",
    "measured": "9594948a76d1d26e1248744190e6c47c542a1ccba978b9ff2b6ae8e7be73aa41",
    "assets": "70e58c865880d0b330ba631c9ab8293d564799c2f2bc92b01260e64d8091de47",
}


@pytest.mark.parametrize("name", list(CASES))
def test_wp113k_rows_layout_is_byte_identical(name: str, tmp_path: Path) -> None:
    values, with_assets = CASES[name]
    library = AssetLibrary.open([make_library(tmp_path / "lib")]) if with_assets else None
    text = recipe_document("car_park", values, library).text
    assert hashlib.sha256(text.encode()).hexdigest() == GOLDEN[name]
