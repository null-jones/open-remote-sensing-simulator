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
    "default": "c51f5a6f39f0f37007f3c65d19682a9de67876706fd7bae255570063d234002a",
    "small_new": "3e99febc834ff297fcd910d9dc3283b9d4e5012886f0e3e019391af7c26d97c8",
    "us": "0d586b5278fa97a3ad511709ec3095eb5451008bfaec97a236b802bc9f698c39",
    "measured": "5444094a0a414ffc82a6f89258432454d790ccdaac6faad8766210842ed2c7c3",
    "assets": "e1f0d7a761fbf3d928064618ba46610a917cd20c94b3b2239da92b5ce991103d",
}


@pytest.mark.parametrize("name", list(CASES))
def test_wp113k_rows_layout_is_byte_identical(name: str, tmp_path: Path) -> None:
    values, with_assets = CASES[name]
    library = AssetLibrary.open([make_library(tmp_path / "lib")]) if with_assets else None
    text = recipe_document("car_park", values, library).text
    assert hashlib.sha256(text.encode()).hexdigest() == GOLDEN[name]
