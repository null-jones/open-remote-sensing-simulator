"""WP-1.13k: the ``rows`` layout writes the same bytes as before there were other layouts.

The hashes were made on main before WP-1.13k changed the recipe. A change of the recipe on
purpose changes them: run this file, check that only the intended documents differ, and paste
the new hashes.

Taken again for WP-1.13j: new ground, asphalt, concrete and surroundings.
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
    "default": "12264029c405595652e5c55193270f84bb36f00ea9d0c617f0ba33f5c31bc50a",
    "small_new": "bbc1bb98a0a464ea619c50e93d5739673eb38353a6dbf4ef37c6c9a0f31daede",
    "us": "0c9133464cebbb29127ad6cbb2d4eca904d41f49e733da02e448ae4a1d7bb262",
    "measured": "d8d31582a320881173ae86938e028219badbbc9f16e1b7cdaddcce5f2d29611a",
    "assets": "58101ed4c7fe95a471cbb410fc6c8f2010f35e2204065f2f7d0131a22004a2ff",
}


@pytest.mark.parametrize("name", list(CASES))
def test_wp113k_rows_layout_is_byte_identical(name: str, tmp_path: Path) -> None:
    values, with_assets = CASES[name]
    library = AssetLibrary.open([make_library(tmp_path / "lib")]) if with_assets else None
    text = recipe_document("car_park", values, library).text
    assert hashlib.sha256(text.encode()).hexdigest() == GOLDEN[name]
