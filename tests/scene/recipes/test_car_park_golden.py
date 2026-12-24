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
    "default": "3fb5c18ac8ae9f2e7d833656c0bfd59e82d9c494234d154d4b8044d4bd87f1e7",
    "small_new": "60aa3b26264751e9353e2c22e6f8dce9481c436a1c5447cd953512fac35c03e9",
    "us": "2eb7520ee169eb45de9ac89eef8c0c077011872cccde41a0518f3374c380625f",
    "measured": "0173b0ae8359ecb6986e8ec018e67d5bfc073b1728cd920d3c4dd8d8087ef217",
    "assets": "9c3f529644253418e8bf53b55e0eabfaa7bdc266b44ea0e5bbcd3ceaae9bbe84",
}


@pytest.mark.parametrize("name", list(CASES))
def test_wp113k_rows_layout_is_byte_identical(name: str, tmp_path: Path) -> None:
    values, with_assets = CASES[name]
    library = AssetLibrary.open([make_library(tmp_path / "lib")]) if with_assets else None
    text = recipe_document("car_park", values, library).text
    assert hashlib.sha256(text.encode()).hexdigest() == GOLDEN[name]
