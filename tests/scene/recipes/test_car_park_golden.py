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
    "default": "f7a8e98a4d8afa034b2d59ba847996856e668cbb21d92e72c244765bb7da1117",
    "small_new": "ad0d25df76bc774c65400ee0bad1c61c363ea26d3a5e329280dc8c9e274abd70",
    "us": "f7ed82c934b6da18008a8564db8fed76a9f78007f7c2ab592d55c3d34700b8ef",
    "measured": "b75d61ef23a4664f7331eca79193a73a595eb67c0ac79e7e54f0821d0ff8c549",
    "assets": "0138695d92ce14a42a3df8d7300b75a27f7671b2e368523e1f143ad8aa464d1a",
}


@pytest.mark.parametrize("name", list(CASES))
def test_wp113k_rows_layout_is_byte_identical(name: str, tmp_path: Path) -> None:
    values, with_assets = CASES[name]
    library = AssetLibrary.open([make_library(tmp_path / "lib")]) if with_assets else None
    text = recipe_document("car_park", values, library).text
    assert hashlib.sha256(text.encode()).hexdigest() == GOLDEN[name]
