"""WP-1.13k: the ``rows`` layout writes the same bytes as before there were other layouts.

The hashes were made on main before WP-1.13k changed the recipe. A change of the recipe on
purpose changes them: run this file, check that only the intended documents differ, and paste
the new hashes. WP-2.9b-5b did: the only new lines are ``seat``, ``level_with`` and
``plinth_material``, which say how objects stand on terrain.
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
    "default": "9a561235779a674d641d77100e1edeb252aa92d59a25ac0622c5a3eb937983fa",
    "small_new": "2ef0eb4cd765a23042fcc3e13a9b106ac1b0fec37cd8716340cee7ce9bf256cd",
    "us": "62109b3fac170d25d7fb9aeeb836c6845824f66d2c89df548686641dad976105",
    "measured": "11f5b22f0546e143c31d50dd1d590e751a53ec78a87d427edd588a45b045ccf7",
    "assets": "b820bf20d8117013dcbba8e53ed521795506af65af12ae833e1c9a6563373c42",
}


@pytest.mark.parametrize("name", list(CASES))
def test_wp113k_rows_layout_is_byte_identical(name: str, tmp_path: Path) -> None:
    values, with_assets = CASES[name]
    library = AssetLibrary.open([make_library(tmp_path / "lib")]) if with_assets else None
    text = recipe_document("car_park", values, library).text
    assert hashlib.sha256(text.encode()).hexdigest() == GOLDEN[name]
