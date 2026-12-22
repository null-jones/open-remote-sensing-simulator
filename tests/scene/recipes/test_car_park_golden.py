"""WP-1.13k: the ``rows`` layout writes the same bytes as before there were other layouts.

The hashes were made on main before WP-1.13k changed the recipe. A change of the recipe on
purpose changes them: run this file, check that only the intended documents differ, and paste
the new hashes.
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
    "default": "8334fe1585fb43b0bba752d58fbce571fcef2eb48480eb585de3c0be7414ce4e",
    "small_new": "ddd7230849ccb178d9145b69a2dbbe7d4400d6fe2b74e75ad57dc411e2b1a986",
    "us": "8a21147fd7306c6ebe25d7c5d898b5e5f3c366170c0c8e149c203427221103aa",
    "measured": "316f4aab6c9e51d8a67840e179218bd89899f1ce0bf1e837fe4b070b53e8500a",
    "assets": "d05d0d8233fe789913bd50f2c78da7025896ac4669bb376b3af37006a3f15709",
}


@pytest.mark.parametrize("name", list(CASES))
def test_wp113k_rows_layout_is_byte_identical(name: str, tmp_path: Path) -> None:
    values, with_assets = CASES[name]
    library = AssetLibrary.open([make_library(tmp_path / "lib")]) if with_assets else None
    text = recipe_document("car_park", values, library).text
    assert hashlib.sha256(text.encode()).hexdigest() == GOLDEN[name]
