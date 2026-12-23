"""WP-2.13i: an unknown material class over HTTP; a class of one's own pack is taken."""

from pathlib import Path

import httpx
import numpy as np
import pytest
from apihelpers import EXAMPLES
from tests.materials.viewkit import Spec, make_pack

from orss.core import SpectralGrid

SCENE = "/projects/survey/documents/scene/s"
CUSTOM = "custom.crushed_shell"


def scene(name: str) -> str:
    text = (EXAMPLES / "scenes" / "flat_site.yaml").read_text("utf-8")
    return text.replace(
        "reflectance: {type: constant, value: 0.05}",
        f"reflectance: {{type: class, class: {name}}}",
    )


def put(client: httpx.Client, name: str) -> httpx.Response:
    return client.put(SCENE, json={"content": scene(name), "base_revision": None})


def test_an_unknown_class_is_refused_with_its_path(
    client: httpx.Client, project: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ORSS_MATERIAL_PACK", raising=False)
    response = put(client, "roof.clay_tiles")
    assert response.status_code == 422, response.text
    assert "/materials/grey_05/reflectance/class" in response.text
    assert "did you mean 'roof.clay_tile'" in response.text
    assert "taxonomy.yaml" in response.text


def test_a_class_of_the_configured_pack_is_saved(
    client: httpx.Client, project: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    grid = SpectralGrid(np.arange(350.0, 2601.0, 5.0))
    pack = make_pack(grid, [Spec(np.full(grid.size, 0.2), class_name=CUSTOM)])
    monkeypatch.setenv("ORSS_MATERIAL_PACK", str(pack.save(tmp_path / "own.parquet")))
    response = put(client, CUSTOM)
    assert response.status_code in (200, 201), response.text
