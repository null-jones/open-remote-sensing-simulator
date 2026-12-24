"""The water's choices over HTTP, and what choosing one writes (WP-8.5b)."""

from pathlib import Path

import httpx

from orss.services.projects import create_project, get_document, patch_document, save_document

SCENE = """\
schema_version: 0
kind: scene
sun: {type: angles, solar_zenith_deg: 30, solar_azimuth_deg: 180}
materials: {sand: {reflectance: 0.3}}
ground: {material: sand}
water:
  preset: coastal
  bottom: {depth: 4}
"""


def test_wp85b_kinds_and_a_description(client: httpx.Client) -> None:
    kinds = client.get("/water/kinds").json()["kinds"]
    assert [k["name"] for k in kinds][:3] == ["Pure water", "Clear sea", "Coastal"]
    said = client.post("/water/describe", json={"preset": "green_lake"}).json()
    assert said["seeing"] == "Visibility 1.5 m"
    bad = client.post(
        "/water/describe", json={"preset": "coastal", "content": {"minerals_mg_l": -1}}
    )
    assert bad.status_code == 200
    assert bad.json()["problems"][0]["key"] == "minerals_mg_l"
    for body in ({"preset": "swamp"}, {"preset": "coastal", "depth": 3}):
        assert client.post("/water/describe", json=body).status_code == 422


def test_wp85b_choosing_a_kind_writes_its_water_and_nothing_of_the_last(tmp_path: Path) -> None:
    """The patch the Studio sends: the preset, and null for what only the last one filled."""
    root = tmp_path / "p"
    create_project(root, "Pool")
    saved = save_document(root, "scene", "pool", SCENE)
    assert saved.valid, saved.issues

    def patch(water: dict[str, object]) -> dict[str, object]:
        done = patch_document(root, "scene", "pool", {"water": water}, patch_format="merge_patch")
        assert done.valid, done.issues
        data = get_document(root, "scene", "pool").data  # as the Studio reads it
        found: dict[str, object] = data["water"]
        return found

    lake = patch({"preset": "green_lake", "content": None, "salinity": None})
    assert lake["preset"] == "green_lake"
    assert lake["salinity"] == "fresh"
    assert lake["content"]["minerals_mg_l"] == 8  # type: ignore[index]
    more = patch({"content": {"cyanobacteria": {"chlorophyll_mg_m3": 30}}})
    assert more["content"]["cyanobacteria"]["chlorophyll_mg_m3"] == 30  # type: ignore[index]
    assert more["content"]["minerals_mg_l"] == 8  # type: ignore[index]
    pure = patch({"preset": "pure_water", "content": None, "salinity": None})
    assert (pure["content"], pure["salinity"]) == (None, "fresh")
    stored = get_document(root, "scene", "pool").text
    assert "minerals_mg_l" not in stored
