"""WP-2.3b: the 3D view over HTTP, against a real server."""

import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.geo.terrain_dems import LATITUDE, LONGITUDE, write_ramp

EXAMPLES = Path(__file__).parents[2] / "examples"


def put(client: httpx.Client, slug: str, kind: str, name: str, text: str) -> None:
    response = client.put(
        f"/projects/{slug}/documents/{kind}/{name}", json={"content": text, "author": "t"}
    )
    assert response.status_code in (200, 201), response.text


@pytest.fixture
def vehicles(client: httpx.Client, project: str) -> str:
    put(client, project, "scene", "vehicles", (EXAMPLES / "scenes/vehicles.yaml").read_text())
    return project


def test_the_description_and_the_model(client: httpx.Client, vehicles: str) -> None:
    url = f"/projects/{vehicles}/view3d"
    described = client.get(url, params={"scene": "vehicles"})
    assert described.status_code == 200, described.text
    model = client.get(f"{url}/model.glb", params={"scene": "vehicles"})
    assert model.status_code == 200
    assert model.headers["content-type"] == "model/gltf-binary"
    assert model.content[:4] == b"glTF"
    assert len(model.content) == described.json()["glb_bytes"]
    assert model.headers["etag"] == described.headers["etag"]
    again = client.get(
        f"{url}/model.glb",
        params={"scene": "vehicles"},
        headers={"If-None-Match": model.headers["etag"]},
    )
    assert again.status_code == 304


@pytest.mark.parametrize(
    ("params", "status", "code"),
    [
        ({}, 422, "invalid_argument"),
        ({"scene": "vehicles", "run": "x"}, 422, "invalid_argument"),
        ({"scene": "none"}, 404, "document_not_found"),
        ({"run": "none"}, 404, "document_not_found"),
        ({"scene": "../../x"}, 422, "invalid_document_name"),
        ({"scene": "vehicles", "texture": 100000}, 422, "invalid_request"),
    ],
)
def test_bad_requests(
    client: httpx.Client, vehicles: str, params: dict, status: int, code: str
) -> None:
    response = client.get(f"/projects/{vehicles}/view3d", params=params)
    assert (response.status_code, response.json()["code"]) == (status, code), response.text


def test_an_oversized_scene_is_refused_and_the_server_goes_on(
    client: httpx.Client, vehicles: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from orss.services.scene3d import view

    monkeypatch.setattr(view, "MAX_TRIANGLES", 10)
    response = client.get(f"/projects/{vehicles}/view3d", params={"scene": "vehicles"})
    assert response.status_code == 422
    assert response.json()["code"] == "view_too_large"
    assert "fewer" in response.json()["message"]
    assert client.get("/info").status_code == 200


def test_a_hostile_scene_is_refused_quickly(client: httpx.Client, project: str) -> None:
    text = (
        "kind: scene\nschema_version: 0\nsun: {type: angles, solar_zenith_deg: 1, "
        "solar_azimuth_deg: 1}\nground: {material: a}\nmaterials: {a: {reflectance: 0.1}}\n"
        "scatter:\n  s:\n    count: 100000000\n    region: {type: rectangle, size_m: [9, 9]}\n"
        "    choices: [{geometry: {type: box, size_m: [1, 1, 1]}, material: a, "
        "semantic_class: x}]\n"
    )
    saved = client.put(f"/projects/{project}/documents/scene/h", json={"content": text})
    assert saved.status_code == 422  # it cannot even be saved
    started = time.monotonic()
    response = client.get(f"/projects/{project}/view3d", params={"scene": "h"})
    assert response.status_code == 404
    assert time.monotonic() - started < 5


def test_a_view_waits_for_the_library_without_holding_up_other_requests(
    client: httpx.Client, vehicles: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.3d: while the build runs the view request waits outside the image queue."""
    from orss.api import routes_scene3d
    from orss.services.material_library import MaterialLibraryBuilding

    real = routes_scene3d.build_view
    release = threading.Event()
    asked: list[int] = []

    def building(*args: Any, **kwargs: Any) -> Any:
        asked.append(1)
        if not release.is_set():
            raise MaterialLibraryBuilding
        return real(*args, **kwargs)

    monkeypatch.setattr(routes_scene3d, "build_view", building)
    monkeypatch.setattr(routes_scene3d, "material_library_warming", lambda: not release.is_set())
    monkeypatch.setattr(routes_scene3d, "material_library_building", lambda: not release.is_set())
    monkeypatch.setattr(routes_scene3d, "_POLL_S", 0.01)
    url = f"/projects/{vehicles}/view3d"
    with ThreadPoolExecutor(1) as pool:
        waiting = pool.submit(client.get, url, params={"scene": "vehicles"}, timeout=60)
        deadline = time.monotonic() + 30
        while not asked and time.monotonic() < deadline:
            time.sleep(0.01)
        assert client.get("/material-library").json() == {"building": True, "share": None}
        assert client.get("/info").status_code == 200
        assert not waiting.done()
        release.set()
        assert waiting.result().status_code == 200
    assert len(asked) == 2  # asked once, waited, asked again


TOWN = """kind: scene
schema_version: 0
sun: {type: angles, solar_zenith_deg: 35, solar_azimuth_deg: 140}
ground: {material: ground}
materials:
  ground: {reflectance: 0.12}
  brick: {reflectance: 0.3}
objects:
  yard:
    geometry:
      type: extruded_polygon
      outer_m: [[0, 0], [19, 0], [19, 21], [0, 21]]
      holes_m: [[[5, 5], [14, 5], [14, 16], [5, 16]]]
      top_m: 8
    material: brick
    semantic_class: building
    instance_id: 1
"""


def test_a_polygon_is_described_and_in_the_model(client: httpx.Client, project: str) -> None:
    """WP-2.10b-3: the 3D view draws an extruded polygon with its hole."""
    put(client, project, "scene", "town", TOWN)
    url = f"/projects/{project}/view3d"
    described = client.get(url, params={"scene": "town"})
    assert described.status_code == 200, described.text
    (yard,) = described.json()["objects"]
    assert yard["shape"] == "extruded_polygon"
    assert yard["drawn"]
    assert not yard["placeholder"]
    assert not yard["simplified"]
    assert yard["size_m"] == [19, 21, 8]
    assert yard["center_m"] == [9.5, 10.5, 4]
    # walls: 2 triangles for each of 8 edges; roof and underside: n + 2 h - 2 = 8 each
    ground = 2  # one quad: the ground of one material
    assert described.json()["triangles"] == 16 + 8 + 8 + ground
    model = client.get(f"{url}/model.glb", params={"scene": "town"})
    assert model.status_code == 200
    assert len(model.content) == described.json()["glb_bytes"]


def test_wp29c3_4_a_terrain_file_that_is_missing_changed_or_damaged_is_said_not_a_500(
    client: httpx.Client, project: str, tmp_path: Path
) -> None:
    folder = tmp_path / "workspace" / project / "documents" / "scenes"
    dem = write_ramp(folder)
    sha = hashlib.sha256(dem.read_bytes()).hexdigest()
    put(
        client,
        project,
        "scene",
        "hill",
        "kind: scene\nschema_version: 0\n"
        f"origin: {{latitude_deg: {LATITUDE}, longitude_deg: {LONGITUDE}}}\n"
        "sun: {type: angles, solar_zenith_deg: 30, solar_azimuth_deg: 180}\n"
        "ground: {type: terrain, material: a, elevation: {path: dem.tif, "
        f"sha256: '{sha}', vertical_datum: EGM2008, unit: m}}}}\n"
        "materials: {a: {reflectance: 0.3}}\n",
    )
    url = f"/projects/{project}/view3d"
    good = client.get(url, params={"scene": "hill"})
    assert good.status_code == 200, good.text
    assert good.json()["terrain"]["highest_m"] > good.json()["terrain"]["lowest_m"] + 5

    original = dem.read_bytes()
    for content, code in (
        (original[:-1] + bytes([original[-1] ^ 1]), "elevation_hash"),
        (original[:300], "elevation_hash"),
        (None, "terrain"),
    ):
        if content is None:
            dem.unlink()
        else:
            dem.write_bytes(content)
        for target in (url, f"{url}/model.glb"):
            response = client.get(target, params={"scene": "hill"})
            assert (response.status_code, response.json()["code"]) == (422, code), response.text
            assert response.json()["message"]
    assert client.get("/info").status_code == 200
