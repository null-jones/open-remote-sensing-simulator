"""WP-2.9c c-2: terrain over HTTP, from files of the project's folder only."""

from pathlib import Path
from typing import Any

import httpx
import pytest
from apihelpers import Server
from tests.geo.terrain_dems import LATITUDE, LONGITUDE, write_ramp

BODY: dict[str, Any] = {
    "name": "hill",
    "source": "elevation/dem.tif",
    "centre": [LATITUDE, LONGITUDE],
    "size_m": [400, 300],
    "unit": "m",
    "vertical_datum": "EGM2008",
    "credit": "usgs-3dep",
}


@pytest.fixture
def folder(server: Server, project: str) -> Path:
    found = Path(server.workspace) / project / "elevation"
    found.mkdir()
    write_ramp(found)
    return found


def test_c2_http_cuts_the_terrain_and_saves_the_scene(
    client: httpx.Client, project: str, folder: Path
) -> None:
    response = client.post(f"/projects/{project}/terrain", json=BODY)
    assert response.status_code == 200, response.text
    made = response.json()
    assert (made["valid"], made["revision"]) == (True, 1)
    assert made["report"]["extent_m"] == [-200.0, -150.0, 200.0, 150.0]
    assert made["summary"][0] == "wrote scene hill"
    cut = folder.parent / made["report"]["elevation_file"]
    assert cut.is_file()
    stored = client.get(f"/projects/{project}/documents/scene/hill").json()
    assert f"path: {cut.name}" in stored["text"]
    # no path of the server's machine in the answer
    assert str(folder.parent.parent) not in response.text

    taken = client.post(f"/projects/{project}/terrain", json=BODY)
    assert taken.status_code == 422
    assert "add_to_existing" in taken.json()["message"]
    again = client.post(
        f"/projects/{project}/terrain", json=BODY | {"add_to_existing": True, "size_m": [200, 200]}
    )
    assert again.status_code == 200, again.text
    assert again.json()["revision"] == 2


@pytest.mark.parametrize(
    "source",
    [
        "/etc/hosts",
        "../dem.tif",
        "elevation/../../dem.tif",
        "elevation\\dem.tif",
        "elevation",
        "elevation/none.tif",
        "elevation/link.tif",
        "linked/dem.tif",
        "elevation/hard.tif",
    ],
)
def test_c2_http_reads_only_plain_files_of_the_project(
    client: httpx.Client, project: str, folder: Path, tmp_path: Path, source: str
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    real = write_ramp(outside)
    (folder / "link.tif").symlink_to(real)
    (folder.parent / "linked").symlink_to(outside)
    (folder / "hard.tif").hardlink_to(real)
    response = client.post(f"/projects/{project}/terrain", json=BODY | {"source": source})
    assert response.status_code == 422, response.text
    message = response.json()["message"]
    assert message.startswith("source")
    assert str(tmp_path) not in message
    assert client.get(f"/projects/{project}/documents/scene/hill").status_code == 404


def test_c2_http_refusals_name_the_field_and_the_cure(
    client: httpx.Client, project: str, folder: Path
) -> None:
    response = client.post(f"/projects/{project}/terrain", json=BODY | {"unit": None})
    assert response.status_code == 422
    assert response.json()["message"].startswith("unit is needed")
    large = client.post(f"/projects/{project}/terrain", json=BODY | {"size_m": [9e4, 10]})
    assert large.status_code == 422
    assert "size_m" in large.text
