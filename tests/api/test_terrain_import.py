"""WP-2.9c c-2: terrain over HTTP, from files of the project's folder only."""

import os
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from apihelpers import Server
from tests.geo.terrain_dems import LATITUDE, LONGITUDE, write_ramp

from orss.services import terrain_import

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
    ("source", "code"),
    [
        ("/etc/hosts", "unsafe_path"),
        ("../dem.tif", "unsafe_path"),
        ("elevation/../../dem.tif", "unsafe_path"),
        ("elevation\\dem.tif", "unsafe_path"),
        ("elevation", "unsafe_path"),
        ("elevation/none.tif", "invalid_argument"),
        ("elevation/link.tif", "unsafe_path"),
        ("linked/dem.tif", "unsafe_path"),
        ("elevation/hard.tif", "unsafe_path"),
    ],
)
def test_c2_http_reads_only_plain_files_of_the_project(
    client: httpx.Client, server: Server, project: str, folder: Path, tmp_path: Path,
    source: str, code: str,
) -> None:  # fmt: skip
    outside = tmp_path / "outside"
    outside.mkdir()
    real = write_ramp(outside)
    # a readable elevation file where "../dem.tif" leads: only the check keeps it out
    write_ramp(Path(server.workspace))
    (folder / "link.tif").symlink_to(real)
    (folder.parent / "linked").symlink_to(outside)
    (folder / "hard.tif").hardlink_to(real)
    response = client.post(f"/projects/{project}/terrain", json=BODY | {"source": source})
    assert response.status_code == 422, response.text
    assert response.json()["code"] == code, response.text
    message = response.json()["message"]
    assert message.startswith("source")
    if "link" in source and "hard" not in source:
        assert "symbolic link" in message
    assert str(tmp_path) not in message
    assert client.get(f"/projects/{project}/documents/scene/hill").status_code == 404


@pytest.mark.parametrize("changes", [{"ground_class": "no such"}, {"credit": "a\x00b"}])
def test_h2_http_writes_nothing_for_a_scene_that_would_not_be_valid(
    client: httpx.Client, project: str, folder: Path, changes: dict[str, Any]
) -> None:
    response = client.post(f"/projects/{project}/terrain", json=BODY | changes)
    assert response.status_code == 422, response.text
    assert not list(folder.parent.rglob("*-elevation-*.tif"))
    assert client.get(f"/projects/{project}/documents/scene/hill").status_code == 404


def test_http_a_scene_changed_meanwhile_is_not_overwritten(
    client: httpx.Client, project: str, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert client.post(f"/projects/{project}/terrain", json=BODY).status_code == 200
    again = BODY | {"add_to_existing": True, "size_m": [200, 200]}
    cut = terrain_import._cut

    def meanwhile(*args: Any, **options: Any) -> Any:
        monkeypatch.setattr(terrain_import, "_cut", cut)
        assert client.post(f"/projects/{project}/terrain", json=again).status_code == 200
        return cut(*args, **options)

    monkeypatch.setattr(terrain_import, "_cut", meanwhile)
    response = client.post(f"/projects/{project}/terrain", json=again | {"size_m": [250, 250]})
    assert response.status_code == 409, response.text
    assert len(list(folder.parent.rglob("*-elevation-*.tif"))) == 2


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs file modes")
def test_m7_http_an_unreadable_file_is_not_a_server_error(
    client: httpx.Client, project: str, folder: Path
) -> None:
    (folder / "dem.tif").chmod(0)
    try:
        response = client.post(f"/projects/{project}/terrain", json=BODY)
    finally:
        (folder / "dem.tif").chmod(0o600)
    assert response.status_code == 422, response.text
    assert response.json()["message"].startswith("source")


def test_c2_http_refusals_name_the_field_and_the_cure(
    client: httpx.Client, project: str, folder: Path
) -> None:
    response = client.post(f"/projects/{project}/terrain", json=BODY | {"unit": None})
    assert response.status_code == 422
    assert response.json()["message"].startswith("unit is needed")
    large = client.post(f"/projects/{project}/terrain", json=BODY | {"size_m": [9e4, 10]})
    assert large.status_code == 422
    assert "size_m" in large.text
