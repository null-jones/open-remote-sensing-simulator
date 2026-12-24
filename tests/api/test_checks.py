"""WP-2.2b: run checks, plan and hand-edited files over HTTP."""

import os
import re
from pathlib import Path

import httpx
import pytest
from apihelpers import EXAMPLES, Server
from typer.testing import CliRunner

from orss.api import server as api_server
from orss.cli.main import app as cli
from orss.services.geometry.models import GeometryProblem
from orss.services.geometry.report import _lines, _locate
from orss.services.specs.serialization import MAX_DOCUMENT_BYTES

DOCUMENTS = "/projects/survey/documents"
RUN = "/projects/survey/runs/s2"


def example(name: str) -> str:
    return (EXAMPLES / name).read_text("utf-8")


def put(client: httpx.Client, kind: str, name: str, content: str, base: object = None) -> None:
    response = client.put(
        f"{DOCUMENTS}/{kind}/{name}", json={"content": content, "base_revision": base}
    )
    assert response.status_code in (200, 201), response.text


@pytest.fixture
def run(client: httpx.Client, project: str) -> None:
    put(client, "scene", "flat_site", example("scenes/flat_site.yaml"))
    put(client, "run", "s2", example("flat_site_sentinel2.run.yaml"))


def scene_file(server: Server) -> Path:
    return server.workspace / "survey" / "documents" / "scenes" / "flat_site.yaml"


def test_check_reports_summary_and_locates_objects(client: httpx.Client, run: None) -> None:
    report = client.get(f"{RUN}/check").json()
    assert report["revision"] == 1
    assert [i["kind"] for i in report["inputs"]] == ["scene", "sensor", "atmosphere"]
    assert report["summary"]["image"]["columns"] > 0
    assert report["problems"] == []
    assert "Summary" in report["text"]

    # A panel moved far outside the picture is named, at its line in the stored scene.
    stored = client.get(f"{DOCUMENTS}/scene/flat_site").json()["text"]
    moved = stored.replace("[-40, 0, 0.01]", "[9000, 0, 0.01]")
    put(client, "scene", "flat_site", moved, base=1)
    changed = client.get(f"{RUN}/check").json()
    assert changed["key"] != report["key"]
    lines = moved.splitlines()
    named = [o for p in changed["problems"] for o in p["objects"]]
    assert [o["id"] for o in named] == ["panel_dark"]
    for source in named:
        assert source["section"] == "objects"
        assert lines[source["line"] - 1].strip() == f"{source['key']}:"


def test_plan_is_a_png_cached_by_revision(client: httpx.Client, run: None) -> None:
    first = client.get(f"{RUN}/plan.png")
    assert first.status_code == 200
    assert first.content.startswith(b"\x89PNG")
    etag = first.headers["etag"]
    assert etag.strip('"') == client.get(f"{RUN}/check").json()["key"]
    again = client.get(f"{RUN}/plan.png", headers={"If-None-Match": etag})
    assert again.status_code == 304

    stored = client.get(f"{DOCUMENTS}/scene/flat_site").json()["text"]
    put(client, "scene", "flat_site", stored.replace("[40, 0, 0.01]", "[60, 0, 0.01]"), base=1)
    after = client.get(f"{RUN}/plan.png", headers={"If-None-Match": etag})
    assert after.status_code == 200
    assert after.headers["etag"] != etag


def test_plan_goes_through_the_image_queue(client: httpx.Client, server: Server, run: None) -> None:
    gate = server.app.state.context.heavy
    gate._admitted = gate._capacity  # every place taken
    try:
        for route in ("check", "plan.png"):
            response = client.get(f"{RUN}/{route}")
            assert (response.status_code, response.json()["code"]) == (503, "busy")
    finally:
        gate._admitted = 0


def test_a_run_that_does_not_hold_together_says_why(client: httpx.Client, run: None) -> None:
    missing = client.get("/projects/survey/runs/nothing/check")
    assert (missing.status_code, missing.json()["code"]) == (404, "document_not_found")
    stored = client.get(f"{DOCUMENTS}/scene/flat_site").json()["text"]
    broken = stored.replace("material: grass", "material: nothing", 1)
    response = client.put(
        f"{DOCUMENTS}/scene/flat_site", json={"content": broken, "base_revision": 1}
    )
    assert response.status_code == 422  # a scene that cannot be checked is never saved


def test_a_thermal_band_is_refused_by_the_check_and_the_start(
    client: httpx.Client, run: None
) -> None:
    """WP-6.0b: over HTTP, before a run and when one is submitted."""
    sensor = example("sensors/satellite_30m.yaml")
    assert "center_nm: 865" in sensor
    put(client, "sensor", "imager", sensor)
    stored = client.get(f"{DOCUMENTS}/run/s2").json()["text"]
    changed = re.sub(r"(?m)^sensor:.*$", "sensor: {path: sensors/imager.yaml}", stored)
    put(client, "run", "s2", changed, base=1)
    assert client.get(f"{RUN}/check").status_code == 200

    put(client, "sensor", "imager", sensor.replace("center_nm: 865", "center_nm: 10900"), base=1)
    checked = client.get(f"{RUN}/check")
    assert checked.status_code == 422
    (issue,) = checked.json()["issues"]
    assert (issue["document"], issue["path"]) == ("sensor", "/bands/items/3")
    assert issue["code"] == "thermal_not_simulated"
    # every job on a saved run pins its documents, and so checks them, in the same way
    started = client.post(
        "/projects/survey/jobs",
        json={"operation": "test.echo_inputs", "parameters": {}, "run_name": "s2"},
    )
    assert started.status_code == 422
    for said in ("'b4'", "2600 nm", "thermal emission", "remove the band"):
        assert said in issue["message"]
        assert said in started.json()["message"]


def _edits(client: httpx.Client) -> list[dict[str, object]]:
    response = client.get("/projects/survey/file-edits")
    assert response.status_code == 200, response.text
    edits: list[dict[str, object]] = response.json()
    return edits


FILE = f"{DOCUMENTS}/scene/flat_site/file"


def test_a_hand_edit_is_listed_shown_and_taken_in(
    client: httpx.Client, server: Server, run: None
) -> None:
    assert _edits(client) == []
    path = scene_file(server)
    path.write_text(path.read_text().replace("solar_zenith_deg: 35", "solar_zenith_deg: 50"))
    (edit,) = _edits(client)
    assert (edit["kind"], edit["name"]) == ("scene", "flat_site")

    shown = client.get(FILE).json()
    assert "+  solar_zenith_deg: 50" in shown["diff"]
    assert shown["can_take_in"] is True
    assert shown["recovery"] == "history"

    taken = client.post(f"{FILE}/take-in", json={"author": "studio"})
    assert taken.json()["revision"]["number"] == 2
    assert _edits(client) == []


def test_a_discarded_edit_can_be_got_back_from_the_history(
    client: httpx.Client, server: Server, run: None
) -> None:
    path = scene_file(server)
    saved = path.read_text()
    path.write_text(saved.replace("solar_zenith_deg: 35", "solar_zenith_deg: 50"))
    digest = client.get(FILE).json()["digest"]

    stale = client.post(f"{FILE}/discard", json={"digest": "0" * 64})
    assert (stale.status_code, stale.json()["code"]) == (409, "revision_conflict")
    assert "solar_zenith_deg: 50" in path.read_text()

    done = client.post(f"{FILE}/discard", json={"digest": digest}).json()
    assert done["recovery"] == "history"
    assert path.read_text() == saved
    assert _edits(client) == []
    kept = client.get(f"{DOCUMENTS}/scene/flat_site", params={"revision": 2}).json()
    assert "solar_zenith_deg: 50" in kept["text"]
    now = client.get(f"{DOCUMENTS}/scene/flat_site").json()
    assert (now["revision"]["number"], now["text"]) == (3, saved)


@pytest.mark.parametrize(
    ("change", "takeable"),
    [
        (lambda text: text + "nonsense: [\n", False),
        (lambda text: text.replace("\n", "\r\n"), True),
    ],
    ids=["invalid", "line-ends-only"],
)
def test_an_edit_that_history_cannot_hold_says_so(
    client: httpx.Client, server: Server, run: None, change: object, takeable: bool
) -> None:
    path = scene_file(server)
    saved = path.read_bytes()
    edited = change(saved.decode()).encode()  # type: ignore[operator]
    path.write_bytes(edited)
    shown = client.get(FILE).json()
    assert shown["can_take_in"] is takeable
    assert shown["recovery"] == "file"
    assert "NOT be in the history" in shown["recovery_note"]
    if not takeable:
        refused = client.post(f"{FILE}/take-in", json={})
        assert refused.status_code == 422
        assert path.read_bytes() == edited

    done = client.post(f"{FILE}/discard", json={"digest": shown["digest"]}).json()
    assert done["recovery"] == "file"
    assert path.read_bytes() == saved
    kept = list((server.workspace / "survey" / "revisions" / "objects").glob("*.yaml"))
    assert edited in [k.read_bytes() for k in kept]
    history = client.get(f"{DOCUMENTS}/scene/flat_site/history").json()
    assert len(history["revisions"]) == 1


def test_a_file_never_saved_can_be_taken_in_but_not_discarded(
    client: httpx.Client, server: Server, run: None
) -> None:
    path = scene_file(server).with_name("handmade.yaml")
    path.write_text(scene_file(server).read_text())
    shown = client.get(f"{DOCUMENTS}/scene/handmade/file").json()
    assert (shown["can_discard"], shown["recovery"]) == (False, "none")
    refused = client.post(
        f"{DOCUMENTS}/scene/handmade/file/discard", json={"digest": shown["digest"]}
    )
    assert (refused.status_code, refused.json()["code"]) == (409, "hand_edit_not_discardable")
    assert path.exists()
    assert client.post(f"{DOCUMENTS}/scene/handmade/file/take-in", json={}).status_code == 200
    assert client.get(f"{DOCUMENTS}/scene/handmade/file").status_code == 404


@pytest.mark.parametrize("why", ["too-large", "unreadable"])
def test_work_that_cannot_be_kept_is_never_discarded(
    client: httpx.Client, server: Server, run: None, why: str
) -> None:
    path = scene_file(server)
    edited = path.read_text() + "# " + "x" * (MAX_DOCUMENT_BYTES if why == "too-large" else 1)
    path.write_text(edited)
    if why == "unreadable":
        path.chmod(0o200)
        if os.access(path, os.R_OK):  # pragma: no cover - running as root
            pytest.skip("permissions do not stop this user reading")
    try:
        shown = client.get(FILE).json()
        assert (shown["can_discard"], shown["recovery"]) == (False, "none")
        assert "yourself" in shown["recovery_note"]
        refused = client.post(f"{FILE}/discard", json={"digest": shown["digest"]})
        assert (refused.status_code, refused.json()["code"]) == (409, "hand_edit_not_discardable")
    finally:
        path.chmod(0o644)
    assert path.read_text() == edited


def test_serve_says_how_to_build_the_studio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_server, "serve", lambda *args, **kwargs: None)
    # no server is started, so another program's hold on the default port is nothing to this test
    monkeypatch.setattr("orss.services.studio.port_in_use", lambda host, port: False)
    arguments = ["serve", "--workspace", str(tmp_path / "w"), "--studio", str(tmp_path / "none")]
    arguments += ["--port", "0"]  # a port that is free whatever else runs here
    unbuilt = CliRunner().invoke(cli, arguments)
    assert unbuilt.exit_code == 0, unbuilt.output
    assert "mise run studio-setup && mise run studio-build" in unbuilt.output
    (tmp_path / "none").mkdir()
    (tmp_path / "none" / "index.html").write_text("<!doctype html>")
    built = CliRunner().invoke(cli, arguments)
    assert "has not been built" not in built.output
    assert "Web Studio: http://127.0.0.1:0/" in built.output


def test_copies_and_groups_are_found_where_they_are_written() -> None:
    scene = """objects:
  body:
    group: car
  wheel:
    group: car
scatter:
  trees: {}
"""
    problem = GeometryProblem(
        code="x", message="y", count=4, objects=("wheel", "car", "trees-0002", "gone")
    )
    found = _locate(problem, _lines(scene)).objects
    assert [(o.section, o.key, o.line) for o in found] == [
        ("objects", "wheel", 4),
        ("objects", "body", 2),
        ("scatter", "trees", 7),
        (None, None, None),
    ]


def test_a_discarded_comment_only_edit_is_in_the_history(
    client: httpx.Client, server: Server, run: None
) -> None:
    path = scene_file(server)
    saved = path.read_text()
    path.write_text("# a note\n" + saved)
    shown = client.get(FILE).json()
    assert (shown["can_take_in"], shown["recovery"]) == (True, "history")
    done = client.post(f"{FILE}/discard", json={"digest": shown["digest"]}).json()
    assert done["recovery"] == "history"
    assert path.read_text() == saved
    second = client.get(f"{DOCUMENTS}/scene/flat_site", params={"revision": 2}).json()
    assert second["text"] == "# a note\n" + saved


def test_estimate_and_bands_of_a_saved_run(client: httpx.Client, run: None) -> None:
    times = client.get(f"{RUN}/estimate").json()
    for quality in ("preview", "full"):
        t = times[quality]
        assert 0 < t["low_s"] < t["typical_s"] < t["high_s"]
    # Full quality traces eight times the samples of a preview.
    assert times["full"]["low_s"] > times["preview"]["low_s"]
    # Sentinel-2's pixel is 10 m; a preview keeps the ground and takes at most 320 pixels a side.
    assert times["full_gsd_m"] == pytest.approx(10.0, rel=1e-3, abs=0)
    assert times["preview_gsd_m"] >= times["full_gsd_m"]
    for quality in (times["preview"], times["full"]):
        assert quality["columns"] > 0
        assert quality["rows"] > 0
    assert times["preview"]["columns"] <= times["full"]["columns"]

    bands = client.get(f"{RUN}/bands").json()["bands"]
    # Sentinel-2 MSI has 13 bands; B4, red, is centred near 665 nm (ESA, S2 spectral responses).
    assert len(bands) == 13
    centres = [b["center_nm"] for b in bands]
    assert centres == sorted(centres)
    assert bands[3] == {"id": "b04", "center_nm": 664.6, "fwhm_nm": 31}


def test_every_band_of_a_spectrometer_is_given(client: httpx.Client, project: str) -> None:
    put(client, "scene", "flat_site", example("scenes/flat_site.yaml"))
    put(client, "sensor", "airborne_spectrometer", example("sensors/airborne_spectrometer.yaml"))
    put(
        client,
        "run",
        "s2",
        example("flat_site_sentinel2.run.yaml").replace(
            "{preset: sentinel2a_msi}", "{path: sensors/airborne_spectrometer.yaml}"
        ),
    )
    bands = client.get(f"{RUN}/bands").json()["bands"]
    # 400 to 2500 nm every 5 nm: more than the 32 that a run's summary lists.
    assert [b["center_nm"] for b in bands] == [400.0 + 5 * k for k in range(421)]


def test_estimate_of_a_broken_or_absent_run_says_why(client: httpx.Client, project: str) -> None:
    assert client.get(f"{RUN}/estimate").status_code == 404
    assert client.get(f"{RUN}/bands").status_code == 404


def test_the_sun_path_of_a_day(client: httpx.Client) -> None:
    query = "date=2024-12-21&latitude_deg=80&longitude_deg=0"
    night = client.get(f"sun-path?{query}").json()
    assert night["polar"] == "night"
    assert len(night["points"]) == 145
    bad = client.get("sun-path?date=2024-12-21&latitude_deg=91&longitude_deg=0")
    assert bad.status_code == 422


def test_a_run_too_large_only_at_full_quality_keeps_its_preview(
    client: httpx.Client, run: None
) -> None:
    """WP-1.17a."""
    sensor = (
        "kind: sensor\nschema_version: 0\n"
        "bands: {type: regular, start_nm: 450, stop_nm: 850, step_nm: 10, fwhm_nm: 12}\n"
        "camera: {type: gsd, gsd_m: 0.3, swath_m: 4915.2}\n"
        "platform: {altitude_m: 600000}\n"
    )
    put(client, "sensor", "big", sensor)
    stored = client.get(f"{DOCUMENTS}/run/s2").json()["text"]
    changed = stored.replace("{preset: sentinel2a_msi}", "{path: sensors/big.yaml}")
    assert changed != stored
    put(client, "run", "s2", changed, base=1)

    checked = client.get(f"{RUN}/check")
    assert checked.status_code == 200, checked.text
    qualities = checked.json()["qualities"]
    assert qualities["preview"] == {"can_run": True, "reason": None}
    assert qualities["full"]["can_run"] is False
    for part in ("layer 'radiance'", "layer 'surface_reflectance'", "for one layer"):
        assert part in qualities["full"]["reason"]
    assert qualities["full"]["reason"].endswith("A preview of this run is possible.")
    assert client.get(f"{RUN}/plan.png").status_code == 200


def test_the_check_says_why_neither_quality_can_start(
    client: httpx.Client, run: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.17a."""
    monkeypatch.setenv("ORSS_MEMORY_BUDGET_GB", "0.001")
    qualities = client.get(f"{RUN}/check").json()["qualities"]
    for quality in ("preview", "full"):
        assert qualities[quality]["can_run"] is False
        assert "of memory" in qualities[quality]["reason"]
