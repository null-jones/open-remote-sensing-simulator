"""Projects and documents over HTTP."""

from collections.abc import Callable
from typing import Any

import httpx
import pytest
from apihelpers import EXAMPLES, Server

from orss.api import routes_catalog
from orss.services.jobs import OperationRegistry
from orss.services.renderer_state import RendererState
from orss.services.run.job import register_run_operation

SCENE = (EXAMPLES / "scenes" / "flat_site.yaml").read_text()
RUN = (EXAMPLES / "flat_site_sentinel2.run.yaml").read_text()


def put(client: httpx.Client, kind: str, name: str, content: Any, **body: Any) -> httpx.Response:
    return client.put(
        f"/projects/survey/documents/{kind}/{name}", json={"content": content, **body}
    )


@pytest.fixture
def scene(client: httpx.Client, project: str) -> str:
    response = put(client, "scene", "flat", SCENE, author="ana")
    assert response.status_code == 201, response.text
    return response.json()["revision"]["revision_id"]


def test_project_lifecycle(client: httpx.Client, server: Server, project: str, scene: str) -> None:
    listing = client.get("/projects").json()
    assert [p["slug"] for p in listing["projects"]] == ["survey"]
    described = client.get("/projects/survey").json()
    assert described["slug"] == "survey"
    documents = client.get("/projects/survey/documents", params={"kind": "scene"}).json()
    assert [d["name"] for d in documents["documents"]] == ["flat"]

    refused = client.delete("/projects/survey")
    assert (refused.status_code, refused.json()["code"]) == (409, "project_not_empty")
    exists = client.post("/projects", json={"slug": "survey", "name": "x"})
    assert (exists.status_code, exists.json()["code"]) == (409, "project_exists")
    assert str(server.workspace) not in refused.text + exists.text
    assert client.delete("/projects/survey", params={"force": True}).json()["deleted"]
    gone = client.get("/projects/survey")
    assert (gone.status_code, gone.json()["code"]) == (404, "project_not_found")


def test_two_clients_edit_one_document(server: Server, scene: str, client: httpx.Client) -> None:
    url = "/projects/survey/documents/scene/flat"
    with server.client(base_url=client.base_url) as other:
        mine = client.get(url).json()
        theirs = other.get(url).json()
        first = other.patch(
            url,
            json={
                "patch": {"metadata": {"name": "Theirs"}},
                "patch_format": "merge_patch",
                "base_revision": theirs["revision"]["revision_id"],
                "author": "ben",
            },
        )
        assert first.json()["saved"], first.text
        data = mine["data"] | {"metadata": mine["data"]["metadata"] | {"name": "Mine"}}
        clash = put(client, "scene", "flat", data, base_revision=mine["revision"]["revision_id"])
        assert clash.status_code == 409, clash.text
        body = clash.json()
        assert body["code"] == "revision_conflict"
        assert body["details"]["current_number"] == 2
        # Re-read, apply the change again, save: the recovery the message asks for.
        current = body["details"]["current_revision_id"]
        data["metadata"]["name"] = "Mine, on top of theirs"
        assert put(client, "scene", "flat", data, base_revision=current).status_code == 200
    history = client.get(f"{url}/history", params={"limit": 2}).json()
    assert [r["number"] for r in history["revisions"]] == [3, 2]
    assert history["has_more"]
    changed = client.get(f"{url}/diff", params={"from": 1, "to": 3}).json()
    assert [c["path"] for c in changed["changes"]] == ["/metadata/name"]
    restored = client.post(f"{url}/restore", json={"revision": 1, "base_revision": None}).json()
    assert restored["revision"]["number"] == 4
    assert (
        client.get(url, params={"revision": "4"}).json()["text"]
        == client.get(url, params={"revision": "1"}).json()["text"]
    )


def test_dry_run_and_invalid_documents(client: httpx.Client, scene: str) -> None:
    url = "/projects/survey/documents/scene/flat"
    bad = {"patch": [{"op": "add", "path": "/nonsense", "value": 1}], "base_revision": 1}
    refused = client.patch(url, json=bad)
    assert refused.status_code == 422, refused.text
    assert refused.json()["code"] == "spec_validation"
    assert "/nonsense" in [i["path"] for i in refused.json()["issues"]]
    checked = client.patch(url, json=bad | {"dry_run": True})
    assert (checked.status_code, checked.json()["valid"]) == (200, False)

    broken = put(client, "scene", "other", "kind: scene\nschema_version: 0\nbogus: 1\n")
    assert broken.status_code == 422
    assert any(i["path"] for i in broken.json()["issues"])
    dry = put(client, "scene", "other", "kind: scene\n", dry_run=True)
    assert (dry.status_code, dry.json()["valid"]) == (200, False)
    assert client.get("/projects/survey/documents/scene/other").status_code == 404

    wrong = {"patch": [{"op": "replace", "path": "/sead", "value": 1}], "base_revision": None}
    path = client.patch(url, json=wrong)
    assert (path.status_code, path.json()["code"]) == (422, "patch_path")

    run_without_scene = put(client, "run", "main", RUN)
    assert run_without_scene.status_code == 422
    assert any(i["code"] == "reference_not_found" for i in run_without_scene.json()["issues"])


@pytest.mark.parametrize(
    ("method", "url", "body", "status", "code"),
    [
        ("GET", "/projects/nope", None, 404, "project_not_found"),
        ("GET", "/projects/Bad%20Slug", None, 422, "invalid_project"),
        ("GET", "/projects/survey/documents/scene/nope", None, 404, "document_not_found"),
        (
            "GET",
            "/projects/survey/documents/scene/flat?revision=9",
            None,
            404,
            "revision_not_found",
        ),
        ("GET", "/projects/survey/documents/nonsense/flat", None, 422, "invalid_request"),
        ("GET", "/projects?limit=0", None, 422, "invalid_argument"),
        ("GET", "/projects?limit=abc", None, 422, "invalid_request"),
        ("POST", "/projects", {"slug": "../up", "name": "x"}, 422, "invalid_project"),
        ("POST", "/projects", {"slug": "a"}, 422, "invalid_request"),
        ("GET", "/nothing", None, 404, "not_found"),
        ("PUT", "/projects", {}, 405, "method_not_allowed"),
    ],
)
def test_error_statuses(
    client: httpx.Client,
    server: Server,
    scene: str,
    method: str,
    url: str,
    body: Any,
    status: int,
    code: str,
) -> None:
    response = client.request(method, url, json=body)
    assert (response.status_code, response.json()["code"]) == (status, code), response.text
    assert str(server.workspace) not in response.text


@pytest.mark.parametrize(
    "body",
    [
        b'{"content": ' + b"[" * 100_000 + b"]" * 100_000 + b"}",
        b'{"content": {"a": NaN}}',
        b'{"content": "\\ud800"}',
        b'{"content": "x", "author": "\\ud800", "\\ud800": 1}',
        b"\xff\xfe",
        b"{",
    ],
)
def test_hostile_bodies_are_refused_not_crashed_on(
    client: httpx.Client, project: str, body: bytes
) -> None:
    response = client.put(
        "/projects/survey/documents/scene/x",
        content=body,
        headers={"content-type": "application/json"},
    )
    assert 400 <= response.status_code < 500, response.text
    assert response.json()["code"]


def test_catalog(client: httpx.Client) -> None:
    assert client.get("/info").json()["api_version"] == "1"
    assert "scene" in client.get("/schemas").json()["kinds"]
    assert client.get("/schemas/scene").json()["title"]
    assert client.get("/schemas/nope").status_code == 404
    presets = client.get("/presets").json()
    assert {"kind": "sensor", "id": "sentinel2a_msi"} in presets
    assert "kind: sensor" in client.get("/presets/sensor/sentinel2a_msi").json()["text"]
    assert client.get("/presets/sensor/nope").status_code == 404
    examples = client.get("/examples").json()
    assert {"kind": "run", "name": "vehicles_uav", "path": "vehicles_uav.run.yaml"} in examples
    assert client.get("/examples/scene/flat_site").json()["text"] == SCENE
    assert client.get("/examples/scene/nope").status_code == 404


def test_patch_and_restore_need_a_base_revision(client: httpx.Client, scene: str) -> None:
    url = "/projects/survey/documents/scene/flat"
    patch = {"patch": {"metadata": {"name": "Renamed"}}, "patch_format": "merge_patch"}
    restore = {"revision": 1}
    for method, path, body in (("PATCH", url, patch), ("POST", f"{url}/restore", restore)):
        silent = client.request(method, path, json=body)
        assert (silent.status_code, silent.json()["code"]) == (422, "invalid_request"), silent.text
    assert client.get(url).json()["revision"]["number"] == 1
    # null is the explicit "whatever is current"; a stale number is a conflict.
    assert client.patch(url, json=patch | {"base_revision": None}).json()["saved"]
    for method, path, body in (("PATCH", url, patch), ("POST", f"{url}/restore", restore)):
        stale = client.request(method, path, json=body | {"base_revision": 1})
        assert (stale.status_code, stale.json()["code"]) == (409, "revision_conflict")
    restored = client.post(f"{url}/restore", json=restore | {"base_revision": None})
    assert restored.json()["revision"]["number"] == 3, restored.text


def test_the_car_park_example_and_its_estimate(
    start_server: Callable[..., Server], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ORSS_ASSET_LIBRARY", raising=False)
    server = start_server(test_operations=True)
    with server.client(base_url=server.url + "/api/v1") as client:
        assert client.post("/projects", json={"slug": "first", "name": "First"}).status_code == 201
        made = client.post("/projects/first/examples/car-park")
        assert made.status_code == 201, made.text
        assert made.json() == {"run": "car_park", "vehicle_models": False}
        assert client.get("/projects/first/runs/car_park/check").json()["simple_shapes"]
        again = client.post("/projects/first/examples/car-park")
        assert again.status_code == 409, again.text

        # The route's wiring; what a named run changes is the runner's, tested below it.
        body = {"operation": "test.sleep_count"}
        of_run = client.post("/projects/first/runs/car_park/estimate", json=body)
        assert of_run.status_code == 200, of_run.text
        assert of_run.json()["time_s"] > 0
        nowhere = client.post("/projects/nope/runs/car_park/estimate", json=body)
        assert nowhere.status_code == 404, nowhere.text


def test_the_estimate_route_passes_the_run_and_the_parameters(
    start_server: Callable[..., Server], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ORSS_ASSET_LIBRARY", raising=False)
    builtins = OperationRegistry.with_builtins

    def with_render_run() -> OperationRegistry:
        registry = builtins()
        register_run_operation(registry)  # the real render.run, as `orss serve` has it
        return registry

    monkeypatch.setattr(OperationRegistry, "with_builtins", with_render_run)
    server = start_server(test_operations=True)
    with server.client(base_url=server.url + "/api/v1") as client:
        assert client.post("/projects", json={"slug": "first", "name": "First"}).status_code == 201
        assert client.post("/projects/first/examples/car-park").status_code == 201
        url = "/projects/first/runs/car_park/estimate"

        def estimate(preview: bool) -> dict:
            body = {"operation": "render.run", "parameters": {"preview": preview}}
            answer = client.post(url, json=body)
            assert answer.status_code == 200, answer.text
            return answer.json()

        preview, full = estimate(True), estimate(False)
        assert "320 x 240 pixels" in preview["basis"]  # this run's, not an order of magnitude
        assert full["basis"] != preview["basis"]
        assert preview["time_max_s"] > preview["time_s"] > 0
        missing = client.post(
            "/projects/first/runs/none/estimate", json={"operation": "render.run"}
        )
        assert missing.status_code == 404, missing.text


@pytest.mark.parametrize(
    "state",
    [
        RendererState(True),
        RendererState(False, "renderer_missing", "install it", "cmd"),
        RendererState(False, "renderer_broken", "reinstall it", "cmd", reason="/a/path.so"),
    ],
)
def test_info_says_whether_a_simulation_can_start(
    client: httpx.Client, monkeypatch: pytest.MonkeyPatch, state: RendererState
) -> None:
    monkeypatch.setattr(routes_catalog, "renderer_state", lambda: state)
    assert client.get("/info").json()["renderer"] == {
        "can_simulate": state.can_simulate,
        "code": state.code,
        "message": state.message,
        "command": state.command,
    }


def test_a_huge_tabulated_response_is_an_issue(client: httpx.Client, project: str) -> None:
    """WP-2.13e: values near the largest float are refused with a message, not a failure."""
    response = client.put(
        f"/projects/{project}/documents/sensor/huge",
        json={"content": HUGE_RESPONSE, "base_revision": None},
    )
    assert response.status_code < 500, response.text
    assert "at most 1e+06" in response.text


HUGE_RESPONSE = """\
kind: sensor
schema_version: 0
bands:
  type: list
  items:
    - {id: b, center_nm: 550, fwhm_nm: 50, response: {wavelength_nm: [500, 550, 600],
       relative_response: [0.0, 1.0e+308, 0.0]}}
camera: {type: gsd, gsd_m: 5, swath_m: 100}
platform: {altitude_m: 500000}
"""


def test_projects_are_renamed_sized_reopened_and_deleted_over_http(client: httpx.Client) -> None:
    body = {"slug": "a", "name": "Car park", "distinct_name": True}
    assert client.post("/projects", json=body).status_code == 201
    second = client.post("/projects", json=body | {"slug": "b"}).json()
    assert second["name"] == "Car park 2"
    assert client.patch("/projects/b", json={"name": "Car park"}).json()["name"] == "Car park 2"
    assert client.patch("/projects/b", json={"name": "Quay"}).json()["name"] == "Quay"
    assert client.patch("/projects/b", json={"name": ""}).status_code == 422

    assert client.get("/unused-example", params={"which": "car-park"}).json() == {"slug": None}
    assert client.post("/projects/a/examples/car-park").status_code == 201
    assert client.get("/unused-example", params={"which": "car-park"}).json() == {"slug": "a"}
    assert client.get("/unused-example", params={"which": "castle"}).status_code == 422
    examples = client.get("/example-projects").json()["examples"]
    assert [(e["key"], e["name"]) for e in examples] == [
        ("car-park", "Car park"),
        ("flat-site", "Flat site"),
    ]

    size = client.get("/projects/a/footprint").json()
    assert (size["name"], size["documents"], size["outputs"]) == ("Car park", 3, 0)
    assert size["bytes"] > 0
    assert client.delete("/projects/a").status_code == 409  # not empty, and not agreed
    assert client.delete("/projects/a", params={"force": True, "stop_jobs": True}).json()["deleted"]
    assert client.get("/projects/a/footprint").status_code == 404
