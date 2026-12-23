"""WP-2.4b criteria 5 and 6 over HTTP: the live picture of a job."""

import json
import time
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any

import httpx
import preview_ops
import pytest
import yaml
from apihelpers import Server

from orss.services.jobs import OperationSpec

SPEC = OperationSpec(
    name="render.run",
    function="preview_ops:publish",
    parameters="preview_ops:Parameters",
    result="preview_ops:Result",
    description="test",
)
JOBS = "/projects/survey/jobs"


@pytest.fixture(autouse=True)
def stand_in(server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    # for the job's worker process, which imports the stand-in by name
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent))
    server.app.state.context.runner._registry.register(SPEC, replace=True)


#: jobs of the test that is running, cancelled after it whatever happens to it
_SUBMITTED: list[str] = []


@pytest.fixture(autouse=True)
def no_job_left_behind(client: httpx.Client) -> Iterator[None]:
    _SUBMITTED.clear()
    yield
    for job_id in _SUBMITTED:
        client.post(f"/jobs/{job_id}/cancel")
    for job_id in _SUBMITTED:
        until(partial(over, client, job_id))


def over(client: httpx.Client, job_id: str) -> bool:
    return client.get(f"/jobs/{job_id}").json()["state"] in {"succeeded", "failed", "cancelled"}


def submit(client: httpx.Client, **parameters: Any) -> str:
    response = client.post(JOBS, json={"operation": "render.run", "parameters": parameters})
    assert response.status_code == 202, response.text
    _SUBMITTED.append(str(response.json()["job_id"]))
    return _SUBMITTED[-1]


def until(found: Callable[[], Any], seconds: float = 120.0) -> Any:
    deadline = time.monotonic() + seconds
    while not (value := found()):
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)
    return value


def preview(client: httpx.Client, job_id: str) -> dict[str, Any]:
    response = client.get(f"{JOBS}/{job_id}/preview")
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    return dict(response.json())


def live(client: httpx.Client, job_id: str, version: int = 1) -> dict[str, Any]:
    def found() -> Any:
        answer = preview(client, job_id)
        return answer if answer["picture"] == "live" and answer["live"]["version"] >= version else 0

    return dict(until(found))


def ended(client: httpx.Client, job_id: str, state: str) -> None:
    until(lambda: client.get(f"/jobs/{job_id}").json()["state"] == state)


def files(server: Server, job_id: str) -> list[str]:
    directory = server.app.state.context.runner.jobs_dir / job_id
    return sorted(p.name for p in directory.glob("*preview*"))


def go(server: Server, job_id: str) -> None:
    output = server.app.state.context.runner.inspect(job_id).output_dir
    (Path(output) / "go").touch()


def test_c5_picture_etag_and_reconnect_while_running(
    client: httpx.Client, server: Server, project: str, start_server: Callable[..., Server]
) -> None:
    job_id = submit(client, pictures=3)
    answer = live(client, job_id, 3)
    assert answer["job_state"] == "running"
    assert answer["live"]["tiles"] == ["coarse"]
    url = f"{JOBS}/{job_id}/preview.png"
    first = client.get(url)
    assert first.status_code == 200
    assert first.headers["content-type"] == "image/png"
    assert first.content == preview_ops.png(3)
    again = client.get(url, headers={"If-None-Match": first.headers["etag"]})
    assert (again.status_code, again.content) == (304, b"")
    other = client.get(url, headers={"If-None-Match": '"stale"'})
    assert other.content == first.content

    # a server started afresh on the same workspace (a restart) shows the same
    second = start_server(workspace=server.workspace, test_operations=True)
    with second.client(base_url=second.url + "/api/v1") as fresh:
        assert live(fresh, job_id, 3)["live"]["version"] == 3
        assert fresh.get(url).content == first.content
        fresh.post(f"/jobs/{job_id}/cancel")
    ended(client, job_id, "cancelled")


def test_c5_a_new_picture_is_a_job_event(
    client: httpx.Client, server: Server, project: str
) -> None:
    job_id = submit(client, pictures=2)
    live(client, job_id, 2)
    before = client.get(f"/jobs/{job_id}").json()["change_counter"]
    path = server.app.state.context.runner.jobs_dir / job_id / "progress.json"
    # the stand-in reports once, then each picture counts; the count is written after the
    # picture, so it may be a moment behind what was just read
    until(lambda: json.loads(path.read_text())["sequence"] == 3)
    progress = json.loads(path.read_text())
    assert progress["stage"] == "rendering tile 1 of 1"
    assert before >= 3
    client.post(f"/jobs/{job_id}/cancel")
    ended(client, job_id, "cancelled")


@pytest.mark.parametrize("then", ["wait", "fail", "die"])
def test_c6_c5_ending_without_success_leaves_no_picture(
    client: httpx.Client, server: Server, project: str, then: str
) -> None:
    job_id = submit(client, then=then)
    live(client, job_id)
    assert files(server, job_id) == ["preview.asked", "preview.json", "preview.png"]
    output = Path(server.app.state.context.runner.inspect(job_id).output_dir)
    assert not list(output.glob("*preview*")), "never in the output"
    # what a writer killed half way would leave
    (server.app.state.context.runner.jobs_dir / job_id / ".preview.png.ab12.tmp").write_bytes(b"x")
    if then == "wait":
        client.post(f"/jobs/{job_id}/cancel")
    else:
        go(server, job_id)
    state = "cancelled" if then == "wait" else "failed"
    ended(client, job_id, state)
    assert files(server, job_id) == []
    assert preview(client, job_id) == {
        "job_id": job_id,
        "job_state": state,
        "picture": "none",
        "live": None,
        "product_id": None,
        "message": None,
    }
    gone = client.get(f"{JOBS}/{job_id}/preview.png")
    assert (gone.status_code, gone.json()["code"]) == (404, "preview_not_available")


def test_c5_success_switches_to_the_final_picture_without_a_gap(
    client: httpx.Client, server: Server, project: str
) -> None:
    job_id = submit(client, then="succeed")
    live(client, job_id)
    url = f"{JOBS}/{job_id}/preview.png"
    before = client.get(url)
    go(server, job_id)
    seen = []

    def final() -> bool:
        response = client.get(url)
        assert response.status_code == 200, "no moment without a picture"
        seen.append(response.content)
        return bool(preview(client, job_id)["picture"] == "final")

    until(final)
    assert preview(client, job_id)["job_state"] == "succeeded"
    after = client.get(url)
    assert after.content == preview_ops.png(200)
    assert after.headers["etag"] != before.headers["etag"]
    assert files(server, job_id) == []


def test_c5_no_picture_for_another_project_or_an_unknown_job(
    client: httpx.Client, server: Server, project: str
) -> None:
    job_id = submit(client)
    live(client, job_id)
    assert client.post("/projects", json={"slug": "other", "name": "Other"}).status_code == 201
    for url in (
        f"/projects/other/jobs/{job_id}/preview",
        f"/projects/other/jobs/{job_id}/preview.png",
        f"{JOBS}/nosuchjob/preview",
        f"{JOBS}/nosuchjob/preview.png",
    ):
        response = client.get(url)
        assert (response.status_code, response.json()["code"]) == (404, "unknown_job"), url
    missing = client.get(f"/projects/absent/jobs/{job_id}/preview")
    assert missing.json()["code"] == "project_not_found"
    client.post(f"/jobs/{job_id}/cancel")
    ended(client, job_id, "cancelled")


def test_c5_the_access_token_is_required(start_server: Callable[..., Server]) -> None:
    guarded = start_server(token="secret-token-0123456789", test_operations=True)  # noqa: S106
    with guarded.client() as anonymous:
        for name in ("preview", "preview.png"):
            response = anonymous.get(f"/api/v1/projects/survey/jobs/abc/{name}")
            assert response.status_code == 401


def test_c5_a_real_render_over_http(
    client: httpx.Client, server: Server, project: str, tmp_path: Path
) -> None:
    """The real operation: while it runs a live picture, afterwards the quicklook."""
    from orss.services.run.job import RENDER_RUN_SPEC

    server.app.state.context.runner._registry.register(RENDER_RUN_SPEC, replace=True)
    documents = {
        ("scene", "main"): {
            "kind": "scene",
            "schema_version": 0,
            "sun": {"type": "angles", "solar_zenith_deg": 40.0, "solar_azimuth_deg": 150.0},
            "ground": {"material": "grey"},
            "materials": {"grey": {"reflectance": 0.3}},
        },
        ("sensor", "main"): {
            "kind": "sensor",
            "schema_version": 0,
            "bands": {
                "type": "list",
                "items": [{"id": "g", "center_nm": 550.0, "fwhm_nm": 40.0}],
            },
            "camera": {"type": "gsd", "gsd_m": 0.5, "swath_m": 192.0},
            "platform": {"altitude_m": 500.0},
            "detector": {"integration_time_s": 0.001},
            "optics": {"aperture_diameter_mm": 25.0, "transmission": 0.9},
        },
        ("atmosphere", "none"): {
            "kind": "atmosphere",
            "schema_version": 0,
            "model": {"type": "none"},
        },
        ("run", "main"): {
            "kind": "run",
            "schema_version": 0,
            "scene": {"path": "scenes/main.yaml"},
            "sensor": {"path": "sensors/main.yaml"},
            "atmosphere": {"path": "atmospheres/none.yaml"},
            "seed": 3,
            "samples_per_pixel": 256,
        },
    }
    root = server.app.state.context.workspace.path("survey")
    from orss.services.projects import save_document

    for (kind, name), document in documents.items():
        save_document(root, kind, name, yaml.safe_load(yaml.safe_dump(document)))
    response = client.post(JOBS, json={"operation": "render.run", "run_name": "main"})
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    seen = set()

    def watch() -> bool:
        answer = preview(client, job_id)
        seen.add(answer["picture"])
        if answer["picture"] != "none":
            assert client.get(f"{JOBS}/{job_id}/preview.png").status_code == 200
        return bool(answer["picture"] == "final")

    until(watch, 300.0)
    assert seen >= {"live", "final"}
    assert files(server, job_id) == []


def test_c5_cache_headers_and_conditional_requests(
    client: httpx.Client, server: Server, project: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Weak tags and ``*`` match, HEAD answers, and nothing decodes the quicklook unless its
    bytes are sent."""
    from orss.services.run import preview as service

    made: list[str] = []
    plain = service.job_picture

    def counting(project: Any, output_path: str) -> bytes | None:
        made.append(output_path)
        return plain(project, output_path)

    monkeypatch.setattr(service, "job_picture", counting)
    job_id = submit(client, then="succeed")
    live(client, job_id)
    url = f"{JOBS}/{job_id}/preview.png"
    first = client.get(url)
    assert first.headers["cache-control"] == "private, no-cache"
    tag = first.headers["etag"]
    for wanted in (f"W/{tag}", "*", f'"other", {tag}'):
        again = client.get(url, headers={"If-None-Match": wanted})
        assert (again.status_code, again.headers["cache-control"]) == (304, "private, no-cache")
    head = client.head(url)
    assert (head.status_code, head.content, head.headers["etag"]) == (200, b"", tag)
    assert client.head(url, headers={"If-None-Match": tag}).status_code == 304
    assert client.head(f"{JOBS}/{job_id}/preview").status_code == 200

    go(server, job_id)
    ended(client, job_id, "succeeded")
    finished = preview(client, job_id)
    assert finished["picture"] == "final"
    # the product is named at once, without waiting for the list of products
    assert finished["product_id"] == f"{job_id}~product.zarr"
    head = client.head(url)
    assert head.status_code == 200
    assert head.headers["x-orss-preview-version"] == "final"
    final = head.headers["etag"]
    assert final != tag
    assert client.get(url, headers={"If-None-Match": final}).status_code == 304
    assert made == [], "neither the state, HEAD nor a 304 reads the quicklook"
    one, two = client.get(url), client.get(url)
    assert one.content == two.content
    assert one.headers["etag"] == final
    assert len(made) == 1, "rendered once, then from the cache"


def test_c5_a_job_that_ends_between_the_two_reads_shows_the_final_picture(
    client: httpx.Client, server: Server, project: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_id = submit(client, then="succeed")
    live(client, job_id)
    runner = server.app.state.context.runner

    def ending(job: str) -> None:
        go(server, job)
        ended(client, job, "succeeded")

    monkeypatch.setattr(runner, "preview_files", ending)
    assert preview(client, job_id)["picture"] == "final"


def test_c5_a_picture_too_large_to_serve_is_said(
    client: httpx.Client, server: Server, project: str
) -> None:
    job_id = submit(client)
    live(client, job_id)
    path = server.app.state.context.runner.jobs_dir / job_id / "preview.json"
    path.write_bytes(b" " * ((4 << 20) + 1))
    answer = preview(client, job_id)
    assert answer["picture"] == "none"
    assert "preview state" in answer["message"]
    response = client.get(f"{JOBS}/{job_id}/preview.png")
    assert response.status_code == 404
    assert "bytes" in response.json()["message"]


def test_head_of_the_state_answers_as_get_does(client: httpx.Client, project: str) -> None:
    """HEAD on the JSON route once went to the picture's handler: 404 where GET said 200."""
    job_id = submit(client, pictures=0)
    ended_or_waiting = f"{JOBS}/{job_id}/preview"  # no picture: the PNG route answers 404
    until(lambda: preview(client, job_id)["picture"] == "none")
    get, head = client.get(ended_or_waiting), client.head(ended_or_waiting)
    assert (get.status_code, head.status_code) == (200, 200)
    assert head.content == b""
    for name in ("content-type", "cache-control"):
        assert head.headers[name] == get.headers[name]
    assert "etag" not in head.headers
    assert client.head(f"{JOBS}/{job_id}/preview.png").status_code == 404
    assert client.head(f"{JOBS}/nosuchjob/preview").status_code == 404
