"""Jobs and their event streams over HTTP."""

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from apihelpers import Server

from orss.api import routes_jobs


def submit(client: httpx.Client, **parameters: Any) -> str:
    response = client.post(
        "/projects/survey/jobs",
        json={"operation": "test.sleep_count", "parameters": parameters},
    )
    assert response.status_code == 202, response.text
    return response.json()["job_id"]


def events(response: httpx.Response) -> Iterator[dict[str, str]]:
    event: dict[str, str] = {}
    for line in response.iter_lines():
        if not line:
            if "event" in event:
                yield event
            event = {}
        elif not line.startswith(":"):
            key, _, value = line.partition(": ")
            event[key] = value


def test_event_stream_survives_a_reconnect(client: httpx.Client, project: str) -> None:
    job_id = submit(client, steps=8, step_interval_s=0.3)
    url = f"/jobs/{job_id}/events"
    with client.stream("GET", url) as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        first = next(events(response))  # then the connection drops
    last = first["id"]
    with client.stream("GET", url, headers={"Last-Event-ID": last}) as response:
        rest = list(events(response))
    ids = [int(last), *(int(e["id"]) for e in rest)]
    assert ids == sorted(set(ids)), "the last seen state is not sent again"
    final = json.loads(rest[-1]["data"])
    assert final["state"] == "succeeded"
    assert final["progress"]["fraction"] == 1.0
    # A client that already has the final state is told to stop reconnecting.
    assert client.get(url, headers={"Last-Event-ID": rest[-1]["id"]}).status_code == 204
    assert client.get(f"/jobs/{job_id}/result").json()["state"] == "succeeded"


def test_cancel_a_job(client: httpx.Client, server: Server, project: str) -> None:
    job_id = submit(client, steps=200, step_interval_s=0.2)
    early = client.get(f"/jobs/{job_id}/result")
    assert (early.status_code, early.json()["code"]) == (409, "job_not_finished")
    assert client.delete(f"/jobs/{job_id}").status_code == 409
    busy = client.delete("/projects/survey", params={"force": True})
    assert (busy.status_code, busy.json()["code"]) == (409, "project_busy")
    with client.stream("GET", f"/jobs/{job_id}/events") as response:
        stream = events(response)
        next(stream)
        assert client.post(f"/jobs/{job_id}/cancel").status_code == 200
        final = json.loads(list(stream)[-1]["data"])
    assert final["state"] == "cancelled"
    status = client.get(f"/jobs/{job_id}")
    assert status.json()["state"] == "cancelled"
    assert str(server.workspace) not in status.text
    assert client.delete(f"/jobs/{job_id}").status_code == 204
    assert client.get(f"/jobs/{job_id}").status_code == 404


def test_listing_and_refusals(client: httpx.Client, project: str) -> None:
    operations = client.get("/operations").json()
    assert "test.sleep_count" in [o["name"] for o in operations]
    estimate = client.post("/jobs/estimate", json={"operation": "test.sleep_count"})
    assert estimate.json()["time_s"] > 0, estimate.text
    ids = [submit(client, steps=1, step_interval_s=0.0) for _ in range(3)]
    page = client.get("/projects/survey/jobs", params={"limit": 2}).json()
    assert [j["job_id"] for j in page["jobs"]] == ids[::-1][:2]
    after = {"limit": 2, "cursor": page["next_cursor"]}
    rest = client.get("/projects/survey/jobs", params=after).json()
    assert [j["job_id"] for j in rest["jobs"]] == ids[:1]
    everything = client.get("/jobs", params={"state": ["queued", "running", "succeeded"]})
    assert len(everything.json()["jobs"]) == 3

    bad = client.post(
        "/projects/survey/jobs",
        json={"operation": "test.sleep_count", "parameters": {"steps": "many"}},
    )
    assert (bad.status_code, bad.json()["code"]) == (422, "invalid_parameters")
    assert bad.json()["field_errors"][0]["path"] == "parameters.steps"
    unknown = client.post("/projects/survey/jobs", json={"operation": "nope"})
    assert (unknown.status_code, unknown.json()["code"]) == (422, "unknown_operation")
    nowhere = client.post("/projects/nope/jobs", json={"operation": "test.sleep_count"})
    assert nowhere.status_code == 404
    escape = client.post(
        "/projects/survey/jobs", json={"operation": "test.sleep_count", "output_dir": "/srv/x"}
    )
    assert escape.status_code == 422
    assert client.get("/jobs/../../etc").status_code in (403, 404)
    assert client.get("/jobs/nope/events").json()["code"] == "unknown_job"


def test_too_many_event_streams(
    client: httpx.Client, project: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(routes_jobs, "MAX_EVENT_STREAMS", 0)
    job_id = submit(client, steps=1, step_interval_s=0.0)
    assert client.get(f"/jobs/{job_id}/events").status_code == 503


def test_keepalive_and_a_job_that_vanishes(
    client: httpx.Client, server: Server, project: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(routes_jobs, "_KEEPALIVE_S", 0.0)
    job_id = submit(client, steps=100, step_interval_s=2.0)
    with client.stream("GET", f"/jobs/{job_id}/events") as response:
        lines = response.iter_lines()
        assert any(line == ": keep-alive" for line in lines)
        runner = server.app.state.context.runner
        real = runner.status

        def vanished(*_: object, **__: object) -> None:
            real("job-000000000000")

        monkeypatch.setattr(runner, "status", vanished)
        assert any(line == "event: problem" for line in lines)
    monkeypatch.undo()
    client.post(f"/jobs/{job_id}/cancel")
    assert server.app.state.context.runner.wait(job_id, 30).status.state == "cancelled"
