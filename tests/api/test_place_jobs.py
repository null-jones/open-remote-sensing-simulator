"""WP-2.10c2: ``scene.from_map`` through the generic HTTP jobs route."""

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from apihelpers import Server
from tests.osm.test_pbf import data_block, num, pbf, raw, zig
from tests.services.place.small_map import ORIGIN, hamlet

from orss.services import place_map
from orss.services.operations import register_user_operations
from orss.services.place_map import keep_map

BOX = {"latitude_deg": ORIGIN[0], "longitude_deg": ORIGIN[1], "width_m": 200, "height_m": 200}


@pytest.fixture
def server(start_server: Callable[..., Server]) -> Server:
    """The server with the operations `orss studio` offers."""
    register_user_operations()
    return start_server()


@pytest.fixture
def town(server: Server, project: str, tmp_path: Path) -> str:
    source = tmp_path / "area.osm"
    source.write_bytes(hamlet().xml())
    return keep_map(tmp_path / "workspace" / project, source).name


def submit(client: httpx.Client, **parameters: object) -> httpx.Response:
    return client.post(
        "/projects/survey/jobs", json={"operation": "scene.from_map", "parameters": parameters}
    )


def jobs(client: httpx.Client) -> list[object]:
    return client.get("/projects/survey/jobs").json()["jobs"]


@pytest.mark.parametrize(
    "change",
    [
        {"box": BOX | {"width_m": 5000}},
        {"box": {"south_deg": -80, "west_deg": -170, "north_deg": 80, "east_deg": 170}},
        {"box": BOX | {"width_m": 1e308}},
        {"map": "../../project.yaml"},
        {"map": "/etc/passwd"},
        {"map": "missing.osm"},
        {"name": "<script>alert(1)</script>"},
        {"name": "a" * 100_000},
        {"seed": 2**80},
        {"options": {"occupancy": 1e9}},
        {"sensor_altitude_m": 1e12},
        {"surprise": True},
    ],
    ids=[
        "wide", "world", "huge-width", "traversal", "absolute", "missing", "markup", "long-name",
        "seed", "option", "altitude", "unknown-field",
    ],
)  # fmt: skip
def test_wp210c2_a_hostile_or_oversized_request_is_refused_at_submit(
    client: httpx.Client, town: str, tmp_path: Path, change: dict[str, object]
) -> None:
    response = submit(client, **({"map": town, "box": BOX} | change))
    assert response.status_code == 422, response.text
    assert len(response.text) < 20_000
    assert str(tmp_path) not in response.text
    assert jobs(client) == []


def test_wp210c2_a_body_over_the_limit_is_refused(client: httpx.Client, town: str) -> None:
    response = submit(client, map=town, box=BOX, name="a" * (9 * 1024 * 1024))
    assert response.status_code == 413


def test_wp210c2_the_result_and_status_hold_no_path_of_the_server(
    client: httpx.Client, server: Server, town: str, tmp_path: Path
) -> None:
    response = submit(client, map=town, box=BOX, seed=3)
    assert response.status_code == 202, response.text
    job = response.json()["job_id"]
    done = server.app.state.context.runner.wait(job, timeout_s=60)
    assert done.status.state == "succeeded", done.status.error
    result = client.get(f"/jobs/{job}/result")
    assert result.status_code == 200
    seen = result.text + client.get(f"/jobs/{job}").text + json.dumps(jobs(client))
    assert str(tmp_path) not in seen
    assert str(Path.home()) not in seen


def test_wp210c2_many_submits_of_a_costly_map_leave_the_server_answering(
    client: httpx.Client,
    server: Server,
    project: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # a few kilobytes that ask the reader for nine million fields
    node = raw(1, num(1, zig(1)) + num(8, zig(520000000)) + num(9, zig(50000000)))
    block = data_block([], node) + b"\xf8\x01\x00" * 3_000_000
    source = tmp_path / "costly.osm.pbf"
    source.write_bytes(pbf(data_block([], node)))
    workspace = tmp_path / "workspace" / project
    name = keep_map(workspace, source).name
    costly = pbf(block, block, block)
    assert len(costly) < 40_000
    (workspace / "documents" / "scenes" / "maps" / "costly.osm.pbf").write_bytes(costly)
    assert name != "costly.osm.pbf"
    jobs_made: list[str] = []
    codes: list[int] = []

    def ask() -> None:
        response = submit(client, map="costly.osm.pbf", box=BOX)
        codes.append(response.status_code)
        if response.status_code == 202:
            jobs_made.append(response.json()["job_id"])

    # wp217i: what made the server slow was reading the map at submit, so the reads in the
    # server's process are counted, which a busy computer does not change (jobs run apart)
    reads: list[object] = []

    def counted(real: Callable[..., object]) -> Callable[..., object]:
        def read(*args: object, **kwargs: object) -> object:
            reads.append(args[0])
            return real(*args, **kwargs)

        return read

    for reader in ("_file_bytes", "parse_osm"):
        monkeypatch.setattr(place_map, reader, counted(getattr(place_map, reader)))
    threads = [threading.Thread(target=ask) for _ in range(44)]
    try:
        for thread in threads:
            thread.start()
        while any(thread.is_alive() for thread in threads):
            assert client.get("/projects/survey").status_code == 200
            time.sleep(0.05)
        for thread in threads:
            thread.join(60)
    finally:
        for job in jobs_made:
            client.post(f"/jobs/{job}/cancel")
    assert set(codes) <= {202, 429}, codes
    assert 202 in codes
    assert reads == []
