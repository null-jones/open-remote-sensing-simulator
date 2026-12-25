"""WP-2.10c7a (tests named wp210c7a): a map file sent over HTTP, its plan and a box of it."""

import base64
import threading
import time
from pathlib import Path

import httpx
import pytest
from apihelpers import Server
from tests.services.place.small_map import hamlet

from orss.services.place_plan import MapReader, MapStreets
from orss.services.place_upload import PIECE_BYTES


def files(tmp_path: Path) -> set[str]:
    root = tmp_path / "workspace" / "survey"
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def start(client: httpx.Client, size: int) -> httpx.Response:
    return client.post("/projects/survey/maps/uploads", json={"size_bytes": size})


def send(client: httpx.Client, upload: str, index: int, data: bytes) -> httpx.Response:
    return client.put(
        f"/projects/survey/maps/uploads/{upload}/pieces/{index}",
        json={"data": base64.b64encode(data).decode()},
    )


def test_wp210c7a_criterion9_a_map_is_sent_planned_and_boxed(
    client: httpx.Client, project: str
) -> None:
    data = hamlet().xml()
    begun = start(client, len(data))
    assert begun.status_code == 201, begun.text
    upload = begun.json()["upload_id"]
    assert begun.json()["piece_bytes"] == PIECE_BYTES
    assert send(client, upload, 0, data).status_code == 200
    kept = client.post(f"/projects/{project}/maps/uploads/{upload}/finish")
    assert kept.status_code == 200, kept.text
    name = kept.json()["name"]
    plan = client.get(f"/projects/{project}/maps/{name}/plan").json()
    assert {o["kind"] for o in plan["outlines"]} >= {"building", "road", "water", "tree"}
    found = client.post(f"/projects/{project}/maps/{name}/box", json={}).json()
    assert (found["buildings"], found["heights_guessed"], found["trees"]) == (6, 4, 4)
    assert found["road_km"] == pytest.approx(0.22, abs=0.02)
    assert found["box"]["width_m"] == 300
    job = client.post(
        f"/projects/{project}/jobs",
        json={"operation": "scene.from_map", "parameters": {"map": name, "box": found["box"]}},
    )
    assert job.status_code != 404


def test_wp210c7a_criterion3_refusals_are_answers_with_reasons(
    client: httpx.Client, project: str, tmp_path: Path
) -> None:
    before = files(tmp_path)
    large = start(client, 300 * 2**20)
    assert (large.status_code, large.json()["code"]) == (422, "upload_refused")
    upload = start(client, 9).json()["upload_id"]
    assert send(client, upload, 1, b"x").json()["code"] == "upload_state"
    assert send(client, upload, 0, b"not a map").status_code == 200
    refused = client.post(f"/projects/{project}/maps/uploads/{upload}/finish")
    assert (refused.status_code, refused.json()["code"][:3]) == (422, "osm")
    assert str(tmp_path) not in refused.text
    gone = send(client, upload, 1, b"x")
    assert (gone.status_code, gone.json()["code"]) == (404, "upload_not_found")
    assert files(tmp_path) == before


def test_wp210c7a_criterion4_cancel_wrong_pieces_and_path_tricks(
    client: httpx.Client, project: str, tmp_path: Path
) -> None:
    before = files(tmp_path)
    upload = start(client, 10).json()["upload_id"]
    assert client.delete(f"/projects/{project}/maps/uploads/{upload}").status_code == 204
    assert client.delete(f"/projects/{project}/maps/uploads/{upload}").status_code == 204
    assert send(client, upload, 0, b"0123456789").status_code == 404
    upload = start(client, 10).json()["upload_id"]
    bad = client.put(
        f"/projects/{project}/maps/uploads/{upload}/pieces/0", json={"data": "!!not base64"}
    )
    assert bad.status_code == 422
    assert send(client, upload, 0, b"0" * 11).json()["code"] == "upload_refused"
    for trick in ("..%2F..%2Fproject.yaml", "%00", "x" * 2000):
        assert send(client, trick, 0, b"0").status_code in (404, 405, 422)
    named = client.post(
        f"/projects/{project}/maps/uploads", json={"size_bytes": 3, "name": "../../x"}
    )
    assert named.status_code == 422  # no name is taken from a client
    for name in ("..%2Fproject.yaml", "missing.osm", ".hidden"):
        assert client.get(f"/projects/{project}/maps/{name}/plan").status_code in (404, 405, 422)
    over = client.put(
        f"/projects/{project}/maps/uploads/{upload}/pieces/0",
        json={"data": "A" * (9 * 1024 * 1024)},
    )
    assert over.status_code == 413
    assert files(tmp_path) == before


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({"Origin": "https://elsewhere.example"}, 403),
        ({"Sec-Fetch-Site": "cross-site"}, 403),
        ({"Host": "elsewhere.example"}, 403),
        ({"Content-Type": "text/plain"}, 415),
    ],
    ids=["origin", "fetch-site", "host", "not-json"],
)
def test_wp210c7a_criterion4_the_routes_have_the_access_rules_of_the_others(
    client: httpx.Client, server: Server, project: str, headers: dict[str, str], status: int
) -> None:
    upload = start(client, 4).json()["upload_id"]
    base = f"/projects/{project}/maps/uploads"
    for method, path, body in (
        ("POST", base, b'{"size_bytes": 4}'),
        ("PUT", f"{base}/{upload}/pieces/0", b'{"data": "YWJjZA=="}'),
        ("POST", f"{base}/{upload}/finish", b"{}"),
    ):
        answer = client.request(
            method, path, content=body, headers={"Content-Type": "application/json", **headers}
        )
        assert answer.status_code == status, (method, path, answer.text)


def test_wp210c7a_criterion4_with_a_token_nothing_is_taken_without_it(
    start_server: object, tmp_path: Path
) -> None:
    server = start_server(token="s" * 32)  # type: ignore[operator]
    with server.client(base_url=server.url + "/api/v1") as client:
        for method, path in (
            ("POST", "/projects/survey/maps/uploads"),
            ("DELETE", "/projects/survey/maps/uploads/x"),
            ("GET", "/projects/survey/maps/x.osm/plan"),
        ):
            assert client.request(method, path).status_code == 401, path


def test_wp210c7a_criterion9_the_streets_and_a_wider_plan_are_routes(
    client: httpx.Client, project: str
) -> None:
    town = hamlet()
    town.way([(-80, 60), (80, 60)], highway="residential", name="Mill Lane")
    data = town.xml()
    upload = start(client, len(data)).json()["upload_id"]
    send(client, upload, 0, data)
    name = client.post(f"/projects/{project}/maps/uploads/{upload}/finish").json()["name"]
    streets = client.get(f"/projects/{project}/maps/{name}/streets").json()["streets"]
    assert [s["name"] for s in streets] == ["Mill Lane"]
    plan = client.get(f"/projects/{project}/maps/{name}/plan", params={"span_m": 3000})
    assert plan.status_code == 200, plan.text
    assert any(o["name"] == "Mill Lane" for o in plan.json()["outlines"])
    wrong = client.get(f"/projects/{project}/maps/{name}/plan", params={"span_m": "nan"})
    assert wrong.status_code == 422


def test_wp210c7a_criterion4_maps_are_read_one_at_a_time(
    client: httpx.Client, project: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    reading: list[int] = [0]
    most: list[int] = []

    def slow(self: MapReader, root: object, name: str) -> MapStreets:
        reading[0] += 1
        most.append(reading[0])
        time.sleep(0.3)
        reading[0] -= 1
        return MapStreets(streets=())

    monkeypatch.setattr(MapReader, "streets", slow)
    url = f"{client.base_url}projects/{project}/maps/x.osm/streets"
    asks = [threading.Thread(target=lambda: client.get(url).raise_for_status()) for _ in range(3)]
    for ask in asks:
        ask.start()
    for ask in asks:
        ask.join()
    assert most == [1, 1, 1]
