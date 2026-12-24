"""WP-2.14k: what a scene needs and fetching it over HTTP, as a job, against the loopback test
server."""

import importlib.util
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest
from apihelpers import Server
from tests.scene.recipes.published_fixtures import publishable_library
from tests.services.dataserver import CONTENT, Script, serving

from orss.services import model_jobs
from orss.services.jobs import DEFAULT_REGISTRY
from orss.services.jobs.models import OperationSpec
from orss.services.recipes import save_recipe


@pytest.fixture(scope="module")
def release(tmp_path_factory: pytest.TempPathFactory) -> Path:
    top = tmp_path_factory.mktemp("api_release")
    path = Path(__file__).resolve().parents[2] / "scripts/build_models_release.py"
    spec = importlib.util.spec_from_file_location("orss_build_models_release_3", path)
    assert spec
    assert spec.loader
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    _, refused = script.build(
        publishable_library(top / "library"),
        top / "out",
        index_out=top / "index.json.gz",
        names=(),
    )
    assert not refused
    return top / "out"


@pytest.fixture
def source(release: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Script]:
    for path in release.glob("*.zip"):
        monkeypatch.setitem(CONTENT, path.name, path.read_bytes())
    with serving() as script:
        yield script


@pytest.fixture
def wired(
    release: Path, source: Script, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Path]:
    """This process and the job's: the test index, cache and server."""
    data = tmp_path / "data"
    monkeypatch.delenv("ORSS_ASSET_LIBRARY", raising=False)
    monkeypatch.setenv("ORSS_TEST_MODELS_INDEX", str(release / "models-index.json"))
    monkeypatch.setenv("ORSS_TEST_MODELS_CACHE", str(data))
    monkeypatch.setenv("ORSS_TEST_MODELS_URL", source.url(""))
    from tests.services import models_job

    models_job.wire(monkeypatch.setattr)
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parents[2]))
    # the job process runs the real job with the test's index, cache and server
    monkeypatch.setattr(
        model_jobs,
        "_SPEC",
        OperationSpec(
            name="models.fetch",
            function="tests.services.models_job:fetch_job",
            parameters="orss.services.model_jobs:ModelFetchParameters",
            result="orss.services.model_jobs:ModelFetchResult",
        ),
    )
    before = DEFAULT_REGISTRY._operations.pop("models.fetch", None)
    yield data
    if before is None:
        DEFAULT_REGISTRY._operations.pop("models.fetch", None)
    else:
        DEFAULT_REGISTRY._operations["models.fetch"] = before


@pytest.fixture
def client(wired: Path, start_server: Callable[..., Server]) -> Iterator[httpx.Client]:
    """A server with the real registry of operations, as ``orss serve`` has."""
    server = start_server()
    with server.client(base_url=server.url + "/api/v1") as found:
        yield found


def _wait(client: httpx.Client, job: str) -> dict[str, object]:
    deadline = time.monotonic() + 60
    while (status := client.get(f"/jobs/{job}").json())["state"] in (
        "queued",
        "starting",
        "running",
    ):
        assert time.monotonic() < deadline, status
        time.sleep(0.05)
    return status  # type: ignore[no-any-return]


def test_needed_and_fetched_over_http(
    wired: Path,
    source: Script,
    tmp_path: Path,
    client: httpx.Client,
    project: str,
) -> None:
    """A scene's missing published models are listed with their size; the job fetches them
    and copies them beside the scene; then nothing is needed."""
    workspace = tmp_path / "workspace" / project
    from orss.services.recipes import asset_library

    library = asset_library(published=True)
    assert library is not None
    save_recipe(workspace, "park", "car_park", {"seed": 2, "bays": 20}, library=library)
    where = {"project": project, "scene": "park"}
    needed = client.get("/models/needed", params=where).json()
    assert needed["total_bytes"] == sum(m["download_bytes"] for m in needed["models"]) > 0
    assert needed["job"] is None
    assert all(set(m) >= {"id", "name", "author", "licence"} for m in needed["models"])

    started = client.post("/models/fetch", json=where)
    assert started.status_code == 202, started.text
    done = _wait(client, started.json()["job_id"])
    assert done["state"] == "succeeded", done
    result = client.get(f"/jobs/{started.json()['job_id']}/result").json()["result"]
    assert set(result["fetched"]) == {m["id"] for m in needed["models"]}
    assert result["files_installed"] > 0
    after = client.get("/models/needed", params=where).json()
    assert after["models"] == []
    assert after["total_bytes"] == 0
    assert (workspace / "documents/scenes/assets").is_dir()


def test_refusals_over_http(wired: Path, client: httpx.Client) -> None:
    unknown = client.post("/models/fetch", json={"models": ["nothing"]})
    assert unknown.status_code == 404
    assert unknown.json()["code"] == "unknown_model"
    for body in ({}, {"scene": "park"}, {"project": "p", "models": ["x"]}, {"url": "x"}):
        assert client.post("/models/fetch", json=body).status_code == 422, body
    assert client.get("/models/needed", params={"project": "p", "scene": "s"}).status_code == 404


def test_ids_without_a_scene_and_one_at_a_time(
    wired: Path, client: httpx.Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ids of the index can be fetched with no project; a second fetch is refused while one is
    running."""
    body = {"models": ["suv_compact"], "fine": True}
    started = client.post("/models/fetch", json=body)
    assert started.status_code == 202, started.text
    done = _wait(client, started.json()["job_id"])
    assert done["state"] == "succeeded", done
    result = client.get(f"/jobs/{done['job_id']}/result").json()["result"]
    assert result == {"fetched": ["suv_compact"], "files_installed": 0, "unknown_paths": []}
    assert (wired / "models-v1/vehicles/suv_compact/third_party/l1.glb").is_file()
    monkeypatch.setattr(model_jobs, "running_model_fetch", lambda _: object())
    busy = client.post("/models/fetch", json=body)
    assert (busy.status_code, busy.json()["code"]) == (409, "data_busy")


def test_the_example_says_what_it_lacks_and_can_be_written_with_simple_shapes(
    start_server: Callable[..., Server], wired: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14p, points 1 and 2: with nothing set the car park example draws from the published
    models and the answer says what is missing; without a network it can be written again with
    simple shapes, and that can be undone."""
    monkeypatch.delenv("ORSS_PUBLISHED_MODELS", raising=False)
    server = start_server()
    with server.client(base_url=server.url + "/api/v1") as client:
        client.post("/projects", json={"slug": "first", "name": "First"})
        made = client.post("/projects/first/examples/car-park").json()
        missing = made["missing_models"]
        assert missing["total_bytes"] > 0
        assert missing["models"]
        at = {"project": "first", "scene": "car_park"}

        def needed() -> dict:
            return client.get("/models/needed", params=at).json()

        assert needed()["simple_shapes"]
        done = client.post("/models/simple-shapes", json=at)
        assert done.status_code == 201, done.text
        assert done.json() == {"revision": 2, "previous": 1}
        assert needed()["models"] == []
        assert not needed()["simple_shapes"]
        url = "/projects/first/documents/scene/car_park"
        text = client.get(url).json()["text"]
        assert "type: mesh" not in text
        assert "seed: 0" in text
        # not the example as written any more: nothing to write again
        refused = client.post("/models/simple-shapes", json=at)
        assert (refused.status_code, refused.json()["code"]) == (422, "invalid_argument")
        restored = client.post(f"{url}/restore", json={"revision": 1, "base_revision": 2})
        assert restored.status_code == 200, restored.text
        assert needed()["models"] == missing["models"]
        # undone, it is the example as written again, and can be chosen again
        assert needed()["simple_shapes"]
        again = client.post("/models/simple-shapes", json=at)
        assert again.json() == {"revision": 4, "previous": 3}, again.text


def test_an_edited_scene_is_not_rewritten(
    start_server: Callable[..., Server], wired: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14p, point 2: a scene somebody changed is never replaced by the simple one."""
    monkeypatch.delenv("ORSS_PUBLISHED_MODELS", raising=False)
    server = start_server()
    with server.client(base_url=server.url + "/api/v1") as client:
        client.post("/projects", json={"slug": "first", "name": "First"})
        client.post("/projects/first/examples/car-park")
        url = "/projects/first/documents/scene/car_park"
        now = client.get(url).json()["text"].replace("name: Car park", "name: Mine")
        saved = client.put(url, json={"content": now, "base_revision": 1, "author": "ana"})
        assert saved.status_code == 200, saved.text
        at = {"project": "first", "scene": "car_park"}
        assert not client.get("/models/needed", params=at).json()["simple_shapes"]
        refused = client.post("/models/simple-shapes", json=at)
        assert refused.status_code == 422, refused.text
        assert client.get(url).json()["text"] == now
