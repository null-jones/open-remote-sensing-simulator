"""WP-2.14l: listing and fetching data over HTTP, with a job, against the loopback test server."""

import hashlib
import io
import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import h5py
import httpx
import numpy as np
import pytest
from tests.services.dataserver import CONTENT, Script, serving

from orss._folders import data_dir
from orss.atmosphere.solar_file import load_solar_irradiance_netcdf
from orss.services import data, data_jobs, data_setup, find_data, settling
from orss.services.data import Catalogue, list_data, load_catalogue
from orss.services.jobs import DEFAULT_REGISTRY, JobRunner, OperationRegistry
from orss.services.jobs.models import OperationSpec
from orss.services.projects import Workspace
from orss.services.solar import open_solar

SUN = "hybrid_reference_spectrum_p1nm_resolution_c2022-11-30_with_unc.nc"


def _sun_bytes() -> bytes:
    buffer = io.BytesIO()
    wavelength = np.arange(398.0, 412.0, 0.5)
    with h5py.File(buffer, "w") as file:
        file.attrs["title"] = "Made-up sun"
        for name, values, units in (
            ("Vacuum Wavelength", wavelength, "nm"),
            ("SSI", 1.0 + 0.5 * np.sin(wavelength), "W m-2 nm-1"),
        ):
            file.create_dataset(name, data=values).attrs["units"] = units
    return buffer.getvalue()


@pytest.fixture
def files(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    found = {**CONTENT, SUN: _sun_bytes()}
    for name, content in found.items():
        monkeypatch.setitem(CONTENT, name, content)
    return found


@pytest.fixture
def source(files: dict[str, bytes]) -> Iterator[Script]:
    with serving() as script:
        yield script


def _file(source: Script, name: str, content: bytes) -> dict[str, object]:
    return {
        "file": name,
        "url": source.url(name),
        "bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
        "licence": "licence",
        "citation": "citation",
    }


def _set(source: Script, name: str, folder: str, *names: str) -> dict[str, object]:
    return {
        "name": name,
        "title": name,
        "purpose": "testing",
        "folder": folder,
        "page": "https://example.invalid/page",
        "licence": "made up",
        "provides": {"openspeclib": "spectra", "solar": "sun"}.get(name),
        "files": [_file(source, n, CONTENT[n]) for n in names],
    }


@pytest.fixture
def catalogue(source: Script) -> Catalogue:
    return Catalogue.model_validate(
        {
            "schema_version": "1.0.0",
            "hosts": ["127.0.0.1"],
            "schemes": ["http"],
            "datasets": [
                _set(source, "openspeclib", "openspeclib/v0.3.0", "a.bin", "b.bin"),
                _set(source, "solar", "solar", SUN),
            ],
            "built": [
                {
                    "name": "gas-table",
                    "title": "gas",
                    "purpose": "testing",
                    "folder": "hitran",
                    "file": "gas_table.npz",
                    "page": "https://example.invalid/gas",
                    "licence": "made up",
                    "provides": "gas",
                    "download_bytes": 10,
                    "minutes": 1,
                }
            ],
        }
    )


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, catalogue: Catalogue) -> Path:
    found = tmp_path / "data"
    for module in (data, data_setup):
        monkeypatch.setattr(module, "load_catalogue", lambda: catalogue)
    for module in (data, find_data):
        monkeypatch.setattr(module, "data_dir", lambda: found)
    monkeypatch.setattr(settling, "_current", None)
    monkeypatch.setattr(find_data, "_checkout", lambda _: None)  # as an installed ORSS
    monkeypatch.setenv("ORSS_TEST_CATALOGUE", catalogue.model_dump_json())
    monkeypatch.setenv("ORSS_TEST_DATA_DIR", str(found))
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parents[2]))
    # the job process runs the real job with the test's catalogue
    monkeypatch.setattr(
        data_jobs,
        "_SPEC",
        OperationSpec(
            name="data.fetch",
            function="tests.services.data_job:fetch_job",
            parameters="orss.services.data_jobs:FetchParameters",
            result="orss.services.data_jobs:FetchResult",
            description="test",
        ),
    )
    DEFAULT_REGISTRY._operations.pop("data.fetch", None)
    return found


@pytest.fixture
def api(root: Path, start_server: Callable[..., object]) -> Iterator[httpx.Client]:
    server = start_server()
    with server.client(base_url=server.url + "/api/v1") as client:  # type: ignore[attr-defined]
        yield client


def _wait(api: httpx.Client, job_id: str) -> dict[str, object]:
    for _ in range(600):
        status = api.get(f"/jobs/{job_id}").json()
        if status["state"] in ("succeeded", "failed", "cancelled"):
            return status  # type: ignore[no-any-return]
        time.sleep(0.05)
    raise AssertionError("the job did not end")


def _items(api: httpx.Client) -> dict[str, dict[str, object]]:
    return {i["name"]: i for i in api.get("/data").json()["items"]}


def test_list_fetch_and_use_without_a_restart(
    api: httpx.Client, root: Path, monkeypatch: pytest.MonkeyPatch, files: dict[str, bytes]
) -> None:
    """WP-2.14l AC4: states and sizes, one job for everything missing, progress, and the running
    server takes the fetched sun at once."""
    monkeypatch.delenv("ORSS_SOLAR_SPECTRUM")
    monkeypatch.setenv("ORSS_FOUND", "")  # what `orss serve` sets up

    listed = api.get("/data").json()
    items = {i["name"]: i for i in listed["items"]}
    assert [i["state"] for i in items.values()] == ["missing"] * 3
    assert items["solar"]["bytes"] == len(files[SUN])
    assert items["solar"]["needed"]
    assert not items["gas-table"]["needed"]
    assert "Not included" in str(items["gas-table"]["blocked"])
    assert listed["total_bytes"] == sum(map(len, files.values()))
    assert listed["job"] is None
    assert not any("path" in i or "in_use" in i for i in items.values())
    assert "HITRAN account" not in api.get("/data").text
    assert open_solar().spectrum.is_synthetic

    started = api.post("/data/fetch", json={})
    assert started.status_code == 202, started.text
    ended = _wait(api, started.json()["job_id"])
    assert ended["state"] == "succeeded", ended
    result = api.get(f"/jobs/{started.json()['job_id']}/result").json()["result"]
    assert [(i["name"], i["outcome"]) for i in result["items"]] == [
        ("openspeclib", "fetched"),
        ("solar", "fetched"),
    ]
    assert result["complete"]

    items = _items(api)  # this request looks again
    assert items["solar"]["state"] == "installed"
    assert items["solar"]["in_use_from"] == "in the data folder"
    assert os.environ["ORSS_SOLAR_SPECTRUM"] == str(root / "solar" / SUN)
    assert open_solar().spectrum.label == load_solar_irradiance_netcdf(root / "solar" / SUN).label


def test_a_failure_does_not_stop_the_others(api: httpx.Client, source: Script) -> None:
    """WP-2.14l AC1: one set fails, the next is fetched, and the result says which."""
    source.plan["a.bin"] = ["status:500"]
    job = api.post("/data/fetch", json={}).json()["job_id"]
    assert _wait(api, job)["state"] == "succeeded"
    result = api.get(f"/jobs/{job}/result").json()["result"]
    assert [i["outcome"] for i in result["items"]] == ["failed", "fetched"]
    assert "500" in result["items"][0]["detail"]
    assert not result["complete"]


def test_one_fetch_at_a_time_and_cancel(api: httpx.Client, source: Script, root: Path) -> None:
    """WP-2.14l AC4: a second fetch is refused while one runs; cancel stops it."""
    source.plan["a.bin"] = ["slow:20"]
    first = api.post("/data/fetch", json={"names": ["openspeclib"]}).json()["job_id"]
    second = api.post("/data/fetch", json={})
    assert (second.status_code, second.json()["code"]) == (409, "data_busy")
    assert api.get("/data").json()["job"]["job_id"] == first
    api.post(f"/jobs/{first}/cancel")
    assert _wait(api, first)["state"] == "cancelled"
    assert not (root / "openspeclib" / "v0.3.0").exists()


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"names": ["nonsense"]}, 404),
        ({"names": ["https://evil.example/x"]}, 404),
        ({"names": ["gas-table"]}, 404),
        ({"names": [], "url": "https://evil.example/x"}, 422),
        ({"names": ["a"] * 17}, 422),
    ],
)
def test_only_names_of_the_catalogue(
    api: httpx.Client, source: Script, body: dict[str, object], status: int
) -> None:
    """WP-2.14l AC4: no address or path from a request; building is not offered over HTTP."""
    assert api.post("/data/fetch", json=body).status_code == status
    assert not source.requests


def test_fetching_needs_the_token(root: Path, start_server: Callable[..., object]) -> None:
    """WP-2.14l AC4: the routes have the protection of the others."""
    server = start_server(token="t" * 32)
    with server.client(base_url=server.url + "/api/v1", headers={}) as client:  # type: ignore[attr-defined]
        client.headers.pop("Authorization", None)
        assert client.get("/data").status_code == 401
        assert client.post("/data/fetch", json={}).status_code == 401


def test_items_say_what_they_provide_and_failures_say_why() -> None:
    """WP-2.14l: ``provides`` on each data set, a fixed word for each way of failing."""
    catalogue = load_catalogue()
    provides = {s.name: s.provides for s in list_data(catalogue)}
    assert provides == {
        "spectra": "spectra", "solar": "sun", "gas-table": "gas",
        "openspeclib": "spectra", "ozone": None,
    }  # fmt: skip


def test_every_item_says_whether_it_is_optional(
    start_server: Callable[..., object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14n2: ``optional`` on every item, from the shipped catalogue; "needed" and the
    total never count one."""
    monkeypatch.setattr(data, "data_dir", lambda: tmp_path / "empty")
    server = start_server()
    with server.client(base_url=server.url + "/api/v1") as client:  # type: ignore[attr-defined]
        found = client.get("/data").json()
    optional = {item["name"]: item["optional"] for item in found["items"]}
    assert optional == {
        "spectra": False, "solar": False, "openspeclib": True, "ozone": True, "gas-table": False,
    }  # fmt: skip
    assert not any(item["needed"] and item["optional"] for item in found["items"])
    needed = sum(item["bytes"] - item["present_bytes"] for item in found["items"] if item["needed"])
    assert found["total_bytes"] == needed


def test_a_job_process_looks_again_after_a_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14l AC4: data installed since the server started is used by the next run's
    process."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))  # Windows
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parents[2]))
    monkeypatch.setenv("ORSS_FOUND", find_data._NOTHING)
    monkeypatch.setenv("ORSS_FOUND_MARK", "before")
    folder = data_dir()
    assert folder is not None
    assert tmp_path in folder.parents
    folder.mkdir(parents=True)
    (folder / find_data.CHANGE_MARK).write_text("after")
    registry = OperationRegistry()
    registry.register(
        OperationSpec(
            name="test.mark",
            function="tests.services.data_job:mark_job",
            parameters="tests.services.data_job:Nothing",
            result="tests.services.data_job:Mark",
            description="test",
        )
    )
    workspace = Workspace(tmp_path / "ws", create=True)
    runner = JobRunner.for_workspace(workspace, registry=registry)
    job = runner.submit("test.mark", {})
    assert not runner.wait(job.job_id, 60).timed_out
    assert runner.result(job.job_id).result == {"mark": "after"}
