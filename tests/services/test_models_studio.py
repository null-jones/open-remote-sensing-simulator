"""WP-2.14k2: what the Studio's button for 3D models needs from the service: why a fetch
failed, missing models as an issue of their own, and a view that loads again."""

# ruff: noqa: F811 - the fixtures of test_models are imported, then named as parameters

from pathlib import Path

import pytest
from tests.services.dataserver import CONTENT, Script
from tests.services.test_models import (  # noqa: F401 - fixtures
    _catalogue,
    _fetch,
    cache,
    index,
    published,
    release,
    server,
)

import orss
from orss.errors import DataBusyError, DataError, SpecValidationError
from orss.scene.recipes.assets import AssetLibrary
from orss.scene.recipes.model_index import ModelIndex
from orss.services import model_jobs, models
from orss.services.car_park_example import save_car_park_example
from orss.services.errors_info import error_info
from orss.services.geometry import check_run_file, report_run
from orss.services.jobs import JobRunner, OperationRegistry
from orss.services.jobs.models import OperationSpec
from orss.services.projects import Workspace, create_project, get_document
from orss.services.run.job import RENDER_RUN_SPEC
from orss.services.scene3d import build_view, service, view_revision
from orss.specs.codes import IssueCode

ROOT = Path(__file__).parents[2]


@pytest.fixture
def switched_on(published: AssetLibrary, monkeypatch: pytest.MonkeyPatch) -> AssetLibrary:
    monkeypatch.setenv("ORSS_PUBLISHED_MODELS", "on")
    return published


def _wire_jobs(monkeypatch: pytest.MonkeyPatch, release: Path, cache: Path, source: str) -> None:
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    monkeypatch.setenv("ORSS_TEST_MODELS_INDEX", str(release / "out/models-index.json"))
    monkeypatch.setenv("ORSS_TEST_MODELS_CACHE", str(cache.parent))
    monkeypatch.setenv("ORSS_TEST_MODELS_URL", source)


def _spec(function: str, name: str, like: OperationSpec) -> OperationSpec:
    return like.model_copy(update={"function": function, "name": name})


def _failed(tmp_path: Path, spec: OperationSpec, parameters: dict[str, object], **options: str):
    registry = OperationRegistry()
    registry.register(spec)
    workspace = Workspace(tmp_path / "ws", create=True)
    runner = JobRunner.for_workspace(workspace, registry=registry)
    submitted = runner.submit(spec.name, parameters, **options)
    return runner.wait(submitted.job_id, 60).status


# ---------------------------------------------------------------- why a fetch failed


def test_a_failed_fetch_job_says_why(
    tmp_path: Path,
    server: Script,
    release: Path,
    cache: Path,
    monkeypatch: pytest.MonkeyPatch,
    index: ModelIndex,
) -> None:
    """The job's error carries the ``reason`` of ``data.fetch``."""
    _wire_jobs(monkeypatch, release, cache, server.url(""))
    name = index.get("bench_park").base.file  # type: ignore[union-attr]
    monkeypatch.setitem(CONTENT, name, b"x" * len(CONTENT[name]))
    spec = OperationSpec(
        name="models.fetch",
        function="tests.services.models_job:fetch_job",
        parameters="orss.services.model_jobs:ModelFetchParameters",
        result="orss.services.model_jobs:ModelFetchResult",
    )
    status = _failed(tmp_path, spec, {"models": ["bench_park"]})
    assert status.state == "failed"
    assert status.error is not None
    assert status.error.details.get("reason") == "wrong_content", status.error


@pytest.mark.parametrize(
    ("error", "reason"),
    [(DataBusyError("x"), "busy"), (DataError("x", reason="disk_full"), "disk_full")],
)
def test_the_reason_is_in_the_details(error: DataError, reason: str) -> None:
    assert error_info(error).details == {"reason": reason}


def test_an_unreachable_server_and_a_folder_that_cannot_be_written(
    published: AssetLibrary, server: Script, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(DataError) as error:
        models.fetch_models(
            {"bench_park": False},
            catalogue=_catalogue(server),
            base_url="http://127.0.0.1:9/",
            timeout_s=5,
        )
    assert error.value.reason == "unreachable"

    def full(*args: object, **kwargs: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(models, "fetch_models", full)
    with pytest.raises(DataError) as error:
        model_jobs.model_fetch_job(
            model_jobs.ModelFetchParameters(models=["bench_park"]),
            type("C", (), {"progress": None, "cancel": type("K", (), {"is_cancelled": None})})(),
        )
    assert error.value.reason == "disk_full"


# ---------------------------------------------------------------- missing_models


def _example(tmp_path: Path) -> Path:
    root = tmp_path / "ws" / "p"
    Workspace(tmp_path / "ws", create=True)
    create_project(root, "p")
    save_car_park_example(root, author="t")
    return root


def _missing(issues: object) -> list[str]:
    return [i.message for i in issues if i.code == IssueCode.MISSING_MODELS]  # type: ignore[attr-defined]


def test_the_run_check_reports_missing_models(
    tmp_path: Path, switched_on: AssetLibrary, server: Script
) -> None:
    root = _example(tmp_path)
    report, _ = report_run(root, "car_park")
    (message,) = _missing(report.warnings)
    assert "MB to download" in message
    assert "hatchback" in message or "saloon" in message or "van_full_size" in message
    assert not report.qualities.full.can_run
    assert report.qualities.full.reason == message
    # a run file names its documents from its own folder: beside scenes/, as `orss check`
    beside = root / "documents" / "check.yaml"
    beside.write_text(get_document(root, "run", "car_park").text)
    with pytest.raises(SpecValidationError) as error:
        check_run_file(beside)
    assert _missing(error.value.issues) == [message], [
        (i.code, i.path, i.message) for i in error.value.issues
    ]
    _fetch(server, models.scene_requests(root, "car_park", switched_on))
    models.install_into_scene(root, "car_park", switched_on)
    report, _ = report_run(root, "car_park")
    assert not _missing(report.warnings)


def test_simulate_fails_with_missing_models(
    tmp_path: Path,
    switched_on: AssetLibrary,
    server: Script,
    release: Path,
    cache: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """As ``missing_spectra``: a field error of the failed job."""
    _example(tmp_path)
    _wire_jobs(monkeypatch, release, cache, server.url(""))
    spec = _spec("tests.services.models_job:render_job", "render.run", RENDER_RUN_SPEC)
    status = _failed(
        tmp_path, spec, {"preview": True}, project="p", run_name="car_park"
    )  # fmt: skip
    assert status.state == "failed", status
    assert status.error is not None
    codes = [(f.code, f.path) for f in status.error.field_errors]
    assert codes == [("missing_models", "scene:/objects")]
    assert "MB to download" in status.error.field_errors[0].message


# ---------------------------------------------------------------- the 3D view


def test_the_view_changes_once_the_models_are_installed(
    tmp_path: Path, switched_on: AssetLibrary, server: Script
) -> None:
    root = _example(tmp_path)
    before = view_revision(root, run="car_park")
    build_view(root, run="car_park")  # a view of a scene without its models can be made
    _fetch(server, models.scene_requests(root, "car_park", switched_on))
    assert view_revision(root, run="car_park") == before  # fetched is not installed
    models.install_into_scene(root, "car_park", switched_on)
    assert view_revision(root, run="car_park") != before


def test_without_published_models_the_revision_is_what_it_was(tmp_path: Path) -> None:
    """The parts of the key are those on main: version, textures, packs, documents, meshes."""
    root = _example(tmp_path)
    head = get_document(root, "scene", "car_park").revision.revision_id
    expected = service._digest(
        [
            orss.__version__,
            512,
            list(service.pack_identity()),
            ["scene", head],
            service._mesh_stamps(root, "car_park"),
        ]
    )
    assert view_revision(root, scene="car_park", texture_px=512) == expected
