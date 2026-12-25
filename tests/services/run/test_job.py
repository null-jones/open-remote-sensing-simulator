"""WP-1.10a: the ``render.run`` job: start, progress, cancel, failure, result."""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml
from tests.services.run.conftest import RunWriter, plate_scene, sensor_document

from orss.errors import (
    InvalidJobParametersError,
    JobCancelledError,
    RunRequestError,
    SpecValidationError,
)
from orss.io import read_zarr
from orss.services.jobs import JobRunner, OperationRegistry
from orss.services.jobs.context import JobContext
from orss.services.jobs.models import JobInput
from orss.services.projects import Workspace, get_document, save_document, snapshot_run
from orss.services.run.estimate import estimate_run
from orss.services.run.job import (
    RENDER_RUN_SPEC,
    RenderRunFileParameters,
    RenderRunParameters,
    estimate_render_run,
    register_run_operation,
    render_run,
)
from orss.services.specs.crosscheck import load_run_bundle


class _Progress:
    def __init__(self, stop_at: str | None = None) -> None:
        self.stages: list[tuple[float, str]] = []
        self.lines: list[str] = []
        self.stop_at = stop_at
        self.cancelled = False

    def report(self, fraction: float, stage: str) -> None:
        self.stages.append((fraction, stage))
        if self.stop_at and stage.startswith(self.stop_at):
            self.cancelled = True

    def log(self, line: str) -> None:
        self.lines.append(line)

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise JobCancelledError("cancelled")


def _context(output: Path, events: _Progress, inputs: tuple[JobInput, ...] = ()) -> JobContext:
    output.mkdir(parents=True, exist_ok=True)
    return JobContext("job-1", output, events, events, inputs)  # type: ignore[arg-type]


@pytest.fixture
def run_path(write_run: RunWriter) -> Path:
    return write_run(plate_scene(), sensor_document(pixels=16))


@pytest.fixture
def workspace(tmp_path: Path, run_path: Path) -> Workspace:
    """A project ``yard`` holding the small run as saved documents."""
    workspace = Workspace(tmp_path / "ws", create=True)
    workspace.create("yard", "Yard")
    root = workspace.path("yard")

    def load(name: str) -> dict[str, Any]:
        return dict(yaml.safe_load((run_path.parent / name).read_text()))

    save_document(root, "scene", "main", load("scene.yaml"))
    save_document(root, "sensor", "main", load("sensor.yaml"))
    save_document(root, "atmosphere", "none", load("atmosphere.yaml"))
    run = load("case.run.yaml")
    run["scene"] = {"path": "scenes/main.yaml"}
    run["sensor"] = {"path": "sensors/main.yaml"}
    run["atmosphere"] = {"path": "atmospheres/none.yaml"}
    save_document(root, "run", "main", run)
    return workspace


def _pinned(workspace: Workspace) -> tuple[JobInput, ...]:
    pinned = snapshot_run(workspace.path("yard"), "main")
    found = []
    for kind, ref in (
        ("run", pinned.run),
        ("scene", pinned.scene.revision),
        ("sensor", pinned.sensor.revision),
        ("atmosphere", pinned.atmosphere.revision),
    ):
        assert ref is not None
        name = {"atmosphere": "none"}.get(kind, "main")
        found.append(JobInput(kind=kind, name=name, revision_id=ref.revision_id))
    return tuple(found)


@pytest.fixture
def runner(workspace: Workspace) -> Iterator[JobRunner]:
    registry = OperationRegistry()
    register_run_operation(registry)
    register_run_operation(registry)  # safe twice
    runner = JobRunner.for_workspace(workspace, registry=registry)
    yield runner
    for job in runner.list_jobs(states=["queued", "starting", "running"]).jobs:
        runner.cancel(job.job_id)
        runner.wait(job.job_id, 60.0)


def _finish(runner: JobRunner, job_id: str) -> str:
    for _ in range(5):
        waited = runner.wait(job_id, 60.0)
        if not waited.timed_out:
            break
    return str(waited.status.state)


# ----------------------------------------------------------------------------- real processes


def test_a_submitted_job_runs_and_returns_its_files(
    runner: JobRunner, workspace: Workspace
) -> None:
    job = runner.submit("render.run", {}, project="yard", run_name="main")
    assert _finish(runner, job.job_id) == "succeeded"
    outcome = runner.result(job.job_id)
    result = outcome.result
    assert result is not None
    output = workspace.path("yard") / str(outcome.output_path)
    for name in (result["product"], result["quicklook"], result["summary"]):
        assert (output / name).exists()
    assert result["rows"] == result["columns"] == 16
    assert result["warning_count"] >= len(result["warnings"])
    assert any("Illustrative" in note for note in result["key_warnings"])
    assert [c["text"] for c in result["key_caveats"]] == result["key_warnings"]
    typed_note = next(c for c in result["key_caveats"] if c["code"] == "typed_spectra")
    assert typed_note["severity"] == "caution"
    with read_zarr(output / result["product"]) as product:
        assert product.provenance is not None
        made_with = product.provenance.extra["settings"]
    assert made_with["typed_materials"]
    # each name under its own key: the documents' names
    for key, kind, name in (("sensor", "sensor", "main"), ("air", "atmosphere", "none")):
        document = yaml.safe_load(get_document(workspace.path("yard"), kind, name).text)
        assert made_with[key] == (document.get("metadata") or {}).get("name", name)
    assert made_with["sensor"] != made_with["air"]
    # every class that wears a typed-in spectrum says which
    assert made_with["typed_classes"]
    typed = set(made_with["typed_materials"])
    assert all(names and set(names) <= typed for names in made_with["typed_classes"].values())
    assert not list(output.glob(".partial-*"))
    assert runner.status(job.job_id).progress.fraction == 1.0


@pytest.mark.skipif(sys.platform != "darwin", reason="only macOS keeps freed blocks")
def test_a_job_that_needs_less_memory_starts_again_and_succeeds(
    workspace: Workspace, run_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The job's process starts itself again before it takes anything, keeps its lock and
    runs to the end."""
    bundle = load_run_bundle(run_path)
    lean = estimate_run(bundle).memory_bytes  # the test process keeps no blocks
    monkeypatch.delenv("MallocLargeCache")
    full = estimate_run(bundle).memory_bytes
    monkeypatch.setenv("ORSS_MEMORY_BUDGET_GB", str((lean + full) / 2e9))
    registry = OperationRegistry()
    register_run_operation(registry)
    runner = JobRunner.for_workspace(workspace, registry=registry)
    job = runner.submit("render.run", {}, project="yard", run_name="main")
    assert _finish(runner, job.job_id) == "succeeded"
    logs = [p.read_text() for p in workspace.path("yard").parent.rglob("worker.log")]
    assert [log.count("orss: less memory, up to a third slower") for log in logs] == [1]


def test_a_cancelled_job_leaves_no_product(runner: JobRunner, workspace: Workspace) -> None:
    job = runner.submit("render.run", {}, project="yard", run_name="main")
    runner.cancel(job.job_id)
    assert _finish(runner, job.job_id) == "cancelled"
    output = runner.inspect(job.job_id).output_dir
    assert output is None or not (Path(output) / "summary.json").exists()


def test_a_job_that_cannot_run_fails_with_the_reason(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scene that needs a material pack, in a worker that has none."""
    monkeypatch.delenv("ORSS_MATERIAL_PACK", raising=False)
    monkeypatch.delenv("ORSS_OPENSPECLIB_DIR", raising=False)
    scene = plate_scene()
    scene["materials"]["grey"]["reflectance"] = {"type": "class", "class": "soil.dry.loam"}
    save_document(
        workspace.path("yard"),
        "scene",
        "main",
        scene,
        base_revision=get_document(workspace.path("yard"), "scene", "main").revision.revision_id,
    )
    registry = OperationRegistry()
    register_run_operation(registry)
    runner = JobRunner.for_workspace(workspace, registry=registry)
    job = runner.submit("render.run", {}, project="yard", run_name="main")
    assert _finish(runner, job.job_id) == "failed"
    error = runner.result(job.job_id).error
    assert error is not None
    assert "material spectra" in error.message
    # what is wrong where, for an interface to take a person to the document
    assert [(f.path, f.code) for f in error.field_errors] == [
        ("scene:/materials", "missing_spectra")
    ]
    assert "material spectra" in error.field_errors[0].message


def test_a_missing_mesh_file_is_reported_on_the_scene(workspace: Workspace) -> None:
    """The document saves (a warning), the job fails and says where and why."""
    scene = plate_scene()
    scene["objects"] = {
        "shed": {
            "geometry": {"type": "mesh", "path": "meshes/shed.obj"},
            "material": "grey",
            "semantic_class": "building",
            "instance_id": 1,
        }
    }
    save_document(
        workspace.path("yard"),
        "scene",
        "main",
        scene,
        base_revision=get_document(workspace.path("yard"), "scene", "main").revision.revision_id,
    )
    registry = OperationRegistry()
    register_run_operation(registry)
    runner = JobRunner.for_workspace(workspace, registry=registry)
    job = runner.submit("render.run", {}, project="yard", run_name="main")
    assert _finish(runner, job.job_id) == "failed"
    error = runner.result(job.job_id).error
    assert error is not None
    assert [(f.path, f.code) for f in error.field_errors] == [
        ("scene:/objects/shed/geometry/path", "reference_not_found")
    ]


def test_clients_cannot_name_a_file_unless_it_was_allowed(
    runner: JobRunner, run_path: Path
) -> None:
    with pytest.raises(InvalidJobParametersError):
        runner.estimate("render.run", {"run_path": str(run_path)})
    registry = OperationRegistry()
    register_run_operation(registry, run_files=True)
    allowed = JobRunner(run_path.parent / "jobs", registry=registry)
    estimate = allowed.estimate("render.run", {"run_path": str(run_path)})
    assert estimate is not None
    assert estimate.disk_bytes is not None


# ----------------------------------------------------------------------------- the operation


def test_progress_rises_tile_by_tile_to_one(workspace: Workspace, tmp_path: Path) -> None:
    events = _Progress()
    output = workspace.path("yard") / "outputs" / "job-1"
    result = render_run(RenderRunParameters(), _context(output, events, _pinned(workspace)))
    fractions = [f for f, _ in events.stages]
    assert fractions == sorted(fractions)
    assert fractions[-1] == 1.0
    assert any(stage.startswith("rendering tile 1 of") for _, stage in events.stages)
    assert events.lines == list(result.warnings)


@pytest.mark.parametrize("stage", ["rendering", "assembling"])
def test_cancel_between_steps_leaves_the_directory_empty(
    run_path: Path, tmp_path: Path, stage: str
) -> None:
    output = tmp_path / "job-out"
    with pytest.raises(JobCancelledError):
        render_run(
            RenderRunFileParameters(run_path=str(run_path)), _context(output, _Progress(stage))
        )
    assert list(output.iterdir()) == []


def test_requests_that_name_no_run_or_two_are_refused(
    workspace: Workspace, run_path: Path, tmp_path: Path
) -> None:
    project = workspace.path("yard") / "outputs" / "job-1"
    with pytest.raises(RunRequestError, match="not both"):
        render_run(
            RenderRunFileParameters(run_path=str(run_path)),
            _context(project, _Progress(), _pinned(workspace)),
        )
    with pytest.raises(RunRequestError, match="run_name"):
        render_run(RenderRunFileParameters(run_path=str(run_path)), _context(project, _Progress()))
    with pytest.raises(RunRequestError, match="submit with run_name"):
        render_run(RenderRunParameters(), _context(tmp_path / "o", _Progress()))
    without = JobContext("job-1", None, _Progress(), _Progress())  # type: ignore[arg-type]
    with pytest.raises(RunRequestError, match="output directory"):
        render_run(RenderRunParameters(), without)


def test_inputs_without_a_run_are_refused(workspace: Workspace) -> None:
    output = workspace.path("yard") / "outputs" / "job-1"
    inputs = _pinned(workspace)[1:]
    with pytest.raises(SpecValidationError, match="run_name"):
        render_run(RenderRunParameters(), _context(output, _Progress(), inputs))


def test_estimate(run_path: Path) -> None:
    unknown = estimate_render_run(RenderRunParameters())
    assert unknown.confidence == "low"
    assert unknown.time_s is not None
    quick = estimate_render_run(RenderRunParameters(preview=True))
    assert quick.time_s is not None
    assert quick.time_s < unknown.time_s
    known = estimate_render_run(RenderRunFileParameters(run_path=str(run_path)))
    assert known.disk_bytes is not None
    assert known.disk_bytes > 0
    assert known.time_s is not None
    assert 0 < known.time_s < 60
    assert RENDER_RUN_SPEC.name == "render.run"
    broken = estimate_render_run(RenderRunFileParameters(run_path=str(run_path.parent / "no.yaml")))
    assert "cannot be resolved" in broken.basis


def test_the_job_says_it_is_building_the_material_library(
    workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-3d-first-build: the stage and a share done; the bar never goes back."""

    def waited(_: object, *, progress: Callable[[float | None], None], **__: object) -> None:
        for share in (None, 0.0, 0.4, 0.4):
            progress(share)

    monkeypatch.setattr("orss.services.run.materials.needs_pack", lambda *_: True)
    monkeypatch.setattr("orss.services.run.plan.open_materials", waited)
    events = _Progress()
    output = workspace.path("yard") / "outputs" / "job-1"
    render_run(RenderRunParameters(), _context(output, events, _pinned(workspace)))
    building = "Building the material library (only the first time)"
    assert [stage for _, stage in events.stages[1:4]] == [
        building,
        f"{building}: 0%",
        f"{building}: 40%",
    ]
    share = events.stages[3][0] / 0.4  # the library's share of the bar
    assert 0.0 < share <= 0.6
    assert [fraction for fraction, _ in events.stages[1:4]] == pytest.approx(
        [0.0, 0.0, 0.4 * share]
    )
    fractions = [fraction for fraction, _ in events.stages]
    assert fractions == sorted(fractions)
    assert fractions[4] >= share


def test_a_cached_library_takes_none_of_the_bar(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("orss.services.run.materials.needs_pack", lambda *_: True)
    # A pack that is there reports no share (see pack_cache.cached_pack).
    monkeypatch.setattr("orss.services.run.plan.open_materials", lambda *_, **__: None)
    events = _Progress()
    output = workspace.path("yard") / "outputs" / "job-1"
    render_run(RenderRunParameters(), _context(output, events, _pinned(workspace)))
    assert events.stages[1][0] == 0.0
    fractions = [fraction for fraction, _ in events.stages]
    assert fractions == sorted(fractions)


def test_the_bar_never_runs_backwards_while_another_process_builds(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    def waited(_: object, *, progress: Callable[[float | None], None], **__: object) -> None:
        for share in (0.8, None, 0.1):
            progress(share)

    monkeypatch.setattr("orss.services.run.materials.needs_pack", lambda *_: True)
    monkeypatch.setattr("orss.services.run.plan.open_materials", waited)
    events = _Progress()
    output = workspace.path("yard") / "outputs" / "job-1"
    render_run(RenderRunParameters(), _context(output, events, _pinned(workspace)))
    fractions = [fraction for fraction, _ in events.stages]
    assert fractions == sorted(fractions)
    assert fractions[1] > 0.0
    assert fractions[2] == fractions[3] == fractions[1], "a lower share does not move the bar back"


@pytest.mark.parametrize(("modelled_s", "share"), [(0.0, 0.6), (10.0, 0.5), (190.0, 0.05)])
def test_the_librarys_share_of_the_bar_is_its_share_of_the_time(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch, modelled_s: float, share: float
) -> None:
    from orss.services.run import estimate

    real = estimate.estimate_run
    monkeypatch.setattr(
        estimate, "estimate_run", lambda *a, **k: replace(real(*a, **k), time_s=modelled_s)
    )
    monkeypatch.setattr("orss.services.run.materials.needs_pack", lambda *_: True)
    monkeypatch.setattr(
        "orss.services.run.plan.open_materials",
        lambda *_, progress, **__: progress(1.0),
    )
    events = _Progress()
    output = workspace.path("yard") / "outputs" / "job-1"
    render_run(RenderRunParameters(), _context(output, events, _pinned(workspace)))
    assert events.stages[1][0] == pytest.approx(share)


def test_what_the_studio_shows_of_the_parameters_names_no_address() -> None:
    """A description is shown to a person behind an information icon: no API paths in it."""
    for name, field in RenderRunParameters.model_fields.items():
        text = field.description or ""
        assert text, name
        assert not re.search(r"\b(GET|POST|PUT|DELETE)\b|/projects|/api\b", text), name
