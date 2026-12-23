"""WP-1.8e: the project store and the job runner working together.

Items: 1 error details, 2 shared atomic write, 3 cheap worker import, 4 pinned runs, 5 errors at
the service boundary, 6 workspace adapters.
"""

import errno
import inspect
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import orss._fsutil as fsutil
import orss.errors as errors
from orss.errors import (
    IdempotencyConflictError,
    InvalidJobRequestError,
    JobError,
    JobStorageError,
    OrssError,
    ProjectError,
    UnsafeJobOutputError,
    UnsupportedProjectVersionError,
)
from orss.services.errors_info import error_info
from orss.services.jobs import JobErrorInfo, JobRunner, OperationRegistry, _child
from orss.services.jobs._layout import MAX_STATE_FILE_BYTES, OutcomeFile
from orss.services.jobs.context import ProgressReporter
from orss.services.jobs.models import _error_info as job_error_info
from orss.services.projects import (
    Workspace,
    create_project,
    get_document,
    save_document,
)

EXAMPLES = Path(__file__).resolve().parents[3] / "examples"
QUICK = {"steps": 1, "step_interval_s": 0}
RUN = """\
kind: run
schema_version: 0
scene: {path: scenes/flat.yaml}
sensor: {path: sensors/uav.yaml}
atmosphere: {path: atmospheres/clear.yaml}
seed: 3
outputs: [radiance]
"""
PRESET_RUN = RUN.replace("{path: atmospheres/clear.yaml}", "{preset: midlatitude_summer_clear}")


def _example(*parts: str) -> str:
    return (EXAMPLES.joinpath(*parts)).read_text("utf-8")


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A project holding a scene, a sensor, an atmosphere and a run that uses all three."""
    root = tmp_path / "project"
    create_project(root, "integration")
    save_document(root, "scene", "flat", _example("scenes", "flat_site.yaml"))
    save_document(root, "sensor", "uav", _example("sensors", "uav_multispectral.yaml"))
    save_document(root, "atmosphere", "clear", _example("atmospheres", "clear_continental.yaml"))
    save_document(root, "run", "main", RUN)
    return root


@pytest.fixture
def echo_runner(make_runner: Callable[..., JobRunner]) -> JobRunner:
    return make_runner(max_concurrent=4)


# ----------------------------------------------------------------------------- item 1: details


def test_an_idempotency_conflict_names_the_existing_job(runner: JobRunner, project: Path) -> None:
    first = runner.submit("test.sleep_count", QUICK, project_root=project, idempotency_key="k")
    with pytest.raises(IdempotencyConflictError) as caught:
        runner.submit(
            "test.sleep_count", {**QUICK, "steps": 2}, project_root=project, idempotency_key="k"
        )
    assert caught.value.details == {"existing_job_id": first.job_id, "idempotency_key": "k"}
    info = error_info(caught.value)
    assert info.code == "idempotency_conflict"
    assert info.details == {"existing_job_id": first.job_id, "idempotency_key": "k"}


def test_a_storage_failure_names_the_os_error_but_not_the_server_path(
    runner: JobRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    from orss.services.jobs import runner as runner_module

    def full(*args: Any, **kwargs: Any) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(runner_module, "write_text", full)
    with pytest.raises(JobStorageError) as caught:
        runner.submit("test.sleep_count", QUICK)
    info = error_info(caught.value)
    assert info.code == "job_storage_error"
    assert "No space left" in str(info.details["os_error"])
    assert str(runner.jobs_dir) not in info.message
    assert str(runner.jobs_dir) not in json.dumps(info.details)


def test_an_unsafe_output_names_the_location(
    make_runner: Callable[..., JobRunner], project: Path
) -> None:
    runner = make_runner(id_factory=lambda: "fixed1")
    outside = project.parent / "elsewhere"
    outside.mkdir()
    (project / "outputs" / "fixed1").symlink_to(outside, target_is_directory=True)
    with pytest.raises(UnsafeJobOutputError) as caught:
        runner.submit("test.sleep_count", QUICK, project_root=project)
    info = error_info(caught.value)
    assert info.code == "unsafe_job_output"
    assert info.details["path"] == "outputs/fixed1"  # project-relative, no server path
    assert str(project) not in info.message


def test_every_job_error_class_has_details_that_default_to_empty() -> None:
    assert JobError("x").details == {}
    error = JobError("x", details={"a": 1})
    error.details["b"] = 2  # what is returned is a copy: the error is not changed
    assert error.details == {"a": 1}


# ----------------------------------------------------------------------------- item 2: atomic write


def test_durable_writes_sync_the_file_and_the_directory_progress_writes_do_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced: list[int] = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(fd), real(fd))[1])
    fsutil.atomic_write(tmp_path, "d.txt", b"x", overwrite=True)
    # the file, then the directory; Windows cannot sync a directory
    assert len(synced) == (1 if sys.platform == "win32" else 2)
    synced.clear()
    fsutil.atomic_write(tmp_path, "n.txt", b"x", overwrite=True, durable=False)
    assert synced == []
    assert (tmp_path / "n.txt").read_bytes() == b"x"  # still written, still atomic


def test_the_progress_reporter_writes_without_syncing_and_state_writes_sync(
    runner: JobRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced: list[int] = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(fd), real(fd))[1])
    reporter = ProgressReporter(tmp_path / "progress.json", tmp_path / "log.txt")
    reporter.report(0.5, "half")
    assert synced == []
    assert json.loads((tmp_path / "progress.json").read_text())["fraction"] == 0.5
    runner.submit("test.sleep_count", QUICK)  # job.json, state.json, .seq are durable
    assert len(synced) >= 3


def test_hidden_names_need_allow_hidden_and_allow_only_one_dot(tmp_path: Path) -> None:
    fsutil.atomic_write(tmp_path, ".config.json", b"{}", overwrite=True, allow_hidden=True)
    assert (tmp_path / ".config.json").read_bytes() == b"{}"
    for name in (".config.json", ".seq"):
        with pytest.raises(errors.UnsafePathError, match="invalid file name"):
            fsutil.atomic_write(tmp_path, name, b"x", overwrite=True)
    for name in ("..x", ".", "..", "a/b", "..seq", ".-x", ""):
        with pytest.raises(errors.UnsafePathError):
            fsutil.atomic_write(tmp_path, name, b"x", overwrite=True, allow_hidden=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == [".config.json"]  # nothing left behind


def test_a_symbolic_link_in_the_jobs_directory_is_refused_not_followed(
    runner: JobRunner, tmp_path: Path
) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("precious")
    seq = runner.jobs_dir / ".seq"
    seq.unlink(missing_ok=True)
    seq.symlink_to(victim)
    with pytest.raises(JobStorageError, match="symbolic link"):
        runner.submit("test.sleep_count", QUICK)
    assert victim.read_text() == "precious"
    assert list(runner.jobs_dir.glob("job-*")) == []


def test_an_oversize_or_linked_state_file_reads_as_a_corrupt_job(
    runner: JobRunner, tmp_path: Path
) -> None:
    from orss.errors import CorruptJobStateError

    job = runner.submit("test.sleep_count", {"steps": 100_000, "step_interval_s": 0.05})
    runner.cancel(job.job_id)
    runner.wait(job.job_id, 60)
    state = runner.jobs_dir / job.job_id / "state.json"
    state.unlink()
    outside = tmp_path / "state-elsewhere.json"
    outside.write_text("{}")
    state.symlink_to(outside)
    with pytest.raises(CorruptJobStateError, match="cannot be read"):
        runner.status(job.job_id)
    state.unlink()
    state.write_text(" " * (MAX_STATE_FILE_BYTES + 1))
    with pytest.raises(CorruptJobStateError, match="larger than the limit"):
        runner.status(job.job_id)


def test_small_reads_are_bounded_and_do_not_follow_links(tmp_path: Path) -> None:
    from orss.services.jobs._files import read_small_text, write_text

    write_text(tmp_path / "a", "41\n")
    assert read_small_text(tmp_path / "a", 32) == "41\n"
    (tmp_path / "link").symlink_to(tmp_path / "a")
    with pytest.raises(errors.UnsafePathError, match="symlink"):
        read_small_text(tmp_path / "link", 32)
    with pytest.raises(errors.LimitExceededError):
        read_small_text(tmp_path / "a", 2)
    with pytest.raises(errors.ProductNotFoundError):
        read_small_text(tmp_path / "missing", 32)
    with pytest.raises(errors.UnsafePathError):  # a link is not replaced either
        write_text(tmp_path / "link", "x")
    assert (tmp_path / "a").read_text() == "41\n"


def test_no_second_atomic_write_remains_in_the_jobs_package() -> None:
    from orss.services.jobs import _files

    source = inspect.getsource(_files)
    assert "os.replace" not in source
    assert ".replace(" not in source
    assert "def write_atomic" not in source
    assert "def read_bounded" not in source


# ----------------------------------------------------------------------------- item 3: import cost

_WORKER_PROBE = """
import json, sys
from orss.services.jobs import _child
from orss.services.projects import resolve_in_project
resolve_in_project(sys.argv[1], "outputs", "job-1")
print(json.dumps(sorted(sys.modules)))
"""

_FORBIDDEN_TOP_LEVEL = {"numpy", "zarr", "scipy", "numcodecs", "zstandard", "pandas"}
_FORBIDDEN_ORSS = (
    "orss.io",
    "orss.scene",
    "orss.instrument",
    "orss.atmosphere",
    "orss.services.specs.crosscheck",
    "orss.services.specs.presets",
    "orss.services.specs.run",
    "orss.services.projects.documents",
    "orss.services.projects.lifecycle",
    "orss.services.projects.patching",
    "orss.services.projects.workspace",
)
_ALLOWED_PROJECT_MODULES = {
    "orss.services.projects",
    "orss.services.projects._paths",
    "orss.services.projects._store",
    "orss.services.projects.models",
}


def test_a_project_worker_imports_only_the_path_checks_and_the_manifest_reader(
    project: Path,
) -> None:
    done = subprocess.run(
        [sys.executable, "-I", "-c", _WORKER_PROBE, str(project)],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    modules = set(json.loads(done.stdout))
    assert not {m.split(".")[0] for m in modules} & _FORBIDDEN_TOP_LEVEL
    heavy = sorted(m for m in modules if m.startswith(_FORBIDDEN_ORSS))
    assert heavy == []
    projects = {m for m in modules if m.startswith("orss.services.projects")}
    assert projects == _ALLOWED_PROJECT_MODULES


def test_the_package_still_exports_every_name_it_listed() -> None:
    import orss.services.projects as package

    for name in package.__all__:
        assert getattr(package, name) is not None, name
    assert "save_document" in dir(package)
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        package.nope  # type: ignore[attr-defined]  # noqa: B018


# ----------------------------------------------------------------------------- item 4: pinned runs


def _pins(status: Any) -> dict[str, tuple[str, str]]:
    return {i.kind: (i.name, i.revision_id) for i in status.inputs}


def test_a_run_is_pinned_with_what_it_references(echo_runner: JobRunner, project: Path) -> None:
    job = echo_runner.submit("test.echo_inputs", {}, project_root=project, run_name="main")
    pins = _pins(job)
    assert set(pins) == {"run", "scene", "sensor", "atmosphere"}
    for kind, (name, revision_id) in pins.items():
        assert get_document(project, kind, name).revision.revision_id == revision_id  # type: ignore[arg-type]
    assert pins["scene"][0] == "flat"
    assert pins["sensor"][0] == "uav"
    assert pins["atmosphere"][0] == "clear"


def test_a_later_edit_does_not_change_the_recorded_inputs_and_the_operation_receives_them(
    echo_runner: JobRunner, project: Path
) -> None:
    job = echo_runner.submit("test.echo_inputs", {}, project_root=project, run_name="main")
    recorded = _pins(job)
    scene_text = get_document(project, "scene", "flat").text
    edited = save_document(
        project,
        "scene",
        "flat",
        scene_text.replace("Flat calibration", "Edited later"),
        base_revision=recorded["scene"][1],
    )
    assert edited.revision.revision_id != recorded["scene"][1]
    done = echo_runner.wait(job.job_id, 60)
    assert done.status.state == "succeeded"
    assert _pins(echo_runner.status(job.job_id)) == recorded  # unchanged by the edit
    result = echo_runner.result(job.job_id).result
    assert result is not None
    received = {i["kind"]: (i["name"], i["revision_id"]) for i in result["inputs"]}
    assert received == recorded  # what the operation was given
    old = get_document(project, "scene", "flat", revision=recorded["scene"][1])
    assert "Edited later" not in old.text  # the pinned text is still readable
    assert result["output_dir_name"] == job.job_id


def test_a_preset_reference_is_not_a_document_and_is_not_recorded(
    echo_runner: JobRunner, project: Path
) -> None:
    save_document(project, "run", "preset", PRESET_RUN)
    job = echo_runner.submit("test.echo_inputs", {}, project_root=project, run_name="preset")
    assert set(_pins(job)) == {"run", "scene", "sensor"}


def test_explicit_inputs_are_added_and_a_repeat_of_a_document_is_refused(
    echo_runner: JobRunner, project: Path
) -> None:
    extra = save_document(
        project, "atmosphere", "other", _example("atmospheres", "clear_continental.yaml")
    )
    explicit = {"kind": "atmosphere", "name": "other", "revision_id": extra.revision.revision_id}
    job = echo_runner.submit(
        "test.echo_inputs", {}, project_root=project, run_name="main", inputs=[explicit]
    )
    assert len(job.inputs) == 5
    clash = {
        "kind": "scene",
        "name": "flat",
        "revision_id": get_document(project, "scene", "flat").revision.revision_id,
    }
    with pytest.raises(InvalidJobRequestError, match="listed twice"):
        echo_runner.submit(
            "test.echo_inputs", {}, project_root=project, run_name="main", inputs=[clash]
        )


@pytest.mark.parametrize(
    ("run_name", "match"),
    [("missing", "no run document"), (3, "run_name must be text"), ("Bad Name", "invalid")],
)
def test_a_run_that_cannot_be_pinned_is_a_request_error_naming_run_name(
    echo_runner: JobRunner, project: Path, run_name: Any, match: str
) -> None:
    with pytest.raises(InvalidJobRequestError, match=match) as caught:
        echo_runner.submit("test.echo_inputs", {}, project_root=project, run_name=run_name)
    assert list(echo_runner.jobs_dir.glob("job-*")) == []
    if isinstance(run_name, str):
        assert caught.value.field_errors[0][0] == "run_name"


def test_run_name_needs_a_project(echo_runner: JobRunner) -> None:
    with pytest.raises(InvalidJobRequestError, match="run_name need project"):
        echo_runner.submit("test.echo_inputs", {}, run_name="main")


def test_a_repeat_after_an_edit_is_an_idempotency_conflict_not_a_silent_new_pin(
    echo_runner: JobRunner, project: Path
) -> None:
    first = echo_runner.submit(
        "test.echo_inputs", {}, project_root=project, run_name="main", idempotency_key="k"
    )
    again = echo_runner.submit(
        "test.echo_inputs", {}, project_root=project, run_name="main", idempotency_key="k"
    )
    assert again.job_id == first.job_id  # nothing changed: the same job
    current = get_document(project, "scene", "flat")
    save_document(
        project,
        "scene",
        "flat",
        current.text.replace("Flat calibration", "Changed"),
        base_revision=current.revision.revision_id,
    )
    with pytest.raises(IdempotencyConflictError) as caught:
        echo_runner.submit(
            "test.echo_inputs", {}, project_root=project, run_name="main", idempotency_key="k"
        )
    assert caught.value.details["existing_job_id"] == first.job_id
    # the safe way to repeat: the first status's inputs
    replay = echo_runner.submit(
        "test.echo_inputs",
        {},
        project_root=project,
        inputs=list(first.inputs),
        idempotency_key="k",
    )
    assert replay.job_id == first.job_id


# ----------------------------------------------------------------------------- item 5: boundary


def _example_error(cls: type[OrssError]) -> OrssError:
    if cls is UnsupportedProjectVersionError:
        return cls("newer project", found=3, supported=1)  # type: ignore[call-arg]
    return cls(f"an example {cls.__name__}")


def _job_and_project_errors() -> list[type[OrssError]]:
    classes = [getattr(errors, name) for name in errors.__all__]
    return [c for c in classes if issubclass(c, JobError | ProjectError)]


def test_the_parametrisation_covers_both_families() -> None:
    found = {c.__name__ for c in _job_and_project_errors()}
    assert {"JobError", "IdempotencyConflictError", "UnsafeJobOutputError"} <= found
    assert {"ProjectError", "RevisionConflictError", "UnsupportedProjectVersionError"} <= found
    assert len(found) >= 25


@pytest.mark.parametrize("cls", _job_and_project_errors(), ids=lambda c: c.__name__)
def test_error_info_is_strict_json_with_the_class_code(cls: type[OrssError]) -> None:
    exc = _example_error(cls)
    info = error_info(exc)
    assert info.code == cls.code
    assert info.error_type == cls.__name__
    text = info.model_dump_json()
    json.loads(text, parse_constant=lambda c: pytest.fail(f"non-JSON constant {c}"))
    assert type(info).model_validate_json(text) == info


@pytest.mark.parametrize(
    "cls",
    [c for c in _job_and_project_errors() if issubclass(c, JobError)],
    ids=lambda c: c.__name__,
)
def test_the_stored_job_error_uses_the_same_code_and_fields(cls: type[JobError]) -> None:
    exc = cls("bad thing", field_errors=[("parameters.a", "too big")], valid=("x", "y"))
    shared = error_info(exc)
    stored = job_error_info(exc)
    assert isinstance(stored, JobErrorInfo)
    assert stored.code == shared.code == cls.code
    assert [(f.path, f.message) for f in stored.field_errors] == [
        (f.path, f.message) for f in shared.field_errors
    ]
    assert stored.valid == shared.valid
    assert stored.exception_type == shared.error_type
    # what the worker records for an operation that raises it
    recorded = _child._failure(exc)
    assert recorded.code == cls.code
    json.loads(recorded.model_dump_json(), parse_constant=lambda c: pytest.fail(c))


@pytest.mark.parametrize(
    "cls",
    [
        c
        for c in _job_and_project_errors()
        # one that is also a job error keeps its own code, as the test above checks
        if issubclass(c, ProjectError) and not issubclass(c, JobError)
    ],
    ids=lambda c: c.__name__,
)
def test_a_project_error_inside_an_operation_is_recorded_with_its_type(
    cls: type[OrssError],
) -> None:
    """A project error raised by an operation is a failed operation: the stored code is
    ``operation_failed`` and ``exception_type`` names the class, whose stable code
    ``error_info`` gives (docs/guides/jobs.md)."""
    recorded = _child._failure(_example_error(cls))
    assert recorded.code == "operation_failed"
    assert recorded.exception_type == cls.__name__


def test_a_worker_stores_the_job_error_code_end_to_end(tmp_path: Path, prepare: Any) -> None:
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    project = tmp_path / "project"
    create_project(project, "p")
    paths = prepare(
        jobs,
        "j1",
        parameters={"steps": 1, "step_interval_s": 0},
        project_root=project,
        area="outputs",
        output_dir=project / "outputs" / "not-j1",  # does not match the layout for job j1
    )
    assert _child.run_job(str(jobs), "j1") == 0
    outcome = OutcomeFile.model_validate_json(paths.outcome.read_text("utf-8"))
    assert outcome.kind == "failed"
    assert outcome.error is not None
    assert outcome.error.code == UnsafeJobOutputError.code == "unsafe_job_output"


# ----------------------------------------------------------------------------- item 6: workspace


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    ws = Workspace(tmp_path / "ws", create=True)
    ws.create("site", "Site")
    return ws


@pytest.fixture
def ws_runner(workspace: Workspace) -> JobRunner:
    runner = JobRunner.for_workspace(
        workspace, max_concurrent=2, registry=OperationRegistry.with_builtins()
    )
    return runner


def test_for_workspace_puts_the_jobs_directory_inside_the_workspace(
    workspace: Workspace, ws_runner: JobRunner
) -> None:
    assert ws_runner.jobs_dir == workspace.root / ".orss-jobs"
    assert ws_runner.workspace is workspace
    assert [p.slug for p in workspace.list().projects] == ["site"]  # not listed as a project


def test_submit_resolves_a_slug_with_workspace_path(
    workspace: Workspace, ws_runner: JobRunner
) -> None:
    job = ws_runner.submit("test.echo_inputs", {}, project="site")
    assert ws_runner.inspect(job.job_id).project_root == str(workspace.path("site"))
    assert (job.project, job.project_id) == ("site", workspace.open("site").project_id)
    assert job.output_path == f"outputs/{job.job_id}"
    done = ws_runner.wait(job.job_id, 60)
    assert done.status.state == "succeeded"
    assert (workspace.path("site") / "outputs" / job.job_id).is_dir()


def test_a_slug_and_a_run_name_pin_the_run(workspace: Workspace, ws_runner: JobRunner) -> None:
    root = workspace.path("site")
    save_document(root, "scene", "flat", _example("scenes", "flat_site.yaml"))
    save_document(root, "sensor", "uav", _example("sensors", "uav_multispectral.yaml"))
    save_document(root, "run", "main", PRESET_RUN)
    job = ws_runner.submit("test.echo_inputs", {}, project="site", run_name="main")
    assert {i.kind for i in job.inputs} == {"run", "scene", "sensor"}


@pytest.mark.parametrize(
    ("slug", "code", "why"),
    [
        ("nope", "project_not_found", "no project"),
        ("../etc", "invalid_project", "invalid project slug"),
        ("/etc/passwd", "invalid_project", "invalid project slug"),
        ("A", "invalid_project", "did you mean"),
        (5, "invalid_project", "must be a string"),
        (".orss-jobs", "invalid_project", "invalid project slug"),
    ],
)
def test_a_bad_slug_raises_the_project_stores_own_error_and_reaches_nothing(
    workspace: Workspace, ws_runner: JobRunner, slug: Any, code: str, why: str
) -> None:
    """An adapter maps ``project_not_found`` to 404 exactly as for any other project call."""
    with pytest.raises(ProjectError, match=why) as caught:
        ws_runner.submit("test.echo_inputs", {}, project=slug)
    assert caught.value.code == code
    assert error_info(caught.value).code == code
    assert list(ws_runner.jobs_dir.glob("job-*")) == []


def test_a_runner_without_a_workspace_refuses_a_slug(runner: JobRunner) -> None:
    with pytest.raises(InvalidJobRequestError, match="for_workspace"):
        runner.submit("test.echo_inputs", {}, project="site")


def test_project_and_project_root_are_exclusive(workspace: Workspace, ws_runner: JobRunner) -> None:
    with pytest.raises(InvalidJobRequestError, match="slug only"):  # refused before "not both"
        ws_runner.submit(
            "test.echo_inputs", {}, project="site", project_root=workspace.path("site")
        )
    plain = JobRunner(workspace.root / ".plain-jobs", registry=OperationRegistry.with_builtins())
    with pytest.raises(InvalidJobRequestError, match="not both"):
        plain.submit("test.echo_inputs", {}, project_root=workspace.path("site"), output_dir="x")


def test_for_workspace_checks_its_arguments(tmp_path: Path, workspace: Workspace) -> None:
    with pytest.raises(InvalidJobRequestError, match="Workspace"):
        JobRunner.for_workspace(tmp_path)  # type: ignore[arg-type]
    for name in ("jobs", "../x", ".", ".a/b", ""):
        with pytest.raises(InvalidJobRequestError, match="jobs_dir_name"):
            JobRunner.for_workspace(workspace, jobs_dir_name=name)
    with pytest.raises(InvalidJobRequestError, match="do not pass"):
        JobRunner.for_workspace(workspace, jobs_dir=tmp_path)
    other = JobRunner.for_workspace(workspace, jobs_dir_name=".more-jobs")
    assert other.jobs_dir == workspace.root / ".more-jobs"


def test_two_runners_on_one_workspace_share_the_queue(
    workspace: Workspace, ws_runner: JobRunner
) -> None:
    other = JobRunner.for_workspace(workspace, registry=OperationRegistry.with_builtins())
    job = ws_runner.submit("test.echo_inputs", {}, project="site")
    assert other.status(job.job_id).job_id == job.job_id
    ws_runner.wait(job.job_id, 60)
