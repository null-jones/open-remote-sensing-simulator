"""What an adapter (HTTP API, MCP server) relies on: client views without server paths or pids,
slugs and project ids, a project recreated under a slug, project deletion that knows the jobs,
a workspace runner that refuses raw paths, stored error details, pagination, change counter."""

import base64
import contextlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from orss.errors import (
    InvalidCursorError,
    InvalidJobParametersError,
    InvalidJobRequestError,
    InvalidProjectError,
    OrssError,
    ProjectBusyError,
    ProjectError,
    ProjectNotEmptyError,
    ProjectNotFoundError,
)
from orss.services.errors_info import error_info
from orss.services.jobs import (
    JobDetails,
    JobOutcome,
    JobRunner,
    JobStatus,
    OperationRegistry,
    Problem,
    delete_project,
)
from orss.services.jobs import models as models_module
from orss.services.jobs._layout import OutcomeFile
from orss.services.projects import Workspace

QUICK = {"steps": 1, "step_interval_s": 0}
LONG = {"steps": 100_000, "step_interval_s": 0.05}
ABSOLUTE = ("/", "\\\\")


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    ws = Workspace(tmp_path / "ws", create=True)
    ws.create("site", "Site")
    ws.create("other", "Other")
    return ws


@pytest.fixture
def ws_runner(workspace: Workspace, make_runner: Callable[..., JobRunner]) -> JobRunner:
    runner = make_runner(
        jobs_dir=workspace.root / ".orss-jobs", max_concurrent=4, workspace=workspace
    )
    return runner


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [t for v in value.values() for t in _strings(v)]
    if isinstance(value, list | tuple):
        return [t for v in value for t in _strings(v)]
    return []


# ----------------------------------------------------------------- client and internal views


def test_status_and_outcome_have_no_server_path_and_no_pid_fields() -> None:
    forbidden = {"project_root", "output_dir", "supervisor_pid", "worker_pid"}
    assert forbidden.isdisjoint(JobStatus.model_fields)
    assert forbidden.isdisjoint(JobOutcome.model_fields)
    assert forbidden <= set(JobDetails.model_fields)
    assert {"project", "project_id", "output_path"} <= set(JobStatus.model_fields)
    assert {"project", "project_id", "output_path"} <= set(JobOutcome.model_fields)


def test_a_slug_job_shows_slug_project_id_and_relative_output_only(
    workspace: Workspace, ws_runner: JobRunner
) -> None:
    job = ws_runner.submit("test.sleep_count", {**QUICK, "write_files": True}, project="site")
    assert job.project == "site"
    assert job.project_id == workspace.open("site").project_id
    assert job.output_path == f"outputs/{job.job_id}"
    final = ws_runner.wait(job.job_id, 60).status
    outcome = ws_runner.result(job.job_id)
    for view in (job, final, outcome):
        text = view.model_dump_json()
        assert str(workspace.root) not in text
        assert "/private/" not in text
        assert "supervisor_pid" not in text
    details = ws_runner.inspect(job.job_id)
    assert details.output_dir == str(workspace.path("site") / "outputs" / job.job_id)
    assert details.supervisor_pid is not None
    assert details.project_root == str(workspace.path("site"))


def test_error_texts_in_a_client_view_name_placeholders_not_server_paths(
    workspace: Workspace, ws_runner: JobRunner
) -> None:
    """A job refused in the worker carries the path in its message and details; the client view
    shows ``<output>``/``<project>``, the internal view the stored text."""
    job = ws_runner.submit("test.sleep_count", QUICK, project="site")
    ws_runner.wait(job.job_id, 60)
    store = ws_runner._store
    record = store.read_record(job.job_id)
    assert record.output_dir is not None
    outcome = OutcomeFile.model_validate(
        {
            "kind": "failed",
            "finished_utc": "2026-01-01T00:00:00Z",
            "error": {
                "code": "unsafe_job_output",
                "message": (
                    f"refused {record.output_dir} in {record.project_root} ({ws_runner.jobs_dir})"
                ),
                "details": {"path": record.output_dir, "nested": [record.project_root]},
                "detail": f"File {ws_runner.jobs_dir}/x.py",
                "field_errors": [{"path": "p", "message": record.output_dir}],
            },
        }
    )
    state = store.read_state(job.job_id)
    store_error = outcome.error
    forced = state.model_copy(update={"error": store_error, "state": "failed"})
    view = ws_runner._view(job.job_id, state=forced)
    assert view.error is not None
    text = view.error.model_dump_json()
    assert record.output_dir not in text
    assert str(ws_runner.jobs_dir) not in text
    assert "<output>" in view.error.message
    assert "<project>" in view.error.message
    assert "<jobs>" in view.error.message
    assert view.error.details["path"] == "<output>"
    inner = ws_runner._view(job.job_id, state=forced, internal=True)
    assert inner.error is not None
    assert record.output_dir in inner.error.message


def test_listing_names_no_server_path_either(workspace: Workspace, ws_runner: JobRunner) -> None:
    ws_runner.submit("test.fail", {}, project="site")
    ws_runner.wait(ws_runner.list_jobs().jobs[0].job_id, 60)
    text = ws_runner.list_jobs(log_lines=20).model_dump_json()
    assert str(workspace.root) not in text


# ----------------------------------------------------------------- slugs


def test_list_jobs_by_slug_and_an_unknown_slug_is_project_not_found(
    ws_runner: JobRunner,
) -> None:
    a = ws_runner.submit("test.sleep_count", QUICK, project="site").job_id
    b = ws_runner.submit("test.sleep_count", QUICK, project="other").job_id
    c = ws_runner.submit("test.sleep_count", QUICK, project="site").job_id
    for job_id in (a, b, c):
        ws_runner.wait(job_id, 60)
    assert [j.job_id for j in ws_runner.list_jobs(project="site").jobs] == [c, a]
    assert [j.job_id for j in ws_runner.list_jobs(project="other").jobs] == [b]
    assert ws_runner.list_jobs(project="site").total is None  # filtered: no total
    with pytest.raises(ProjectNotFoundError) as caught:
        ws_runner.list_jobs(project="nope")
    assert error_info(caught.value).code == "project_not_found"
    with pytest.raises(ProjectError):
        ws_runner.list_jobs(project="../x")


# ----------------------------------------------------------------- N1: a recreated project


def test_job_refuses_a_project_recreated_under_the_same_slug(
    workspace: Workspace, make_runner: Callable[..., JobRunner], poll: Callable[..., Any]
) -> None:
    runner = make_runner(
        jobs_dir=workspace.root / ".orss-jobs", max_concurrent=1, workspace=workspace
    )
    blocker = runner.submit("test.sleep_count", LONG, project="other")
    poll(lambda: runner.status(blocker.job_id).progress.stage)
    queued = runner.submit("test.sleep_count", {**QUICK, "write_files": True}, project="site")
    assert queued.state == "queued"
    old_id = queued.project_id
    workspace.delete("site", force=True)
    workspace.create("site", "A different project")
    new_id = workspace.open("site").project_id
    assert new_id != old_id
    runner.cancel(blocker.job_id)
    final = runner.wait(queued.job_id, 60).status
    assert final.state == "failed"
    assert final.error is not None
    assert final.error.code == "unsafe_job_output"
    assert "not the project this job was submitted for" in final.error.message
    assert final.error.details["project_id"] == old_id
    assert not final.outputs_partial
    assert list((workspace.path("site") / "outputs").iterdir()) == []  # nothing written


def test_partial_marker_is_not_written_into_a_recreated_project(
    workspace: Workspace, ws_runner: JobRunner, prepare: Any
) -> None:
    old = workspace.open("site")
    outputs = workspace.path("site") / "outputs" / "j1"
    outputs.mkdir()
    paths = prepare(
        ws_runner.jobs_dir,
        "j1",
        state="running",
        project_root=workspace.path("site"),
        area="outputs",
        output_dir=outputs,
        project="site",
        project_id=old.project_id,
    )
    workspace.delete("site", force=True)
    workspace.create("site", "again")
    (workspace.path("site") / "outputs" / "j1").mkdir()
    status = ws_runner.status("j1")  # the worker is gone: finalised as crashed
    assert status.state == "failed"
    assert not status.outputs_partial
    assert not (workspace.path("site") / "outputs" / "j1" / "ORSS-JOB-PARTIAL.json").exists()
    assert any("replaced by another" in w for w in status.warnings)
    assert paths.output_prepared.exists()


# ----------------------------------------------------------------- project deletion


def test_project_is_busy_while_a_job_has_not_ended(
    workspace: Workspace, ws_runner: JobRunner, poll: Callable[..., Any]
) -> None:
    assert ws_runner.project_is_busy("site") is False
    job = ws_runner.submit("test.sleep_count", LONG, project="site")
    poll(lambda: ws_runner.status(job.job_id).progress.stage)
    assert ws_runner.project_is_busy("site") is True
    assert ws_runner.project_is_busy("other") is False
    ws_runner.cancel(job.job_id)
    ws_runner.wait(job.job_id, 60)
    assert ws_runner.project_is_busy("site") is False
    with pytest.raises(ProjectError):
        ws_runner.project_is_busy("../x")
    plain = JobRunner(workspace.root / ".plain", registry=OperationRegistry.with_builtins())
    with pytest.raises(InvalidJobRequestError, match="for_workspace"):
        plain.project_is_busy("site")


def test_a_queued_job_makes_the_project_busy_too(
    workspace: Workspace, make_runner: Callable[..., JobRunner], poll: Callable[..., Any]
) -> None:
    runner = make_runner(
        jobs_dir=workspace.root / ".orss-jobs", max_concurrent=1, workspace=workspace
    )
    blocker = runner.submit("test.sleep_count", LONG, project="other")
    poll(lambda: runner.status(blocker.job_id).progress.stage)
    queued = runner.submit("test.sleep_count", QUICK, project="site")
    assert queued.state == "queued"
    assert runner.project_is_busy("site") is True
    runner.cancel(queued.job_id)
    assert runner.project_is_busy("site") is False


class _RecordingWorkspace(Workspace):
    """Stands in for the project-store branch's ``Workspace.delete(..., busy=...)``."""

    calls: list[tuple[str, bool, Callable[[str], bool]]]

    def delete(self, slug: str, *, force: bool = False, busy: Any = None) -> Any:
        self.calls.append((slug, force, busy))
        return "deleted"


def test_delete_project_passes_the_runners_busy_check_to_the_workspace(tmp_path: Path) -> None:
    ws = _RecordingWorkspace(tmp_path / "ws", create=True)
    ws.calls = []
    runner = JobRunner.for_workspace(ws, registry=OperationRegistry.with_builtins())
    assert delete_project(ws, runner, "site", force=True) == "deleted"
    (slug, force, busy) = ws.calls[0]
    assert (slug, force) == ("site", True)
    assert busy == runner.project_is_busy
    assert busy("site") is False


def test_delete_project_checks_its_arguments(tmp_path: Path, workspace: Workspace) -> None:
    ws = _RecordingWorkspace(tmp_path / "ws2", create=True)
    ws.calls = []
    runner = JobRunner.for_workspace(ws, registry=OperationRegistry.with_builtins())
    for bad in (1, "yes", None):
        with pytest.raises(InvalidProjectError, match="boolean"):
            delete_project(ws, runner, "site", force=bad)  # type: ignore[arg-type]
    with pytest.raises(InvalidJobRequestError, match="JobRunner"):
        delete_project(ws, object(), "site")  # type: ignore[arg-type]
    with pytest.raises(InvalidJobRequestError, match="of this workspace"):
        delete_project(workspace, runner, "site")
    assert ws.calls == []


def test_delete_project_refuses_a_busy_project_and_leaves_its_job_undisturbed(
    workspace: Workspace, ws_runner: JobRunner, poll: Callable[..., Any]
) -> None:
    job = ws_runner.submit(
        "test.sleep_count",
        {"steps": 40, "step_interval_s": 0.05, "write_files": True},
        project="site",
    )
    poll(lambda: ws_runner.status(job.job_id).progress.stage)
    for force in (False, True):
        with pytest.raises(ProjectBusyError):
            delete_project(workspace, ws_runner, "site", force=force)
    assert workspace.path("site").is_dir()
    assert ws_runner.wait(job.job_id, 60).status.state == "succeeded"
    with pytest.raises(ProjectNotEmptyError):  # ended: the ordinary rules apply again
        delete_project(workspace, ws_runner, "site")
    assert delete_project(workspace, ws_runner, "site", force=True).deleted
    with pytest.raises(ProjectNotFoundError):
        delete_project(workspace, ws_runner, "site")


def test_a_job_submitted_after_the_first_busy_check_still_stops_the_delete(
    workspace: Workspace, ws_runner: JobRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    answers = [False, True]
    monkeypatch.setattr(ws_runner, "project_is_busy", lambda slug: answers.pop(0))
    with pytest.raises(ProjectBusyError):
        delete_project(workspace, ws_runner, "site", force=True)
    assert answers == []  # the workspace asked through its ``busy`` hook
    assert workspace.open("site").name == "Site"  # renamed back


# ----------------------------------------------------------------- workspace runner and raw paths


def test_a_workspace_runner_refuses_project_root_and_output_dir(
    workspace: Workspace, ws_runner: JobRunner, tmp_path: Path
) -> None:
    for kwargs in (
        {"project_root": workspace.path("site")},
        {"output_dir": tmp_path / "free"},
        {"project": "site", "project_root": workspace.path("site")},
    ):
        with pytest.raises(InvalidJobRequestError, match="slug only"):
            ws_runner.submit("test.sleep_count", QUICK, **kwargs)
    with pytest.raises(InvalidJobRequestError, match="project=<slug>"):
        ws_runner.list_jobs(project_root=workspace.path("site"))
    assert list(ws_runner.jobs_dir.glob("job-*")) == []
    assert not (tmp_path / "free").exists()


HOSTILE_SLUGS = [
    "../site",
    "site/../../x",
    "/etc",
    "..",
    ".",
    "",
    "a\x00b",
    "SITE",
    ".orss-jobs",
    "site\n",
    "sité",
    "x" * 500,
    5,
    None,
    ["site"],
]
HOSTILE_NAMES = ["../../etc/passwd", "/abs", "a/b", "..", "", "a\x00", "x" * 1000, 5, None]


def _tree(root: Path) -> set[str]:
    return {str(p.relative_to(root)) for p in root.rglob("*") if ".orss-jobs" not in p.parts}


def test_every_submit_argument_an_adapter_forwards_is_safe(
    workspace: Workspace, ws_runner: JobRunner, tmp_path: Path
) -> None:
    """Contract: whatever a client sends in each argument, ``submit`` either accepts it as
    data or raises an ORSS error. It raises no other exception, writes nothing outside the jobs
    directory and the project's outputs, and creates no job for a refusal."""
    deep: dict[str, Any] = {}
    node = deep
    for _ in range(5000):
        node["a"] = {}
        node = node["a"]
    cycle: list[Any] = []
    cycle.append(cycle)
    attempts: list[dict[str, Any]] = []
    for slug in HOSTILE_SLUGS:
        attempts.append({"project": slug})
    for name in HOSTILE_NAMES:
        attempts += [
            {"project": "site", "run_name": name},
            {
                "project": "site",
                "inputs": [{"kind": "scene", "name": name, "revision_id": "0" * 64}],
            },
            {"project": "site", "idempotency_key": name},
            {"project": "site", "label": name},
        ]
    for area in ("../outputs", "OUTPUTS", "cache/../x", "", 5, "/"):
        attempts.append({"project": "site", "area": area})
    for grace in (-1, 0, float("nan"), float("inf"), 10**400, "5", True, [1]):
        attempts.append({"project": "site", "cancel_grace_s": grace})
    for inputs in ("scene/x", {"a": 1}, [None], [5], [{"kind": "scene"}], [{"kind": "x"}], 5):
        attempts.append({"project": "site", "inputs": inputs})
    for key in ("a b", "é", "x" * 129, "a\n", "../x", 5):
        attempts.append({"project": "site", "idempotency_key": key})
    for label in ("a\x1b[2J", "\u202e", "x" * 201, 5, "a\nb"):
        attempts.append({"project": "site", "label": label})
    for params in (
        deep,
        {"steps": 10**5000},
        {"steps": 2**300},
        {"steps": cycle},
        {"steps": float("nan")},
        {"steps": "x", "note": 1},
        [1],
        "text",
        5,
        {"__class__": 1},
    ):
        attempts.append({"project": "site", "parameters": params})
    attempts += [
        {"project": "site", "project_root": "/etc"},
        {"project": "site", "output_dir": str(tmp_path / "x")},
        {"project": "site", "run_name": "main", "inputs": []},
    ]
    before = _tree(workspace.root)
    assert attempts
    for attempt in attempts:
        params = attempt.pop("parameters", QUICK)
        with contextlib.suppress(OrssError):  # a refusal with a stable code is the contract
            ws_runner.submit("test.sleep_count", params, **attempt)
        # any other exception type escapes this try and fails the test
    for job in ws_runner.list_jobs(limit=1000).jobs:
        ws_runner.wait(job.job_id, 60)
    after = _tree(workspace.root)
    new = {p for p in after - before if not Path(p).as_posix().startswith("site/outputs/job-")}
    assert new == set()
    assert not (tmp_path / "x").exists()


def test_hostile_parameters_are_refused_by_explicit_checks_not_by_exceptions(
    runner: JobRunner,
) -> None:
    deep: dict[str, Any] = {}
    node = deep
    for _ in range(5000):
        node["a"] = {}
        node = node["a"]
    for params in (deep, {"steps": 10**5000}, {"steps": 2**300}, {"note": ["a"] * 200_000}):
        with pytest.raises(InvalidJobParametersError, match="refused"):
            runner.submit("test.stress", {"mode": "big_result", **params})
    assert list(runner.jobs_dir.glob("job-*")) == []


def test_programming_errors_are_not_client_errors(
    runner: JobRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A TypeError or ValueError raised by the runner's own code propagates unchanged."""
    from orss.services.jobs import runner as runner_module

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise TypeError("a bug in the runner")

    monkeypatch.setattr(runner_module, "_estimate_of", broken)
    with pytest.raises(TypeError, match="a bug in the runner"):
        runner.submit("test.sleep_count", QUICK)
    assert runner.list_jobs().jobs == ()  # nothing was created


# ----------------------------------------------------------------- stored errors


def test_the_stored_error_keeps_the_details_of_the_job_error(runner: JobRunner) -> None:
    job = runner.submit("test.sleep_count", QUICK)
    runner.wait(job.job_id, 60)
    from orss.errors import UnsafeJobOutputError
    from orss.services.jobs._child import _failure

    stored = _failure(UnsafeJobOutputError("refused", details={"path": "outputs/j", "n": 3}))
    assert stored.details == {"path": "outputs/j", "n": 3}
    json.loads(stored.model_dump_json())
    plain = _failure(RuntimeError("x"))
    assert plain.details == {}


def test_the_job_state_schema_is_3_and_older_files_are_refused(
    runner: JobRunner, prepare: Any
) -> None:
    from orss.errors import CorruptJobStateError
    from orss.services.jobs.models import JOB_SCHEMA_VERSION

    assert JOB_SCHEMA_VERSION == 3
    paths = prepare(runner.jobs_dir, "old", state="succeeded")
    paths.record.write_text(
        paths.record.read_text().replace('"schema_version":3', '"schema_version":2')
    )
    with pytest.raises(CorruptJobStateError, match="older version"):
        runner.status("old")


def test_there_is_no_public_error_info_in_the_jobs_package() -> None:
    import orss.services.jobs as jobs

    assert not hasattr(jobs, "error_info")
    assert not hasattr(models_module, "error_info")
    assert "error_info" not in jobs.__all__
    assert callable(models_module._error_info)


def test_json_details_are_bounded_and_strict() -> None:
    from orss.services.jobs._text import json_details

    out = json_details(
        {
            "a": 2**70,
            "b": float("nan"),
            "c": object(),
            "d": "x" * 5000,
            5: [1] * 100,
            "e": {"f": {}},
        }
    )
    json.dumps(out, allow_nan=False)
    assert out["a"] == str(2**70)
    assert out["b"] == "nan"
    assert len(str(out["d"])) <= 500
    assert len(out["5"]) == 30  # type: ignore[arg-type]


# ----------------------------------------------------------------- pagination


def test_every_listing_page_has_cursor_has_more_and_a_total_when_unfiltered(
    runner: JobRunner,
) -> None:
    ids = [runner.submit("test.fail", {}, label=f"j{i}").job_id for i in range(5)]
    for job_id in ids:
        runner.wait(job_id, 60)
    first = runner.list_jobs(limit=2)
    assert (first.has_more, first.total) == (True, 5)
    assert isinstance(first.next_cursor, str)
    assert not first.next_cursor.isdigit()  # opaque: not a bare number
    second = runner.list_jobs(limit=2, cursor=first.next_cursor)
    last = runner.list_jobs(limit=2, cursor=second.next_cursor)
    assert [j.job_id for j in (*first.jobs, *second.jobs, *last.jobs)] == ids[::-1]
    assert (last.has_more, last.next_cursor) == (False, None)
    assert runner.list_jobs().total == 5
    assert runner.list_jobs(states=["failed"]).total is None
    assert "before" not in JobRunner.list_jobs.__wrapped__.__annotations__  # type: ignore[attr-defined]


@pytest.mark.parametrize("payload", [b"s2:1", b"1", b":1", b"s1:-1", b"s1:1.5", b"s1:", b"\xff"])
def test_a_cursor_this_listing_did_not_make_is_refused(runner: JobRunner, payload: bytes) -> None:
    forged = base64.urlsafe_b64encode(payload).decode().rstrip("=")
    with pytest.raises(InvalidCursorError, match="next_cursor"):
        runner.list_jobs(cursor=forged)


def test_the_default_page_size_is_50(runner: JobRunner) -> None:
    import inspect

    from orss.services.jobs.runner import DEFAULT_LIST_LIMIT

    assert DEFAULT_LIST_LIMIT == 50
    signature = inspect.signature(JobRunner.list_jobs)
    assert signature.parameters["limit"].default == 50
    assert signature.parameters["limit"].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.parameters["cursor"].default is None


def test_problems_are_structured_with_exactly_code_message_and_path() -> None:
    assert list(Problem.model_fields) == ["code", "message", "path"]


# ----------------------------------------------------------------- change counter


def test_a_cancel_request_moves_the_change_counter(
    runner: JobRunner, poll: Callable[..., Any]
) -> None:
    job = runner.submit("test.sleep_count", {"steps": 100_000, "step_interval_s": 5})
    poll(lambda: runner.status(job.job_id).progress.stage)  # reported once, then sleeps 5 s
    before = runner.status(job.job_id)
    assert not before.cancel_requested
    assert runner.status(job.job_id).change_counter == before.change_counter  # nothing yet
    after = runner.cancel(job.job_id)
    assert after.cancel_requested
    assert after.change_counter > before.change_counter
    final = runner.wait(job.job_id, 60).status
    assert final.change_counter > after.change_counter  # the end moves it again, never back


def test_a_queue_position_change_moves_the_change_counter(
    make_runner: Callable[..., JobRunner], poll: Callable[..., Any]
) -> None:
    runner = make_runner(max_concurrent=1)
    blocker = runner.submit("test.sleep_count", LONG)
    poll(lambda: runner.status(blocker.job_id).progress.stage)
    second = runner.submit("test.sleep_count", LONG)
    third = runner.submit("test.sleep_count", LONG)
    assert (second.queue_position, third.queue_position) == (1, 2)
    before = runner.status(third.job_id)
    assert runner.status(third.job_id).change_counter == before.change_counter
    runner.cancel(second.job_id)  # the third moves up
    after = runner.status(third.job_id)
    assert after.queue_position == 1
    assert after.change_counter > before.change_counter
    listed = {j.job_id: j for j in runner.list_jobs().jobs}
    assert listed[third.job_id].change_counter == after.change_counter  # same in listings
    runner.cancel(third.job_id)
    runner.cancel(blocker.job_id)
