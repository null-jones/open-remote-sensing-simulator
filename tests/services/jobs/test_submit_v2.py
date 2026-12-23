"""Submit arguments, projects, pinned inputs, idempotency, pagination, delete and prune.

WP-1.8d items 1 (silent parameter changes, unreadable jobs) and 6 (API for the adapters).
"""

from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from orss.errors import (
    IdempotencyConflictError,
    InvalidCursorError,
    InvalidJobParametersError,
    InvalidJobRequestError,
    JobNotFinishedError,
    UnknownJobError,
    UnsafeJobOutputError,
)
from orss.services.jobs import JobInput, JobRunner
from orss.services.jobs._text import find_nonfinite
from orss.services.projects import create_project, save_document
from orss.services.projects.models import KIND_DIRECTORIES

EXAMPLES = Path(__file__).resolve().parents[3] / "examples"
QUICK = {"steps": 1, "step_interval_s": 0}
LONG = {"steps": 100_000, "step_interval_s": 0.05}


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    create_project(root, "jobs project")
    return root


@pytest.fixture
def atmosphere_revision(project: Path) -> str:
    text = (EXAMPLES / "atmospheres" / "clear_continental.yaml").read_text("utf-8")
    return save_document(project, "atmosphere", "clear", text).revision.revision_id


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_nonfinite_parameters_are_refused_not_stored_as_null(
    runner: JobRunner, value: float
) -> None:
    """Item 1: a NaN or infinity used to be stored as null, so the job ran with None."""
    with pytest.raises(InvalidJobParametersError, match=r"parameters\.factor") as info:
        runner.submit("test.stress", {"mode": "big_result", "factor": value})
    assert info.value.field_errors == (("parameters.factor", "must be a finite number"),)
    assert list(runner.jobs_dir.glob("job-*")) == []
    with pytest.raises(InvalidJobParametersError, match=r"parameters\.factor"):
        runner.estimate("test.stress", {"mode": "big_result", "factor": value})


def test_find_nonfinite_walks_nested_values() -> None:
    assert find_nonfinite({"a": [1.0, {"b": float("nan")}]}) == "a[1].b"
    assert find_nonfinite({"a": (float("inf"),)}) == "a[0]"
    assert find_nonfinite({"a": [1, 2.5, "nan", None, True]}) is None
    assert find_nonfinite(float("nan")) == "(value)"


@pytest.mark.parametrize(
    "value",
    [float("inf"), float("nan"), 10**400, -1, 0, 7 * 24 * 3600 + 1, "5", None.__class__, [1]],
)
def test_cancel_grace_refuses_nonfinite_huge_and_wrong_types(runner: JobRunner, value: Any) -> None:
    with pytest.raises(InvalidJobRequestError, match="cancel_grace_s"):
        runner.submit("test.sleep_count", QUICK, cancel_grace_s=value)
    assert list(runner.jobs_dir.glob("job-*")) == []


def test_default_cancel_grace_is_validated_like_the_argument(tmp_path: Path) -> None:
    for bad in (float("inf"), float("nan"), 10**400, "5", True):
        with pytest.raises(InvalidJobRequestError, match="default_cancel_grace_s"):
            JobRunner(tmp_path / "j", default_cancel_grace_s=bad)


def test_a_huge_parameter_is_refused_and_the_runner_stays_usable(runner: JobRunner) -> None:
    """Item 1: a 2 MB parameter made an unreadable job that was stuck for ever."""
    with pytest.raises(InvalidJobParametersError, match="limit is 262144"):
        runner.submit(
            "test.stress", {"mode": "big_result", "size_bytes": 1, "note": "x" * 2_000_000}
        )
    assert list(runner.jobs_dir.glob("job-*")) == []
    # just under the limit is accepted, readable and runs to the end
    ok = runner.submit(
        "test.stress", {"mode": "big_result", "size_bytes": 1, "note": "x" * 200_000}
    )
    assert runner.status(ok.job_id).job_id == ok.job_id
    assert runner.wait(ok.job_id, 60).status.state == "succeeded"
    assert runner.result(ok.job_id).result == {"text": "x", "number": 0.0, "big": 0}


def test_a_nonfinite_result_fails_the_job_with_a_clear_message(runner: JobRunner) -> None:
    job = runner.submit("test.stress", {"mode": "nonfinite_result"})
    status = runner.wait(job.job_id, 60).status
    assert status.state == "failed"
    assert status.error is not None
    assert "NaN or infinite number at 'number'" in status.error.message


def test_integers_beyond_2_53_survive_in_python_and_are_documented(
    runner: JobRunner,
) -> None:
    job = runner.submit("test.stress", {"mode": "huge_int"})
    runner.wait(job.job_id, 60)
    assert runner.result(job.job_id).result == {"text": "", "number": 0.0, "big": 2**70}
    doc = (Path(__file__).resolve().parents[3] / "docs" / "guides" / "jobs.md").read_text("utf-8")
    assert "2^53" in doc


# ----------------------------------------------------------------------------- item 6: projects


def test_a_project_job_gets_its_own_output_directory_and_reports_it_twice(
    runner: JobRunner, project: Path
) -> None:
    job = runner.submit(
        "test.sleep_count", {**QUICK, "write_files": True}, project_root=project, area="cache"
    )
    assert runner.inspect(job.job_id).project_root == str(project.resolve())
    assert job.area == "cache"
    assert job.output_path == f"cache/{job.job_id}"
    assert runner.inspect(job.job_id).output_dir == str(project.resolve() / "cache" / job.job_id)
    done = runner.wait(job.job_id, 60).status
    assert done.state == "succeeded"
    assert (project / "cache" / job.job_id / "step_00001.txt").is_file()
    outcome = runner.result(job.job_id)
    assert (outcome.output_path, outcome.project_id) == (job.output_path, job.project_id)
    assert job.project_id is not None


def test_submit_refuses_a_non_project_and_a_planted_symlink(
    runner: JobRunner, project: Path, tmp_path: Path
) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(InvalidJobRequestError, match="not usable as a project"):
        runner.submit("test.sleep_count", QUICK, project_root=plain)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (project / "outputs" / "job-planted").symlink_to(elsewhere, target_is_directory=True)
    ids = iter(["job-planted"])
    other = JobRunner(
        runner.jobs_dir,
        registry=runner._registry,
        id_factory=lambda: next(ids),
    )
    with pytest.raises(UnsafeJobOutputError, match="symbolic link"):
        other.submit("test.sleep_count", QUICK, project_root=project)
    assert list(elsewhere.iterdir()) == []
    assert not (runner.jobs_dir / "job-planted").exists()


def test_free_output_dir_is_only_for_jobs_without_a_project(
    runner: JobRunner, project: Path, tmp_path: Path
) -> None:
    with pytest.raises(InvalidJobRequestError, match="not both"):
        runner.submit("test.sleep_count", QUICK, project_root=project, output_dir=tmp_path / "o")
    with pytest.raises(InvalidJobRequestError, match="area"):
        runner.submit("test.sleep_count", QUICK, project_root=project, area="documents")  # type: ignore[arg-type]


# ----------------------------------------------------------------------------- item 6: inputs


def test_inputs_are_pinned_recorded_and_shown(
    runner: JobRunner, project: Path, atmosphere_revision: str
) -> None:
    pin = JobInput(kind="atmosphere", name="clear", revision_id=atmosphere_revision)
    job = runner.submit("test.sleep_count", QUICK, project_root=project, inputs=[pin])
    assert job.inputs == (pin,)
    assert runner.status(job.job_id).inputs == (pin,)
    record = (runner.jobs_dir / job.job_id / "job.json").read_text()
    assert atmosphere_revision in record
    # a mapping works too, and the pin survives a later change of the document
    text = (EXAMPLES / "atmospheres" / "hazy_urban.yaml").read_text("utf-8")
    save_document(project, "atmosphere", "clear", text, base_revision=1)
    again = runner.submit(
        "test.sleep_count",
        QUICK,
        project_root=project,
        inputs=[{"kind": "atmosphere", "name": "clear", "revision_id": atmosphere_revision}],
    )
    assert again.inputs == (pin,)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (
            lambda rev: [{"kind": "atmosphere", "name": "clear", "revision_id": "0" * 64}],
            "does not exist",
        ),
        (
            lambda rev: [{"kind": "atmosphere", "name": "nope", "revision_id": rev}],
            "does not exist",
        ),
        (
            lambda rev: [{"kind": "atmosphere", "name": "clear", "revision_id": "abc"}],
            "revision_id",
        ),
        (lambda rev: [{"kind": "mesh", "name": "clear", "revision_id": rev}], "kind"),
        (lambda rev: [{"kind": "atmosphere", "name": "clear"}], "revision_id"),
        (
            lambda rev: [
                {"kind": "atmosphere", "name": "clear", "revision_id": rev},
                {"kind": "atmosphere", "name": "clear", "revision_id": rev},
            ],
            "listed twice",
        ),
        (lambda rev: "atmosphere/clear", "inputs must be a list"),
        (lambda rev: [42], "invalid input"),
    ],
)
def test_bad_inputs_are_refused_with_the_item_path(
    runner: JobRunner,
    project: Path,
    atmosphere_revision: str,
    make: Callable[[str], Any],
    message: str,
) -> None:
    with pytest.raises(InvalidJobRequestError, match=message):
        runner.submit(
            "test.sleep_count", QUICK, project_root=project, inputs=make(atmosphere_revision)
        )
    assert list(runner.jobs_dir.glob("job-*")) == []


def test_a_revision_prefix_is_not_a_pin(
    runner: JobRunner, project: Path, atmosphere_revision: str
) -> None:
    with pytest.raises(InvalidJobRequestError, match="revision_id"):
        runner.submit(
            "test.sleep_count",
            QUICK,
            project_root=project,
            inputs=[
                {"kind": "atmosphere", "name": "clear", "revision_id": atmosphere_revision[:12]}
            ],
        )


# ----------------------------------------------------------------------------- item 6: idempotency


def test_same_key_and_request_returns_the_existing_job(runner: JobRunner, project: Path) -> None:
    a = runner.submit("test.sleep_count", QUICK, project_root=project, idempotency_key="k1")
    b = runner.submit("test.sleep_count", QUICK, project_root=project, idempotency_key="k1")
    assert a.job_id == b.job_id
    assert b.idempotency_key == "k1"
    assert len(runner.list_jobs().jobs) == 1


def test_same_key_with_different_parameters_is_a_specific_error(
    runner: JobRunner, project: Path
) -> None:
    runner.submit("test.sleep_count", QUICK, project_root=project, idempotency_key="k1")
    with pytest.raises(IdempotencyConflictError, match="different request") as info:
        runner.submit(
            "test.sleep_count", {**QUICK, "steps": 2}, project_root=project, idempotency_key="k1"
        )
    assert info.value.code == "idempotency_conflict"
    with pytest.raises(IdempotencyConflictError):
        runner.submit("test.fail", {}, project_root=project, idempotency_key="k1")
    assert len(runner.list_jobs().jobs) == 1


def test_keys_are_scoped_to_the_project_and_released_by_delete(
    runner: JobRunner, project: Path, tmp_path: Path
) -> None:
    other = tmp_path / "other"
    create_project(other, "other")
    a = runner.submit("test.sleep_count", QUICK, project_root=project, idempotency_key="k")
    b = runner.submit("test.sleep_count", QUICK, project_root=other, idempotency_key="k")
    assert a.job_id != b.job_id
    runner.wait(a.job_id, 60)
    runner.delete(a.job_id)
    c = runner.submit("test.sleep_count", QUICK, project_root=project, idempotency_key="k")
    assert c.job_id not in (a.job_id, b.job_id)  # the key was released with the job


@pytest.mark.parametrize("key", ["", " ", "a b", "x" * 129, "-lead", 5, "é"])
def test_idempotency_key_shape(runner: JobRunner, key: Any) -> None:
    with pytest.raises(InvalidJobRequestError, match="idempotency_key"):
        runner.submit("test.sleep_count", QUICK, idempotency_key=key)


# ----------------------------------------------------------------------------- item 6: listing


def make_jobs(runner: JobRunner, count: int, **kwargs: Any) -> list[str]:
    return [
        runner.submit("test.fail", {"message": f"m{i}"}, label=f"j{i}", **kwargs).job_id
        for i in range(count)
    ]


def test_cursor_pagination_walks_every_job_once_newest_first(runner: JobRunner) -> None:
    ids = make_jobs(runner, 7)
    for job_id in ids:
        runner.wait(job_id, 60)
    seen: list[str] = []
    cursor = None
    pages = 0
    while True:
        page = runner.list_jobs(limit=3, cursor=cursor)
        seen += [j.job_id for j in page.jobs]
        pages += 1
        cursor = page.next_cursor
        assert page.has_more == (cursor is not None)
        assert page.total == 7  # unfiltered: counted from file names
        if cursor is None:
            break
        assert isinstance(cursor, str)
        assert len(page.jobs) == 3
    assert seen == list(reversed(ids))
    assert pages == 3
    exact = runner.list_jobs(limit=7)  # exactly full: no phantom next page
    assert (exact.next_cursor, exact.has_more) == (None, False)
    assert runner.list_jobs(limit=6).has_more


def test_listing_filters_by_project_and_state(
    runner: JobRunner, project: Path, tmp_path: Path
) -> None:
    other = tmp_path / "other"
    create_project(other, "other")
    mine = make_jobs(runner, 2, project_root=project)
    theirs = make_jobs(runner, 1, project_root=other)
    loose = make_jobs(runner, 1)
    ok = runner.submit("test.sleep_count", QUICK, project_root=project).job_id
    for job_id in (*mine, *theirs, *loose, ok):
        runner.wait(job_id, 60)
    assert [j.job_id for j in runner.list_jobs(project_root=project).jobs] == [ok, *reversed(mine)]
    assert [j.job_id for j in runner.list_jobs(project_root=other).jobs] == theirs
    assert [
        j.job_id for j in runner.list_jobs(project_root=project, states=["failed"]).jobs
    ] == list(reversed(mine))
    assert [
        j.job_id for j in runner.list_jobs(project_root=project, states=["succeeded"]).jobs
    ] == [ok]
    assert runner.list_jobs(project_root=tmp_path / "nowhere").jobs == ()
    assert len(runner.list_jobs().jobs) == 5


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"limit": 0}, "limit"),
        ({"limit": 1001}, "limit"),
        ({"limit": True}, "limit"),
        ({"states": "queued"}, "collection of state names"),
        ({"states": [["queued"]]}, "only text"),
    ],
)
def test_listing_arguments_are_validated(
    runner: JobRunner, kwargs: dict[str, Any], message: str
) -> None:
    with pytest.raises(InvalidJobRequestError, match=message):
        runner.list_jobs(**kwargs)


@pytest.mark.parametrize("cursor", ["abc", "-3", 7, "c" * 65])
def test_a_bad_listing_cursor_is_invalid_cursor(runner: JobRunner, cursor: Any) -> None:
    with pytest.raises(InvalidCursorError, match="next_cursor"):
        runner.list_jobs(cursor=cursor)


# ----------------------------------------------------------------------------- item 6: status


def test_change_counter_never_decreases_and_moves_with_every_change(
    runner: JobRunner, wait_for_step: Callable[..., Any]
) -> None:
    job = runner.submit("test.sleep_count", {"steps": 6, "step_interval_s": 0.05})
    counters = [job.change_counter]
    final = job
    while not final.is_terminal:
        final = runner.status(job.job_id)
        counters.append(final.change_counter)
    assert counters == sorted(counters)  # monotonic
    assert len(set(counters)) >= 6  # states, progress reports and log lines all move it
    assert runner.status(job.job_id).change_counter == counters[-1]  # stable once final


def test_change_counter_moves_with_a_state_change_alone(
    make_runner: Callable[..., JobRunner], wait_for_start: Callable[..., Any]
) -> None:
    runner = make_runner(max_concurrent=1)
    blocker = runner.submit("test.sleep_count", LONG)
    wait_for_start(runner, blocker.job_id)
    waiting = runner.submit("test.sleep_count", LONG)  # queued: no progress, no log
    before = runner.status(waiting.job_id).change_counter
    assert runner.status(waiting.job_id).change_counter == before  # nothing changed: same value
    after = runner.cancel(waiting.job_id)
    assert after.state == "cancelled"
    assert after.change_counter > before
    runner.cancel(blocker.job_id)


def test_operations_info_includes_the_result_schema(runner: JobRunner) -> None:
    info = {i.name: i for i in runner.operations()}["test.sleep_count"]
    properties = info.result_schema["properties"]
    assert set(properties) == {"steps_completed", "files_written"}  # type: ignore[arg-type]
    assert "steps" in info.parameters_schema["properties"]  # type: ignore[operator]


# --------------------------------------------------------------------- item 6: delete, prune


def test_delete_removes_a_final_job_but_not_its_outputs(runner: JobRunner, project: Path) -> None:
    job = runner.submit(
        "test.sleep_count", {**QUICK, "write_files": True}, project_root=project, label="x"
    )
    runner.wait(job.job_id, 60)
    runner.delete(job.job_id)
    with pytest.raises(UnknownJobError):
        runner.status(job.job_id)
    assert not (runner.jobs_dir / job.job_id).exists()
    assert runner.list_jobs().jobs == ()
    assert (project / "outputs" / job.job_id / "step_00001.txt").is_file()  # kept
    with pytest.raises(UnknownJobError):
        runner.delete(job.job_id)


def test_delete_refuses_a_job_that_has_not_ended(
    runner: JobRunner, wait_for_start: Callable[..., Any]
) -> None:
    job = runner.submit("test.sleep_count", LONG)
    wait_for_start(runner, job.job_id)
    with pytest.raises(JobNotFinishedError, match="Cancel it first"):
        runner.delete(job.job_id)
    runner.cancel(job.job_id)
    runner.wait(job.job_id, 60)
    runner.delete(job.job_id)


def test_prune_deletes_old_jobs_in_the_chosen_states_only(
    make_runner: Callable[..., JobRunner],
) -> None:
    from datetime import UTC, datetime

    now = [datetime(2026, 1, 1, tzinfo=UTC)]
    runner = make_runner(max_concurrent=4, clock=lambda: now[0])
    failed = runner.submit("test.fail", {}).job_id
    ok = runner.submit("test.sleep_count", QUICK).job_id
    for job_id in (failed, ok):
        runner.wait(job_id, 60)
    # the jobs ended in real time (worker clock); move the runner's clock past them
    now[0] = datetime.now(UTC) + timedelta(days=1)
    assert runner.prune(older_than_s=2 * 86400).deleted == ()  # too young
    assert runner.prune(older_than_s=3600, states=["failed"]).deleted == (failed,)
    assert [j.job_id for j in runner.list_jobs().jobs] == [ok]
    assert runner.prune(older_than_s=3600).deleted == (ok,)
    assert runner.list_jobs().jobs == ()
    with pytest.raises(InvalidJobRequestError, match="valid states"):
        runner.prune(3600, states=["running"])
    with pytest.raises(InvalidJobRequestError, match="older_than_s"):
        runner.prune(-1)


def test_the_bad_input_message_names_every_document_kind(
    runner: JobRunner, project: Path, atmosphere_revision: str
) -> None:
    item = {"kind": "mesh", "name": "clear", "revision_id": atmosphere_revision}
    with pytest.raises(InvalidJobRequestError) as caught:
        runner.submit("test.sleep_count", QUICK, project_root=project, inputs=[item])
    hint = str(caught.value).split("Give kind (")[1].split(")")[0]
    for kind in KIND_DIRECTORIES:
        assert kind in hint
