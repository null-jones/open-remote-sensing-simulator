"""Registry, models and typed errors (WP-1.8 AC 4 cost estimate, AC 5 typed results and errors)."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from orss.errors import (
    InvalidJobParametersError,
    InvalidJobRequestError,
    JobError,
    OperationRegistrationError,
    UnknownJobError,
    UnknownOperationError,
)
from orss.services.errors_info import error_info
from orss.services.jobs import (
    CostEstimate,
    JobErrorInfo,
    JobListing,
    JobOutcome,
    JobProgress,
    JobRunner,
    JobStatus,
    OperationRegistry,
    OperationSpec,
    WaitResult,
)
from orss.services.jobs.builtin import SleepCountParameters

BUILTIN = "orss.services.jobs.builtin"


def spec(**changes: str | None) -> OperationSpec:
    values: dict[str, str | None] = {
        "name": "my.op",
        "function": f"{BUILTIN}:sleep_count",
        "parameters": f"{BUILTIN}:SleepCountParameters",
        "result": f"{BUILTIN}:SleepCountResult",
    }
    values.update(changes)
    return OperationSpec(**values)  # type: ignore[arg-type]


def roundtrip(model: BaseModel) -> None:
    again = type(model).model_validate_json(model.model_dump_json())
    assert again == model
    assert json.loads(model.model_dump_json())  # is JSON


# ----------------------------------------------------------------------------- registry


def test_builtins_registered_and_described() -> None:
    registry = OperationRegistry.with_builtins()
    assert registry.names() == ("test.echo_inputs", "test.fail", "test.sleep_count", "test.stress")
    infos = {i.name: i for i in registry.infos()}
    assert infos["test.sleep_count"].has_cost_estimate
    assert not infos["test.fail"].has_cost_estimate
    assert "steps" in infos["test.sleep_count"].parameters_schema["properties"]  # type: ignore[operator]
    roundtrip(infos["test.sleep_count"])


def test_unknown_operation_lists_registered_ones() -> None:
    with pytest.raises(UnknownOperationError) as info:
        OperationRegistry.with_builtins().get("render")
    assert info.value.valid == ("test.echo_inputs", "test.fail", "test.sleep_count", "test.stress")
    assert "test.fail, test.sleep_count" in str(info.value)
    assert "'render'" in str(info.value)


def test_empty_registry_says_so() -> None:
    with pytest.raises(UnknownOperationError, match=r"\(none\)"):
        OperationRegistry().get("x")


def test_duplicate_registration_refused_unless_replace() -> None:
    registry = OperationRegistry([spec()])
    with pytest.raises(OperationRegistrationError, match="already registered"):
        registry.register(spec())
    registry.register(spec(description="new"), replace=True)
    assert registry.get("my.op").spec.description == "new"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"function": "no.such.module_xyz:f"}, "cannot import module 'no.such.module_xyz'"),
        ({"function": f"{BUILTIN}:nothing_here"}, "has no attribute 'nothing_here'"),
        ({"function": f"{BUILTIN}:__all__"}, "is not callable"),
        ({"function": "builtins:len"}, "two positional arguments"),
        ({"parameters": "builtins:int"}, "must be a pydantic BaseModel class"),
        ({"parameters": "pydantic:BaseModel"}, r"extra='forbid'"),
        ({"result": f"{BUILTIN}:SleepCountParameters"}, r"frozen=True"),
        ({"estimator": f"{BUILTIN}:__all__"}, "estimator .* is not callable"),
    ],
)
def test_registration_checks_shape_and_says_what_is_needed(
    changes: dict[str, str], message: str
) -> None:
    with pytest.raises(OperationRegistrationError, match=message):
        OperationRegistry([spec(**changes)])


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"name": "Bad Name"}, "operation name 'Bad Name' is invalid"),
        ({"function": "not a path"}, "write 'package.module:attribute'"),
        ({"estimator": "pkg.mod"}, "import path 'pkg.mod' is invalid"),
    ],
)
def test_spec_validation_messages(changes: dict[str, str], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        spec(**changes)


# ----------------------------------------------------------------------------- models


def test_models_round_trip_through_json(runner: JobRunner) -> None:
    status = runner.submit("test.sleep_count", {"steps": 1, "step_interval_s": 0.0}, label="x")
    roundtrip(status)
    waited = runner.wait(status.job_id, 60)
    roundtrip(waited)
    roundtrip(runner.result(status.job_id))
    roundtrip(runner.list_jobs(log_lines=5))
    roundtrip(CostEstimate(time_s=1.5, disk_bytes=10, confidence="low", basis="guess"))
    roundtrip(JobProgress(fraction=0.5, stage="half"))
    for cls in (JobStatus, JobOutcome, JobListing, WaitResult, JobErrorInfo):
        assert cls.model_config["frozen"] is True
        assert cls.model_config["extra"] == "forbid"


def test_models_are_frozen_and_forbid_extras() -> None:
    progress = JobProgress(fraction=0.5, stage="x")
    with pytest.raises(ValidationError, match="frozen"):
        progress.fraction = 0.6  # type: ignore[misc]
    with pytest.raises(ValidationError, match="Extra inputs"):
        JobProgress(fraction=0.5, stage="x", surprise=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="less than or equal to 1"):
        JobProgress(fraction=1.5, stage="x")


def test_cost_estimate_needs_content_and_finite_time() -> None:
    with pytest.raises(ValidationError, match="an estimate of nothing"):
        CostEstimate(confidence="low", basis="x")
    with pytest.raises(ValidationError, match="finite"):
        CostEstimate(time_s=float("inf"), confidence="low", basis="x")
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        CostEstimate(disk_bytes=-1, confidence="low", basis="x")


def test_error_info_carries_code_fields_and_valid_names() -> None:
    exc = InvalidJobParametersError(
        "bad", field_errors=[("parameters.steps", "too small")], valid=["steps"]
    )
    info = error_info(exc)
    assert info.code == "invalid_parameters"
    assert info.field_errors[0].path == "parameters.steps"
    assert info.valid == ("steps",)
    assert info.error_type == "InvalidJobParametersError"
    roundtrip(info)


# ----------------------------------------------------------------------------- submit errors


def test_unknown_operation_on_submit_names_the_valid_ones(runner: JobRunner) -> None:
    with pytest.raises(UnknownOperationError) as info:
        runner.submit("render.scene", {})
    assert "test.fail" in str(info.value)
    assert error_info(info.value).valid == (
        "test.echo_inputs",
        "test.fail",
        "test.sleep_count",
        "test.stress",
    )
    assert list(runner.jobs_dir.glob("job-*")) == []  # nothing was written


def test_invalid_parameters_name_the_field_path_and_valid_fields(runner: JobRunner) -> None:
    with pytest.raises(InvalidJobParametersError) as info:
        runner.submit("test.sleep_count", {"steps": 0, "step_interval_s": -1, "bogus": 1})
    paths = {p for p, _ in info.value.field_errors}
    assert paths == {"parameters.steps", "parameters.step_interval_s", "parameters.bogus"}
    message = str(info.value)
    assert "parameters.steps: Input should be greater than or equal to 1" in message
    assert (
        "Valid fields: steps, step_interval_s, cooperative, ignore_sigterm, write_files" in message
    )
    assert list(runner.jobs_dir.glob("job-*")) == []


def test_parameters_may_be_a_model_but_not_another_type(runner: JobRunner) -> None:
    with pytest.raises(InvalidJobParametersError, match="must be a SleepCountParameters"):
        runner.submit("test.sleep_count", JobProgress(fraction=0, stage=""))
    with pytest.raises(InvalidJobParametersError, match="must be a mapping"):
        runner.submit("test.sleep_count", [1, 2])  # type: ignore[arg-type]
    estimate = runner.estimate("test.sleep_count", SleepCountParameters(steps=10))
    assert estimate is not None
    assert estimate.time_s == pytest.approx(10 * 0.1 + 0.5, rel=1e-12, abs=0)


def test_cost_estimate_before_submission(runner: JobRunner) -> None:
    estimate = runner.estimate(
        "test.sleep_count", {"steps": 100, "step_interval_s": 0.5, "write_files": True}
    )
    assert estimate is not None
    assert estimate.time_s == pytest.approx(50.5, rel=1e-12, abs=0)
    assert estimate.disk_bytes == 800
    assert estimate.confidence == "medium"
    assert "step_interval_s" in estimate.basis
    assert runner.estimate("test.fail", {}) is None  # no estimator
    with pytest.raises(InvalidJobParametersError, match=r"parameters\.steps"):
        runner.estimate("test.sleep_count", {"steps": "many"})
    with pytest.raises(UnknownOperationError):
        runner.estimate("nope")


def test_estimator_failure_is_the_authors_bug_and_propagates(
    make_runner: Callable[..., JobRunner],
) -> None:
    """Decision: an estimator is the operation author's code. Whatever it raises is not a client
    error, so it is not turned into an ``InvalidJobRequestError``; an adapter answers it as an
    internal error. Nothing is written for a refused submit."""
    runner = make_runner()
    with pytest.raises(RuntimeError, match="broken on purpose"):
        runner.estimate("test.stress", {"mode": "estimator_error"})
    with pytest.raises(RuntimeError, match="broken on purpose"):
        runner.submit("test.stress", {"mode": "estimator_error"})
    assert list(runner.jobs_dir.glob("job-*")) == []


def test_an_estimator_returning_the_wrong_type_is_a_programming_error(
    make_runner: Callable[..., JobRunner],
) -> None:
    runner = make_runner(
        registry=OperationRegistry([spec(name="bad.estimate", estimator="builtins:dict")])
    )
    with pytest.raises(TypeError, match="must return a CostEstimate"):
        runner.estimate("bad.estimate", {})


def test_a_600_kb_estimator_basis_is_refused(make_runner: Callable[..., JobRunner]) -> None:
    """The basis is bounded in the model, so a huge one never reaches the job record."""
    from pydantic import ValidationError

    runner = make_runner()
    with pytest.raises(ValidationError, match="basis"):
        runner.submit("test.stress", {"mode": "big_basis", "size_bytes": 600_000})
    assert list(runner.jobs_dir.glob("job-*")) == []
    ok = runner.estimate("test.stress", {"mode": "big_basis", "size_bytes": 2000})
    assert ok is not None
    assert len(ok.basis) == 2000


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"label": "x" * 201}, "label must be at most 200"),
        ({"cancel_grace_s": 0}, "cancel_grace_s must be a finite number above 0"),
        ({"cancel_grace_s": True}, "cancel_grace_s must be a number"),
        ({"output_dir": "a", "project_root": "b"}, "not both"),
        ({"project_root": "/no/such/dir/xyz"}, "is not usable as a project"),
        ({"area": "cache"}, "area, inputs and run_name need project"),
    ],
)
def test_invalid_submit_arguments(
    runner: JobRunner, kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(InvalidJobRequestError, match=message):
        runner.submit("test.sleep_count", {}, **kwargs)  # type: ignore[arg-type]


def test_runner_arguments_validated(tmp_path: Path) -> None:
    for bad in (0, 65, -1):
        with pytest.raises(InvalidJobRequestError, match="at least 1 and at most 64"):
            JobRunner(tmp_path / "j", max_concurrent=bad)
    with pytest.raises(InvalidJobRequestError, match="max_concurrent must be an integer"):
        JobRunner(tmp_path / "j", max_concurrent=True)
    assert JobRunner(tmp_path / "j64", max_concurrent=64).max_concurrent == 64
    with pytest.raises(InvalidJobRequestError, match="default_cancel_grace_s"):
        JobRunner(tmp_path / "j", default_cancel_grace_s=0)
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(InvalidJobRequestError, match=r"cannot use .* as the jobs directory"):
        JobRunner(blocker / "sub")


def test_job_id_is_validated_against_traversal(runner: JobRunner) -> None:
    for bad in ["../x", "a/b", "", ".hidden", "x" * 65, "a\x00b", "UPPER"]:
        with pytest.raises(InvalidJobRequestError, match="invalid job id"):
            runner.status(bad)
    with pytest.raises(UnknownJobError, match="there are no jobs"):
        runner.status("job-missing")


def test_unknown_job_lists_known_ids(runner: JobRunner, prepare: Callable[..., object]) -> None:
    prepare(runner.jobs_dir, "known-1", state="succeeded")
    with pytest.raises(UnknownJobError, match="recent job ids include: known-1") as info:
        runner.cancel("other")
    assert info.value.valid == ("known-1",)


def test_list_arguments_validated(runner: JobRunner) -> None:
    with pytest.raises(
        InvalidJobRequestError, match="valid states: queued, starting, running"
    ) as info:
        runner.list_jobs(states=["done"])
    assert "queued" in info.value.valid
    with pytest.raises(InvalidJobRequestError, match="limit"):
        runner.list_jobs(limit=0)


def test_all_errors_are_job_errors_with_codes() -> None:
    from orss import errors

    codes = set()
    for name in dir(errors):
        obj = getattr(errors, name)
        if isinstance(obj, type) and issubclass(obj, JobError) and obj is not JobError:
            codes.add(obj.code)
    assert len(codes) == 13  # every subclass has its own stable code


def test_services_package_exports_the_runner_without_importing_pydantic_eagerly(
    run_python: Callable[[str, list[str]], str],
) -> None:
    script = (
        "import sys\n"
        "import orss.services as s\n"
        "assert 'pydantic' not in sys.modules, 'importing orss.services must stay light'\n"
        "assert s.JobRunner.__name__ == 'JobRunner'\n"
        "assert 'JobRunner' in dir(s)\n"
        "try:\n"
        "    s.Nothing\n"
        "except AttributeError as exc:\n"
        "    print(exc)\n"
    )
    assert "has no attribute 'Nothing'" in run_python(script, [])
