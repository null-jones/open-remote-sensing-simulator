# Jobs: running long operations without blocking

This page lists how to run slow work from your own Python program. A job runs something slow (a render, a material pack) in another process, so that your program can ask how far it is. To run a simulation yourself, see [Run from the command line](command-line.md).

## Do this first

This runs a test operation that counts to three:

<!-- run -->
```python
from orss.services.jobs import JobRunner, OperationRegistry

runner = JobRunner("jobs", registry=OperationRegistry.with_builtins())
job = runner.submit("test.sleep_count", {"steps": 3}, output_dir="counted", label="first job")

runner.wait(job.job_id, 30.0)
status = runner.status(job.job_id)
print(status.state, status.progress.fraction, status.progress.stage)
print(runner.result(job.job_id).result)
```

It prints:

<!-- output -->
```text
succeeded 1.0 step 3 of 3
{'steps_completed': 3, 'files_written': []}
```

`submit` returns at once; `status` gives the state and progress at any time; `result` gives the typed result when the job has ended. A runner offers only the operations it is given; the built-ins here are for testing. [`orss serve`](running.md) and [`orss mcp`](mcp.md) run one for you.

## Common tasks

| I want to | Call |
|---|---|
| Start a job | `runner.submit(operation, parameters, ...)` returns a `JobStatus` at once |
| Ask how far it is | `runner.status(job_id)` |
| Wait a while | `runner.wait(job_id, timeout_s)`; `timed_out` is a normal answer |
| Get the result | `runner.result(job_id)` |
| Stop it | `runner.cancel(job_id)` |
| List jobs | `runner.list_jobs(project=..., states=..., limit=50, cursor=None)` |
| Read the whole log | `runner.read_log(job_id, offset)` |
| Clean up | `runner.delete(job_id)`, `runner.prune(older_than_s=7 * 86400)` (output files are kept) |

## Jobs in a project

A server makes its runner with `JobRunner.for_workspace(workspace)` and names the project by its slug. Such a runner refuses file paths from clients.

```python
runner = JobRunner.for_workspace(workspace)
job = runner.submit("render.run", {}, project="survey-1", run_name="main")
```

The output goes to `outputs/<job_id>/` in the project. `run_name` pins the run and its documents as they are now, so editing the scene afterwards does not change what runs. Scripts can instead use `JobRunner("jobs")` with `output_dir=`, which must be a new or empty folder.

## States

`queued` → `starting` → `running` → `succeeded`, `failed` or `cancelled`.

| State | Meaning |
|---|---|
| `queued` | Waiting for a slot; `queue_position` 1 is next |
| `starting` | The worker is being launched; treat it as `running` |
| `running` | Running; `cancel_requested` is true after a cancel |
| `succeeded` | The result is ready |
| `failed` | It raised, its result was wrong, or the worker died; `error` says which |
| `cancelled` | Cancelled before start, stopped cooperatively, or killed after the grace period (`cancel_mode`) |

The last three are final. A job that did not succeed leaves its output folder, marked with `ORSS-JOB-PARTIAL.json` (`outputs_partial`): treat it as incomplete.

## Poll from a user interface

1. `submit` and keep `job_id`.
2. Call `status(job_id)` (or `wait(job_id, 1.0)`) no faster than about once a second. Show `progress.fraction`, `progress.stage` and `log_tail`. To emit events, send one whenever `change_counter` differs.
3. When `state` is final, call `result(job_id)`, or show `status.error`.

`status`, `list_jobs`, `wait` and `result` are safe to call from a `GET` handler, but they also write: they finish jobs whose worker died and start queued ones.

---

## Reference

[Submitting](#submitting) · [views](#two-views-of-a-job) · [writing an operation](#writing-an-operation) · [registering](#registering) · [estimates](#cost-estimates) · [errors](#errors) · [limits](#limits)

How the runner keeps state and survives crashes is in [job runner internals](../development/jobs-internals.md).

### Submitting

```python
submit(operation, parameters, *, project=None, project_root=None, area=None, output_dir=None,
       inputs=(), run_name=None, idempotency_key=None, label=None, cancel_grace_s=None)
```

| Argument | Meaning |
|---|---|
| `parameters` | Checked against the operation's model first. At most 256 KiB; no NaN or infinity. Put large data in a file and pass its name |
| `project` | Workspace slug (runner from `for_workspace`). If the project is deleted and recreated meanwhile, the job fails with `unsafe_job_output` |
| `project_root` | A project folder, for scripts (not with `project`; refused by a workspace runner) |
| `area` | `outputs` (default) or `cache` |
| `output_dir` | For jobs without a project (scripts only): new or empty; not `/`, your home folder or above, or the jobs folder |
| `inputs` | Pin document revisions: `[{"kind", "name", "revision_id"}]` with the full id |
| `run_name` | Pin a run and its scene, sensor and atmosphere. A missing or invalid run is `InvalidJobRequestError` |
| `idempotency_key` | 1 to 128 characters `A-Z a-z 0-9 . _ : -`, starting with a letter or digit, per project. The same request returns the same job; a different one raises `IdempotencyConflictError`. `delete` frees it |
| `label` | Plain text, up to 200 characters |
| `cancel_grace_s` | Seconds to stop cooperatively before being killed: above 0, at most 7 days, default 30 |

The idempotency comparison includes pinned revisions: repeating a `run_name` submit after a document changed is a conflict. To repeat safely, pass the first status's `inputs`.

`max_concurrent` (default 2) is stored in the jobs folder; `JobRunner(dir, max_concurrent=n)` sets it. Queued jobs start in order. In `orss serve` they also wait while data is still being found at start-up (up to 30 s).

To delete a project, call `delete_project(workspace, runner, slug)`: it raises `ProjectBusyError` while one of its jobs is queued or running.

### Two views of a job

`status`, `list_jobs`, `wait` and `result` return the **client view** (`JobStatus`, `JobOutcome`): safe to send to a client. It names the project by `project` and `project_id`, and the output by `area` and `output_path`. Server paths appear only as `<output>`, `<project>`, `<jobs>` and `<workspace>`; a traceback in `error.detail` does name server source files.

`inspect(job_id)` returns the internal view (`JobDetails`) with `project_root`, `output_dir` and process ids. Never send it to a client.

### Writing an operation

An operation is `fn(parameters, context) -> result`. `parameters` is a pydantic model with `extra="forbid"`; `result` one with `frozen=True`.

```python
class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tiles: int = Field(ge=1)


class Result(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    tiles_done: int


def render(parameters: Parameters, context: JobContext) -> Result:
    for tile in range(parameters.tiles):
        context.cancel.raise_if_cancelled()  # stop here if cancel was requested
        ...  # one unit of work
        context.progress.report((tile + 1) / parameters.tiles, f"tile {tile + 1}")
        context.progress.log(f"tile {tile} done")
    return Result(tiles_done=parameters.tiles)
```

`context` has `job_id`, `output_dir` (created and empty, or `None`), `output_dir_fd`, `inputs`, `progress` and `cancel`.

| Task | Call |
|---|---|
| Report progress | `progress.report(fraction, stage)`, 0 to 1, a few tens of times a second at most; `progress.log(line)` |
| Show a picture | `progress.publish_preview(png_bytes, state_json)`; removed when the job ends. `progress.preview_asked_age_s()` says how long ago anyone looked, so a job can draw less often |
| Stop when asked | `cancel.raise_if_cancelled()` between steps of under a second or two, or `cancel.is_cancelled()` to clean up first |
| Write a file | `context.output_path(name)`, `context.open_output(name)` or `os.open(name, ..., dir_fd=context.output_dir_fd)` with `O_NOFOLLOW` |
| Write a folder | `with context.output_subdir("cube.zarr") as sub:`, then `sub.open`, `sub.mkdir`, `sub.subdir` |

Write only inside the output folder, and use these calls: a path can be redirected while the job runs. For a library that needs a path, such as Zarr, take `sub.path` late and call `sub.check()` after a long write:

```python
with context.output_subdir("cube.zarr") as sub:
    array = zarr.open_array(store=sub.path, mode="w", shape=shape, chunks=chunks)
    for index, chunk in chunks_of(cube):
        context.cancel.raise_if_cancelled()
        array[index] = chunk
    sub.check()  # still the directory this job created
```

An exception makes the job `failed` with `operation_failed`, its type, message and traceback. A `JobError` keeps its own code, field errors and `details`.

A result is stored as JSON, at most 4 MiB (else `outcome_too_large`; write big data to the output folder and return paths). NaN and infinity fail the job. Integers beyond 2^53 are kept by Python but rounded by JavaScript: return them as strings.

### Registering

Operations are registered by import path, because each worker is a fresh interpreter:

```python
from orss.services.jobs import OperationSpec, register_operation

register_operation(
    OperationSpec(
        name="render.scene",  # a-z 0-9 . _ -
        function="orss.render.jobs:render",
        parameters="orss.render.jobs:Parameters",
        result="orss.render.jobs:Result",
        estimator="orss.render.jobs:estimate",  # optional
        description="Render a scene.",
    )
)
```

Registration checks the paths at once (`OperationRegistrationError`). Put it in a module the package imports, not in a script's `__main__`.

| `OperationSpec` field | Meaning |
|---|---|
| `estimator` | Optional [cost estimate](#cost-estimates) |
| `needs_run` | The job is about a project run: `submit` needs `run_name` |
| `needs_dataset` | The job builds a dataset named by the parameter `dataset`; its revision is pinned |
| `admit` | Optional `admit(parameters, estimate, project_root)`; raising refuses the submit |

The built-in test operations (`OperationRegistry.with_builtins()`): `test.sleep_count`, `test.fail`, `test.echo_inputs` and `test.stress`.

### Cost estimates

`estimator(parameters)` returns a `CostEstimate`: `time_s` (and `time_max_s` for a range), `disk_bytes`, `confidence` (`low`, `medium`, `high`) and `basis`. With `needs_run` or `needs_dataset` it also gets the project root and the pinned inputs. `runner.estimate(operation, parameters, project_root=..., run_name=...)` returns it before anything is submitted, or `None`. An estimator that raises is a bug in the operation, so the exception is passed on.

### Errors

Every public call raises `JobError`s with a stable `code` ([all codes](error-codes.md)). Turn one into data with `orss.services.errors_info.error_info(exc)`. Project errors such as `project_not_found` pass through.

| Code | Suggested HTTP status |
|---|---|
| `unknown_job` | 404 |
| `invalid_parameters`, `unknown_operation`, `invalid_request`, `unsafe_job_output` | 422 |
| `job_not_finished`, `idempotency_conflict`, `project_busy` | 409 |
| `job_storage_error` | 503 |

`details`: `idempotency_conflict` has `existing_job_id` and `idempotency_key`; `job_storage_error` has `os_error` and sometimes `path`; `unsafe_job_output` has `path` when known.

### Limits

| Item | Limit |
|---|---|
| Parameters | 256 KiB (the whole job record 512 KiB) |
| Result (`outcome.json`) | 4 MiB |
| Log per job | 1 MiB; a log line 500 characters; a stage text 200 |
| Error message; traceback text | 2000; 4000 characters |
| `details` | 30 items, 500 characters per text, 4 levels |
| `status` log tail | Last 20 lines by default, whole lines only |
| `list_jobs` page | 1 to 1000, default 50 |
