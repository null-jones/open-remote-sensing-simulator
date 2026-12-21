# Jobs: running long operations without blocking

Building a material pack, rendering and running a whole simulation take seconds to hours.
Interfaces (CLI, HTTP API, MCP server, Web Studio) therefore never run them in the request:
they **submit a job** and **poll it**. The job runner (`orss.services.jobs`) is the service
behind that. It is local (worker processes on this machine) and keeps all state on disk.

```python
from orss.services.jobs import JobRunner

runner = JobRunner("project/.orss-jobs", max_concurrent=2)
job = runner.submit("test.sleep_count", {"steps": 20}, label="demo")  # returns at once
runner.status(job.job_id)  # state, progress.fraction, progress.stage, log_tail
runner.wait(job.job_id, 5.0)  # up to 5 s; .timed_out says whether it ended
runner.cancel(job.job_id)
runner.result(job.job_id)  # the typed result, once the job is final
```

## States

```
            submit                 a slot is free                 operation returns
(nothing) ─────────▶  queued  ───────────────────▶  running  ──────────────────────▶  succeeded
                        │                              │   │
                        │ cancel                       │   └─ operation raises, or the worker
                        ▼                              │      dies (exit status, signal) ─▶ failed
                    cancelled  ◀───────────────────────┘
                  (before_start)      cancel: operation stops (cooperative) or is
                                      terminated after the grace period (hard_deadline)
```

| State | Meaning | Final |
|---|---|---|
| `queued` | Accepted and validated, waiting for a free slot (`max_concurrent`). `queue_position` 1 is next. | no |
| `running` | A worker process is executing the operation. `cancel_requested` is true once a cancel was accepted. | no |
| `succeeded` | The operation returned a valid result. | yes |
| `failed` | The operation raised, its result did not match its model, or the worker died. `error` says which. | yes |
| `cancelled` | Cancelled before it started, or the operation stopped after a cancel request (`cancel_mode`: `before_start`, `cooperative` or `hard_deadline`). | yes |

A job in a final state never changes again. If a job that ended without succeeding has an
output directory, that directory is left as it is (nothing is deleted) and a file
`ORSS-JOB-PARTIAL.json` naming the job and its state is written into it; `outputs_partial` is
true in the status and the result. Treat such a directory as incomplete.

A cancel that arrives when the operation has just finished does not turn a success into a
cancellation: the operation's own outcome wins.

## Writing an operation

An operation is a function `fn(parameters, context) -> result`:

* `parameters` is an instance of a pydantic v2 model with `extra="forbid"`;
* `result` is an instance of a pydantic v2 model with `frozen=True` (it is stored as JSON);
* `context` is a `JobContext`: `job_id`, `output_dir` (a `Path`, already created, or `None`),
  `progress` and `cancel`.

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

* **Progress.** `progress.report(fraction, stage)`: fraction 0 to 1, a short stage text (kept
  when omitted; at most 200 characters). Reports are written immediately and not throttled:
  report at most a few tens of times per second. `progress.log(message)` appends one line (at
  most 500 characters; the log is capped at 1 MiB per job). `status` returns the last
  `log_lines` lines (default 20).
* **Cancellation.** `cancel.raise_if_cancelled()` raises `JobCancelledError` once a cancel was
  requested; let it propagate and the job ends `cancelled`. `cancel.is_cancelled()` is a cheap
  check for loops that want to clean up first. Call one of them between units of work that
  take under a second or two. After a cancel request the worker gets `cancel_grace_s` seconds
  (per job, default 30); then its process group is sent SIGTERM, and SIGKILL two seconds later
  if it is still there. The job ends `cancelled` with `cancel_mode="hard_deadline"`. An operation
  that cannot be interrupted cleanly must therefore keep its outputs consistent at all times
  or accept that they are marked partial.
* **Output.** Write only inside `context.output_dir`. When a job is submitted with
  `project_root=`, outputs go to `<project_root>/<outputs_subdir>/<job_id>`, and the worker
  refuses to run if that path resolves outside the project (for example through a symlink).
* **Errors.** An exception becomes `failed` with `error.code="operation_failed"`, the exception
  type, a message and the last 4000 characters of the traceback.

### Registering

Operations are registered **by import path**, because a worker is a freshly started
interpreter that imports the code itself:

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

Registration imports the paths and checks their shape at once (`OperationRegistrationError`
says what is wrong). The code must be importable in a fresh interpreter, so register
operations in a module that the package imports, not in a script's `__main__`. The workers
re-read the paths from the job's own record, so the registry is only needed by the process
that submits.

Two operations ship for tests of the runner and of the interfaces: `test.sleep_count` (counts
steps, reports progress, can ignore cancellation, ignore SIGTERM or write files) and
`test.fail` (raises, exits with a status, or kills its own process).

### Cost estimates

An operation may provide `estimator(parameters) -> CostEstimate` (time in seconds and/or disk
in bytes, `confidence` low/medium/high and a `basis` sentence). `runner.estimate(name,
parameters)` returns it before anything is submitted (or `None` if the operation has none), and
the estimate is stored with the job.

## Persistence

All state is in the jobs directory; nothing is kept in the process. Any process that opens the
directory with a `JobRunner` sees every job and can cancel it.

```
<jobs_dir>/
  .lock  .seq                 global lock; last queue sequence number
  <job_id>/
    job.json                  what was submitted (operation import paths, parameters, output dir, ...)
    state.json                state, times, pids, exit status, error; replaced atomically
    progress.json             latest progress report
    log.txt                   log lines
    cancel_requested          marker: its existence is the cancellation request
    outcome.json              result or error written by the operation process
    worker.lock  worker.log   liveness lock; stdout and stderr of the workers
```

Every JSON file carries `schema_version` and is written to a temporary sibling and renamed, so a
reader sees the old or the new content, never half. A job directory is created complete and
renamed into place. All state transitions happen under a directory-wide `flock`, which the kernel
releases if its holder dies. Job ids are `job-` and 12 hex digits unless an id factory is injected
(1 to 64 characters from `A-Z a-z 0-9 _ -`; anything else is refused, which blocks path
traversal).

**Workers.** `submit` starts a *supervisor* (`python -P -m orss.services.jobs._worker`), a
fresh interpreter detached from the submitter (new session, no inherited state: the `spawn`
model), so the job continues if the submitting process exits. The supervisor starts the
*operation process* (`...jobs._child`), waits for it, enforces the hard deadline, records how it
ended, and starts the next queued job. Only `-P` (no current directory on `sys.path`) and the
installed `orss` are used.

**Liveness without process ids.** The runner takes an `flock` on `worker.lock` before starting
the supervisor and hands the open descriptor to it, and the supervisor hands it to the operation
process. The kernel keeps the lock while either lives and drops it when the last one dies, however
it died. "Is this job alive" is "is that lock held". Any `status`, `list_jobs` or `wait` call
finishes a `running` job whose lock is free: it becomes `failed` with `worker_crashed` (or takes the
result from `outcome.json` if the operation had finished).

**Crashes.** If the operation process dies without writing `outcome.json`, the supervisor records
`failed`, `exit_code` (negative: killed by that signal, for example -9) and
`error.signal` (`SIGKILL`), plus the last lines of `worker.log`. If the supervisor itself is
killed, the operation process keeps running (and still sees cancel requests, but nobody enforces
the hard deadline); the job is finished by whichever process next looks at it, with an unknown
exit status if the operation process died too.

**Queue.** At most `max_concurrent` jobs run at once; the rest wait in submission order (a sequence
number allocated under the lock, so it holds across processes). A finishing supervisor starts the
next job, and every `status`, `list_jobs`, `wait` and `submit` also starts what can be started, so
the queue moves even if nobody finished a job. All runners that share a directory should be given
the same `max_concurrent`.

**Damaged files.** A truncated or invalid `job.json` or `state.json` raises `CorruptJobStateError`
naming the file and the field, from `status`; `list_jobs` returns the rest and puts the unreadable
ones in `problems`. Damaged `progress.json` and `log.txt` only add a `warnings` entry. Nothing in
the directory is deleted or repaired automatically; a damaged job neither runs nor counts toward
the limit.

## How an interface should poll

Use the service, not the files. For all of these the typed models are JSON.

* **Submit.** `submit(...)` returns a `JobStatus` immediately. Return its `job_id` to the caller.
  Validation errors (`UnknownOperationError` lists the registered operations,
  `InvalidJobParametersError` names each field path and lists the valid fields) are returned as
  `error_info(exc)` (`JobErrorInfo`: `code`, `message`, `field_errors`, `valid`).
* **Poll.** `status(job_id)` is cheap (a few small file reads and one lock). Return
  `progress.fraction`, `progress.stage` and `log_tail`. For a model, poll no faster than about once
  per second and stop at `is_terminal`.
* **Wait.** Prefer `wait(job_id, timeout_s)` with a timeout of a few seconds (an MCP tool call or an
  HTTP request must not outlive its own timeout). `timed_out=true` is a normal answer: say "still
  running at 40 %" and let the caller call again. For server-sent events, loop on `status` with
  `wait(job_id, 1.0)` and emit when `progress` or `state` changes.
* **Finish.** When `state` is `succeeded`, `result(job_id)` returns the operation's result model as
  JSON. For `failed`, `status.error` (or `result(...).error`) says what happened; for `cancelled`,
  `outputs_partial` says whether files were left behind. `result` of a job that has not finished
  raises `JobNotFinishedError` (`code="job_not_finished"`).
* **Cancel.** `cancel(job_id)` is safe to repeat and returns the new status; a running job shows
  `cancel_requested=true` until it ends.
* **Errors.** Every `JobError` has a stable `code`; map them to HTTP statuses in the adapter
  (`unknown_job` 404, `invalid_parameters`/`unknown_operation`/`invalid_request` 422,
  `job_not_finished` 409), never in the service.

## Limits

POSIX only (`flock`, process groups). Times written by workers use the system clock; the runner's
injected clock (for tests) applies to submit, cancel and listing times. There is no retention policy:
finished job directories stay until removed. Result JSON is not size-limited by the runner (the
operation's result model should stay small; put large data in the output directory).
