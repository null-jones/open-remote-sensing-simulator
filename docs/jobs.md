# Jobs: running long operations without blocking

Building a material pack, rendering and running a whole simulation take seconds to hours.
Interfaces (CLI, HTTP API, MCP server, Web Studio) therefore never run them in the request:
they **submit a job** and **poll it**. The job runner (`orss.services.jobs`) is the service
behind that. It is local (worker processes on this machine) and keeps all state on disk.

```python
from orss.services.jobs import JobRunner, OperationRegistry

runner = JobRunner("project/.orss-jobs", registry=OperationRegistry.with_builtins())
job = runner.submit(
    "test.sleep_count", {"steps": 20}, project_root="project", label="demo"
)  # returns at once; output goes to project/outputs/<job_id>
runner.status(job.job_id)  # state, progress.fraction, progress.stage, log_tail, change_counter
runner.wait(job.job_id, 5.0)  # up to 5 s; .timed_out says whether it ended
runner.cancel(job.job_id)
runner.result(job.job_id)  # the typed result, once the job is final
runner.list_jobs(project_root="project", states=["failed"], limit=20)  # newest first, paged
runner.delete(job.job_id)  # a final job; its output files are kept
runner.prune(older_than_s=7 * 86400)  # final jobs that ended a week ago
```

The default registry is **empty**: a runner offers only the operations it is given (the test
operations come from `OperationRegistry.with_builtins()`).

## States

```
        submit        slot free,           supervisor            operation returns
(nothing) ───▶ queued ──────▶ starting ───────────▶ running ─────────────────────▶ succeeded
                 │  ▲            │  │                  │  │
                 │  └────────────┘  │ spawn fails      │  └─ operation raises, or the worker
                 │   (the starter   └──▶ failed        │     dies (exit status, signal) ─▶ failed
                 │    died before                      │
                 │    spawning)                        │
                 │ cancel                              │ cancel: operation stops (cooperative) or is
                 ▼                                     │ terminated after the grace period
             cancelled  ◀──────────────────────────────┘ (hard_deadline)
           (before_start)
```

| State | Meaning | Final |
|---|---|---|
| `queued` | Accepted and validated, waiting for a free slot (`max_concurrent`). `queue_position` 1 is next. | no |
| `starting` | A slot was taken and the worker is being launched; seen for milliseconds, or longer if the submitter died at that moment (see below). Treat it like `running`. | no |
| `running` | A worker process is executing the operation. `cancel_requested` is true once a cancel was accepted. | no |
| `succeeded` | The operation returned a valid result. | yes |
| `failed` | The operation raised, its result did not match its model, or the worker died. `error` says which. | yes |
| `cancelled` | Cancelled before it started, or the operation stopped after a cancel request (`cancel_mode`: `before_start`, `cooperative` or `hard_deadline`). | yes |

**Starting.** The runner writes `starting` *before* it spawns the supervisor and `running` after.
If the process that submits dies, or the disk fills, between the two, the job is not lost: the
supervisor writes `running` itself, and a `queued` or `starting` job whose `worker.lock` is held
counts as running. If the starter died *before* spawning, nothing ran, so the job goes back to
`queued` and is started again (after three such attempts it fails with `worker_start_failed`).
If the supervisor cannot be started at all (`OSError`) the job is `failed` with
`worker_start_failed` at once. If the `starting` state cannot be written (disk full) the job
stays `queued` and the next call tries again; `submit` still succeeds.

A job in a final state never changes again (`write_state` refuses to). If a job that ended
without succeeding has an output directory, that directory is left as it is (nothing is deleted)
and a file `ORSS-JOB-PARTIAL.json` naming the job and its state is written into it;
`outputs_partial` is true in the status and the result. Treat such a directory as incomplete. If
the marker cannot be written safely (the directory was replaced by a symbolic link, say) it is
not written, `outputs_partial` is false, and `warnings` says why.

A cancel that arrives when the operation has just finished does not turn a success into a
cancellation: the operation's own outcome wins, also when the hard deadline had passed.

## Submitting

```python
submit(operation, parameters, *, project=None, project_root=None, area=None, output_dir=None,
       inputs=(), run_name=None, idempotency_key=None, label=None, cancel_grace_s=None)
```

**Who calls what.** An HTTP or MCP adapter makes its runner with
`JobRunner.for_workspace(workspace)` and submits with `project="<slug>"` only: the slug is
resolved with `Workspace.path`, so no client-supplied path ever reaches the file system. The
adapter must never pass `project_root` or `output_dir` from a client. Those two stay for library
use (scripts, tests, a trusted caller), where a path is a normal thing to hold. A runner made
with `for_workspace` keeps its jobs in `<workspace root>/.orss-jobs` (a name that starts with a
dot, so it is not a project slug and `Workspace.list` never shows it). `for_workspace` accepts
the other `JobRunner` arguments (`max_concurrent`, `registry`, ...). A slug that is invalid or
unknown, or `project` on a runner without a workspace, is an `InvalidJobRequestError` with the
field error `project`.

* **Parameters.** Validated against the operation's model before anything is written. NaN and
  infinite numbers are refused (`InvalidJobParametersError`, naming `parameters.<path>`): JSON
  cannot carry them and they used to be stored as `null`, so the operation ran with `None`. The
  job record (parameters included) is limited to 512 KiB; larger parameters are refused. Keep
  large data in a project document or a file and pass its name.
* **Jobs in a project.** `project` (a slug, see above) or `project_root` (validated with
  `open_project`; not both) and `area`
  (`"outputs"`, the default, or `"cache"`). The output directory is
  `<project_root>/<area>/<job_id>`, computed with `resolve_in_project` at submit and again in
  the worker immediately before it creates the directory; a symbolic link anywhere on the way
  refuses the job (`UnsafeJobOutputError`). The status shows both `output_path`
  (`outputs/job-1a2b...`, relative to the project) and the absolute `output_dir`.
* **Jobs without a project.** `output_dir` is accepted only here. It is stored as its real path.
  Refused: `/`, the home directory and its parents, anything overlapping the jobs directory, an
  existing file, and **an existing directory that is not empty**: a job never writes into data
  that is already there. The worker applies the rules again and requires the directory to be
  empty when it starts, so two jobs cannot share one.
* **Inputs.** `inputs=[{"kind": "atmosphere", "name": "clear", "revision_id": "<64 hex>"}]` pins
  document revisions of the project. Each must exist (checked when submitting); they are
  recorded in `job.json`, shown in `JobStatus.inputs` and given to the operation as
  `context.inputs`, so the job states exactly which versions it ran on whatever happens to the
  documents later. A revision prefix is not accepted.
* **Pinned runs.** `run_name="main"` takes `snapshot_run` of that run document at submit and
  records the pinned revisions of the run, its scene, its sensor and its atmosphere as the job's
  `inputs` (a reference to a preset is not a document and is not recorded: presets never change).
  Edit the scene afterwards and the job still states, and the operation still receives in
  `context.inputs`, the revision it was submitted with; read it with
  `get_document(root, kind, name, revision=<revision_id>)`. Explicit `inputs` are added to these;
  naming one document twice is refused. A run that is missing or invalid is an
  `InvalidJobRequestError` with the field error `run_name`. Design choice: this is one argument of
  `submit`, not a second function, so the idempotency fingerprint and the checks are the ones of
  every other submit. The fingerprint includes the pinned revisions, so repeating a submit with
  `run_name` and the same `idempotency_key` after one of the documents changed raises
  `IdempotencyConflictError` (its `details["existing_job_id"]` names the first job) instead of
  silently running on new versions; to repeat a request safely, pass the first status's `inputs`.
* **Idempotency.** `idempotency_key` (1 to 128 characters from `A-Z a-z 0-9 . _ : -`), scoped to
  the project. Submitting the same key with the same request returns the existing job; with a
  different operation, parameters, inputs or output location it raises
  `IdempotencyConflictError` (`idempotency_conflict`). `delete` releases the key.
* **Label and grace.** `label` is plain text up to 200 characters and refuses control and
  bidirectional characters. `cancel_grace_s` must be a finite number above 0 and at most seven
  days; infinities, NaN, huge integers, booleans and text are refused.

## Writing an operation

An operation is a function `fn(parameters, context) -> result`:

* `parameters` is an instance of a pydantic v2 model with `extra="forbid"`;
* `result` is an instance of a pydantic v2 model with `frozen=True` (it is stored as JSON);
* `context` is a `JobContext`: `job_id`, `output_dir` (a `Path`, already created and empty, or
  `None`), `output_dir_fd`, `inputs`, `progress` and `cancel`.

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
* **Output.** Write only inside `context.output_dir`, and write through one of these, because a
  path can be redirected while the job runs (the directory replaced by a symbolic link):
  `context.output_path(name)` re-checks that the output directory is still the directory the
  job was given and returns the path (a short window remains between the check and the write),
  or `context.open_output(name)` / `os.open(name, ..., dir_fd=context.output_dir_fd)` with
  `O_NOFOLLOW`, which cannot be redirected at all. A replaced directory raises
  `UnsafeJobOutputError` (`unsafe_job_output`) and fails the job. The runner itself writes only
  the partial-output marker, through the same descriptor-based walk (see Persistence).
* **Errors.** An exception becomes `failed` with `error.code="operation_failed"`, the exception
  type, a message and the last 4000 characters of the traceback. Text copied into errors is
  bounded (messages 2000 characters, details 4000) and control and bidirectional characters are
  written as `\x1b` or `\u202e`; the same escaping applies to log lines and stage texts.
* **Results.** The result model is stored as JSON in `outcome.json`, at most 4 MiB; a larger
  result fails the job with `error.code="outcome_too_large"` (write large data to the output
  directory and return paths). NaN and infinities fail the job too. Integers beyond 2^53 are kept
  exactly by Python but rounded by JavaScript clients: return such values (64-bit hashes, huge
  counts) as strings.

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

Three operations ship for tests of the runner and of the interfaces (only through
`OperationRegistry.with_builtins()`): `test.sleep_count` (counts steps, reports progress, can
ignore cancellation, ignore SIGTERM or write files), `test.fail` (raises, exits with a status, or
kills its own process) and `test.stress` (oversized, non-finite, noisy or hostile output).
`OperationInfo` carries the JSON Schemas of both the parameters and the result.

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
  .lock  .seq  .config.json   global lock; last sequence number; schema_version and max_concurrent
  .staging/                   job directories under construction (stale ones are removed)
  queued/ running/ final/     index: one empty file per job, named <seq>~<job_id>~<project>[~<state>]
  idem/                       idempotency keys: sha256(project, key) -> job id
  <job_id>/
    job.json                  what was submitted (operation, parameters, project, area, inputs, ...)
    state.json                state, revision, times, pids, exit status, error; replaced atomically
    progress.json             latest progress report (with a sequence number)
    log.txt                   log lines
    cancel_requested          marker holding the time of the request
    outcome.json              result or error written by the operation process (at most 4 MiB)
    worker.lock               liveness: held by the supervisor and the operation process
    supervisor.lock           liveness of the supervisor alone
    worker.log                stdout and stderr of the workers (bounded)
```

Every JSON file carries `schema_version` (**2**) and is written with `orss._fsutil.atomic_write`
(a temporary sibling, then a rename), so a reader sees the old or the new content, never half;
state, record, outcome, sequence and idempotency files are also synced to disk (file and
directory), progress reports are not (`durable=False`: they are disposable and frequent). A
symbolic link or directory where one of these files belongs is refused, never followed; reads go
through `read_untrusted` (bounded, no symbolic link). Times are ISO 8601 UTC strings
in fields named `*_utc` (`submitted_utc`, `started_utc`, `finished_utc`, `updated_utc`,
`requested_utc`), as in the project store. Files of schema 1 (epoch-second times) are refused:
opening a jobs directory that holds version-1 jobs raises `CorruptJobStateError` saying so, and
a single version-1 file does the same for that job. A job directory is created complete in
`.staging/` and renamed into place; all state transitions happen under a directory-wide `flock`,
which the kernel releases if its holder dies. Job ids are `job-` and 12 hex digits unless an id
factory is injected (1 to 64 **lower-case** characters from `a-z 0-9 _ -`; anything else is
refused, which blocks path traversal and case collisions).

**Index.** `queued/`, `running/` (which also holds `starting`) and `final/` are derived from
`state.json` and move in step with it (the state file is written first, so a crash leaves a
mismatch that the next call repairs). They let the hot paths avoid reading every job: see
Scaling. `rebuild_index()` rebuilds them from the job directories if somebody edits the
directory by hand. An index entry whose job directory is gone is deleted when seen; an
interrupted submit leaves a `.staging` directory, removed once it is older than 60 s.

**Configuration.** `max_concurrent` lives in `.config.json`, so every runner and every supervisor
reads the same value. `JobRunner(dir, max_concurrent=n)` stores `n`; `JobRunner(dir)` uses the
stored value (2 for a new directory).

**Workers.** `submit` starts a *supervisor* (`python -P -m orss.services.jobs._worker`), a
fresh interpreter detached from the submitter (its own session: `getsid(pid) == pid`; no
inherited state: the `spawn` model), so the job continues if the submitting process exits. The
supervisor starts the *operation process* (`...jobs._child`, again its own session and process
group), waits for it, enforces the hard deadline, keeps `worker.log` bounded, records how it
ended, and starts the next queued job. Only `-P` (no current directory on `sys.path`) and the
installed `orss` are used. A thread in the submitting process reaps the supervisor when it
exits, so it does not stay a zombie; if the submitter has exited by then, init does it.

**Liveness without process ids.** The runner takes an `flock` on `worker.lock` before starting
the supervisor and hands the open descriptor to it, and the supervisor hands it to the operation
process. The kernel keeps the lock while either lives and drops it when the last one dies, however
it died. "Is this job alive" is "is that lock held". Any `status`, `list_jobs` or `wait` call
finishes a `running` job whose lock is free: it becomes `failed` with `worker_crashed` (or takes the
result from `outcome.json` if the operation had finished). The supervisor alone holds
`supervisor.lock`, which tells a dead supervisor from a live one.

**Crashes.** If the operation process dies without writing `outcome.json`, the supervisor records
`failed`, `exit_code` (negative: killed by that signal, for example -9) and
`error.signal` (`SIGKILL`), plus the last lines of `worker.log`. If the supervisor itself is
killed, the operation process keeps running and the job is finished by whichever process next
looks at it, with an unknown exit status if the operation process died too.

**Hard deadline without a supervisor.** If a cancel was requested, its grace period plus the
2 s SIGTERM wait plus a 5 s margin have passed, the supervisor is dead (`supervisor.lock` free)
and the worker lock is still held, the next `status`, `list_jobs` or `wait` call sends SIGTERM to
the operation's process group (SIGKILL after 2 s), then finalises the job as `cancelled` with
`cancel_mode="hard_deadline"`. It signals only the recorded worker pid and only if that process is
still its own group leader (a reused pid is not signalled). It waits for the processes with the
directory lock held, so that call can take up to about four seconds. A job whose workers are
all gone and whose deadline has passed is `cancelled`, not `failed`.

**Output safety.** Paths can be redirected while a job runs, so the runner never writes through a
path it checked earlier. The worker opens the output directory one component at a time with
`O_NOFOLLOW` and `dir_fd` and holds the descriptor (`context.output_dir_fd`); for a job in a
project it first recomputes the location with `resolve_in_project` and requires it to equal the
recorded one. The partial-output marker is written after the same walk (and the same
`resolve_in_project` check), as a new file renamed over the old name relative to the descriptor, so
neither a link planted at the output path, nor a link planted at the marker's own name, nor a
replaced parent directory can send it elsewhere. `delete` and `prune` never touch output
directories.

**Queue.** At most `max_concurrent` jobs run at once; the rest wait in submission order (a sequence
number allocated under the lock, so it holds across processes). A finishing supervisor starts the
next job, and every `status`, `list_jobs`, `wait` and `submit` also starts what can be started, so
the queue moves even if nobody finished a job.

**Thread safety.** A `JobRunner` can be shared by the threads of an HTTP server: every state
change takes the directory lock on a descriptor of its own (so threads exclude each other like
processes do) and the runner's critical sections are serialised by a lock; the runner keeps no
other mutable state. The injected `clock` and `id_factory` are called under the lock.

**Side effects of `status`.** `status`, `list_jobs`, `wait` and `result` are not pure reads: under
the directory lock they finish jobs whose worker vanished, terminate a cancelled job's worker if
its supervisor is gone (see above), repair stale states, remove stale staging directories and
start queued jobs (spawning worker processes). The effects are idempotent bookkeeping, so an HTTP
adapter may call them from a `GET` handler, but they write to disk: do not expose them on a
read-only file system.

**Damaged files.** A truncated, oversized or invalid `job.json` or `state.json` raises
`CorruptJobStateError` naming the file and the field, from `status`; `list_jobs` returns the rest
and puts the unreadable ones in `problems`. Damaged `progress.json` and `log.txt` only add a
`warnings` entry. An `outcome.json` that is over the limit or does not parse ends the job `failed`
with `outcome_too_large` or `outcome_unreadable`, not as a crash. Nothing is deleted or repaired
automatically; a damaged job neither runs nor counts toward the limit.

**Bounds.** `job.json` 512 KiB (written) and 1 MiB (read); `outcome.json` 4 MiB (written) and
8 MiB (read); `log.txt` 1 MiB per job; error messages 2000 characters, details 4000; the
supervisor clears `worker.log` when it passes 8 MiB (the check runs every 50 ms, so the file can
exceed the limit by what is written in that time). The log tail returned by `status` contains
only whole lines: a window that starts inside a line drops that line, one that starts at a line
start keeps it, and a last line without a line feed is kept.

## Scaling

`n` jobs in the directory, `q` queued, `r` running, `k` the page size:

| Call | Reads | Names scanned |
|---|---|---|
| `submit` | O(`r`) job files (the running jobs, to notice dead ones), a few writes | O(`q`) for the new job's queue position |
| `status` | O(`r`) + 1 job | O(`q`) if the job is queued (its position) |
| `list_jobs(limit=k)` | O(`k`) jobs | O(`n`) file names, sorted |
| `cancel`, `delete` | O(`r`) / O(1) | none |
| `prune` | O(final jobs in the chosen states) state files | O(final jobs) |

Measured on the development machine (macOS, local SSD) with `r` = 2 and the rest queued; times are
the median of 15 calls:

| | 1,000 queued | 10,000 queued |
|---|---|---|
| `submit` | 2.4 ms | 9.6 ms |
| `status` of a running job | 0.6 ms | 0.6 ms |
| `status` of the last queued job | 1.2 ms | 8.8 ms |
| `list_jobs(limit=50)` | 5.9 ms | 23.8 ms |

Before the index, 1,000 queued jobs made `submit` 169 ms and `status` 0.36 s. With 1,000 and 10,000
*final* jobs: `status` 0.3 ms, `submit` 2.9 / 2.5 ms, `list_jobs(limit=50)` 9.4 / 29.4 ms,
`list_jobs(states=["failed"], limit=50)` 16 / 133 ms (a filter that matches few jobs walks the
final index), `rebuild_index` 0.3 / 2.5 s. A test counts the job files `submit` and `status` read
and requires the count not to depend on the length of the queue.

## How an interface should poll

Use the service, not the files. For all of these the typed models are JSON.

* **Submit.** `submit(...)` returns a `JobStatus` immediately. Return its `job_id` to the caller.
  Validation errors (`UnknownOperationError` lists the registered operations,
  `InvalidJobParametersError` names each field path and lists the valid fields) are returned as
  `error_info(exc)` (`JobErrorInfo`: `code`, `message`, `field_errors`, `valid`).
* **Poll.** `status(job_id)` is cheap (a few small file reads and one lock; see Scaling). Return
  `progress.fraction`, `progress.stage` and `log_tail`. For a model, poll no faster than about once
  per second and stop at `is_terminal`.
* **Wait.** Prefer `wait(job_id, timeout_s)` with a timeout of a few seconds (an MCP tool call or an
  HTTP request must not outlive its own timeout). `timed_out=true` is a normal answer: say "still
  running at 40 %" and let the caller call again. For server-sent events, loop on `wait(job_id, 1.0)`
  and emit an event whenever `status.change_counter` differs from the last one sent: it never
  decreases and moves with every state change, progress report and log line.
* **Finish.** When `state` is `succeeded`, `result(job_id)` returns the operation's result model as
  JSON. For `failed`, `status.error` (or `result(...).error`) says what happened; for `cancelled`,
  `outputs_partial` says whether files were left behind. `result` of a job that has not finished
  raises `JobNotFinishedError` (`code="job_not_finished"`).
* **Cancel.** `cancel(job_id)` is safe to repeat and returns the new status; a running job shows
  `cancel_requested=true` until it ends.
* **List.** `list_jobs(project_root=, states=, limit=, before=)` returns a page and `next_cursor`;
  pass it as `before` for the next page. Unreadable jobs appear in `problems`.
* **Clean up.** `delete(job_id)` removes one final job, `prune(older_than_s, states)` the old ones.
* **Errors.** Every public call raises only `JobError`s (operating-system errors become
  `JobStorageError`, wrong argument types `InvalidJobRequestError`), each with a stable `code`; map
  them to HTTP statuses in the adapter (`unknown_job` 404, `invalid_parameters`/
  `unknown_operation`/`invalid_request` 422, `job_not_finished` and `idempotency_conflict` 409,
  `unsafe_job_output` 422, `job_storage_error` 503), never in the service. Three errors carry
  structured `details` (returned by `orss.services.errors_info.error_info(exc)`):
  `idempotency_conflict` has `existing_job_id` and `idempotency_key` (so a client can fetch the
  job that holds the key), `job_storage_error` has `path` and `os_error`, `unsafe_job_output`
  has `path` when known. The full error-code table is in [projects.md](projects.md#error-codes).
  The `JobErrorInfo` stored in a failed job uses the same codes: a `JobError` raised inside an
  operation or by the worker (`unsafe_job_output` when the output directory is refused) is stored
  with its own `code`; any other exception, including a project error such as `unsafe_path`, is
  `operation_failed` and `exception_type` names the class. A test checks every job and project
  error class: `error_info(exc)` is strict JSON with the class's code and the runner's
  `JobErrorInfo` agrees.

## Worker start-up

A worker (`python -P -m orss.services.jobs._child`) imports the runner's own modules and pydantic.
A job in a project also needs `resolve_in_project`: `orss.services.projects` loads its names on
first use, so the worker imports only the path checks and the manifest reader
(`orss.services.projects._paths`, `_store`, `models`: pydantic and YAML), not the document store,
the scene, sensor and atmosphere spec models, `orss.io`, numpy or zarr. A test
(`test_item3_...`) starts a fresh interpreter and asserts the module list. Measured with
`python -X importtime` on a warm cache (median of five): importing the worker modules plus
`resolve_in_project` took 0.13 s before and 0.12 s after (the project part 40 ms before, 22 ms
after; 23 modules fewer). Numpy and zarr had already left the path when the project store moved to
`orss._fsutil`.

## Limits

POSIX only (`flock`, process groups, `O_NOFOLLOW`). Times written by workers use the system clock;
the runner's injected clock (a function returning an aware `datetime`, for tests) applies to
submit, cancel and listing times. Retention is explicit: `delete` and `prune`. Result JSON is at
most 4 MiB. Local file systems only: `flock` is not reliable on network file systems.
