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
runner.inspect(job.job_id)  # the internal view (paths, pids): for the server's own code
runner.delete(job.job_id)  # a final job; its output files are kept
runner.prune(older_than_s=7 * 86400)  # final jobs that ended a week ago
```

The default registry is **empty**: a runner offers only the operations it is given (the test
operations come from `OperationRegistry.with_builtins()`).

## Two views of a job

`status`, `list_jobs`, `wait` and `result` return the **client view** (`JobStatus`, `JobOutcome`),
which an adapter may return as it is. It names the project by `project` (the workspace slug,
`None` for a job given a directory) and `project_id` (the manifest's id: a project deleted and
created again under the same slug has another one), and the output by `area` and `output_path`
(`outputs/job-1a2b...`, relative to the project). It holds **no absolute path and no process
id**; the paths a job knows (its output directory, its project, the jobs directory, the
workspace) are written `<output>`, `<project>`, `<jobs>` and `<workspace>` in error messages and
details, warnings and log lines. Two limits: the traceback in `error.detail` names source files
of the server, and an exception raised to the adapter (`CorruptJobStateError` names the damaged
file) is the adapter's to shorten.

`inspect(job_id)` returns the **internal view** (`JobDetails`, a `JobStatus` with `project_root`,
`output_dir`, `supervisor_pid`, `worker_pid` and the error texts as stored) for the runner's own
code, tests and operators. Never return it to a client.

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
resolved with `Workspace.path`, so no client-supplied path ever reaches the file system. Such a
runner **refuses** `project_root` and `output_dir` (and `project_root` in `list_jobs`) with
`InvalidJobRequestError`, so an adapter that forwards every argument it receives cannot be
talked into a path; a test (`test_adapter_contract.py`) sends hostile values in every argument
of `submit` and requires an ORSS error or an accepted job, nothing else, and nothing written
outside the jobs directory and the project's outputs. `project_root` and `output_dir` stay for
library use (scripts, tests, a trusted caller) on a runner made with `JobRunner(dir)`. A runner
made with `for_workspace` keeps its jobs in `<workspace root>/.orss-jobs` (a name that starts
with a dot, so it is not a project slug and `Workspace.list` never shows it). `for_workspace`
accepts the other `JobRunner` arguments (`max_concurrent`, `registry`, ...). A slug that is
invalid or unknown raises the project store's own error (`invalid_project`, or
`project_not_found`, which an adapter maps to 404 like any project call); `project` on a runner
without a workspace is an `InvalidJobRequestError`.

**A project recreated under the same slug.** The job records the slug and the manifest's
`project_id`. If the project is deleted and another one created under the slug while the job
waits, the worker (and the partial-output marker) compare the ids and refuse:
the job fails with `unsafe_job_output` (`details.project_id` names the id it expected), and
nothing is written. The remaining window is the instant between that check and the creation of
the output directory.

**Deleting a project.** `runner.project_is_busy(slug)` is true while a job of the project is
queued, starting or running. `delete_project(workspace, runner, slug, force=False)` raises
`ProjectBusyError` (`project_busy`, an adapter maps it to 409) for a busy project before
anything is touched, also with `force=True`, and otherwise calls
`workspace.delete(slug, force=force, busy=runner.project_is_busy)`. The first check matters:
`Workspace.delete` renames the project out of sight while it counts and asks `busy`, and a
running job must not see that for an ordinary refusal. An adapter's delete endpoint calls
`delete_project`, not `Workspace.delete`. A job submitted during the delete is caught by the
`busy` hook (the project is renamed back) or finds the project gone and fails.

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
  `IdempotencyConflictError` (`idempotency_conflict`). `delete` releases the key. The request
  that is compared is the operation, parameters, pinned inputs, project and its id, area,
  output directory, `label` and `cancel_grace_s` (the effective value). The key is looked up
  *before* the output directory is checked for emptiness, so repeating the request of a finished
  job that wrote into an `output_dir` returns that job. The key file is written before the job
  directory appears, so a process killed at any step leaves either no job (a retry creates one)
  or a job that holds its key (a retry returns it), never a second job.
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
* **Pictures.** `progress.publish_preview(png_bytes, state_json)` puts a picture of the running
  job in the job's directory and counts it as a change of the job (`change_counter`), and
  `JobRunner.preview_files(job_id)` reads it. It is not an output: it is removed when the job
  ends in any way. `report`, `log` and `publish_preview` may be called from several threads.
  `preview_files` touches `preview.asked`, and `progress.preview_asked_age_s()` tells the job how
  long ago that was: a run whose picture nobody has asked for in 10 s makes pictures only every
  20 s and does not refine its coarse pass. The product is the same either way.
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
* **Directory products** (a Zarr store, a tile tree): `with context.output_subdir("cube.zarr") as
  sub:` creates the subdirectory (or reopens an existing real directory) relative to the output
  directory's descriptor with `O_NOFOLLOW` and returns an `OutputDirectory`: `sub.open(name)`,
  `sub.mkdir(name)`, `sub.subdir(name)` work through its descriptor, and `sub.check()` raises
  `UnsafeJobOutputError` if it is no longer the directory found at its path. A library that
  insists on a path (zarr's `LocalStore`) takes `sub.path`, which is checked at the moment it is
  read. That is as far as the runner can go; what stays the operation's responsibility is (1) to
  take `path` as late as possible and use it once, (2) to let nothing else write into the store,
  and (3) to call `sub.check()` again after a long write, before it reports success.
* **Zarr and other library-managed stores.** Take the subdirectory's path late and check after:

  ```python
  with context.output_subdir("cube.zarr") as sub:
      array = zarr.open_array(store=sub.path, mode="w", shape=shape, chunks=chunks)
      for index, chunk in chunks_of(cube):
          context.cancel.raise_if_cancelled()
          array[index] = chunk
      sub.check()  # still the directory this job created
  ```
* **Errors.** An exception becomes `failed` with `error.code="operation_failed"`, the exception
  type, a message and the last 4000 characters of the traceback. A `JobError` raised in the job
  keeps its own code, field errors, valid names and `details` (bounded JSON). Text copied into errors is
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
in bytes, `confidence` low/medium/high and a `basis` of at most 2000 characters). The estimator
is the operation author's code: if it raises (or returns something that is not a `CostEstimate`,
or a `CostEstimate` that is invalid) that is a bug in the operation, not a client error, so the
exception propagates from `estimate` and `submit` and an adapter answers it as an internal error;
nothing is written. An operation with `needs_run=True` is about one run of a project: `submit`
refuses it without `run_name`, and calls `estimator(parameters, project_root, inputs)` so that
the stored estimate is that run's own. `runner.estimate(name,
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
    preview.png, preview.json live picture of a running job; removed when the job ends
    preview.asked             empty; when the picture was last asked for
    cancel_requested          marker holding the time of the request
    output_prepared           marker: the worker created (or found empty) the output directory
    outcome.json              result or error written by the operation process (at most 4 MiB)
    worker.lock               liveness: held by the supervisor and the operation process
    supervisor.lock           liveness of the supervisor alone
    worker.log                stdout and stderr of the workers (bounded)
```

Every JSON file carries `schema_version` (**3**) and is written with `orss._fsutil.atomic_write`
(a temporary sibling, then a rename), so a reader sees the old or the new content, never half;
state, record, outcome, sequence and idempotency files are also synced to disk (file and
directory), progress reports are not (`durable=False`: they are disposable and frequent). A
symbolic link or directory where one of these files belongs is refused, never followed; reads go
through `read_untrusted` (bounded, no symbolic link). Times are ISO 8601 UTC strings
in fields named `*_utc` (`submitted_utc`, `started_utc`, `finished_utc`, `updated_utc`,
`requested_utc`), as in the project store. Schema 3 added the project slug and `project_id` to
`job.json` and `details` to a stored error. Files of an older schema are refused (schema 1 had
epoch-second times): opening a jobs directory that holds version-1 jobs raises
`CorruptJobStateError` saying so, and a single older file does the same for that job. A job directory is created complete in
`.staging/` and renamed into place; all state transitions happen under a directory-wide `flock`,
which the kernel releases if its holder dies. Job ids are `job-` and 12 hex digits unless an id
factory is injected (1 to 64 **lower-case** characters from `a-z 0-9 _ -`; anything else is
refused, which blocks path traversal and case collisions).

**Index.** `queued/`, `running/` (which also holds `starting`) and `final/` are derived from
`state.json` and move in step with it (the state file is written first, so a crash leaves a
mismatch that the next call repairs). They let the hot paths avoid reading every job: see
Scaling. `rebuild_index()` rebuilds them from the job directories if somebody edits the
directory by hand. An index entry whose job directory is gone is deleted when seen (a directory or other file
that cannot be unlinked is reported by `list_jobs` in `problems` as `index_entry_unusable`
instead of failing every call, as is a name that is no index entry; `rebuild_index` removes
anything in the index directories). `state.json` is the only truth: an entry in `final/` that
names another state never makes `prune` delete a job, and `place_entry` removes entries that
disagree. `delete` removes the job directory first, in one rename, then the entries and the key;
an interrupted delete or prune leaves either the whole job (visible, key held) or none of it
(stale entries are removed when seen, a key that points at nothing is free).
 an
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
the operation's process group (SIGKILL once 2 s have passed), then finalises the job as
`cancelled` with `cancel_mode="hard_deadline"`. It signals only the recorded worker pid and only
if that process is still its own group leader (a reused pid is not signalled). The signals are
sent under the directory lock but **the wait for the processes to exit happens with no lock
held** (lock, signal, release, sleep, lock again and look), so one slow call never stalls the
other threads; that call itself can take about four seconds. A job whose workers are all gone
and whose deadline has passed is `cancelled`, not `failed`.

**A stopped supervisor.** A supervisor that is alive holds the lock, so the path above does not
apply to it. Decision: a supervisor that is still alive 60 s (`SUPERVISOR_STUCK_S`) after that
deadline has not done its job (stopped with SIGSTOP, starved, deadlocked); the status call then
kills it and the operation's process group (SIGKILL) and finalises the job as above.

**A stray holder of the lock.** The operation process makes the lock descriptor close-on-exec,
so programs it starts never hold it. A process that forks without starting a program inherits it
anyway; if the supervisor is dead, the outcome file exists and the recorded worker pid is no
longer a live process-group leader, the job is finalised from its outcome although the lock is
still held.

**Output safety.** Paths can be redirected while a job runs, so the runner never writes through a
path it checked earlier. The worker opens the output directory one component at a time with
`O_NOFOLLOW` and `dir_fd` and holds the descriptor (`context.output_dir_fd`); for a job in a
project it first recomputes the location with `resolve_in_project` and requires it to equal the
recorded one. The partial-output marker is written after the same walk (and the same
`resolve_in_project` check), as a new file renamed over the old name relative to the descriptor, so
neither a link planted at the output path, nor a link planted at the marker's own name, nor a
replaced parent directory can send it elsewhere. `delete` and `prune` never touch output
directories. The marker is written only into a directory the job prepared (`output_prepared`
exists, written by the worker after it created or verified the directory): a job refused at
start (not empty, project replaced) never writes into a directory it did not create.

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

`read_log(job_id, offset)` returns the whole log in pieces (whole lines, at most 64 KiB, with
`next_offset` and `complete`); `status` has only the tail.

## How an interface should poll

Use the service, not the files. For all of these the typed models are JSON.

* **Submit.** `submit(...)` returns a `JobStatus` immediately. Return its `job_id` to the caller.
  Validation errors (`UnknownOperationError` lists the registered operations,
  `InvalidJobParametersError` names each field path and lists the valid fields) are returned as
  `orss.services.errors_info.error_info(exc)` (`code`, `message`, `field_errors`, `valid`,
  `details`). The jobs package has no public `error_info`: adapters use that one.
* **Change counter.** `change_counter` rises with every state change, progress report, log line,
  cancel request, and every move up the queue. One rare exception: if a start fails and puts an
  earlier job back in the queue, jobs behind it can move down and the counter of a queued job
  falls; the next change is still a difference, so compare for inequality, not order.
* **Poll.** `status(job_id)` is cheap (a few small file reads and one lock; see Scaling). Return
  `progress.fraction`, `progress.stage` and `log_tail`. For a model, poll no faster than about once
  per second and stop at `is_terminal`.
* **Wait.** Prefer `wait(job_id, timeout_s)` with a timeout of a few seconds (an MCP tool call or an
  HTTP request must not outlive its own timeout). `timed_out=true` is a normal answer: say "still
  running at 40 %" and let the caller call again. For server-sent events, loop on `wait(job_id, 1.0)`
  and emit an event whenever `status.change_counter` differs from the last one sent: it (almost) never
  decreases and moves with every state change, progress report and log line.
* **Finish.** When `state` is `succeeded`, `result(job_id)` returns the operation's result model as
  JSON. For `failed`, `status.error` (or `result(...).error`) says what happened; for `cancelled`,
  `outputs_partial` says whether files were left behind. `result` of a job that has not finished
  raises `JobNotFinishedError` (`code="job_not_finished"`).
* **Cancel.** `cancel(job_id)` is safe to repeat and returns the new status; a running job shows
  `cancel_requested=true` until it ends.
* **List.** `list_jobs(project=<slug>, states=, limit=50, cursor=None)` (keyword-only; `limit` 1
  to 1000) returns a page with `next_cursor` (an opaque string, `None` on the last page),
  `has_more` and, unfiltered, `total`; pass `next_cursor` as `cursor` for the next page.
  Unreadable jobs and index entries appear in `problems`, each `Problem(code, message, path)`.
* **Clean up.** `delete(job_id)` removes one final job, `prune(older_than_s, states)` the old ones.
* **Errors.** Every public call raises only `JobError`s (operating-system errors become
  `JobStorageError`, wrong argument types `InvalidJobRequestError`), each with a stable `code`; map
  them to HTTP statuses in the adapter (`unknown_job` 404, `invalid_parameters`/
  `unknown_operation`/`invalid_request` 422, `job_not_finished`, `idempotency_conflict` and `project_busy` 409,
  `unsafe_job_output` 422, `job_storage_error` 503), never in the service. Three errors carry
  structured `details` (returned by `orss.services.errors_info.error_info(exc)`):
  `idempotency_conflict` has `existing_job_id` and `idempotency_key` (so a client can fetch the
  job that holds the key), `job_storage_error` has `os_error` only (the path is not given to
  clients), `unsafe_job_output` has `path` when known (written `<output>` in client views). The full error-code table is in [projects.md](projects.md#error-codes).
  The `JobErrorInfo` stored in a failed job uses the same codes: a `JobError` raised inside an
  operation or by the worker (`unsafe_job_output` when the output directory is refused) is stored
  with its own `code` and `details`; any other exception, including a project error such as `unsafe_path`, is
  `operation_failed` and `exception_type` names the class. A test checks every job and project
  error class: `error_info(exc)` is strict JSON with the class's code and the runner's
  `JobErrorInfo` agrees.
  Only `OSError` and the runner's own argument checks are turned into client errors: a
  `TypeError`, `ValueError`, pydantic `ValidationError`, `OverflowError` or `RecursionError` raised
  by the runner's code or an operation's estimator is a bug and propagates. Hostile input (nesting
  deeper than 32, more than 100 000 values, integers over 256 bits, `wait` timeouts above 60 s,
  `poll_interval_s` below 0.05, `max_concurrent` outside 1 to 64, a flag that is not exactly a
  boolean) is refused where it is parsed.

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
