# Job runner internals

How `orss.services.jobs` keeps its state and survives crashes. Using jobs is described in
[the jobs guide](../guides/jobs.md). The module docstrings of `runner`, `_store` and `_layout`
hold the same design next to the code.

## Starting and finishing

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
An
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
8 MiB (read); `log.txt` 1 MiB per job; error messages 2000 characters, traceback text 4000; the
supervisor clears `worker.log` when it passes 8 MiB (the check runs every 50 ms, so the file can
exceed the limit by what is written in that time). The log tail returned by `status` contains
only whole lines: a window that starts inside a line drops that line, one that starts at a line
start keeps it, and a last line without a line feed is kept.

## Scaling

`submit`, `status`, `cancel` and `delete` read a number of job files that depends on the running jobs, not on the length of the queue; `list_jobs` reads one page. `read_log(job_id, offset)` returns the whole log in pieces (whole lines, at most 64 KiB, with `next_offset` and `complete`); `status` has only the tail.

