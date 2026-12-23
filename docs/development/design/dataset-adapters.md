# Datasets through the job system, MCP and HTTP (WP-2.7, proposal)

Behaviour stays in `orss.services.datasets`; the adapters pass names and return its models.

**The dataset document** becomes a project document kind, `dataset`, so reading, writing,
patching, history and schema tools work for it unchanged. A client names a project and a
dataset. It never gives a path: asset library, material pack and cache come from the server.
`link` stays a command-line option (a linked output can change the cache).

**Job operation `dataset.build`** `{dataset}`. Output: the job's `outputs/` directory. The chip
cache is per project, so a new job after a cancel, crash or restart renders only what is missing.
- Estimator: time = chips not cached × measured seconds per chip; disk = 2 × chips × chip bytes
  (scaled from the measured chip by pixels).
- Progress: fraction = chips done ÷ count; stage "chip 57 of 1000, about 6 h left", from this
  job's own rendered chips; one log line per chip. The job has no preview (decided: not needed;
  `view_dataset_chip` shows chips).
- Cancel: checked between chips and passed into the render, so it takes seconds, not a chip.
- One build per cache at a time; a second one fails at once and says which job holds it.
- Disk: refused before the first render if the estimate does not fit (with both numbers), and
  stopped cleanly if free space falls under two chips. The result gives the cache's size.
- A dying renderer fails the job with its signal; the message says a new job resumes.

**MCP tools:** `plan_dataset {project, dataset}` (draw counts per split, time, disk, problems),
`start_dataset` (job and estimate), the existing `watch_job`, `cancel_job`, `list_jobs`,
`get_dataset_report {project, job_id}` and `view_dataset_chip {project, job_id, chip}` (picture
with boxes).

**HTTP:** the existing `POST /jobs/estimate`, `POST /projects/{slug}/jobs`, cancel and status
routes; `GET /projects/{slug}/datasets/{name}/plan`; under `GET /jobs/{id}/dataset`: the report,
`/contact-sheet.png`, `/chips?cursor=` and `/chips/{chip}/overlay.png`.

**What a language model gets back about 1,000 chips** is a summary of bounded size (about 3 kB,
whatever the count): chips and vehicles per split; complete or not; failures grouped by cause
with at most 10 ids; the release verdict ("412 of 1000 chips over the noise rule, worst band
840 nm"); class shares; chips without vehicles; near-duplicate count; the output's relative
path; and the contact sheet (at most 40 chips) as one picture. Chip ids come 50 to a page; one
chip is opened by id. No arrays, per-chip tables or absolute paths.

**To decide:** (1) a new document kind (recommended), or the document inline in the job;
(2) a highest `count` a client may submit without the user's say (recommended: the estimate is
shown and jobs over 24 h need `confirm_long: true`).
