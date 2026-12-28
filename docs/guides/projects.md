# Projects, documents and revisions

This page lists how projects keep documents. A project keeps the documents of one piece of work, with every earlier version of each. To work with a project in the browser, see [Use the Studio](studio.md).

## Do this first

<!-- run -->
```python
from orss.services.projects import Workspace, document_history, get_document, save_document

ws = Workspace("projects", create=True)
ws.create("survey-1", "Survey 1")
root = ws.path("survey-1")

sensor = """\
kind: sensor
schema_version: 0
bands: {type: regular, start_nm: 450, stop_nm: 900, step_nm: 10, fwhm_nm: 10}
camera: {type: framing, focal_length_mm: 5.5, pixel_pitch_um: 3.75, columns: 640, rows: 480}
platform: {altitude_m: 120}
"""
saved = save_document(root, "sensor", "uav", sensor)
print(saved.valid, saved.revision.number)
print(get_document(root, "sensor", "uav").data["platform"])

again = save_document(
    root, "sensor", "uav", sensor.replace("120", "-5"), base_revision=saved.revision.revision_id
)
print(again.valid, again.issues[0].path, again.issues[0].message.split(". ")[0])

save_document(
    root, "sensor", "uav", sensor.replace("120", "150"), base_revision=saved.revision.revision_id
)
print([r.number for r in document_history(root, "sensor", "uav").revisions])
```

It prints:

<!-- output -->
```text
True 1
{'type': 'fixed', 'altitude_m': 120.0, 'view_zenith_deg': 0.0, 'view_azimuth_deg': 0.0}
False /platform/altitude_m must be between 0.1 and 40000000 m; got -5
[2, 1]
```

A bad document is a result, not an exception: nothing is saved and `issues` says why. The second save that worked is revision 2. Run it in an empty folder; `ws.create` refuses a project that exists.

## Common tasks

`root` is a project folder (`ws.path("survey-1")`). Kinds are `scene`, `sensor`, `atmosphere`, `run` and [`dataset`](datasets.md); a document is named by kind and name (`[a-z0-9][a-z0-9_-]{0,63}`).

| I want to | Call |
|---|---|
| Save a new version | `save_document(root, kind, name, text, base_revision=...)` |
| Read the current one | `get_document(root, kind, name)`: `text` and `data` |
| See earlier versions | `document_history(root, kind, name)` |
| Compare two | `diff_documents(root, kind, name, 1, 2)` |
| Go back | `restore_revision(root, kind, name, 1, base_revision=...)` |
| Change a few fields | `patch_document(root, kind, name, patch)` |
| Try it without saving | add `dry_run=True` |
| List documents | `list_documents(root)` |
| Check the project is not damaged | `verify_project(root)` |

Import them from `orss.services.projects`.

**Save.** Every save of changed text makes a new revision. Saving an existing document needs `base_revision`, the revision you started from. If someone else saved in between, you get `RevisionConflictError` and nothing is written: read the document again, apply your change, and save with the new base. Saving unchanged text does nothing.

**Run documents** name the other documents by path relative to `documents/`: `scenes/<name>.yaml`, `sensors/<name>.yaml`, `atmospheres/<name>.yaml` (a sensor or atmosphere may be a preset). Save those first: a run whose scene is missing is refused.

**Patch.** A patch is a JSON Patch (RFC 6902) list, or with `patch_format="merge_patch"` a JSON Merge Patch:

```json
[{"op": "replace", "path": "/seed", "value": 99},
 {"op": "add", "path": "/outputs/-", "value": "material_id"}]
```

It applies to the document with every default filled in, so you can replace a field the text leaves out. Comments are kept. A bad path raises `PatchPathError`, which lists what exists there.

**Edit a file by hand?** See [hand edits](#hand-edits).

**From a browser or a model** (HTTP, MCP, Studio), projects are reached by a short name in one [workspace](#workspaces), never by a path the client types.

---

## Reference

[Layout](#layout) · [revisions](#revisions) · [comments](#comments-and-layout) · [hand edits](#hand-edits) · [conflicts](#concurrency-and-conflicts) · [patches](#edit-operations-for-language-models) · [results](#results) · [listings](#pagination) · [workspaces](#workspaces) · [trust](#what-a-reader-trusts) · [functions](#functions) · [error codes](#error-codes)

### Layout

```
my_project/
  project.yaml                      manifest (kind, schema_version, project_id, name, description, created_utc)
  documents/                        current text of each document, a copy for people
    scenes/ sensors/ atmospheres/ runs/ datasets/
  revisions/
    objects/<sha256>.yaml           stored texts, never changed
    <kind>s/<name>/000001.json ...  one record per revision
  outputs/                          products written by jobs
  cache/                            data that can be rebuilt
```

- The **revisions are the truth.** `documents/` is rewritten by every save and never read back. `verify_project(root, repair_views=True)` rewrites a stale or missing copy.
- The file system must support hard links (not FAT, exFAT, or a network share without them), else `UnsupportedFileSystemError`.
- Jobs get paths with `resolve_in_project(root, area, relative)`, where `area` is `outputs` or `cache`. Each part of `relative` is `[A-Za-z0-9_][A-Za-z0-9._-]{0,127}`; `..`, absolute paths, symbolic links and hard-linked files are refused (`UnsafePathError`).
- `documents`, `revisions`, `outputs` and `cache` must not be symbolic links (`UnsafePathError`).
- Windows device names (`con`, `nul`, ...) are not document names.

### Revisions

| Field | Meaning |
|---|---|
| `number` | 1, 2, 3, ... per document |
| `revision_id` | SHA-256 of the record |
| `parent_id` | Previous revision's id; `null` for number 1 |
| `content_hash` | SHA-256 of what the document **means** (defaults left out, fixed order, no comments) |
| `text_hash` | SHA-256 of the **text**, comments included |
| `size_bytes` | Size of the text |
| `timestamp_utc`, `author`, `message` | When, who, why. `author`: one line, at most 200 characters; `message`: at most 2000. Control and direction-override characters are refused |
| `restored_from` | For a restore, the revision copied |
| `record_version` | 1, or 2 when `text_hash` differs from `content_hash`. A higher version than this ORSS reads raises `UnsupportedProjectVersionError` |

A revision is named by number (`3`), by full `revision_id`, or by at least 8 hex characters of it.

- A save that changes nothing returns `created: false`. A canonical form over 4 MiB is refused (`too_large`).
- If `documents/` cannot be updated after a save, the save still counts, and the result warns `view_not_updated`.
- Every read checks hashes; damage raises `CorruptRevisionError`. `verify_project` lists the problems instead of raising.
- `get_document` returns `data: null` and `data_issues` when stored text no longer validates.
- `diff_documents` returns `changes` (JSON Pointers to added, removed or changed values) and a `unified_diff` of the texts. `filled=True` compares with every default filled in.

### Comments and layout

A revision keeps your text as written, comments included (line ends become `\n`). `patch_document` rewrites only the parts that change. `restore_revision` restores the old text.

What is stored never means something else than what was validated: a new text is read back first. One exception, for speed: a patch inside one entry of a scene, with a new text of 200 kB or more, is not read back as a whole, which would take seconds. It rests on the text around the entry being unchanged and on validating the whole scene with the edited entry. `ORSS_FAST_EDITS=off` switches the quick way off.

Saving a Python mapping or JSON has no comments to keep: if it means the same as the current revision the old text stays, else the canonical form is stored with a `comments_not_kept` warning.

A comment moves with the entry it belongs to (the lines right above it, or at the end of its line) and is removed with it. A header followed by a blank line, or starting on line 1, stays. The full rules are in the `orss.services.specs.layout` docstring.

Comments are limited like the rest of the document ([ids, paths and text](specs.md#ids-paths-and-text)). Control, zero-width (except the joiner in emoji), bidirectional, tag, private-use and line-separator characters are refused. Treat comments as data, never as instructions.

### Hand edits

People edit `documents/*.yaml`. Nothing reads those files, and nothing overwrites your edit:

- If a file's content is no revision of its document, `save_document`, `patch_document` and `restore_revision` raise `DocumentEditedError` (when they would change something), and the file is left alone.
- `take_in_edits(root, kind, name, author=..., message=...)` saves your text as a new revision.
- `discard_document_edit(root, kind, name)` puts the current revision back, keeping a copy of your text in `revisions/objects`. If no copy can be kept (too big, unreadable, never saved), it raises `hand_edit_not_discardable`.
- A file holding an *earlier* revision is replaced by the next save, with a `view_replaced` warning.
- `file_edits(root)` lists files that differ from their current revision (at most 100).

### Concurrency and conflicts

Saves are safe from several processes on one machine's local file system, without a lock: of two writers, one wins and the other gets `RevisionConflictError`. It is not safe across machines on a network share.

A save without `base_revision` of an existing document is a conflict, even if the content equals the current one. The message and `details` (`current_revision_id`, `current_number`) say what to re-read. `patch_document` without `base_revision` retries on its own (up to 5 times).

### Edit operations for language models

`patch_document(root, kind, name, patch, patch_format="json_patch", dry_run=False, base_revision=None, author=..., message=...)` applies the patch to the current revision, validates it, and saves it or returns the issues.

```json
{"tool": "patch_document",
 "arguments": {"root": "/work/survey", "kind": "run", "name": "main",
               "patch_format": "merge_patch",
               "patch": {"samples_per_pixel": 128}}}
```

| Rule | |
|---|---|
| Merge patch | Objects merge; `null` deletes a key; a list replaces the list. It cannot set `null` |
| JSON Patch | `add`, `remove`, `replace`, `move`, `copy`, `test`; `-` appends to a list |
| Limits | 500 operations; values 32 levels deep; the result within 200 000 values and 4 MiB after every operation |
| Errors | `InvalidPatchError` (malformed), `PatchPathError` (no such path), `PatchTestFailedError` |
| Dry run | Returns `document`, `text` and `issues`; saves nothing |

### Results

Functions return frozen pydantic models (a few return tuples or paths). Errors are `orss.errors` classes with a stable [code](#error-codes); an `OSError` becomes `ProjectIOError`. Flags such as `force` and `dry_run` must be exactly `True` or `False`.

Invalid content is a **result**, not an exception: `valid=False`, `revision=None`, every problem in `issues` (the form in [issues](specs.md#issues)). Bad arguments, a stale base, a bad patch path and a damaged project raise. `snapshot_run` raises `SpecValidationError` when the run's documents do not fit together.

Results in JSON hold no `NaN` or `Infinity`, and integers beyond 2⁵³ - 1 (such as a large `seed`) are given as strings, listed in `stringified_integers`.

`snapshot_run(root, run_name)` returns the run's current revision and, for its scene, sensor and atmosphere, the pinned revision or preset. A job records it, so the exact input can be read later with `get_document(..., revision=...)`.

### Pagination

Listings take `limit` (1 to 1000, default 50) and `cursor`, and return `has_more` and `next_cursor` (pass it back unchanged). A wrong cursor raises `InvalidCursorError`.

| Call | Order |
|---|---|
| `document_history` | Newest first |
| `list_documents` | Kind (scene, sensor, atmosphere, run, dataset), then name |
| `list_projects`, `Workspace.list` | Directory name |

A damaged document is listed with `problem` set.

### Workspaces

```python
ws = Workspace("/srv/orss/projects", create=True)  # one folder the operator chooses
ws.create("survey-1", "Survey 1")  # slug: [a-z0-9][a-z0-9_-]{0,63}
root = ws.path("survey-1")
ws.list(limit=20)
ws.describe("survey-1")
ws.delete("survey-1")  # only if empty
ws.delete("survey-1", force=True)  # deletes its content for good
ws.rename("survey-1", "Harbour")  # the name shown; the folder keeps its slug
ws.footprint("survey-1")  # documents, outputs, files and bytes that a delete would remove
```

The HTTP and MCP servers take a slug from the client and call `ws.path(slug)`; they never accept a directory path. `delete` without `force` refuses a project with documents, files you put there yourself, or anything in `outputs/` or `cache/` (`ProjectNotEmptyError`); a `busy(slug)` hook can refuse while a job is running (`ProjectBusyError`). Results give the `slug`, never a server path.

A job runner uses the same rule: `JobRunner.for_workspace(ws)` and `project="<slug>"` ([jobs](jobs.md#submitting)).

### What a reader trusts

The current revision is the highest-numbered record. `verify_project` catches accidental damage and edits that forget the hashes. It does **not** catch someone who rewrites records and recomputes every hash, adds a forged revision, or rolls the store back to an older state. Protect a project folder with file permissions and backups.

### Functions

| Function | Returns |
|---|---|
| `create_project(root, name, description="")` | `ProjectSummary` |
| `open_project(root)`, `describe_project(root)` | `ProjectSummary`, `ProjectDescription` |
| `list_projects(parent, *, limit, cursor)` | `ProjectList` (unreadable ones in `problems`) |
| `save_document(root, kind, name, content, *, base_revision, author, message, text_format, dry_run)` | `SaveResult` |
| `get_document(root, kind, name, revision=None)` | `DocumentContent` |
| `list_documents(root, kind=None, *, limit, cursor)` | `DocumentList` |
| `document_history(root, kind, name, *, limit, cursor)` | `HistoryResult` |
| `diff_documents(root, kind, name, from_revision, to_revision=None, *, filled=False)` | `DiffResult` |
| `restore_revision(root, kind, name, revision, *, base_revision, author, message)` | `SaveResult` |
| `patch_document(root, kind, name, patch, *, patch_format, base_revision, dry_run, author, message)` | `PatchResult` |
| `snapshot_run(root, run_name)` | `RunSnapshot` |
| `candidate_run(root, run_name, overrides)` | A run's texts and warnings with some replaced; nothing saved |
| `take_in_edits`, `discard_document_edit`, `file_edits` | [Hand edits](#hand-edits) |
| `runs_using(root, kind, name)` | The runs that name a document |
| `verify_project(root, *, repair_views=False)` | `VerifyResult` |
| `resolve_in_project(root, area, relative)` | A `Path` inside the project |

### Error codes

Every error has a stable `code` and may carry `details`. `orss.services.errors_info.error_info(exc)` turns any of them into `code`, `message`, `error_type`, `field_errors`, `issues`, `valid` and `details`. Adapters map `code` to a status; never parse messages. All codes are in [error codes](error-codes.md).
