# Projects, documents and revisions

A project keeps the documents of one piece of work, with every earlier version of each.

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

Every error has a stable `code` and may carry `details`. `orss.services.errors_info.error_info(exc)` turns any of them into `code`, `message`, `error_type`, `field_errors`, `issues`, `valid` and `details`. Adapters map `code` to a status; never parse messages.

**Base and cross-cutting**

| code | class | when |
|---|---|---|
| `orss_error` | `OrssError` | Base class for all errors raised by ORSS. |
| `unsupported_file_system` | `UnsupportedFileSystemError` | A directory is on a file system that lacks a feature ORSS needs (hard links, which give race-free exclusive creation of revision records). |

**Projects**

| code | class | when |
|---|---|---|
| `corrupt_revision` | `CorruptRevisionError` | A revision record or content file does not match its hash, or a revision is missing from the sequence. |
| `document_edited` | `DocumentEditedError` | A file under `documents/` was edited by hand, so a save would overwrite it, or the file cannot be read; see [Hand edits](#hand-edits). `details`: `kind`, `name`. |
| `hand_edit_not_discardable` | `HandEditNotDiscardableError` | Discarding a hand edit (MCP, HTTP, Studio or `discard_document_edit`) would destroy work no copy can be kept of (too large, unreadable), or there is no saved revision to put back. Move the file away yourself. |
| `draft_not_found` | `DraftNotFoundError` | A `draft_id` is unknown, expired or of another document. |
| `document_not_found` | `DocumentNotFoundError` | The project has no document of that kind and name; the message lists the ones it has. |
| `invalid_argument` | `InvalidArgumentError` | An argument is unusable (a flag, a page size, a message or name that is too long). |
| `invalid_cursor` | `InvalidCursorError` | A `cursor` is not the `next_cursor` of a previous page of the same listing. |
| `invalid_document_name` | `InvalidDocumentNameError` | A document name is not a safe, portable name (lowercase ASCII letters, digits, `_` and `-`; see `check_document_name`). |
| `invalid_patch` | `InvalidPatchError` | The patch itself is malformed (not a list of operations, an unknown `op`, a missing `path` or `value`). |
| `invalid_project` | `InvalidProjectError` | A project argument or a project's manifest or layout is invalid (the message names the field or path and what would be valid). |
| `patch` | `PatchError` | A JSON Patch or merge patch could not be applied to the document. |
| `patch_path` | `PatchPathError` | A patch operation addresses a path that does not exist; the message lists what exists at the path's parent. |
| `patch_test_failed` | `PatchTestFailedError` | A JSON Patch `test` operation found a different value than expected. |
| `project_busy` | `ProjectBusyError` | A project was not deleted because work is running in it (a job that reads or writes its documents or products). Nothing was removed. |
| `project_error` | `ProjectError` | Base class for errors raised by the project store (`orss.services.projects`). |
| `project_exists` | `ProjectExistsError` | A project cannot be created because the directory is already a project or is not empty. |
| `project_io` | `ProjectIOError` | The operating system refused or failed a file operation inside a project (permission denied, disk full, read-only file system, a directory where a file should be). |
| `project_not_empty` | `ProjectNotEmptyError` | A project was not deleted because it holds documents, products or files made by hand, and the caller did not ask for a forced delete. |
| `project_not_found` | `ProjectNotFoundError` | There is no project at the given directory (no `project.yaml`). |
| `revision_conflict` | `RevisionConflictError` | A save was based on a revision that is no longer the document's current one (or named no base for an existing document). |
| `revision_not_found` | `RevisionNotFoundError` | The document has no revision matching the given number, id or id prefix. |
| `unsupported_project_version` | `UnsupportedProjectVersionError` | A project manifest or revision record was written by a newer ORSS than this one reads. |

**Specs**

| code | class | when |
|---|---|---|
| `unknown_example` | `UnknownExampleError` | There is no example document of that kind and name; the message lists the ones there are. |
| `unknown_preset` | `UnknownPresetError` | There is no preset of that kind and id; the message lists the ones there are. |
| `unknown_schema` | `UnknownSchemaError` | There is no JSON Schema of that name; the message lists the ones there are. |
| `mesh_format` | `MeshFormatError` | A mesh file could not be read for its material names or its extent. |
| `run_output` | `RunOutputError` | A run's output directory is in use or cannot be written. |
| `run_resources` | `RunResourceError` | This machine has too little memory or free disk space for the run. |
| `run_request` | `RunRequestError` | A simulation was asked for in a way that cannot work. |
| `view_too_large` | `ViewTooLargeError` | A scene is too large for the 3D view (triangles, textures or bytes); the message says what to change. The simulation is not affected. |
| `osm_scene_too_large` | `SceneTooLargeError` | The scene built from a map is beyond the limits of a scene even without detail; use a smaller bbox. |
| `osm_scene_empty` | `SceneEmptyError` | Nothing is mapped in the bbox; check it, or allow an empty scene. |
| `osm_scene_invalid` | `SceneBuildError` | The scene built from a map fails a check that is not about its size; the message names the element. |
| `schema_export_error` | `SchemaExportError` | JSON Schema files could not be written or checked (for example an unusable directory). |
| `spec_error` | `SpecError` | A spec document is invalid. |
| `spec_load` | `SpecLoadError` | The text of a spec document could not be read (syntax, size, depth, duplicate keys). |
| `spec_validation` | `SpecValidationError` | A spec document was read but does not satisfy its schema or its cross-document rules. |

**Job runner**

| code | class | when |
|---|---|---|
| `cancelled` | `JobCancelledError` | Raised by `CancellationToken.raise_if_cancelled` inside an operation once cancellation was requested. |
| `corrupt_job_state` | `CorruptJobStateError` | A job's state file is missing, truncated or does not match its schema. |
| `invalid_operation_registration` | `OperationRegistrationError` | An operation cannot be registered: an import path does not resolve, a model is not a pydantic model with `extra="forbid"` (parameters) or `frozen=True` (result), or the function has the wrong shape. |
| `invalid_parameters` | `InvalidJobParametersError` | The parameters do not satisfy the operation's parameter model; `field_errors` names each offending field path. |
| `invalid_progress` | `InvalidProgressError` | An operation reported a progress fraction outside 0 to 1 (or not a number). |
| `invalid_request` | `InvalidJobRequestError` | A submit, list or wait argument other than the parameters is invalid (an output directory, a label, a timeout, a job-state name, a job id that already exists). |
| `idempotency_conflict` | `IdempotencyConflictError` | An idempotency key was already used for a job with a different operation, parameters, inputs or output location. `details`: `existing_job_id`, `idempotency_key`. |
| `studio_unavailable` | `StudioError` | `orss studio` could neither open a running ORSS nor start one. |
| `job_error` | `JobError` | Base class for errors raised by the job runner. |
| `job_storage_error` | `JobStorageError` | The jobs directory cannot be read or written (deleted, read-only, disk full, no permission). `details`: `path`, `os_error`. |
| `preview_not_available` | `PreviewNotAvailableError` | The job has no picture to show: none published yet, it ended without succeeding, or it makes none. |
| `job_not_finished` | `JobNotFinishedError` | A result was asked for a job that has not reached a final state; poll its status or wait for it first. |
| `unknown_job` | `UnknownJobError` | No job with this id exists in the jobs directory. |
| `unknown_operation` | `UnknownOperationError` | No operation is registered under the given name; `valid` lists the registered names. |
| `unsafe_job_output` | `UnsafeJobOutputError` | A job's output location is not safe to write: it left its project, passes through a symbolic link, or (without a project) is a protected or non-empty directory. `details`: `path` when known. |

**Product I/O**

| code | class | when |
|---|---|---|
| `compressed_chunk` | `CompressedChunkError` | A Zarr chunk's compressed frame is not exactly one zstd frame that declares the chunk's decoded size (a decompression bomb, an unsized or concatenated frame, a skippable frame). |
| `corrupt_product` | `CorruptProductError` | A file or store is malformed or inconsistent: a header that does not parse, a size that does not match the header, missing or damaged chunks, invalid metadata. |
| `invalid_product` | `InvalidProductError` | A product, layer, band table, provenance block or writer/quick-look option has an invalid value (the message names the field and what would be valid). |
| `limit_exceeded` | `LimitExceededError` | A file declares dimensions or sizes beyond the reader's limits (`orss.io.ReadLimits`); nothing was allocated. |
| `missing_chunk` | `MissingChunkError` | A chunk file of a Zarr layer is absent. |
| `missing_data` | `MissingDataError` | A product's metadata is there but the data it describes is not: an ENVI bundle or header whose data file is absent, or (as `MissingChunkError`) a Zarr chunk. |
| `missing_provenance` | `MissingProvenanceError` | A writer was given a product without provenance; every written product needs one. |
| `product_access` | `ProductAccessError` | The operating system refused or failed a read (no permission to search a directory, an I/O error); the original `OSError` is the `__cause__`. |
| `product_closed` | `ProductClosedError` | A layer of a lazy product was read after the product was closed (`close()` or leaving its `with` block). |
| `product_error` | `ProductError` | Base class for errors raised by product I/O (`orss.io`). |
| `product_not_found` | `ProductNotFoundError` | The file or store to read does not exist. |
| `product_read` | `ProductReadError` | Base class for files and stores that a reader refuses. |
| `product_write` | `ProductWriteError` | Writing failed for an operating-system reason (permissions, disk full, ...). |
| `source_overwrite` | `SourceOverwriteError` | A writer was asked to write a lazy product over the very store it reads from. |
| `store_changed` | `StoreChangedError` | The Zarr store that a lazy layer was opened from has been replaced, deleted or edited since it was opened, so reading would return data that does not belong to the opened product. |
| `target_exists` | `TargetExistsError` | The write target already exists and `overwrite` was not requested, or it exists as a different kind of object (a file where a directory is needed, or the reverse). |
| `truncated_data` | `TruncatedDataError` | Data ends before the metadata says it should: an ENVI data file shorter than its header declares, or a Zarr chunk cut short. |
| `unknown_metadata_key` | `UnknownMetadataKeyError` | A Zarr metadata document has a key outside the allow-list (for example `consolidated_metadata`, which would replace the documents the reader validated). |
| `unreplaceable_target` | `UnreplaceableTargetError` | `overwrite=True` was given but the existing target is not recognisably an ORSS product of the format being written (another kind of directory, a product of the other format, a directory with extra entries). |
| `unsafe_path` | `UnsafePathError` | A path is refused for safety: a symlink, a name that is not a single plain file name, a location outside the given directory, or a non-regular file where a file is needed. |
| `unsupported_codec` | `UnsupportedCodecError` | A Zarr array declares a codec chain other than the one ORSS writes (`bytes`, `zstd`, `crc32c`), for example `sharding_indexed`. |
| `unsupported_product` | `UnsupportedProductError` | A well-formed file uses a feature this reader does not support (a data type, a wavelength unit, a newer format version). |
| `working_directory_target` | `WorkingDirectoryTargetError` | The write target is, or contains, the current working directory; replacing it would pull the directory out from under the process. |

**Atmosphere**

| code | class | when |
|---|---|---|
| `atmosphere_error` | `AtmosphereError` | Base class for invalid values given to the atmosphere data model (`orss.atmosphere`). |
| `elevation_file` | `ElevationFileError` | An elevation file is broken, or holds something the reader does not take. |
| `elevation_hash` | `ElevationHashError` | An elevation file is not the one whose SHA-256 was given. |
| `elevation_limit` | `ElevationLimitError` | Reading an elevation file, or the part asked for, would exceed a size limit. |
| `gas_error` | `GasError` | Base class for errors of the gas-absorption modules (`orss.atmosphere.gas`). |
| `frame_past_terrain` | `FrameOutsideTerrainError` | The camera sees past the ground the elevation file holds. |
| `terrain_unsupported` | `TerrainUnsupportedError` | A terrain scene was given to something that handles flat ground only. |
| `geo_error` | `GeoError` | A georeferencing request cannot be carried out. |
| `invalid_gas_argument` | `InvalidGasArgumentError` | An argument of a gas-absorption function has the wrong type, shape or value. |
| `invalid_gas_profile` | `InvalidGasProfileError` | An atmospheric profile is inconsistent or cannot be scaled as requested. |
| `invalid_gas_table` | `InvalidGasTableError` | A gas absorption table or its file is malformed, of an unsupported version, or fails its checksum. |
| `invalid_geo_value` | `InvalidGeoValueError` | A coordinate, zone or projection parameter is not a finite number in its valid range. |
| `outside_gas_table` | `OutsideGasTableError` | A layer's pressure, temperature or water fraction lies outside the grid of the absorption table. |
| `gas_fit_failed` | `GasFitError` | No set of representative points meets the requested accuracy for a spectral cell. |
| `backend_result_mismatch` | `BackendResultMismatchError` | A backend returned tables whose backend name, version, state, geometry or grid differ from the request; nothing is cached. |
| `cache_directory` | `CacheDirectoryError` | The cache directory path exists and is not a directory, or cannot be created. |
| `cache_entry_path` | `CacheEntryPathError` | A cache entry path is a symbolic link; the cache never follows or replaces one. |
| `cache_error` | `CacheError` | Base class for errors of the atmosphere table cache (`orss.atmosphere.cache`). |
| `cache_key` | `CacheKeyError` | A cache key input (backend name, version or class) is text that cannot be encoded as UTF-8, such as a lone surrogate. |
| `cache_reentry` | `CacheReentryError` | `TableCache.get_or_compute` was called for a key whose computation is already running in the same thread (a backend that asks the cache for its own entry): waiting would never end. |
| `cache_store` | `CacheStoreError` | The cache could not write an entry (disk full, permission denied, ...). The original `OSError` is `__cause__`; no temporary file is left behind. |
| `input_shape` | `InputShapeError` | Array arguments of a solar position function cannot be broadcast together. |
| `invalid_analytic_argument` | `InvalidAnalyticArgumentError` | An argument of a public function of the analytic backend (`orss.atmosphere.analytic`) is outside the range documented for it. The message names the argument and the valid range. |
| `invalid_atmosphere_state` | `InvalidAtmosphereStateError` | An `AtmosphereState` field is non-finite, not a real number, or outside its range. |
| `invalid_delta_t` | `InvalidDeltaTError` | A delta T (TT - UT1) is outside the range the solar position algorithm accepts. |
| `invalid_geometry` | `InvalidGeometryError` | A `SunViewGeometry` field is non-finite, not a real number, or outside its range. |
| `invalid_height` | `InvalidHeightError` | An observer height is outside the range the solar position algorithm accepts. |
| `invalid_latitude` | `InvalidLatitudeError` | A latitude is outside [-90, 90] degrees. |
| `invalid_longitude` | `InvalidLongitudeError` | A longitude is outside [-180, 360] degrees. |
| `invalid_sky_basis_spec` | `InvalidSkyBasisSpecError` | A sky basis spec is not a JSON-serialisable dict, or its factory rejected it. |
| `invalid_solar_spectrum` | `InvalidSolarSpectrumError` | A solar irradiance spectrum, or the arguments that build one, is invalid. |
| `invalid_time` | `InvalidTimeError` | A time argument is not a `datetime` (or a sequence or array of them). |
| `invalid_vector` | `InvalidVectorError` | A direction vector does not have shape (..., 3) or has zero length. |
| `naive_datetime` | `NaiveDatetimeError` | A datetime has no timezone; attach UTC explicitly. |
| `non_finite_input` | `NonFiniteInputError` | A numeric input is NaN, infinite or not a real number. |
| `non_utc_timezone` | `NonUtcTimezoneError` | A datetime has a UTC offset other than zero; ORSS rejects it rather than converting. |
| `outside_analytic_validity` | `OutsideAnalyticValidityError` | The analytic single-scattering backend was asked for a case outside its stated validity: a zenith angle, slant optical depth or wavelength beyond the documented limits. |
| `outside_projection` | `OutsideProjectionError` | A point is too far from a projection's central meridian for its series to hold. |
| `outside_terrain` | `OutsideTerrainError` | A point is not on the terrain mesh; heights are never extrapolated. |
| `pickle_refused` | `PickleRefusedError` | Pickling or unpickling an atmosphere object was refused: a pickle that restores state directly (instead of going through the constructor, which validates), or an instance of a subclass (which the constructor-based reduction would silently turn into the base class). |
| `sky_basis_registry` | `SkyBasisRegistryError` | A sky basis registration is invalid: an empty name, a factory that is not callable, or a name that is already registered with a different factory. |
| `gas_build_failed` | `GasBuildError` | The gas absorption table could not be built: missing key, failed or unusable download, missing build dependency, or damaged build files. |
| `solar_position_error` | `SolarPositionError` | Base class for invalid values given to the solar position functions (`orss.atmosphere.sun`); part of the atmosphere family. |
| `solar_spectrum_file_not_found` | `SolarSpectrumFileNotFoundError` | A solar irradiance text file does not exist or is not a regular file. |
| `solar_spectrum_file` | `SolarSpectrumFileError` | A solar irradiance text file is too large, has a malformed line, or has too few rows. |
| `table_consistency` | `TableConsistencyError` | Two `AtmosphereTables` fields contradict each other: direct irradiance above the top-of-atmosphere value, or a two-way product above its un-attenuated counterpart. |
| `table_shape` | `TableShapeError` | An `AtmosphereTables` array does not have the required shape, or the number of coefficient rows differs from the number of sky bases. |
| `table_value` | `TableValueError` | An `AtmosphereTables` array holds non-finite, negative or out-of-range values. |
| `terrain` | `TerrainError` | A terrain surface cannot be built from an elevation grid as asked. |
| `unsupported_array_type` | `UnsupportedArrayTypeError` | A table array is a masked array (its hidden values would be used silently) or a complex array (its imaginary part would be dropped); only plain real arrays are accepted. |
| `unsupported_sky_basis` | `UnsupportedSkyBasisError` | A sky basis cannot be rebuilt exactly from its name and spec through the registry of `orss.atmosphere.register_sky_basis`: its name is not registered, or the registered factory returns something different. Register the basis before building tables with it. |
| `year_out_of_range` | `YearOutOfRangeError` | A year lies outside the validity of the solar position algorithm. |

**Rendering**

| Code | Error | Meaning |
|---|---|---|
| `polygon_invalid` | `PolygonError` | An outline or hole that does not make a solid (crossing or touching edges, too many points, a hole outside); `ring` and `point` say where. |
| `render_error` | `RenderError` | The renderer does not do what was asked (material, camera, geometry, backend); the message names what would be valid. |

**OpenStreetMap extracts**

| Code | Error | Meaning |
|---|---|---|
| `osm_error` | `OsmError` | Base class for errors of the OpenStreetMap readers (`orss.osm`). |
| `osm_file` | `OsmFileError` | An extract cannot be opened or read, or is not a regular file. |
| `osm_format` | `OsmFormatError` | Not a well-formed OSM XML or Overpass JSON extract (broken, truncated, not UTF-8, a DTD, duplicate ids, coordinates out of range); the message gives the place. |
| `osm_incomplete` | `OsmIncompleteError` | An Overpass reply reports a runtime error or remark, so data may be missing; run the query again. |
| `osm_limit` | `OsmLimitError` | The extract is beyond a limit of `orss.osm.limits`, which the message names; cut the area into smaller files. |

**Radiance assembly**

| code | class | when |
|---|---|---|
| `assembly_mismatch` | `AssemblyMismatchError` | Blocks, tables or environment do not belong together (sky bases, wavelength grids, image coverage, tables hash), or the tables' grid lies outside the transfer grid. |
| `assembly` | `AssemblyError` | Base class for errors of radiance assembly (`orss.render`). |
| `invalid_transfer` | `InvalidTransferError` | A `orss.render.transfer.TransferBlock` has a wrong shape, offset, wavelength grid or value (infinite or negative; NaN is allowed and means missing). |
| `unphysical_environment` | `UnphysicalEnvironmentError` | The product of spherical albedo and environment reflectance is 1 or more, so the surface-atmosphere coupling series does not converge. |

**Surface fields**

| Code | Class | Meaning |
|---|---|---|
| `surface` | `SurfaceError` | Base class for errors of the surface fields (`orss.scene.surface`). |
| `asset_library_error` | `AssetLibraryError` | The asset library of a scene recipe cannot be used, or copying its files beside the document would overwrite a different file or follow a link; the message names the file. |
| `invalid_recipe_parameter` | `InvalidRecipeParameterError` | A parameter of a scene recipe (`car_park`, `lawn`) is unknown or out of range; the message names it and says what is valid. |
| `invalid_surface_parameter` | `InvalidSurfaceParameterError` | A parameter of a surface field, mask or weighting function is invalid; the message names it and says what is valid. |

**Spectral core**

| code | class | when |
|---|---|---|
| `grid_mismatch` | `GridMismatchError` | Two spectral objects that must share a wavelength grid do not. |
| `instrument_output_too_large` | `InstrumentOutputTooLargeError` | An instrument-model call would allocate more output than its `max_output_bytes` limit (a digital-number cube, its validity mask or a fixed-pattern map). |
| `invalid_grid` | `InvalidGridError` | A wavelength grid is empty, has one point, is not 1-D, or is not finite, positive and strictly increasing; or `SpectralGrid.regular` got an inconsistent start, stop and step. |
| `invalid_physical_input` | `InvalidPhysicalInputError` | A wavelength, wavenumber or temperature is non-finite or not strictly positive. |
| `invalid_response` | `InvalidResponseError` | A spectral response function is ill-defined: non-positive or non-finite FWHM or truncation, non-finite centre, or a tabulated response that is negative, non-finite or zero everywhere. |
| `invalid_spectrum` | `InvalidSpectrumError` | Spectral values are not real numbers or contain infinities (NaN is allowed: it marks a missing value). |
| `output_too_large` | `OutputTooLargeError` | An array operation would allocate more output than its `max_output_bytes` limit; process the input in tiles (for example by rows) and call the function once per tile. |
| `quantity_mismatch` | `QuantityMismatchError` | Arithmetic between two spectra whose quantities cannot be combined that way. |
| `response_outside_grid` | `ResponseOutsideGridError` | A spectral response function has no part inside the wavelength grid's span. |
| `response_truncated` | `ResponseTruncatedError` | A spectral response is cut by an end of the grid so that less than the required fraction (`min_coverage`) of its integral lies on the grid. |
| `response_undersampled` | `ResponseUndersampledError` | The grid does not resolve a spectral response: no grid wavelength falls where it is positive, or the band's realised centre or width on the grid differs from the response's by more than the guard tolerances. |
| `spectral_error` | `SpectralError` | Base class for invalid values given to the spectral core (`orss.core`). |
| `spectrum_shape` | `SpectrumShapeError` | An array's trailing dimension does not equal the number of grid wavelengths. |

**Instrument model**

| code | class | when |
|---|---|---|
| `band_coverage` | `BandCoverageError` | A band is cut by the edge of the wavelength grid, so the radiance beyond the grid, which the band integral needs, is unknown. |
| `instrument_error` | `InstrumentError` | Base class for errors raised by the instrument model (`orss.instrument`). |
| `instrument_shape` | `InstrumentShapeError` | An array given to the instrument model has the wrong shape: a radiance cube whose last axis is not the grid's, or a fixed-pattern map that does not broadcast to the signal. |
| `invalid_instrument_parameter` | `InvalidInstrumentParameterError` | A detector, optics or noise parameter given to the instrument model has an invalid value (non-finite, out of its physical range, or of the wrong type). |
| `invalid_signal` | `InvalidSignalError` | A signal given to the noise stage is not finite and non-negative (NaN marks a missing value and cannot be given a Poisson distribution), or is too large to sample. |
| `missing_aperture` | `MissingApertureError` | Radiance cannot be converted to electrons because `optics.aperture_diameter_mm` is not set in the sensor document; the entrance-pupil area is part of the radiometric equation. |

**Material packs**

| code | class | when |
|---|---|---|
| `collection_format` | `CollectionFormatError` | An OpenSpecLib collection file does not conform to OpenSpecLib Format v1. |
| `duplicate_collection` | `DuplicateCollectionError` | Two input files hold the same OpenSpecLib collection id (one collection is one file). |
| `invalid_build_request` | `InvalidBuildRequestError` | A material-pack build request (selection, processing options, class rules, licence policy) is invalid or does not parse. |
| `invalid_run_request` | `InvalidRunRequestError` | The arguments of `MaterialPack.for_run` (the run grid, the needed wavelengths, the ranges to leave out or the fill option) are invalid or cannot be met: for example a needed range outside the pack's grid or the run grid, or nothing left to need. |
| `invalid_selection` | `InvalidSelectionError` | A selection, licence policy, class rule or processing option is invalid. |
| `material_error` | `MaterialError` | Base class for errors raised by the material-pack builder (`orss.materials`). |
| `material_pack_format` | `MaterialPackFormatError` | A material pack file is malformed, inconsistent or fails its content checksum. |
| `mixed_scale` | `MixedScaleError` | A class holds spectra of more than one measurement scale (`sample` and `canopy`) and the caller chose neither a scale nor mixing. |
| `pack_exists` | `PackExistsError` | Saving a material pack would overwrite an existing file and `overwrite` is False. |
| `pack_integrity` | `PackIntegrityError` | A pack file's content hash is not the `expected_sha256` the caller passed to `MaterialPack.load`: it is not the pack the caller meant to read. |
| `pack_licence` | `PackLicenceError` | A spectrum in a pack file is not admitted by the pack's recorded licence policy, its recorded licence basis is not what that policy returns, or the caller's policy refuses it. |
| `pack_limit` | `PackLimitError` | A pack file is larger than a `PackLimits` bound; it was refused before its data was decoded. |
| `pack_not_found` | `PackNotFoundError` | There is no pack file at the path given to `MaterialPack.load`. |
| `pack_version` | `PackVersionError` | A pack file declares a format version this reader does not read. |
| `pack_write` | `PackWriteError` | Saving a material pack failed in the file system (missing directory, a directory where the file should go, permissions, a full disk). |
| `sampling` | `SamplingError` | Class sampling cannot be done as asked: invalid options or weights, or a class with no usable spectrum. |
| `unknown_material_class` | `UnknownMaterialClassError` | A material pack has no class of the requested name. |
| `unknown_spectrum` | `UnknownSpectrumError` | A material pack holds no spectrum with the requested id. |
| `unsupported_format_version` | `UnsupportedFormatVersionError` | A collection file declares a `format_version` whose major version is not 1. |
| `unusable_axis` | `UnusableAxisError` | A spectrum's wavelength axis is not strictly monotonic, is too short, or does not match its values (`orss.materials.processing.axis_to_nm`). |
