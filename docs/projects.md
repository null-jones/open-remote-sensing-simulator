# Projects, documents and revisions

A **project** is a directory that holds the scene, sensor, atmosphere and run documents of one piece
of work, every version of each, and the products that jobs write. It is managed by
`orss.services.projects`; the CLI, HTTP API, MCP server and Studio are adapters over the same
functions. Every function returns a frozen pydantic model that serialises to JSON, and every error
is a specific `orss.errors` class whose message names the field or path and says what would be
valid or what to do next.

## Layout

```
my_project/
  project.yaml                           manifest (kind, schema_version, project_id, name, ...)
  documents/
    scenes/flat_site.yaml                current text of each document (a view, see below)
    sensors/  atmospheres/  runs/
  revisions/
    objects/<sha256>.yaml                immutable content, named by the SHA-256 of its bytes
    scenes/flat_site/000001.json         one append-only record per revision
                     000002.json  ...
    sensors/  atmospheres/  runs/
  outputs/                               products written by jobs
  cache/                                 regenerable data (atmosphere tables, ...)
```

`project.yaml` is written last, so a directory that has one is a complete project. Its fields:
`kind: project`, `schema_version: 0`, `project_id` (32 hex characters), `name`, `description`,
`created_utc`. Unknown fields are refused.

* The **revisions are the source of truth.** `documents/` holds the current text for people and
  tools that want a plain file; it is derived from the newest revision and is rewritten by every
  save. `get_document` never reads it. `verify_project(root, repair_views=True)` rewrites a missing
  or stale one.
* Nothing under `revisions/` is ever modified or deleted by the store.
* Jobs write under `outputs/` and `cache/` and must obtain paths from
  `resolve_in_project(root, "outputs", "run_1/radiance.zarr")`.

### Names and paths

Every path is resolved inside the project root; nothing is created by resolving.

* **Document names**: `[a-z0-9][a-z0-9_-]{0,63}`. Lowercase ASCII only, so names cannot collide on
  case-insensitive file systems (macOS, Windows) or after Unicode normalisation (`é` as one code
  point or two). Windows device names (`con`, `nul`, `com1`, ...) are refused.
* **Project paths** (`resolve_in_project`): POSIX `/` separators, each component
  `[A-Za-z0-9_][A-Za-z0-9._-]{0,127}`, not ending in `.`, not a Windows device name (with or without
  an extension). Absolute paths, drive letters, `~`, `..`, empty components, backslashes, NUL bytes
  and non-ASCII are refused. The existing part of the path is walked with `lstat`: a symbolic link
  anywhere in it is refused, and so is a name that differs from an existing entry only in letter
  case.
* The project's own directories (`documents`, `revisions`, `outputs`, `cache`, the per-document
  revision directories, `revisions/objects`) and `project.yaml` must not be symbolic links.
  Opening a project whose layout contains one raises `UnsafePathError`.

## Documents

Kinds: `scene`, `sensor`, `atmosphere`, `run`. A document is identified by `(kind, name)`.

A run document refers to the other documents by path **relative to `documents/`**:
`scenes/<name>.yaml`, `sensors/<name>.yaml`, `atmospheres/<name>.yaml` (a sensor or atmosphere may
instead name a preset). Saving a run validates it against the *current* revisions of those documents
with the same cross-document rules as `orss.services.specs.crosscheck`, so a run cannot be saved while
its scene is missing:

```
sensor: no sensor document 'uav'; save it first. Saved sensors: none   (/sensor/path, reference_not_found)
```

Save the scene, sensor and atmosphere first, then the run.

## Revisions

Every successful save of changed content appends a revision:

| field | meaning |
|---|---|
| `number` | 1, 2, 3, ... per document |
| `revision_id` | SHA-256 of the record itself (including `parent_id` and `content_hash`) |
| `parent_id` | `revision_id` of the previous revision; `null` for number 1 |
| `content_hash` | SHA-256 of the canonical document bytes (UTF-8 YAML) |
| `timestamp_utc`, `author`, `message` | when (UTC, injectable clock), who, why |
| `restored_from` | for a restore, the `revision_id` whose content was copied |

* The stored text is the **canonical YAML** of the validated document (defaults omitted, fixed key
  order), whatever the input format; comments are not kept. A save of text or data that is
  equivalent to the current revision creates **no revision**: the result has `created: false` and
  the message `No change: ... no revision was created.`
* A revision is referred to by number (`3`, `"3"`), by `revision_id`, or by a prefix of at least 8
  hexadecimal characters.
* Every read verifies the record's own hash, its place in the sequence, and the content file's
  SHA-256, and `document_history` also verifies each parent link. Damage raises
  `CorruptRevisionError` naming the file; nothing is repaired silently. `verify_project` lists all
  problems without raising.
* `diff_documents` returns `changes` (each `added` / `removed` / `changed` value with an RFC 6901
  JSON Pointer; arrays are compared by index) and a `unified_diff` of the canonical YAML.
* `restore_revision` appends a **new** revision with the old content (the old text is validated again,
  so a run is checked against today's documents). History is never rewritten.

## Concurrency and conflicts

Saves are safe from any number of processes. A revision record is created with an exclusive hard
link (`orss.io._fs.atomic_file(..., overwrite=False)`): of two writers racing for revision `N+1`
exactly one succeeds. That is the compare-and-swap on the parent revision, and it needs no lock.

Every save of an existing document must name the revision it was based on (`base_revision`). If that
is not the current revision, nothing is saved and `RevisionConflictError` is raised; its message,
`current_revision_id` and `current_number` name the revision to re-read:

```
scene 'flat' has changed: this save was based on base_revision 1, but the current revision is
3f9c... (number 2, by 'claude' at 2026-01-02T03:04:07.000000Z). Nothing was saved. Re-read the
document, apply your change and save again with base_revision='3f9c...'
```

A model should then call `get_document`, redo its change on the new text, and save again. (For an
edit expressed as a patch, `patch_document` always applies to the current revision, so a conflict
only occurs if someone saves between its read and its commit; retry the same call.) Creating a
document that already exists, or saving one without `base_revision`, is also a conflict, never an
overwrite.

## Edit operations for language models

`patch_document(root, kind, name, patch, patch_format=..., dry_run=..., base_revision=...)` applies a
patch to the current revision, validates the result and either saves it or returns the issues.

The patch addresses the document **with every default filled in** (fields that are optional and
unset appear as `null`), so a field omitted from the canonical text can still be replaced, for
example `/samples_per_pixel`.

**JSON Patch (RFC 6902)**: a list of `add`, `remove`, `replace`, `move`, `copy`, `test` operations.
The call as a model would make it:

```json
{
  "tool": "patch_document",
  "arguments": {
    "root": "/work/survey",
    "kind": "run",
    "name": "main",
    "patch": [
      {"op": "replace", "path": "/seed", "value": 99},
      {"op": "add", "path": "/outputs/-", "value": "material_id"}
    ],
    "author": "claude",
    "message": "new seed, add the material map"
  }
}
```

Result (abridged): `{"valid": true, "saved": true, "changed": true, "revision": {"number": 2, ...},
"issues": [], "text": "kind: run\n..."}`.

**JSON Merge Patch (RFC 7386)**: an object merged recursively; `null` deletes a key; a list replaces
the whole list. It cannot set a value to `null`; use JSON Patch for that.

```json
{"tool": "patch_document",
 "arguments": {"root": "/work/survey", "kind": "run", "name": "main",
               "patch_format": "merge_patch",
               "patch": {"samples_per_pixel": 128, "metadata": {"name": "Higher quality"}}}}
```

**Dry run**: `"dry_run": true` returns the would-be document (`document`, `text`) and `issues`, and
saves nothing, whether valid or not.

**Invalid result.** Nothing is saved; `valid` is false and `issues` use the format of
`orss.specs.issues.Issue` (`document`, `source`, `path`, `line`, `severity`, `code`, `message`,
`value`). `document` holds the patched data so the next patch can correct it:

```json
{"valid": false, "saved": false,
 "issues": [{"severity": "error", "path": "/samples_per_pixel", "code": "out_of_range",
             "message": "must be between 1 and 65536; got 0", "value": 0, ...}]}
```

**A path that does not exist** raises `PatchPathError` naming the operation and path and listing
what exists at its parent:

```
operation 0 (replace): path '/sead' does not exist: no key 'sead'; (the document root) is an
object with keys: 'kind', 'schema_version', 'metadata', 'scene', 'sensor', 'atmosphere',
'spectral_grid', 'transfer_step_nm', 'samples_per_pixel', 'seed', 'outputs'
```

Array paths report the valid indexes (`/bands is an array of 3 items; valid indexes are 0-2`); use
`-` as the last token of an `add` to append. A `test` operation that does not match raises
`PatchTestFailedError` (`true` does not equal `1`). A malformed patch raises `InvalidPatchError` with
an example of the right shape. A patch that changes nothing creates no revision.

## Functions

| function | returns |
|---|---|
| `create_project(root, name, description="", *, clock, id_factory)` | `ProjectSummary` |
| `open_project(root)` | `ProjectSummary` |
| `list_projects(parent)` | `ProjectList` (unreadable projects are listed in `problems`) |
| `describe_project(root)` | `ProjectDescription`: manifest, layout, documents, counts |
| `save_document(root, kind, name, content, *, base_revision, author, message, text_format, clock)` | `SaveResult` |
| `get_document(root, kind, name, revision=None)` | `DocumentContent` |
| `list_documents(root, kind=None)` | `DocumentList` |
| `document_history(root, kind, name, limit=None)` | `HistoryResult`, newest first |
| `diff_documents(root, kind, name, from_revision, to_revision=None)` | `DiffResult` |
| `restore_revision(root, kind, name, revision, *, base_revision, author, message, clock)` | `SaveResult` |
| `patch_document(root, kind, name, patch, *, patch_format, base_revision, dry_run, author, message, clock)` | `PatchResult` |
| `verify_project(root, *, repair_views=False)` | `VerifyResult` |
| `resolve_in_project(root, area, relative)` | `Path` inside the project |

Errors (all `orss.errors.OrssError`): `ProjectNotFoundError`, `ProjectExistsError`,
`InvalidProjectError`, `InvalidDocumentNameError`, `UnsafePathError`, `DocumentNotFoundError`,
`RevisionNotFoundError`, `RevisionConflictError`, `CorruptRevisionError`, `InvalidPatchError`,
`PatchPathError`, `PatchTestFailedError`, and `SpecValidationError` (with `issues`) for an invalid
document.
