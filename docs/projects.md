# Projects, documents and revisions

A **project** is a directory that holds the scene, sensor, atmosphere and run documents of one piece
of work, every version of each, and the products that jobs write. It is managed by
`orss.services.projects`; the CLI, HTTP API, MCP server and Studio are adapters over the same
functions. Every function returns a frozen pydantic model that serialises to JSON, and every error
is a specific `orss.errors` class (with a stable `code`, see [Error codes](#error-codes)) whose
message names the field or path and says what would be valid or what to do next. A public function
raises an `OrssError` for anything a caller or the file system can cause: an `OSError` becomes
`ProjectIOError` (naming the file, never its directory), hostile nesting is refused where it is
parsed (`InvalidProjectError`, `InvalidPatchError` or `CorruptRevisionError`), an unreadable
record is `ProjectIOError` or `CorruptRevisionError`. **Programming errors are not converted**: a
`TypeError`, `ValueError`, pydantic `ValidationError` or `RecursionError` from the library's own
code propagates, and an adapter maps any non-`OrssError` to an internal error. Messages and
results never contain an absolute server path: they name documents, project-relative paths and
slugs.

**Flags are booleans.** Every boolean argument (`force`, `dry_run`, `repair_views`, `filled`,
`create`) must be exactly `True` or `False`; anything else (the string `"false"` is truthy) is an
`InvalidProjectError` naming the argument.

**Adapters must address projects through a [workspace](#workspaces), never by raw path.** A path
typed by a client is an arbitrary place on the machine; a slug inside a configured root is not.

## Layout

```
my_project/
  project.yaml                           manifest (kind, schema_version, project_id, name, ...)
  documents/
    scenes/flat_site.yaml                current text of each document (a view, see below)
    sensors/  atmospheres/  runs/
  revisions/
    objects/<sha256>.yaml                immutable stored text, named by the SHA-256 of its bytes
    scenes/flat_site/000001.json         one append-only record per revision
                     000002.json  ...
    sensors/  atmospheres/  runs/
  outputs/                               products written by jobs
  cache/                                 regenerable data (atmosphere tables, ...)
```

**File-system requirement.** Revision records are created with an exclusive hard link (see
[Concurrency](#concurrency-and-conflicts)), so the project must live on a file system that supports
hard links (ext4, XFS, APFS, NTFS, most others), not on a FAT/exFAT volume or a network share
without link support. `create_project` checks this and raises `UnsupportedFileSystemError`; a save
on such a file system raises the same error instead of falling back to a rename that could overwrite
a concurrent save's record.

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
* **Project paths** (`resolve_in_project(root, area, relative)`): `area` is `outputs` or `cache`
  only (anything else is `InvalidProjectError`). The project is opened first (manifest and layout
  checked, so an area directory that is a symbolic link is refused). `relative` uses POSIX `/`
  separators, each component `[A-Za-z0-9_][A-Za-z0-9._-]{0,127}`, not ending in `.`, not a Windows
  device name (with or without an extension). Absolute paths, drive letters, `~`, `..`, empty
  components, backslashes, NUL bytes and non-ASCII are refused. The existing part of the path is
  walked with `lstat`; refused are a symbolic link anywhere in it, a **hard-linked file** (link count
  above one: another name for data that may live outside the project), a file where a directory is
  needed, a device, socket or pipe, and a name that differs from an existing entry only in letter
  case. At most 16 components and 1024 characters. The checks are done with `lstat` and every
  failure is an `OrssError`: `UnsafePathError` for a path problem, `ProjectIOError` when the file
  system refuses (permission denied); a raw `PermissionError` or `ENAMETOOLONG` never escapes.
* The project's own directories (`documents`, `revisions`, `outputs`, `cache`, the per-document
  revision directories, `revisions/objects`) and `project.yaml` must not be symbolic links.
  Opening a project whose layout contains one raises `UnsafePathError`.

Each document's revision directory also holds `.ids/<revision id>` files (the revision's number),
so a full id is found by reading one record. They are hints only: the record is read and its id
compared, a missing or wrong hint falls back to reading the history, and `verify_project` ignores
them.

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
| `revision_id` | SHA-256 of the record itself (including `parent_id` and the two hashes) |
| `parent_id` | `revision_id` of the previous revision; `null` for number 1 |
| `content_hash` | SHA-256 of the canonical form (UTF-8 YAML): the **meaning** of the document |
| `text_hash` | SHA-256 of the **stored text**, comments and layout included; names the content file |
| `size_bytes` | bytes of the stored text |
| `timestamp_utc`, `author`, `message` | when (UTC, injectable clock), who, why |
| `restored_from` | for a restore, the `revision_id` whose content was copied |
| `record_version` | format version of the record: 1, or 2 when the stored text is not the canonical form (the record then holds `text_hash`); a record with a higher version than the reader knows gives `UnsupportedProjectVersionError` ("written by a newer ORSS, upgrade"), not "damaged". A manifest with a higher `schema_version` does the same. |

Every timestamp, in results and on disk, is an ISO 8601 UTC string in a field named `*_utc`.
`author` is one line (at most 200 characters) and `message` at most 2000 characters; control
characters, line and paragraph separators and bidirectional controls (U+202A-202E, U+2066-2069,
U+200E/F, U+061C) are refused (a message may contain newlines and tabs).

* The stored text is the text as it was written, with its comments and layout; see
  [Comments and layout](#comments-and-layout). A save whose stored text equals the current one
  creates **no revision**: the result has `created: false` and the message
  `No change: ... no revision was created.`
* A revision is referred to by number (`3`, `"3"`: ASCII digits only), by `revision_id`, or by a prefix
  of at least 8 hexadecimal characters (case-insensitive). A prefix that matches several revisions is
  refused ("matches several; give more"). A save compares its base with the current revision first,
  so a number or a full id costs the same at 100,000 revisions as at 3 (a prefix has to check
  ambiguity and reads the history).
* **Size.** The canonical YAML of a document can be longer than the text it was given as
  (compact JSON gains indentation and `- `). A canonical form over the 4 MiB document limit is
  refused with a `too_large` issue before anything is stored, in `save_document`,
  `patch_document` (reported as an invalid result) and `restore_revision`, whatever the size of
  the text: it is what a save falls back to.
* **The view.** Once the revision record is linked the save has succeeded. If `documents/` cannot be
  updated afterwards (disk full, read-only, a directory where the file should be) the result's
  `warnings` (`issues` for a patch) holds a `view_not_updated` warning and nothing is raised;
  `get_document` is unaffected and `verify_project(root, repair_views=True)` repairs the view.
* Every read verifies the record's own hash, its place in the sequence, and the content file's
  SHA-256, and `document_history` also verifies each parent link. Damage raises
  `CorruptRevisionError` naming the file; nothing is repaired silently. `verify_project` lists all
  problems without raising.
* `diff_documents` returns `changes` (each `added` / `removed` / `changed` value with an RFC 6901
  JSON Pointer; arrays are compared by index) and a `unified_diff` of the stored texts, so a
  change of comments or layout shows there and only there. `identical` says whether the two mean
  the same, `text_identical` whether the texts are the same. By default `changes` compares the
  canonical forms, where a field at its default is absent; `filled=True` compares the
  forms with every default filled in, so its pointers are exactly what `patch_document` addresses.
* `get_document` returns `text` (the stored YAML, exactly) and `data` (the same document as plain
  data with every default filled in, the form a patch addresses). If the stored text no longer
  validates under today's rules `data` is null and `data_issues` says why.
* `restore_revision` appends a **new** revision with the old text, comments included (it is
  validated again, so a run is checked against today's documents). History is never rewritten.

## Comments and layout

People and language models write these documents, and use comments to say why a number was
chosen or which spectra are illustrative. So a revision keeps **the text**, while everything that
asks what a document *is* uses its **meaning**.

**What is stored and hashed.** The content file is the text. `text_hash` is its SHA-256.
`content_hash` is the SHA-256 of the *canonical form* of the validated document (defaults left
out, fixed key order, no comments). Caching, provenance and "did the meaning change" use
`content_hash`: a comment-only edit is a new revision, visible in history and in the diff, with
the same `content_hash`. "Is there anything to save" uses `text_hash`. The canonical form is
not stored separately; `orss.services.specs.documents.dump_text` of the validated document
produces it (for the hashes, the size limit, the `changes` of a diff and the fallback below).
Revisions written before the text was kept have the canonical form as their text: they have no
`text_hash` in the record (it is then `content_hash`) and open unchanged. A record that does
hold a `text_hash` is `record_version` 2, so an older ORSS says "upgrade" rather than "damaged".

**Which calls keep what.**

| edit | stored text |
|---|---|
| `save_document` with YAML text, `take_in_edits` | the text as given; only line ends become `\n`, a final newline is added and a byte-order mark dropped |
| `patch_document`, draft patches | the current text with only the patched parts rewritten |
| `restore_revision` | the text of that revision |
| `save_document` with a mapping or JSON text | these hold no comments. If they mean what the current revision means, its text stays; otherwise the canonical form, with a `comments_not_kept` warning if comments were replaced |

**Validated once.** A scene text is validated once per process (the API server, the MCP server
and one command line run are each a process): opening, checking and patching reuse what was
found, and each caller gets its own copy. Meshes and material packs are read after that, on every
call, so a changed file is seen. Patching a document that the process has read validates two
texts, the patched data and the edited text; `ORSS_SCENE_CACHE=off` switches the memory off
([running](running.md)).

**One entry of a large scene.** A JSON Patch that only adds, replaces or removes values inside one
material, object or scatter entry is applied to the lines of that entry alone, and the result is
put back in their place; the text of 5,000 objects is not read again. The patched document is
still validated as a whole, and the new text is stored only if it says the same. The usual way is
taken for everything else: a patch that reaches further, or names an entry other parts of the
scene refer to; an entry written in braces or with block scalars; a text with tabs, tags, explicit
keys or document markers; and a text the process has not read. What is stored is the same either
way.

A new text under 200 kB is also read back whole, and on any difference the usual way is taken.
A longer one is not. It rests on the text outside the entry's lines being copied byte for byte,
on checks that those lines are the whole entry and nothing else, and on validating the whole
document with the edited entry in it.

**Never a different meaning.** A text that was not validated exactly as it will be stored
(normalised or patched) is parsed and validated again first; unless its canonical form is that of
the validated document, the canonical form is stored instead and the result carries a
`comments_not_kept` warning. The comments are still in the earlier revisions. An edit of one
entry (above) is the exception for a new text of 200 kB or more: it is not parsed again as a whole,
because that costs seconds for a large scene, and the person editing waits for it. It rests on the
checks named above; the text is read and validated in full when a process next meets it.

**Which comment belongs to an entry** (it moves with the entry, and is removed with it): the
comment lines directly above it with no blank line between and indented no further than it; the
comment at the end of its line or lines; comment lines inside its value and, after it, those
indented further than it. Every other comment, such as a section heading followed by a blank
line, belongs to no entry and stays where it is. In a flow collection a comment after a comma
on the same line belongs to the item before the comma, one on its own line to the item after
it, and one on the bracket's line to the bracket.

The first key of a document follows the same rule: a comment block that touches it is its own,
and one followed by a blank line is the header. Removing `sun:` here removes `why 35`, and the
licence stays:

```yaml
# Licence: CC0.

# why 35: noon
sun: {type: angles, solar_zenith_deg: 35, solar_azimuth_deg: 180}
```

One exception, since losing a licence or title is worse than keeping a stale line: a block that
starts on the first line of the file stays even if it touches the first key. Removing `sun:`
here keeps the title:

```yaml
# Noon over the test site
sun: {type: angles, solar_zenith_deg: 35, solar_azimuth_deg: 180}
```

Emptying a list or mapping loses the comments inside it, with a `comments_not_kept` warning.
Comments may hold a zero-width joiner (it is part of many emoji); values may not.

**Patches.** Only what the patch changes is written anew, in the canonical style (in braces
where the neighbouring entries are). Replacing a mapping or list keeps the text of every part
that stays the same. `move` takes the entry's comments with it (but not into a `[...]` or
`{...}` collection, which has no place for them); `copy` writes the value without them. A field
the text leaves at its default is written when a patch changes it, and removing it changes
nothing. A patch that does not change the meaning does nothing at all. A value written over
several lines that is replaced takes the new value's form.

**The text is untrusted.** The limits of [specs.md](specs.md) apply to it, comments included
(size, depth, value count; no anchors, aliases, tags or duplicate keys). Since comments are now
returned to readers, a text may hold no control, zero-width, bidirectional, tag, private-use or
line-separator character that its values do not have (`invalid_unicode`, with the line).
Comments are stored data, never instructions, like names and messages.

The editor is our own (`orss.services.specs.layout`), built on the node positions of the parser
that reads the documents. `ruamel.yaml` round-trip mode was tried and not used: loading and
saving the example documents unchanged rewrote 20 of their lines, and removing a list item left
its comment above the wrong item.


## Hand edits

People edit `documents/*.yaml`. Those files are a view: nothing reads them, but nothing
overwrites an edit either.

* A file whose content is **no revision of its document** (or a file for a document never saved)
  makes `save_document`, `patch_document` and `restore_revision` of that document raise
  `DocumentEditedError`. Nothing is saved and the file is untouched.
* `take_in_edits(root, kind, name, *, author, message)` validates the file and saves it as a new
  revision, as written (see [Comments and layout](#comments-and-layout)); an edit of comments
  alone too. An invalid file is a result with issues and stays as it is.
* `discard_document_edit(root, kind, name)` puts the current revision back into the file, keeping
  the discarded bytes in `revisions/objects`. A file of which no copy can be kept (over the size
  limit, or unreadable), or one never saved as a document, is left as it is
  (`hand_edit_not_discardable`).
* A file holding an **earlier** revision's content (a view left behind by a failed write, or an
  old copy put back by hand) loses nothing when replaced: the next save replaces it and says so
  with a `view_replaced` warning.
* `file_edits(root)` lists every file that does not hold its current revision.

`runs_using(root, kind, name)` names the runs that refer to a document, so that an interface can
check them after an edit. `snapshot_run` returns the warnings of the pinned set in `warnings`, and
when it fails its issues include the warnings too.

## Concurrency and conflicts

Saves are safe from any number of processes. A revision record is created with an exclusive hard
link (`orss._fsutil.atomic_file(..., overwrite=False)`): of two writers racing for revision `N+1`
exactly one succeeds. That is the compare-and-swap on the parent revision, and it needs no lock.

Every save of an existing document must name the revision it was based on (`base_revision`). If that
is not the current revision, nothing is saved and `RevisionConflictError` is raised, **even when the
content equals the current revision** (without a base the save does not know what it is overwriting);
a save with the right base and unchanged content is the no-op `created: false`; its message,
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

## Dry run, snapshots

* `save_document(..., dry_run=True)` validates and reports without writing: the result has
  `dry_run: true`, `valid`, every error and warning in `issues` (an invalid document is reported there,
  not raised) and says which revision number it would create. A wrong `base_revision` still raises
  the conflict.
* `snapshot_run(root, run_name)` returns a `RunSnapshot`: the run document's current revision and, for
  its `scene`, `sensor` and `atmosphere`, a `PinnedReference` (`source: "document"` with the pinned
  `RevisionInfo`, or `source: "preset"` with the preset id). The job runner records it (`submit(..., run_name=...)`); the pinned
  revisions are immutable, so `get_document(root, kind, name, revision=<revision_id>)` returns the
  exact input later whatever has been saved since. The snapshot is retaken if the run changes while
  it is being read.

## Pagination

Listings are bounded so one call cannot return a whole large store. Every listing takes
keyword-only `limit` (1 to 1000, default 50) and `cursor` (default `None`). The result has its
items under `projects`, `documents` or `revisions`, `has_more`, and `next_cursor`: an **opaque**
string (pass it back unchanged; `None` on the last page). A malformed cursor, or one made for
another listing (another kind filter, another document, `list_projects` against a workspace) is an
`InvalidProjectError` saying so. Problems found while listing are structured
`Problem(code, message, path)` objects, never prose to parse.

| call | order | `total` |
|---|---|---|
| `document_history(root, kind, name, *, limit, cursor)` | newest first | yes |
| `list_documents(root, kind=None, *, limit, cursor)` | kind (scene, sensor, atmosphere, run), then name | yes |
| `list_projects(parent, *, limit, cursor)` | directory name | yes |
| `Workspace.list(*, limit, cursor)` | slug (only directories whose names are valid slugs) | yes |

`list_projects` skips directories that are not projects **before** the limit is applied, so empty
directories cannot hide a project. Listings read only each document's newest record (`revision_count`
is its number), so their cost does not grow with histories; `document_history` reads only the page
and one record more (to check the parent link at its edge). A document whose records are damaged is
listed with `problem` set (and no revision) instead of failing the call, and entries of the revision
store that cannot be documents (a symbolic link, a stray file, a bad name) are reported in
`problems`; hidden entries such as `.DS_Store` are ignored. `verify_project` checks everything.

## Workspaces

```python
ws = Workspace("/srv/orss/projects", create=True)  # the operator configures one root
ws.create("survey-1", "Survey 1")  # slug: [a-z0-9][a-z0-9_-]{0,63}
root = ws.path("survey-1")  # validated, inside the root, a real project
save_document(root, "scene", "flat", text)
ws.list(limit=20)
ws.describe("survey-1")
ws.delete("survey-1")  # empty only
ws.delete("survey-1", force=True)  # with content: only after the user agreed
```

A slug is the project's directory name inside the workspace (not the manifest's random
`project_id`). Slugs are lowercase ASCII, not a Windows device name; `..`, separators, absolute
paths and NUL cannot be spelled. A project that is a symbolic link, or not a project, is refused. The
HTTP and MCP adapters take a slug from the client, call `Workspace.path(slug)` and pass the result to
the document functions; **they must never accept a directory path from a client.** `delete` refuses a
project that holds documents or anything in `outputs/` or `cache/` (`ProjectNotEmptyError` says what
it holds) unless `force=True` (exactly `True`; `"false"` is refused). The directory is renamed to a hidden
sibling first and counted *there*, so nothing can be added between the check and the removal: a
save that returned before the rename is counted (the delete is refused and the project renamed
back), and a save that had not returned fails with `ProjectNotFoundError` (a save checks, after
writing its record, that the project is still where it was) instead of succeeding and vanishing.
The optional `busy(slug) -> bool` hook (the job runner supplies it) is called after the rename and
before the removal; if it returns true the project is renamed back and `ProjectBusyError`
(`project_busy`) is raised. Removal does not follow links. Deletion is permanent. A workspace
returns no server paths: results carry the `slug` (`root` is the empty string).

Jobs follow the same rule: an adapter makes its runner with `JobRunner.for_workspace(ws)` (jobs
directory `<root>/.orss-jobs`) and submits with `project="<slug>"` and, to pin a run,
`run_name="main"`; see [jobs.md](jobs.md#submitting). `project_root=` and `output_dir=` take
directories and are for library callers only.

## What a reader trusts

* **The head.** The current revision is the highest-numbered record in
  `revisions/<kind>/<name>/`, read together with its content file and checked against its hash.
  `documents/` is never trusted: it is a convenience copy, and a rollback of the store (restoring an
  older backup over it) shows only as `documents/` being newer than, or different from, the head
  (`verify_project` reports a stale view).
* **What verification proves.** Every record's hash covers its fields and parent id; every content
  file's SHA-256 is its name. `verify_project` therefore detects accidental damage and edits that
  forget to recompute hashes. It does **not** detect an attacker who rewrites records *and*
  recomputes every hash after the edit, nor one who appends a forged suffix of revisions with valid
  hashes (a chain has no signature or external anchor), nor a rollback to an older consistent
  state. Treat a project directory as trusted storage; protect it with file permissions and backups.
* **Concurrency** is safe across processes on one machine's local file system (see above), not across
  machines over a network share.

## Edit operations for language models

`patch_document(root, kind, name, patch, patch_format=..., dry_run=..., base_revision=...)` applies a
patch to the current revision, validates the result and either saves it or returns the issues.

The patch addresses the document **with every default filled in** (fields that are optional and
unset appear as `null`), so a field the text leaves out can still be replaced, for
example `/samples_per_pixel`. The patch edits the text, keeping comments and layout
([Comments and layout](#comments-and-layout)).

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
'spectral_grid', 'transfer_step_nm', 'samples_per_pixel', 'strict_spectra', 'seed',
'outputs'
```

Array paths report the valid indexes (`/bands is an array of 3 items; valid indexes are 0-2`); use
`-` as the last token of an `add` to append. The error also carries the data for programs
(`op_index`, `op`, `path`, `existing`) in `details`.

**Limits.** A patch is untrusted input and is bounded before anything is copied: at most 500
operations; patch values are plain JSON (objects with string keys, arrays, strings, finite numbers,
booleans, null) no deeper than 32 levels; and the patched document must stay within 200,000 values
and 4 MiB after *every* operation, so repeated `copy` cannot multiply a document into gigabytes.
Anything else is `InvalidPatchError` naming the operation. A patch given as text is strict JSON (no
`NaN`/`Infinity`, no duplicate keys). JSON Pointers follow RFC 6901: `~` must be followed by `0` or
`1` (`~2` and a trailing `~` are errors) and indexes are decimal without leading zeros. A `test` operation that does not match raises
`PatchTestFailedError` (`true` does not equal `1`). A malformed patch raises `InvalidPatchError` with
an example of the right shape. A patch that changes nothing creates no revision.

## Strict JSON results

The JSON form of every result is strict: no `NaN` or `Infinity` (documents cannot hold them) and no
integer outside +-(2^53 - 1), which a JavaScript client would silently round. A document may contain
such an integer (a `seed` up to 2^63 - 1); it is kept exactly in the stored text, and in the
result fields that carry document data (`DocumentContent.data`, `PatchResult.document`,
`Change.before`/`after`) it is given as its decimal string, with the JSON Pointer of each such value
in `stringified_integers`.

## Results for invalid content

`save_document`, `patch_document` and `restore_revision` agree: content that does not validate is
a **result** (`valid=False`, `created`/`saved` false, `revision=None`, every problem in `issues`),
not an exception, so an interface reads one shape for every edit. Malformed arguments, a stale
`base_revision`, a bad patch path and a damaged project still raise. A no-op returns the head
revision (`created=False` / `saved=False, changed=False`). `snapshot_run` raises
`SpecValidationError` when the pinned set is inconsistent (it applies the same cross-document
rules as saving a run) and `RevisionConflictError` if the documents keep changing.

## Adapter import surface

An adapter needs only `orss.services` (names load lazily and are cached; importing it imports
nothing heavy): `Workspace`, `check_slug`, `resolve_in_project`, `check_document_name`, the
functions above, every result model (`SaveResult`, `PatchResult`, `DocumentList`, `ProjectList`,
`HistoryResult`, `DeleteResult`, `RunSnapshot`, ...), `Problem`, `error_info`, `ServiceErrorInfo`
and `FieldError`. `orss.errors` holds the exceptions. The cursor, flag and text helpers
(`encode_cursor`, `decode_cursor`, `check_flag`, `escape_text`) live in `orss.services._common`.

## Functions

| function | returns |
|---|---|
| `create_project(root, name, description="", *, clock, id_factory)` | `ProjectSummary` |
| `open_project(root)` | `ProjectSummary` |
| `list_projects(parent, *, limit, cursor)` | `ProjectList` (unreadable projects are listed in `problems`; `has_more`, `next_cursor`) |
| `describe_project(root)` | `ProjectDescription`: manifest, layout, documents, counts |
| `save_document(root, kind, name, content, *, base_revision, author, message, text_format, dry_run, clock)` | `SaveResult` |
| `get_document(root, kind, name, revision=None)` | `DocumentContent` (`text` and `data`) |
| `list_documents(root, kind=None, *, limit, cursor)` | `DocumentList` |
| `document_history(root, kind, name, *, limit, cursor)` | `HistoryResult`, newest first |
| `diff_documents(root, kind, name, from_revision, to_revision=None, *, filled=False)` | `DiffResult` |
| `snapshot_run(root, run_name)` | `RunSnapshot` |
| `candidate_run(root, run_name, overrides)` | a run's texts and warnings with some documents' text replaced; nothing saved |
| `restore_revision(root, kind, name, revision, *, base_revision, author, message, clock)` | `SaveResult` |
| `patch_document(root, kind, name, patch, *, patch_format, base_revision, dry_run, author, message, clock)` | `PatchResult` |
| `verify_project(root, *, repair_views=False)` | `VerifyResult` |
| `resolve_in_project(root, area, relative)` | `Path` inside the project (`area`: `outputs` or `cache`) |
| `Workspace(root, create=False)`: `create`, `open`, `path`, `describe`, `list`, `delete(slug, *, force=False, busy=None)` | see [Workspaces](#workspaces) |

## Error codes

Every `OrssError` subclass has a stable snake_case `code` (a class attribute that is never
changed once released) and may carry structured data in `details`.
`orss.services.errors_info.error_info(exc)` converts any of them to a `ServiceErrorInfo`: `code`,
`message`, `error_type`, `field_errors` (job parameters), `issues` (a spec error's problems in the
`IssueInfo` format), `valid` (accepted names) and `details`. Examples: a `revision_conflict` has
`details.current_revision_id` and `details.current_number`; a `patch_path` has `op_index`, `op`,
`path` and `existing` (the keys, or `"0-N"`, found at the path's parent); an
`unsupported_project_version` has `found` and `supported`. An adapter maps `code` to its transport
(an HTTP status, an MCP error) in one table and never parses messages.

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
| `project_not_empty` | `ProjectNotEmptyError` | A project was not deleted because it holds documents or products and the caller did not ask for a forced delete. |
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
| `invalid_run_request` | `InvalidRunRequestError` | The arguments of :meth:`~orss.materials.MaterialPack.for_run` (the run grid, the needed wavelengths, the ranges to leave out or the fill option) are invalid or cannot be met: for example a needed range outside the pack's grid or the run grid, or nothing left to need. |
| `invalid_selection` | `InvalidSelectionError` | A selection, licence policy, class rule or processing option is invalid. |
| `material_error` | `MaterialError` | Base class for errors raised by the material-pack builder (`orss.materials`). |
| `material_pack_format` | `MaterialPackFormatError` | A material pack file is malformed, inconsistent or fails its content checksum. |
| `mixed_scale` | `MixedScaleError` | A class holds spectra of more than one measurement scale (`sample` and `canopy`) and the caller chose neither a scale nor mixing. |
| `pack_exists` | `PackExistsError` | Saving a material pack would overwrite an existing file and `overwrite` is False. |
| `pack_integrity` | `PackIntegrityError` | A pack file's content hash is not the `expected_sha256` the caller passed to :meth:`~orss.materials.MaterialPack.load`: it is not the pack the caller meant to read. |
| `pack_licence` | `PackLicenceError` | A spectrum in a pack file is not admitted by the pack's recorded licence policy, its recorded licence basis is not what that policy returns, or the caller's policy refuses it. |
| `pack_limit` | `PackLimitError` | A pack file is larger than a `PackLimits` bound; it was refused before its data was decoded. |
| `pack_not_found` | `PackNotFoundError` | There is no pack file at the path given to :meth:`~orss.materials.MaterialPack.load`. |
| `pack_version` | `PackVersionError` | A pack file declares a format version this reader does not read. |
| `pack_write` | `PackWriteError` | Saving a material pack failed in the file system (missing directory, a directory where the file should go, permissions, a full disk). |
| `sampling` | `SamplingError` | Class sampling cannot be done as asked: invalid options or weights, or a class with no usable spectrum. |
| `unknown_material_class` | `UnknownMaterialClassError` | A material pack has no class of the requested name. |
| `unknown_spectrum` | `UnknownSpectrumError` | A material pack holds no spectrum with the requested id. |
| `unsupported_format_version` | `UnsupportedFormatVersionError` | A collection file declares a `format_version` whose major version is not 1. |
| `unusable_axis` | `UnusableAxisError` | A spectrum's wavelength axis is not strictly monotonic, is too short, or does not match its values (`orss.materials.processing.axis_to_nm`). |

## Shared file helpers

`orss._fsutil` (standard library plus `orss.errors`; no numpy, zarr or pydantic) holds the atomic
write (`atomic_file`, `atomic_write`: hidden temporary sibling, fsync, directory fsync, rename or
exclusive hard link), `check_hard_links`, and bounded readers (`read_untrusted`). The project store
uses it, so `import orss.services.projects` does not import `orss.io` (numpy and zarr). The job
runner uses it for every file it writes and reads in the jobs directory: `durable=False` skips the
fsyncs (progress reports only) and `allow_hidden=True` accepts a name with one leading dot
(`.config.json`, `.seq`).

`orss.services.projects` itself loads its names on first use (PEP 562), so a job worker that needs
only `resolve_in_project` does not import the document store or the spec models.
