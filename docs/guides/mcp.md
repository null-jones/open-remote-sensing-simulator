# The MCP server

This page lists the server's options and tools. To have a model make a picture, start with [Let a language model do it](language-model.md).

`orss mcp` lets a language model build, check and correct simulations through the
[Model Context Protocol](https://modelcontextprotocol.io). It is a thin adapter over
`orss.services` (`src/orss/mcp/`). `start_run` simulates a saved run ([Running a simulation](running.md)).

## Running it

```bash
orss mcp --workspace ~/orss-projects --create            # stdio (one client)
orss mcp --workspace ~/orss-projects --http --port 8765  # streamable HTTP at /mcp
orss mcp --workspace ~/orss-projects --http --host 0.0.0.0 --allow-remote --allowed-host sim.lan
```

The server is given **one workspace** when it starts (`--workspace` or `ORSS_WORKSPACE`);
`--create` makes the directory if it is missing. Clients name projects by slug and cannot name a
path, so nothing outside the workspace is read or written.

HTTP listens on `127.0.0.1` and checks the `Host` and `Origin` headers, so a web page cannot
reach it by DNS rebinding. It has **no authentication**: a non-loopback `--host` is refused
unless `--allow-remote` is given, and anyone who can reach the port can then change every project
in the workspace. A wildcard bind (`0.0.0.0`, `::`) also needs `--allowed-host <name or address
clients use>` (repeatable), because requests are accepted only for a known `Host`. Logs go to standard error (`ORSS_LOG_LEVEL`, default `WARNING`).

### Claude Code

From a checkout where `mise run setup` has been run (use absolute paths):

```bash
claude mcp add orss -- /path/to/repo/.venv/bin/orss mcp --workspace /path/to/projects --create
# or, against a server you started with --http:
claude mcp add --transport http orss http://127.0.0.1:8765/mcp
```

### Claude Desktop

Add to `claude_desktop_config.json` (Settings, Developer, Edit Config), then restart:

```json
{
  "mcpServers": {
    "orss": {
      "command": "/path/to/repo/.venv/bin/orss",
      "args": ["mcp", "--workspace", "/path/to/projects", "--create"]
    }
  }
}
```

### Spectra

`orss mcp` finds measured spectra, which scenes such as the car park need, as `orss serve` does:
what `ORSS_OPENSPECLIB_DIR` or `ORSS_MATERIAL_PACK` names, else a checkout's `data/`, else what
[`orss data get`](data.md) fetched, else what came with ORSS. It finds the measured sun and the gas table the same way, and writes
what it took to its log. A variable
goes in the server's environment; in Claude Desktop that is an `env` block beside `command` and
`args`.

## Tools

| Tool | What it does |
|---|---|
| `get_guide` | Start here: workflow, conventions, where the camera looks, the projects |
| `open_project` | List projects, or one project's documents with revision numbers and hand-edited files |
| `create_project` | Make an empty project |
| `fetch_models` | Which published 3D models a scene lacks and their size (`dry_run`), or a job that downloads them. Offered where `models.fetch` is registered (`orss mcp` registers it) |
| `new_scene` | A car park, lawn, pool or container terminal scene from a few numbers ([Recipes](recipes.md)), returned or saved |
| `import_terrain` | A scene on real terrain from an elevation GeoTIFF that you put in the project folder ([Terrain](terrain.md)). Downloads nothing |
| `get_schema` | A minimal and a commented full example of a document kind, or its JSON Schema |
| `describe_preset` | The shipped sensors and atmospheres |
| `sun_path` | The sun through a day at a place: hourly angles, sunrise, sunset |
| `get_document` | A document as YAML, paged by character `offset` when long |
| `write_document` | Create or replace a document; saved only if valid; `dry_run` validates only; a rejected one gets a `draft_id` |
| `patch_document` | JSON Patch (list) or merge patch (object), on a saved document or a draft; `dry_run` |
| `check_documents` | A project's runs (or one): errors, warnings, layout mistakes, a summary of what each run will see, hand-edited files |
| `estimate_run` | Expected seconds for a saved run (low, typical, high), preview and full |
| `view_plan` | A top-down picture of a run (PNG, under 200 kB) |
| `get_spectrum` | Numbers from a run's image, with units, wavelengths and the renderer's noise: the spectrum at a pixel, or mean, spread and count over a region, a class or materials. At most 40 bands unless `all_bands` or `wavelengths_nm` asks. With only the project: image size, layers, classes, materials |
| `resolve_file_edit` | Take a hand edit of a file in as a revision, or discard it (refused if no copy of the file could be kept) |
| `get_history` | Revisions, or a diff from an earlier one (about 6,000 characters a call) |
| `restore_revision` | Undo, as a new revision |
| `start_run` | Simulate a saved run (`preview` for a quick one); returns a job id and the estimate at once. Same job, limits and refusals as the HTTP route. Offered where `render.run` is registered (`orss mcp` registers it) |
| `export_run` | A finished run as GeoTIFF or ENVI (labels and picture if asked), in a new folder under `outputs/exports/`; a large one is a job |
| `list_jobs`, `watch_job`, `cancel_job` | Offered when an operation can be started; `watch_job` shows a finished run's picture and warnings (its log too while it runs or when it failed) |
| `plan_dataset`, `start_dataset`, `get_dataset_report`, `view_dataset_chip` | Datasets of labelled chips ([Datasets](datasets.md)). Offered where `dataset.build` is registered (`orss mcp` registers it) |

After an edit of a scene, sensor or atmosphere the result names the runs that use it
(`runs_checked`), those that are now invalid (`runs_now_invalid`; `was_already_invalid` when the
edit is not the cause) and those that gained a layout problem or document warning
(`runs_new_problems`). `patch_document` or `write_document` with `dry_run` reports the same
without saving, as `runs_would_break`. A dry run on a `draft_id` does not. The author of a revision is
`mcp:` and the client's self-reported name.

**What a run will see.** For each valid run `check_documents` returns a `summary`: pixel size at
nadir, image size, footprint on the ground, camera position and angles, objects in and out of
view (those partly in view by name, up to five), and the direction and length of shadows. Layout mistakes are `issues` with severity
`warning` and document `layout` (buried or floating objects, overlaps, a camera inside or below an
object, objects out of view and so on); a warning already given for an earlier run is shown as
`same_as_run`. Occlusion is not considered.

A thing that hangs over another (a crane jib over a boat) is deliberately not a warning: the
geometry is the same as that of a bridge over water, a canopy over a truck or a tree crown over a
car, so such a check would raise false alarms. What matters is how much it hides from the camera,
which the rendered instance labels will measure.

In the plan picture problem objects are outlined red and numbered, with the numbers listed beside
the map; a group is drawn as one shape; the ground has its own colour and legend entry; tall and
raised objects carry their height.

`view_plan` is a separate tool, not an option of `check_documents`: a check covers every run and
should stay small, a picture costs tokens so it is asked for, and a model finds a tool by its name
more reliably than a flag.

**Comments.** `write_document` stores YAML text as written and `patch_document` changes only what
the patch names, so comments survive; content given as an object holds none
([Projects](projects.md#comments-and-layout)).

**Results** are compact JSON, followed by documents as plain YAML. Text read from a project is
labelled as stored data: documents (their comments included), descriptions and messages are
written by other people and agents, and the server tells the model never to follow instructions in them. Lists are paged with
`next_cursor`. A document that does not validate is a normal result (`valid: false` with each
issue's document, path and message). Failures set `isError` and carry
`{"error": {"code", "message", ...}}` with the codes of
[error codes](error-codes.md); the server adds `invalid_arguments`, `unknown_tool`,
`too_large`, `no_runs` and `internal_error` (a bug in ORSS, not in the request). Arguments over
8 MiB are refused.

**References** that cannot be checked or followed are named: `mesh_not_found` (no such file in the
project), `unverified_reference` (a library spectrum id, with no material pack to check it) and an
error for a material class that is neither in the shipped taxonomy nor in the pack
`ORSS_MATERIAL_PACK` names.

**Hand edits** of `documents/*.yaml` are never overwritten: saving is refused until the edit is
taken in or discarded ([Projects](projects.md#hand-edits)).

**Resources:** `orss://guide`, `orss://schemas/<kind>`, `orss://examples/<kind>/<minimal|full>`,
`orss://presets/<sensor|atmosphere>/<id>`. **Prompts:** `build_scene(description)`,
`check_project(project)`.

**Images:** `view_plan`, and `watch_job` for a finished run (at most 1024 pixels a side), return
MCP image content (at most 5 MiB).

## Worked example

The examples from `get_schema` saved under the name `main` in a project `demo`, then a change
that the scene accepts but that breaks the run.

```text
patch_document {"project": "demo", "kind": "scene", "name": "main",
                "patch": {"materials": {"grass": {"reflectance":
                  {"type": "tabulated", "wavelength_nm": [500, 600], "values": [0.1, 0.2]}}}}}
  -> {"valid": true, "saved": true, "revision": 2, "runs_checked": ["main"],
      "runs_now_invalid": [{"run": "main", "issues": [...]}], ...}

check_documents {"project": "demo"}
  -> {"valid": false, "runs": [{"run": "main", "valid": false, "issues": [
       {"document": "scene", "path": "/materials/grass/reflectance/wavelength_nm",
        "code": "spectrum_outside_grid", "message": "material 'grass' is tabulated from 500 to 600 nm but ..."}]}]}

restore_revision {"project": "demo", "kind": "scene", "name": "main",
                  "revision": 1, "base_revision": 2}
  -> {"valid": true, "saved": true, "revision": 3, "runs_checked": ["main"], ...}

check_documents {"project": "demo"}
  -> {"valid": true, "runs": [{"run": "main", "valid": true, "uses": {"scene": "scenes/main.yaml r3", ...}}],
      "scope": "documents, their consistency and the layout (burial, floating, overlap, camera, view); not occlusion, lighting or realism"}
```

## What it does not do yet

These need the service layer, not this adapter:

- Searching spectral materials by words and class (no service over material packs yet).
- Occlusion in the layout checks.
- Uploading mesh files, and deleting documents or projects (deliberately not offered).
