# HTTP API

This page lists the routes. To run a simulation without writing a program, see [Run from the command line](command-line.md).

Drive ORSS from your own program: make projects, save documents, run simulations and read the results over HTTP. The Web Studio uses the same routes. One server serves one **workspace**, a folder of projects.

## Do this first

```bash
mise exec -- uv run orss serve --workspace ./workspace      # http://127.0.0.1:8000
```

Make a project and save a sensor in it:

```bash
API=http://127.0.0.1:8000/api/v1
curl -s -X POST $API/projects -H 'Content-Type: application/json' \
     -d '{"slug": "survey-1", "name": "Survey 1"}'
curl -s -X PUT $API/projects/survey-1/documents/sensor/uav -H 'Content-Type: application/json' \
     -d '{"content": "kind: sensor\nschema_version: 0\nbands: {type: regular, start_nm: 450, stop_nm: 900, step_nm: 50, fwhm_nm: 20}\ncamera: {type: framing, focal_length_mm: 5.5, pixel_pitch_um: 3.75, columns: 640, rows: 480}\nplatform: {altitude_m: 120}\n"}'
```

The first answers (ids shortened):

```json
{"root":"","name":"Survey 1","project_id":"380f...","created_utc":"2026-12-23T03:43:47Z","slug":"survey-1"}
```

The second answers HTTP 201:

```json
{"kind":"sensor","name":"uav","created":true,"revision":{"number":1, ...},"valid":true,"issues":[], ...}
```

A bad document answers 422 with every problem:

```json
{"code":"spec_validation","message":"Nothing was saved: the sensor is not valid (4 error(s)). ...",
 "issues":[{"path":"/bands","severity":"error","code":"required","message":"is required (The spectral bands.)", ...}, ...]}
```

The full contract, for generating a client, is [`docs/openapi.json`](../openapi.json), also served at `/api/openapi.json`. There is no interactive page.

## Common tasks

Paths are under `/api/v1`; `P` is `/projects/{slug}`.

| To | Call |
|---|---|
| Ask if a simulation can start | `GET /info` |
| Save a document | `PUT P/documents/{kind}/{name}` |
| Change part of it | `PATCH` the same path |
| Check a run without rendering | `GET P/runs/{name}/check` |
| Start a simulation | `POST P/jobs` with `{"operation": "render.run", "run_name": "main"}` |
| Follow it | `GET /jobs/{job_id}/events`, or `GET /jobs/{job_id}` |
| See the picture as it renders | `GET P/jobs/{job_id}/preview.png` |
| Read the result | `GET P/products`, then the layer routes below |

**Ask `GET /info` first.** `renderer.can_simulate` is `true`, `false`, or `null` while the server is still trying (ask again in a second). When `false`, `code` is `renderer_missing` or `renderer_broken`, and `message` and `command` say what to do. `materials_problem` says why spectra cannot be used, or is `null`.

**Errors** are `code`, `message`, `error_type`, `issues`, `field_errors`, `valid` and `details`. Switch on `code` ([all codes](error-codes.md)):

| Status | Meaning |
|---|---|
| 404 | Missing |
| 405 | Method not allowed |
| 409 | Conflict: `revision_conflict` (with `details.current_revision_id`), `document_edited`, a busy project |
| 422 | Input refused (`issues[].path` for a bad document), or stored data damaged or newer |
| 401, 403, 413, 415 | [Security](#security) checks |
| 500 | Our bug; the server log says more |
| 503 | `busy`, `too_many_streams`, or the jobs folder is unusable |

## Security

- The server listens on 127.0.0.1 **without authentication**: whoever reaches the port controls the workspace.
- Any other `--host` needs a token, printed at start as `http://.../?token=...`. Opening it sets a cookie; scripts send `Authorization: Bearer <token>`. The connection is **plain HTTP**: use a trusted network or an encrypted tunnel. Clients must use a name given by `--host` or `--allow-host`.
- Requests are refused when `Host` is not a loopback or allowed name, or from another `Origin` (add one with `--allow-origin`). No CORS headers are sent, so a development server must proxy `/api`.
- Bodies are `application/json`, at most 8 MiB.

For Studio development: `--allow-origin http://localhost:5173 --test-operations`.

---

## Reference

[Documents](#documents) · [runs and hand edits](#run-checks-and-hand-edits) · [jobs](#jobs) · [live preview](#live-preview) · [products](#products) · [3D view](#3d-view-of-a-scene) · [other routes](#other-routes) · [Studio](#studio)

### Documents

| Route | |
|---|---|
| `GET`, `POST /projects` | List (`limit`, `cursor`), create (`slug`, `name`, `description`) |
| `GET`, `DELETE P` | Describe, delete (`?force=true` when not empty) |
| `POST P/examples/car-park` | Add the example (`?scene_only`) |
| `GET P/documents` | List (`kind`, `limit`, `cursor`) |
| `GET P/documents/{kind}/{name}` | Read (`?revision`) |
| `PUT` | Save; 201 when it creates. Body: `content`, `text_format` (`yaml` or `json`), `base_revision`, `dry_run`, `author`, `message` |
| `PATCH` | Patch. Body: `patch`, `patch_format` (`json_patch` or `merge_patch`), `base_revision`, `dry_run`, `author`, `message` |
| `GET .../history`, `.../diff` | `limit`, `cursor`; `from`, `to`, `filled` |
| `POST .../restore` | Body: `revision`, `base_revision` |

- `PATCH` and `restore` require `base_revision`: a revision, or an explicit `null` for "whatever is current". `PUT` without one only creates.
- A dry run answers 200 with `valid: false` and `issues` instead of 422.
- YAML text is stored as written, comments included ([comments and layout](projects.md#comments-and-layout)); content given as an object or JSON has none.
- A save answers 409 `document_edited` if the file was edited by hand ([hand edits](projects.md#hand-edits)).

### Run checks and hand edits

| Route (after `P`) | Gives |
|---|---|
| `GET /runs/{name}/check` | Summary, geometry problems (each object with its line in the scene), warnings |
| `GET`, `POST /runs/{name}/estimate` | The picture's `columns` and `rows` and its time (`low_s`, `typical_s`, `high_s`) at preview and full quality (`POST`: one operation) |
| `GET /runs/{name}/bands` | Each band: id, centre, width |
| `GET /runs/{name}/plan.png` | Plan from above (`ETag` follows the revisions) |
| `GET /file-edits` | Hand-edited files |
| `GET /documents/{kind}/{name}/file` | The difference, and whether it can be taken in |
| `POST /documents/{kind}/{name}/file/take-in` | Saves it as a revision; 422 if invalid |
| `POST /documents/{kind}/{name}/file/discard` | Needs the `digest` you saw (409 if the file changed, or `hand_edit_not_discardable`) |

Discarding keeps the text: a valid edit goes into history, an invalid one into `revisions/objects/` (`recovery` says where).

### Jobs

| Route | |
|---|---|
| `GET /operations` | What can be run |
| `POST P/jobs` | 202. Body: `operation`, `parameters`, `run_name`, `inputs`, `area`, `idempotency_key`, `label`, `cancel_grace_s` |
| `POST /jobs/estimate` | Cost before submitting |
| `GET /jobs`, `GET P/jobs` | List (`state`, `limit`, `cursor`) |
| `GET /jobs/{job_id}`, `.../result` | Status (`log_lines`), result |
| `GET /jobs/{job_id}/log?offset=` | The whole log: pass `next_offset` back until `complete` |
| `POST .../cancel`, `DELETE /jobs/{job_id}` | Stop it; delete a finished one |
| `GET .../events` | Server-sent events |

The meanings are those of [jobs](jobs.md). `GET .../events` sends a `status` event (a `JobStatus`, its `change_counter` as id) until the job ends. `EventSource` reconnects with `Last-Event-ID`, and gets 204 (stop) after the final status. A `problem` event means the job could not be read; call `close()` on a final state. Events are snapshots: states between two of them are not sent. At most 64 streams are open, and browsers allow about six per origin, so poll for jobs that are not on screen.

### Live preview

While `render.run` works, the server has a picture of the whole frame.

| Route (after `P/jobs/{job_id}`) | Answer |
|---|---|
| `GET /preview` | `PreviewStatus`: `job_state`, `picture`, `live`, `message` |
| `GET /preview.png` | The picture (`ETag`, `X-Orss-Preview-Version`; `If-None-Match` answers 304). Also `HEAD` |

`picture` is `live` while the job runs, `final` once it has succeeded (the product's quicklook, reduced to match), and `none` when queued, not yet published, cancelled, failed, `live_preview: false`, or too short to be worth it. A quick `preview` run has a smaller first pass and no refinement. A `final` status names the finished product (`product_id`). If the live picture itself fails, the status is `none` and the job runs on. For `none`, `preview.png` answers 404 `preview_not_available`. A new picture is a change of the job, so it arrives as a `status` event.

| `live` field | Meaning |
|---|---|
| `stage` | `coarse`, `rendering`, `finishing` |
| `tiles`, `tile_px`, `tile_columns`, `tile_rows` | Each tile `coarse` or `finished`, in pixels of the simulated image (`image_width` x `image_height`; the picture is `width` x `height`, at most 1024) |
| `tiles_done`/`tiles_total`, `samples_done`/`samples_total`, `preview_samples` | Progress |
| `noise` | Estimate of the relative standard error near 550 nm (root mean square), if the run estimates noise |
| `seconds_left` | Rough; `null` until a tenth is done and while finishing |
| `white`, `version`, `updated_utc` | Stretch white level, version, time |
| `without_blur` | The live picture does not show the sensor's blur, so the final one is less sharp |

The white level (99th percentile) and the light from the surroundings are estimates until the end.

### Products

A product is a Zarr store under `outputs/`; its `product_id` is that path with `~` for `/`. Row 0 is the top. Products are listed newest first.

| Route (after `P/products/{id}`) | Gives |
|---|---|
| (none) | Layers, units, wavelengths, provenance, georeference |
| `/layers/{layer}/image.png`, `.../image.json` | A picture; what it shows |
| `/layers/{layer}/pixel?row&col` | The spectrum (or value) at a pixel |
| `/layers/{layer}/region?row&col&rows&cols` | Mean, standard deviation and count per band |
| `/layers/{layer}/labels.png`, `/legend` | A coloured label layer; its colours, counts and names |

| Image parameter | Meaning |
|---|---|
| `band` (one or three), `wavelength_nm` | What to show; default true colour or grey |
| `p_low`, `p_high` | Stretch percentiles (2 and 98) |
| `lo`, `hi` | Fixed stretch in data units, to compare images |
| `gamma`, `max_dim` | Brightening; largest side (default 1024) |
| `row`, `col`, `rows`, `cols` | A window (only its chunks are read) |

- No-data is transparent. The headers `X-Orss-Bands`, `X-Orss-Wavelengths-Nm`, `X-Orss-Stretch` and `X-Orss-Downsample` say what was done.
- With no `p_low`, `p_high`, `lo` or `hi`, a nearly flat radiance or reflectance layer is not stretched to noise: the range is widened (`widened`, `X-Orss-Widened`).
- With downsample factor `f`, image pixel `(i, j)` is centred on source row `row + i*f + (f - 1)/2`. The last block may be partial: use `rows` and `cols` from `image.json`. Labels are sampled, not averaged.
- Label colours depend only on the value. Names come from the product's `class_names`, else `null`.
- Images send an `ETag` (`If-None-Match` answers 304); they are `immutable` for succeeded jobs.
- Images, legends and region statistics, and also run checks, estimates, bands, plans and 3D views, share a queue: two at a time and 16 waiting, then 503 `busy`. Abort requests you no longer need.

### 3D view of a scene

`GET P/view3d` describes and `GET P/view3d/model.glb` draws the latest saved `?scene=<name>` or `?run=<name>`. It is for checking a scene by eye, not a simulated image.

| Item | |
|---|---|
| Parameters | `texture` (64 to 2048, default 1024); `detail` (`full` default, or `first` for a quick coarse one) |
| Format | glTF 2.0, y up (`x` east, `-z` north), metres about `asset.extras.orss.origin_m`; repeated objects use GPU instancing; node extras give `id`, `group`, `instance_id`, `class`, `material` |
| Geometry | The renderer's own |
| Terrain | The relief, at most 500,000 triangles; a larger model keeps every Nth point. `terrain` gives the outline, lowest and highest height, step, triangles and the largest height error of the reduction. A missing, changed or damaged elevation file is a 422 |
| Colour | Each reflectance under 6504 K light, linear sRGB; a spectrum must cover 400 to 700 nm, else magenta with a reason |
| Library and class spectra | From the server's material pack ([running](running.md)); without one, placeholder greys and `material_notice` |
| Warm-up | With `ORSS_OPENSPECLIB_DIR`, the pack is built when the server starts; `GET /material-library` says `{"building": true, "share": 0.4}` |
| Limits | 15 million triangles drawn, 6 million held, 96 MB of GLB; beyond them small and far objects become boxes (`simplified`), else 422 `view_too_large` |
| Unreadable mesh | Drawn as a box (`placeholder`) or not drawn (`drawn: false`), with a `note` |
| Caching | `ETag` (the view's `revision`); baked data is kept in the user cache (`ORSS_VIEW_CACHE`, or `off`; `ORSS_VIEW_CACHE_MB`, default 300) |

### Other routes

| Route | Gives |
|---|---|
| `GET /sun-path?date=&latitude_deg=&longitude_deg=` | The sun through a UTC day, every ten minutes, with `sunrise_utc`, `sunset_utc`, `polar` |
| `GET /schemas`, `/schemas/{kind}` | JSON Schemas |
| `GET /presets`, `/presets/{kind}/{id}` | Presets |
| `GET /examples`, `/examples/{kind}/{name}` | Example documents |
| `GET P/datasets/{name}/plan` | A [dataset](datasets.md)'s plan |
| `GET /jobs/{job_id}/dataset`, `.../chips` | A built dataset (`cursor`) |
| `GET /jobs/{job_id}/dataset/contact-sheet.png`, `.../chips/{chip}/overlay.png` | Its pictures |
| `GET /models/needed?project=&scene=`, `POST /models/fetch` | The [published models](recipes.md#published-models) a scene lacks, and fetching them as a job |
| `GET /data`, `POST /data/fetch` | The [data sets](data.md) and their state, and fetching the missing ones as a job |
| `POST /models/simple-shapes` | Writes the car park example's scene again without published models |
| `GET /studio/hello`, `POST /studio/quit` | Used by `orss studio`: proof that a server is the running Studio, and ending it |

### Studio

The server serves the Studio at `/`: `studio/dist` in a checkout, the pages inside an installed package, or `--studio DIR`. Without them `/` says so.

After changing a route, run `mise exec -- uv run orss openapi --out docs/openapi.json`.
