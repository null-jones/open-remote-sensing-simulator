# HTTP API

`orss.api` is a thin adapter over the service layer for **one workspace**; the Web Studio uses it.

```bash
mise exec -- uv run orss serve --workspace ./workspace            # http://127.0.0.1:8000
mise exec -- uv run orss serve --workspace ./workspace \
    --allow-origin http://localhost:5173 --test-operations        # Studio development
```

Routes are under `/api/v1`. The committed [`docs/openapi.json`](../openapi.json) is the contract to
generate a client from (the server also serves it at `/api/openapi.json`; there is no interactive
page, since the usual ones load scripts from a public CDN). After changing a route run
`mise exec -- uv run orss openapi --out docs/openapi.json`.

## Security

* Listens on 127.0.0.1 without authentication: whoever reaches the port controls the workspace.
* **Any other `--host` requires a token**, generated at each start and printed as a
  `http://.../?token=...` address. Opening it swaps the token for an `HttpOnly; SameSite=Strict`
  cookie; scripts may send `Authorization: Bearer <token>`. Every request, the Studio's files
  included, needs one of the two. The token is removed from the request before anything sees it
  and the access log is off. **The connection is plain HTTP**: use it on a trusted network or
  behind an encrypted tunnel. Clients must use a name given by `--host` or `--allow-host`.
* `Host` must be a loopback name or an allowed one (DNS rebinding).
* A request with an `Origin` other than the server's own or an `--allow-origin` one is refused, as
  is a cross-site or same-site browser request to `/api`. No CORS headers are ever sent, so a
  development server must **proxy** `/api` (and be listed with `--allow-origin`).
* Bodies must be `application/json` and at most 8 MiB.
* HTML pages carry a content security policy: scripts, styles and requests only from this server.

## Errors

Every failure is a `ServiceErrorInfo` (`code`, `message`, `issues`, `field_errors`, `valid`,
`details`); switch on `code`. 404 missing, 409 conflict (`details.current_revision_id` for
`revision_conflict`), 422 refused input (`issues[].path` for a bad document) and damaged or newer
stored data, 401, 403, 413 and 415 for the security checks, 500 ours, 503 `busy` or jobs storage.
A 500 message never says more than to read the server log. Schema, preset and example lookups are
in `orss.services.catalog`, so every interface gives the same codes.

A job that failed on a document carries its problems in `error.field_errors`: `path` is
`<document>:<path in it>` (`scene:/materials/roof`) and `code` the issue code. Only errors are
listed, at most 20. A job that found no room on the disk has the error code `disk_full`.

The run check (`GET /projects/{slug}/runs/{name}/check`) gives, for each of `qualities.preview` and
`qualities.full` that can run, the picture's `columns` and `rows` and the modelled time range
`time_s` to `time_max_s`.

`GET /sun-path?date=&latitude_deg=&longitude_deg=` gives the sun through a UTC day: zenith and
azimuth every ten minutes, `sunrise_utc`, `sunset_utc` and `polar` (`day`, `night` or null).

A save answers 409 `document_edited` when the document's file under `documents/` was edited by
hand; see the routes below and [projects.md](projects.md#hand-edits).

## Server information

`GET /info` gives the version, `materials_problem` (why no material spectra can be used, or null)
and `renderer`: whether a simulation can start. Ask it before offering to run one.

| `renderer` field | |
|---|---|
| `can_simulate` | true, false, or null while the server is still trying the renderer (ask again in a second) |
| `code` | when false: `renderer_missing` or `renderer_broken` (installed, but its import fails) |
| `message` | what is wrong and what to do; names no path on the server |
| `command` | the command that installs or reinstalls the renderer; it differs between a source checkout (`mise run setup`) and an installed ORSS |

```json
{"orss_version": "0.1.0.dev0", "api_version": "1", "materials_problem": null,
 "renderer": {"can_simulate": false, "code": "renderer_missing",
  "message": "No renderer is installed, so no simulation can run. Install it with: pip install 'embreex>=4.4.0.post1'",
  "command": "pip install 'embreex>=4.4.0.post1'"}}
```

`renderer_missing` is what an ORSS without Embree and Mitsuba answers. Embree comes with ORSS
where it has wheels; on Windows and Linux on ARM it does not. A renderer installed while the server runs is noticed; a broken one is tried once, so restart the
server after repairing it (`orss doctor` shows why the import fails). A job submitted all the same
fails with its own message.

## Documents

`PUT` saves (201 when it creates), `PATCH` patches; both take `base_revision` and `dry_run`.
`PATCH` and `restore` **require** `base_revision`: a revision, or an explicit `null` for "whatever
is current" (`PUT` without one only creates). An
invalid document is a 422, except in a dry run, which answers 200 with `valid: false` and
`issues`. See [projects.md](projects.md).

`PUT` with YAML text stores it as written, comments and layout included; `PATCH` changes only the
patched parts of the text; `GET` returns it exactly. `content` given as an object (or JSON text)
holds no comments. A comments-only `PUT` is a new revision with the same `content_hash`
([comments and layout](projects.md#comments-and-layout)).

## Run checks and hand edits

| Route (after `/projects/{slug}`) | Gives |
|---|---|
| `GET /runs/{name}/check` | summary, geometry problems (each object with its line in the scene), warnings, the same as text |
| `GET /runs/{name}/estimate` | seconds it is expected to take (`low_s`, `typical_s`, `high_s`), at preview and full quality |
| `GET /runs/{name}/bands` | every band of its sensor: id, centre and width in nm |
| `GET /runs/{name}/plan.png` | the plan from above; `ETag` changes with any revision it is drawn from |
| `GET /file-edits` | files under `documents/` that do not hold their document's current revision |
| `GET /documents/{kind}/{name}/file` | that file's difference, whether it can be taken in, and where discarding would leave it |
| `POST /documents/{kind}/{name}/file/take-in` | saves it as a revision; 422 if it does not validate |
| `POST /documents/{kind}/{name}/file/discard` | needs the `digest` seen (409 if the file changed since; 409 `hand_edit_not_discardable` if the text could not be kept) |

The check and the plan wait in the same queue as images (503 `busy` when it is full). Discard
saves a valid edit as a revision and then restores the previous one, so it stays in the history;
an edit that cannot be a revision is kept only under `revisions/objects/`, and `recovery` says
which.

## Job events

`GET /jobs/{job_id}/events` is a server-sent event stream. Each `status` event carries a
`JobStatus` and has its `change_counter` as id; the stream ends when the job does. `EventSource`
reconnects with `Last-Event-ID` and gets the current status if it changed, and 204 (stop) once it
has the final one. A `problem` event (an error body) means the job could not be read any more.
Call `close()` on a final state. Events are **snapshots**: states and progress between two of
them are not sent, and `log_tail` holds only the last lines. `GET /jobs/{job_id}/log?offset=`
reads the whole log: pass `next_offset` back until `complete`. At most 64 streams are open at once; browsers allow about six per
origin over HTTP/1.1, so open one only for jobs on screen and otherwise poll the job list.

## Live preview

While a `render.run` job works, the server has a picture of the whole frame.

| Route | Answer |
|---|---|
| `GET /projects/{slug}/jobs/{job_id}/preview` | JSON (`PreviewStatus`): `job_state`, `picture` and, for a live picture, `live` |
| `GET /projects/{slug}/jobs/{job_id}/preview.png` | the picture, with an `ETag` and `X-Orss-Preview-Version` (the live picture's `version`, so a page can match it to the tile map, or `final`); `If-None-Match` answers 304 |

Both also answer `HEAD`. Asking for the state, a `HEAD` or a 304 does not read the finished
quicklook; only sending its bytes does.

`picture` is `live` while the job runs (once something has been published), `final` once it has
succeeded (the same route then serves the product's `quicklook.png`, reduced as the live picture
is, so a page switches without a gap or a jump), and `none` otherwise: queued, not yet published, cancelled, failed,
`live_preview: false`, or a run so small that it is over before a picture would help (the
first pass would cost more than a tenth of it; a quick `preview` run has a smaller first pass, at
most 3 % of its light paths and no refinement, and none if that would be under 32 pixels a side). If a state or picture cannot be served, `message`
says why. `preview.png` answers 404 `preview_not_available` for `none`. A job of
another project, or an unknown id, is 404 `unknown_job`.

A `final` status names the finished product (`product_id`). If the live picture stops for a fault
of its own, its two files are taken back and the status is `none` while the job runs on.

A new picture counts as a change of the job, so it arrives as a `status` event of the job's event
stream; fetch the preview then. A client that reconnects just asks again, and so does one after a
server restart.

The live state says:

- `stage`: `coarse` (no tile finished), `rendering`, `finishing` (the product is being made);
- `tiles`, one per tile row by row, `coarse` or `finished`, with `tile_px`, `tile_columns`,
  `tile_rows` in pixels of the simulated image (`image_width` x `image_height`; the picture is
  `width` x `height`, at most 1024 a side);
- `tiles_done`/`tiles_total`, `samples_done`/`samples_total` (finished tiles), `preview_samples`
  (spent on the coarse picture);
- `noise`: the upper estimate of the relative standard error near 550 nm, if the run estimates
  noise; `seconds_left`: rough, with the finishing after the last tile, null until a tenth of the
  tiles are finished and while finishing; `quick`: a preview run; `white`: the stretch in use;
  `version`, `updated_utc`;
- `without_blur`: the live picture does not show the sensor's blur. The finished picture does, so
  it is less sharp. With blur the renderer also traces a margin, which the pictures leave out; the
  first tile of each row and column is narrower than `tile_px` by it.

Finished tiles use the quicklook's bands and gamma. Two things are only known at the end and are
estimated until then: the white level (the 99th percentile) and the light from the surroundings,
taken from the coarse pass unless the run gives `surroundings`.

## Products

A product is a Zarr store under a project's `outputs/`; its `product_id` is that path with `~`
for `/`. Pixel `(row, col)` has row 0 at the top and columns run to the right.

| Route (after `/projects/{slug}/products/{id}`) | Gives |
|---|---|
| (none) | layers, units, wavelengths, provenance, georeference |
| `/layers/{layer}/image.png` | see below |
| `/layers/{layer}/image.json` | what `image.png` with the same parameters shows |
| `/layers/{layer}/pixel?row&col` | spectrum, or the one value of a 2-D layer; missing values are null |
| `/layers/{layer}/region?row&col&rows&cols` | mean, population standard deviation and count per band |
| `/layers/{layer}/labels.png`, `/legend` | a label layer coloured by value; colours, counts and names |
| `/typed?row&col&rows&cols` | the share of a pixel or area that wears typed-in spectra, and which; null where the product does not say |
| `/picks` | up to three pixels on clearly different materials, to look at first; none without data |

**Images.** `band` (once or three times) or `wavelength_nm`, else true colour or grey. Stretch:
percentiles `p_low`, `p_high` (default 2 and 98, of what is shown), or fixed `lo` and `hi` in data
units (once, or once per channel), so that windows and products compare. `gamma`; `max_dim`; a
window `row`, `col`, `rows`, `cols` (default: the whole image; only its chunks are read). No-data
is transparent. `image.json` gives the limits used, the window and the image size.

**Flat images.** Without `p_low`, `p_high`, `lo` and `hi`, the range of a radiance or
reflectance layer is at least 5 % of the middle value and twenty standard errors of its
`radiance_noise_*nm` layer, shifted to stay between zero and the white of the run's quicklook
where that is recorded. `widened` in `image.json` (header `X-Orss-Widened`) says when. Limits and
percentiles that are given are used as they are.

**Picks.** The same pixels every time for one product. Labels are `material_id`, else the largest
`abundance`, `class_mask` or `instance_mask`; spectra are `surface_reflectance`, else radiance. The
largest surface comes first, then surfaces that differ most from those taken, large ones counting
for more. Each pixel has data, is lit, away from the others, among the purest of its surface and
well inside it. The search reads one chunk at a time and keeps every n-th pixel (about 66,000 of
them) in at most 60 bands; the answer is kept until the product changes, and searches take turns.
A product with no spectra gives none.

**What made it.** A run writes `provenance.extra.settings`: the names of its `scene`, `sensor` and
`air`, `typed_materials`, the materials whose spectra were typed in rather than measured, and
`typed_classes`, for each label class the typed-in ones it wears.
A run's result also gives `key_caveats`: each of `key_warnings` with a `code` and a `severity`
(`note` or `caution`), so that a viewer need not read the sentence to title it.
Products written before this have no `settings`.

**Order.** Products are listed newest first, by when their store was written.

**Pixel centres.** With downsample factor `f` (`downsample_factor`, header `X-Orss-Downsample`),
image pixel `(i, j)` covers source rows `row + i*f` to `row + i*f + f - 1` and is centred on
`row + i*f + (f - 1)/2` (columns likewise). The last block of a row or column may be partial: use
`rows` and `cols` from `image.json`, not `width * f`. Masks and labels are not averaged: the pixel
shows the source sample at offset `min(f, remaining) // 2` into its block.

**Labels.** A value's colour depends only on the value, and different classes get different
colours. Names come from the provenance, `extra["class_names"] = {"<layer>": {"<id>": "<name>"}}`,
which the writer of the layer (the render package) fills; without it `name` is null.

**Caching.** Images and label images have an `ETag` (the store's identity and the parameters) and
answer `If-None-Match` with 304. `Cache-Control` is `private, no-cache`, or `immutable` for the
products of a job that succeeded.

**Load.** Images, legends and region statistics run two at a time; up to 16 more wait, and beyond
that the answer is 503 `busy`. A waiting request whose client goes away is dropped, so abort
requests you no longer need.

Measured on a 1000 x 1000 x 200 float32 cube (`pytest -m slow tests/api -s`, on a loaded
8-core Mac): list 0.04 s, metadata 0.01 s, pixel 0.04 s, 100 x 100 region 0.08 s, whole-image
region 1.9 s, full-resolution true colour 1.7 s.

## 3D view of a scene

`GET /projects/{slug}/view3d` describes and `GET /projects/{slug}/view3d/model.glb` draws the
latest saved `?scene=<name>` or `?run=<name>` (one of the two); `texture` (64 to 2048, default
1024) is the longest side of the ground texture. It is for checking a scene by eye, not a
simulated image.

- The GLB is glTF 2.0, y up (`x` east, `y` up, `-z` north), in metres about
  `asset.extras.orss.origin_m` (so that 32-bit floats keep millimetres far from the scene's
  origin). Repeated objects use `EXT_mesh_gpu_instancing`. Node extras name `id`, `group`,
  `instance_id`, `class` and `material` (instanced nodes: a list, `instances`).
- The geometry is what the renderer traces: its primitives, its reader of mesh files and its
  path rules, the scatter expansion and the camera of the geometry checks.
- Colour is the reflectance spectrum under a 6504 K Planckian illuminant through the CIE 1931
  observer (the multi-lobe fit of Wyman, Sloan and Shirley, *JCGT* 2(2), 2013, within about 1 %
  of the peak of the tabulated functions), white-balanced so that reflectance 1 is white, in
  linear sRGB (IEC 61966-2-1). A spectrum must cover 400 to 700 nm, or the
  surface gets a magenta and black pattern and a reason.
- `class` and `library` spectra come from the server's material pack (`ORSS_MATERIAL_PACK`, or
  `ORSS_OPENSPECLIB_DIR` as in [running.md](running.md)), drawn with the renderer's seeding from
  the run's seed (0 for a scene without a run), so an object has the colour of the spectrum the
  run gives it. A class or id the pack lacks is magenta, with the reason. With no readable pack
  they are placeholder greys and `material_notice` says how to configure one. (Layered
  surfaces are coloured by the same rule.)
- The starter pack of `ORSS_OPENSPECLIB_DIR` is built in a separate process when `orss serve`
  starts, if it is not cached. A view that needs it waits, outside the image queue, and
  `GET /material-library` answers `{"building": true, "share": 0.4}` meanwhile.
- A test (`tests/services/scene3d/test_against_renderer.py`) casts the renderer's camera rays
  into the GLB and compares each object's base colour with the renderer's
  `surface_reflectance`: at most 0.008 in linear sRGB.
- Layered surfaces are baked from the weights of their layers; `textures` says the
  centimetres a texel covers.
- `detail=first` answers as soon as it can: unless the full view is at hand, layered surfaces
  are baked with a sixteenth of the texels and `coarse` is true. `detail=full` (the default)
  never is. Both have the same `revision`; the coarse one's `ETag` ends in `-first`.
- Baked textures and joined meshes are kept in the user's cache directory, named by what they
  are made from and by the code, so that a later view, also of another scene with the same
  surfaces or models, is quick. `ORSS_VIEW_CACHE` names another directory or `off`
  (`ORSS_TABLE_CACHE=off` turns it off too); `ORSS_VIEW_CACHE_MB` bounds its size (default
  300), the entries unused longest going first.
  On a car park of 3.5 million triangles the first picture took about 11 s with nothing kept
  and 4 s with a filled cache on a busy machine (one run each); about 6 s with nothing kept is expected
  on a quiet one, not verified.
- A mesh that cannot be read is an outlined box of its extent (`placeholder`), or, if the extent
  is unknown, not drawn (`drawn: false`, `size_m` null); `note` says why and what to do.
- The description and the GLB share an `ETag`, the view's `revision`; it changes when a document
  or a mesh file or the configured material pack does. Both answer `If-None-Match` with 304.
- Limits: 15 million triangles drawn (every copy), 6 million held (a repeated model counted
  once), 96 MB of GLB, 2048 px of texture. Beyond the first three the smallest and farthest
  objects are drawn as boxes (`simplified`, with a note); only what boxes cannot bring within
  the limits is refused with 422 `view_too_large`. Views are built in the same queue as images
  and kept in a cache in memory of at most 128 MB.
- The limits follow measurements in Chrome on an Apple M2, 1440 x 900, on a busy machine
  (median time of a frame; JavaScript heap):

  | Drawn | Held | GLB | Frame | Heap |
  | --- | --- | --- | --- | --- |
  | 2 M | 2 M | 13 MB | 9 ms | 63 MB |
  | 4 M | 4 M | 26 MB | 11 ms | 111 MB |
  | 8 M | 8 M | 50 MB | 17 ms | 210 MB |
  | 10 M | 1 M | 7 MB | 19 ms | 41 MB |
  | 20 M | 1 M | 7 MB | 34 ms | 43 MB |
  | 40 M | 1 M | 7 MB | 65 ms | 46 MB |

## Studio

The server serves `studio/dist` (or `--studio DIR`) at `/`, answering unknown paths with
`index.html` (served `no-cache`); without a build, or in an installed package, which carries
none, `/` says so.
