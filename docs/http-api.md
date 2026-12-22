# HTTP API

`orss.api` is a thin adapter over the service layer for **one workspace**; the Web Studio uses it.

```bash
mise exec -- uv run orss serve --workspace ./workspace            # http://127.0.0.1:8000
mise exec -- uv run orss serve --workspace ./workspace \
    --allow-origin http://localhost:5173 --test-operations        # Studio development
```

Routes are under `/api/v1`. The committed [`docs/openapi.json`](openapi.json) is the contract to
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

A save answers 409 `document_edited` when the document's file under `documents/` was edited by
hand; see the routes below and [projects.md](projects.md#hand-edits).

## Documents

`PUT` saves (201 when it creates), `PATCH` patches; both take `base_revision` and `dry_run`.
`PATCH` and `restore` **require** `base_revision`: a revision, or an explicit `null` for "whatever
is current" (`PUT` without one only creates). An
invalid document is a 422, except in a dry run, which answers 200 with `valid: false` and
`issues`. See [projects.md](projects.md).

## Run checks and hand edits

| Route (after `/projects/{slug}`) | Gives |
|---|---|
| `GET /runs/{name}/check` | summary, geometry problems (each object with its line in the scene), warnings, the same as text |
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
| `GET /projects/{slug}/jobs/{job_id}/preview.png` | the picture, with an `ETag`; `If-None-Match` answers 304 |

`picture` is `live` while the job runs (once something has been published), `final` once it has
succeeded (the same route then serves the product's `quicklook.png`, reduced as the live picture
is, so a page switches without a gap or a jump), and `none` otherwise: queued, not yet published, cancelled, failed, a quick `preview` run, or
`live_preview: false`. `preview.png` answers 404 `preview_not_available` for `none`. A job of
another project, or an unknown id, is 404 `unknown_job`.

A new picture counts as a change of the job, so it arrives as a `status` event of the job's event
stream; fetch the preview then. A client that reconnects just asks again, and so does one after a
server restart.

The live state says:

- `stage`: `coarse` (no tile finished), `rendering`, `assembling`;
- `tiles`, one per tile row by row, `coarse` or `finished`, with `tile_px`, `tile_columns`,
  `tile_rows` in pixels of the simulated image (`image_width` x `image_height`; the picture is
  `width` x `height`, at most 1024 a side);
- `tiles_done`/`tiles_total`, `samples_done`/`samples_total` (finished tiles), `preview_samples`
  (spent on the coarse picture);
- `noise`: the upper estimate of the relative standard error near 550 nm, if the run estimates
  noise; `seconds_left`: rough, null until the first tile; `white`: the stretch in use;
  `version`, `updated_utc`.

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

**Images.** `band` (once or three times) or `wavelength_nm`, else true colour or grey. Stretch:
percentiles `p_low`, `p_high` (default 2 and 98, of what is shown), or fixed `lo` and `hi` in data
units (once, or once per channel), so that windows and products compare. `gamma`; `max_dim`; a
window `row`, `col`, `rows`, `cols` (default: the whole image; only its chunks are read). No-data
is transparent. `image.json` gives the limits used, the window and the image size.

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

## Studio

The server serves `studio/dist` (or `--studio DIR`) at `/`, answering unknown paths with
`index.html` (served `no-cache`); without a build, or in an installed package, which carries
none, `/` says so.
