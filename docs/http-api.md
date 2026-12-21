# HTTP API

`orss.api` is a thin adapter over the service layer for **one workspace**; the Web Studio uses it.

```bash
mise exec -- uv run orss serve --workspace ./workspace            # http://127.0.0.1:8000
mise exec -- uv run orss serve --workspace ./workspace \
    --allow-origin http://localhost:5173 --test-operations        # Studio development
```

Routes are under `/api/v1`. Interactive documentation is at `/api/docs`. The committed
[`schemas/openapi.json`](../schemas/openapi.json) is the contract to generate a client from; after
changing a route run `mise exec -- uv run orss openapi --out schemas/openapi.json`.

## Security

There is no authentication: whoever reaches the port controls the workspace.

* Listens on 127.0.0.1. `--host` changes that and prints a warning; clients must then use a name
  given by `--host` or `--allow-host`.
* `Host` must be a loopback name or an allowed one (DNS rebinding).
* A request with an `Origin` other than the server's own or an `--allow-origin` one is refused, as
  is a cross-site or same-site browser request to `/api`. No CORS headers are ever sent, so a
  development server must **proxy** `/api` (and be listed with `--allow-origin`).
* Bodies must be `application/json` and at most 8 MiB.

## Errors

Every failure is a `ServiceErrorInfo` (`code`, `message`, `issues`, `field_errors`, `valid`,
`details`); switch on `code`. 404 missing, 409 conflict (`details.current_revision_id` for
`revision_conflict`), 422 refused input (`issues[].path` for a bad document), 403, 413 and 415 for
the security checks, 500 ours, 503 jobs storage. A 5xx message never says more than to read the
server log.

## Documents

`PUT` saves (201 when it creates), `PATCH` patches; both take `base_revision` and `dry_run`. An
invalid document is a 422, except in a dry run, which answers 200 with `valid: false` and
`issues`. See [projects.md](projects.md).

## Job events

`GET /jobs/{job_id}/events` is a server-sent event stream. Each `status` event carries a
`JobStatus` and has its `change_counter` as id; the stream ends when the job does. `EventSource`
reconnects with `Last-Event-ID` and gets the current status if it changed, and 204 (stop) once it
has the final one. A `problem` event (an error body) means the job could not be read any more.
Call `close()` on a final state. At most 64 streams are open at once; browsers allow about six per
origin over HTTP/1.1, so open one only for jobs on screen and otherwise poll the job list.

## Products

A product is a Zarr store under a project's `outputs/`; its `product_id` is that path with `~`
for `/`. Pixel `(row, col)` has row 0 at the top.

| Route (after `/projects/{slug}/products/{id}`) | Gives |
|---|---|
| (none) | layers, units, wavelengths, provenance, georeference |
| `/layers/{layer}/image.png` | `band` (once or three times) or `wavelength_nm`, else true colour or grey; stretch `p_low`, `p_high` (percentiles, default 2 and 98), `gamma`, `max_dim`. No-data is transparent |
| `/layers/{layer}/pixel?row&col` | spectrum; missing values are null |
| `/layers/{layer}/region?row&col&rows&cols` | mean, population standard deviation and count per band |
| `/layers/{layer}/labels.png`, `/legend` | a label layer coloured by value, and the colours |

The image headers state what was drawn: `X-Orss-Bands`, `X-Orss-Wavelengths-Nm`,
`X-Orss-Stretch` (`[lo, hi]` in data units per channel) and `X-Orss-Downsample` (multiply image
coordinates by it to get pixel coordinates).

Measured on a 1000 x 1000 x 200 float32 cube (`pytest -m slow tests/api -s`, on a loaded
8-core Mac): list 0.04 s, metadata 0.01 s, pixel 0.04 s, 100 x 100 region 0.08 s, whole-image
region 1.9 s, full-resolution true colour 1.7 s.

## Studio

The server serves `studio/dist` (or `--studio DIR`) at `/`, answering unknown paths with
`index.html`; without a build, `/` says so.
