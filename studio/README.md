# ORSS Web Studio

The browser interface of ORSS: projects, documents, runs and an image viewer. It only talks to
the HTTP API (`docs/http-api.md`); all behaviour lives in `orss.services`.

## Use it

```bash
mise run setup && mise run studio-setup && mise run studio-build
mise exec -- uv run orss serve --workspace ~/orss-workspace   # then open http://127.0.0.1:8000
```

There is no renderer yet. To have something to look at, write a synthetic (not physical) cube
into an existing project:

```bash
mise exec -- uv run python studio/scripts/make_sample_products.py ~/orss-workspace/<project>
```

`--test-operations` on `orss serve` adds jobs that count and fail on purpose, for trying the
Runs page.

## Develop

`mise exec -- pnpm dev` (in `studio/`) serves with hot reload and proxies `/api` to
`http://127.0.0.1:8000` (`ORSS_API` changes it). `pnpm run api` regenerates the typed client from
`docs/openapi.json`. `mise run studio-check` and `mise run studio-e2e` are the checks; CI runs the
first when the Studio, the API description or the schemas change. The journeys need Google Chrome.

## Unsaved edits

Unsaved text is kept in the browser, per tab and per project (by the project's id). A tab only
changes its own draft. A draft left by a closed tab is offered on its document.

## Keys

| Where  | Keys                                                                                                                                                   |
| ------ | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Editor | Ctrl/⌘+S save · Ctrl+Space complete                                                                                                                    |
| Image  | arrows move the pixel cursor (Shift: 10) · Enter read, Shift+Enter add · R start a region · W A S D pan · + − zoom · 0 fit · 1 1:1 · I inspect · H pan |
| Chart  | ← → read values · Enter show that band                                                                                                                 |

## Layout

`src/api` typed client, `src/editor` YAML editor, completion, merge and history, `src/viewer`
canvas, chart and CSV, `src/pages` the four pages, `e2e` Playwright journeys.
