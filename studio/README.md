# ORSS Web Studio

The browser interface of ORSS: projects, documents, runs and an image viewer. It only talks to
the HTTP API (`docs/guides/http-api.md`); all behaviour lives in `orss.services`.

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
Simulate stage.

## Simulate

The picture of the running simulation fills the stage: the rough first pass, then the finished
tiles, fading in (not with reduced motion). Under it are the time left, the light paths per pixel
done and the noise, each only when the service states it, and one **Stop**. A stopped run keeps
nothing on the server; the last picture stays on screen, marked "Not saved", until the page is
reloaded. The log, ids and files of the run are behind its information mark. The picture is asked
for only when the job has changed and only while the page is visible; the job itself is asked
about by the page's one poll loop (`lib/poll.ts`). A quick run has the rough first pass and its
finished tiles, unless it is too small to show one.

A finished quick run offers **Full quality** beside **Look**, with its size and time range from the
run check, refused with the reason behind a mark. Look is the main button until that picture has
been opened in this browser (`simulate/opened.ts`). Only `checks/useSimulate` submits a run. Look
is there as soon as the finished picture is (`product_id`), whether or not the list of pictures can
be read. A live picture that stops is taken away with its figures. A run is "no longer there" only
when the server answers 404.

Earlier runs are a strip above the facts: a small picture, the time it was started (with the date if not today), and the settings by
which the listed runs differ ("Quick" always). Choosing one shows it, with scene, sensor, time and
air from its own record. A run that has ended can be removed there, after a question: its record
goes, its files stay. A failure for something a document names that is not there opens that
document; other failures lead to Set up.

`e2e/simulate.spec.ts` follows real renders, which needs Mitsuba and the OpenSpecLib release.

## Data

What is missing has one button, **Get data**, with the size: on the start page and wherever
something lacks it (spectra, the 3D view's colours, the measured sun, gas bands). One bar under
the top bar shows the fetch in every tab; the page updates by itself. **About** lists the data.
Size, licence and source are behind the information marks. No text names a command or a variable
(`src/dataTexts.test.ts`). `e2e/data.spec.ts` runs against a server with an empty home folder and
downloads from this computer only; its car park needs Mitsuba and the OpenSpecLib release.

A scene that lacks published 3D models (switched off by default) says **Get models**, on Set up
and in the run check; with data missing too it is one notice, one button and one bar. Mesh files
that no fetch can bring are only named; the 3D view marks "Models missing" and pins their places. `e2e/models.spec.ts` uses a made-up release of boxes
(`e2e/models_files.py`).

## 3D view

The 3D view (the **Set up** stage) draws a saved scene, or a run with its sensor's camera and sun, so that you
can check by eye that things are where, how big, which way up and what colour you meant. It is a
quick preview (sun and soft sky light, no atmosphere or sensor), not a simulated image. **Details** opens its tools and list. Click an
object, or choose it in the list, for its details and a link into the document; **3D view** in
the editor selects the object the cursor is in. Exposure 0 shows a level surface of reflectance 1
in full sun as white. It updates when a document is saved.
Measured materials need the material spectra; without them they are placeholder greys, marked
"Colours missing", with the button that gets them. Explanations are behind the
information buttons (hover, focus or tap; Escape closes). The first use of a release folder
builds the material library, which the page says while it lasts. A scene with more triangles than
the view draws quickly has its smallest and farthest objects as boxes, marked "N as boxes".
Surfaces with layers (worn asphalt, markings) first appear coarse, marked "Sharpening…", and
are replaced by full detail without moving the camera. A geometry check is one line; choosing it
outlines and frames what it names, and its information button has the advice. The first view of
a run is from outside with every object in frame; **From sensor** shows the run's camera.
On a car park of 3.5 million triangles with worn surfaces the first picture took about 11 s
with nothing kept and 4 s with the view cache filled, on a busy 8-core Apple machine
(load about 30, one run each). About 6 s with nothing kept is expected on a quiet one, but not verified.

It uses [three.js](https://threejs.org) 0.187 (MIT), chosen for its glTF loader with
instancing, orbit controls and picking; it is loaded only when the tab is opened, about 170 kB
compressed (670 kB unpacked).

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
| 3D     | arrows turn (Shift or top view: move) · + − zoom · R reset · T top · S from sensor · [ ] previous, next object · Esc deselect                          |

## Layout

`src/api` typed client, `src/editor` YAML editor, completion, merge and history, `src/viewer`
canvas, chart and CSV, `src/scene3d` the 3D view, `src/setup` the Set up stage (scene card
pictures and their credits in `src/setup/pictures`), `src/simulate` the Simulate stage, `src/pages`
the pages of the other stages, `src/frame` the rail, project menu and theme around them, `src/ui`
the design system (rules in `docs/development/design/README.md`; `pnpm dev` shows every part at
`/ui`), `e2e` Playwright
journeys.
