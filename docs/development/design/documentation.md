# Documentation: audit, structure, figures and packages (WP-2.17)

For the two writers of WP-2.17a to d. It says what is wrong today, what the documentation becomes, how a page and a figure look, and who writes what. Places are given as page and line at commit `d10af232`.

**Already done here:** the README, the [navigation](../../../website/nav.yml) with every planned page in its place, the script for the figures with three finished ones, and the tests that hold the shape (`tests/test_docs.py`, `tests/test_plots.py`). Nobody needs to edit the navigation: a page appears when its file exists.

## 1. Four newcomers

Each followed only the text, with the real program, an empty home folder and no window. No download was made: the `data-v1` files were imported from disk, and a local copy of the models stood in for fetched ones.

### A student who has never used a terminal

| Where | What happens |
|---|---|
| README 18 | Three big download buttons, then "there is no release yet". The only way is git, mise and six commands. Nothing says what a terminal is or how to open one |
| `getting-started.md` 9 to 11 | *Workspace*, *project* and *material pack* are explained before anything has been seen |
| `getting-started.md` 30 to 52 | Step 2 offers the easy way in one line, then twenty lines on fetching 148 MB by hand and checking them with `shasum` |
| `getting-started.md` 64 | "Press **Open image**". The button is called **Look** |
| `getting-started.md` 70 | "**Limits of this picture**". The heading is **Caveats** |
| Whole site | No page says what a band, a digital number or radiance is |

The Studio itself was easy: example, **Get models**, **Simulate**, picture after 65 seconds.

### An engineer who wants 1,000 labelled chips by tonight

| Where | What happens |
|---|---|
| `datasets.md` 1 to 169 | 2,000 words on draws and splits before the first command, at line 170 |
| `datasets.md` 172 to 174 | Four `export` lines to fill in. None is needed: the program finds the files itself |
| `datasets.md` 429 | The answer to "by tonight?" is in the last third: 100 chips take 2 to 4 processor hours, so 1,000 take 20 to 40. With eight cores that is a night only if nothing else runs |
| `orss dataset plan` | Says how many gigabytes, not how long |
| `datasets.md` 170 to 185 | Does not say that the build stops until the 3D models are fetched (227 MB for the default set) |
| `datasets.md` 437 to 444 | "May I train on it and publish?" is answered last, and the answer is: not decided |

### A scientist who asks whether the numbers can be trusted

| Where | What happens |
|---|---|
| `science/README.md` 85 to 100 | The answer is the last section of a page about equations, and there is no page with that name |
| `science/README.md` 23, 45, 47 | Three statements about what ORSS does are out of date (audit below), on the page meant to earn trust |
| `l1-report.md` | 27 tests pass, with settings, but no sentence for a reader on how large the largest deviation is |
| `running.md` 412 to 435 | The honest list of limits is at the end of a 5,200-word page on the command line |

What earned trust was the program: each run ends with **Before you rely on this picture**. No page says so.

### Someone who drives ORSS through a language model

| Where | What happens |
|---|---|
| `mcp.md` 1 to 56 | How to start the server, and its security, before what one would say to the model |
| `mcp.md` 30, 43 | `/path/to/repo/.venv/bin/orss`: a path to work out, with no way to test it |
| `mcp.md` 139 to 163 | The worked example is a list of tool calls. It has no sentence that a person would type |
| `mcp.md` 54, 66 | Two statements out of date (audit below) |
| After the first picture | A car park of 20 bays under Sentinel-2 fills a handful of pixels. ORSS warns; no page explains which sensor fits which thing |

The tools worked from start to end: create a project, make a scene, write a run, check, estimate, run, look.

## 2. Audit

"Fact" was checked in the code or by running it. The last column is the package that corrects it. README lines are of the old README; those are corrected already.

### Wrong or out of date

| Place | Says | Fact | Fix |
|---|---|---|---|
| README 34 | Presets: Sentinel-2A, 2B, 2C, Landsat 8 and a spectrometer | Also Dragonette-001 to 005, WorldView Legion and SEEING 230 (`orss presets`) | done |
| README 38 | No glossy surfaces | Glass and bare metal are rendered from a scene file; glossy paint is not (`specs.md` 480) | done |
| README 38 | No single command builds a dataset | `orss dataset build` | done |
| `getting-started.md` 64, 70 | **Open image**, **Limits of this picture** | **Look**, **Caveats** | a |
| `getting-started.md` 77 | `export ORSS_OPENSPECLIB_DIR=…` | Not needed: found by itself, or fetched | a |
| `getting-started.md` 102 to 106 | Grass 0.0173, 0.0364, 0.0241, 0.0717, 0.1105 | Now 0.0212, 0.0353, 0.0306, 0.0537, 0.0778: measured sun, gas and real models are the default | a |
| `getting-started.md` 162 | Smooth because there is no gas absorption; link to a README heading that is gone | Gas is on when its table is there: the 760 nm band now shows the dip of oxygen | a |
| `home.md` 27 | Not yet on Windows | The test suite passes on Windows; no person has tried it (`running.md` 383) | a |
| `studio.md` 27 to 29 | The car park needs OpenSpecLib in `data/openspeclib/` | A button in the Studio fetches 22 MB, or `orss data get` | b |
| `studio.md` 119, 120 | Spectra come from three places | Four: the fetched `data-v1` files too | b |
| `osm.md` 88, `terrain.md` 84 | Set `ORSS_OPENSPECLIB_DIR` | `orss data get` | b |
| `mcp.md` 54 | Looks for no other data by itself | It also finds the measured sun and the gas table, and says so | b |
| `mcp.md` 66 | `new_scene`: a car park or lawn | Also `pool` and `container_terminal` | b |
| `running.md` 25 | Without the models' repository, simple shapes | The published models are on by default and fetched on demand | b |
| `running.md` 415 to 417 | Gas only with a table named; the sun is synthetic unless given | Both are found by themselves once fetched (same page, 17 to 27) | b |
| `http-api.md` 201 to 235 | "Other routes" | Lacks `/data/fetch`, `/models/simple-shapes`, `/studio/hello`, `/studio/quit` | b |
| `recipes.md` 7, 64 to 66 | Works without a library, with boxes and spheres | Published models are the default (same page, 154); simple shapes with `ORSS_PUBLISHED_MODELS=off` | d |
| `recipes.md` 472 | The building is always a box | The recipe places library buildings (same page, 151) | d |
| `recipes.md` 474 | Nothing clusters spots or fades a path | Both exist (`specs.md` 561, 565) and the recipes use `fade_m` | d |
| `datasets.md` 122 | `category_id` 1 | 1 to 5: vehicle, container, ship, crane, truck (`factory/labels.py`) | d |
| `datasets.md` 172 to 174 | Four `export` lines | Not needed | d |
| `datasets.md` 189 to 192 | Without variables: black-body sun, no gas | Found by itself once fetched | d |
| `specs.md` 346 to 358 | Table of scene fields | Lacks `water` and `details` | d |
| `specs.md` 360 | Fields of an object | Lacks `detail` | d |
| `science/README.md` 23 | A scene file cannot use glass or metal | It can | d |
| `science/README.md` 45, `l1-report.md` 9 | A gas table that you build from HITRAN | It comes with ORSS or `orss data get`; building one is a choice. The report is generated: change its text in `validation/` | d |
| `science/README.md` 47 | The sun is a black body unless you give a spectrum | The measured TSIS-1 spectrum is used once it is there | d |
| `science/README.md` | (nothing on water) | Flat, clear water over a bottom is computed (`physics/water.md`) | d |
| `examples/README.md` 15, 22 | Needs `--pack` | Found by itself once fetched; the run was tried | d |
| `examples/README.md` 31 | Real sensors' presets have no aperture | True of Sentinel-2, Landsat and Legion; Dragonette, SEEING 230 and the generic one have one | d |
| Navigation | (no water page under Science) | `science/physics/water.md` existed but could not be reached | done |

`terrain.md` 104 (no terrain in the 3D view) and `osm.md` 126 (no Studio button, route or tool) were checked and are still true.

### Said twice or more

| What | Where now | One home |
|---|---|---|
| Installing from source | README, `getting-started.md` 13, `studio.md` 14, CONTRIBUTING | `guides/install.md`; the README keeps its block, CONTRIBUTING adds only what developers need |
| "Port 8000 taken?", "Studio has not been built" | `studio.md` 24 and again 31 | `guides/troubleshooting.md` |
| Fetching spectra by hand | `getting-started.md` 34 to 52, `data.md`, `running.md` 76 | `data.md` |
| Which file is found first | `running.md` 15, `data.md` 57, `mcp.md` 50, `studio.md` 117 | `running.md` 15; the others link |
| What is not modelled | README, `science/README.md`, `running.md` 412, `water.md` 65 | `science/trust.md`, with a link from each |
| Licences of the data | README, `data.md`, `materials.md` | `data.md` |
| Making licence notices | `studio.md` 6 to 12 | CONTRIBUTING. It is the first thing the Studio's guide says, and no user needs it |

## 3. Structure

### Rules

1. **By what people want to do.** Five sections for readers: Start here, Learn, How to, Reference, Science. Development stays last.
2. **Addresses are a promise.** No existing file moves, so no redirect is needed: links on the site, on GitHub, in the program's help and in the tests go on working, and the branches that are changing water, terrain and recipes merge without conflict. New ideas go in `docs/learn/`, new tasks in `docs/guides/`. The folder says nothing to a reader; the navigation does.
3. **Long pages become reference.** `running.md`, `specs.md`, `recipes.md`, `datasets.md`, `products.md`, `mcp.md`, `projects.md`, `jobs.md` and `http-api.md` stay whole. Beside them comes a short page for the task, which links to the section that has the rest. Move nothing out of a reference page; correct it, and take out what a task page now says better.
4. **Shape of a page** in Start here, Learn and How to, checked by `tests/test_docs.py`:
   - the title, in the words a person would search for;
   - `**At the end:** ` and one sentence on what the reader will have or know;
   - the text, at most 1,200 words (code, comments and folded `<details>` do not count);
   - `**Next:** ` and one link, as the last line.
5. **Few words, details on request.** The shortest way comes first. What only some need goes into `<details>` or a link. A new word is explained where it first appears, in one clause, and linked to the glossary.
6. **What a page shows is run.** Commands with an output are marked blocks (see `tests/test_guides.py`), so that a stale number fails a test.
7. **No claim the program does not keep.** Names of buttons are copied from the Studio, and every "not yet" has one home, `science/trust.md`.

Plain English for readers whose first language may be another: short sentences, no idioms, no marketing words, "you" and the present tense.

### Pages

Length is a target in words. "New" pages do not exist yet. Next is the page the last line links to.

**Start here**

| Page | At the end the reader | Length | From | Next |
|---|---|---|---|---|
| Home (`website/home.md`) | knows what ORSS is and has clicked one of four ways in | 250 | itself; correct line 27; the four ways become First image, Learn, Training images, Can I trust it | |
| What ORSS does (new, `guides/what-orss-does.md`) | can say what goes in, what comes out, and what ORSS cannot do | 500 | `science/README.md` 1 to 20, `running.md` 205 to 242 | Install |
| Install ORSS (new, `guides/install.md`) | has the Studio open in the browser | 700 | `getting-started.md` 13 to 30, `running.md` 47 to 75 and 383 to 411. By system; how to open a terminal on each; what each command does in one clause; honest that a download comes later | First image |
| Your first image (`guides/getting-started.md`) | has a simulated car park and the spectrum of its grass | 700 | itself, step 3, in the Studio only. Steps 4 to 6 go to `command-line.md` and `own-sensor.md` | Which sensor |
| Which sensor, pixel size and quality do I need? (new, `guides/choose.md`) | has a preset, a pixel size and a quality for their question | 800 | `sensors.md` 1 to 24, `running.md` 145 to 204 and 282 to 324, `datasets.md` 354 to 436. A table "to see X you need Y"; Quick or Full; how long | From sunlight to a number |
| Opening ORSS on a Mac (`guides/mac-app.md`) | has ORSS open on a Mac | 350 | itself | First image |
| Every page (`docs/README.md`) | finds a page | 300 | one line for each page, in the order of the navigation | |

**Learn** (all new, in `docs/learn/`; every page has a figure and ends with "Try it", one thing to change in the Studio)

| Page | At the end the reader knows | Length | From | Next |
|---|---|---|---|---|
| From sunlight to a number (`learn/sunlight-to-number.md`) | the way of the light, and what radiance, reflectance and digital number are | 700 | `science/README.md` 5 to 44 | Reflectance |
| Reflectance spectra (`learn/reflectance.md`) | why grass, asphalt, paint and water differ, and where ORSS's spectra come from | 600 | `materials.md`, introduction | Bands |
| Spectral bands (`learn/spectral-bands.md`) | what a band is, and why two sensors disagree about one lawn | 600 | `sensors.md`, `specs.md` 166 to 243 | Haze and gas |
| Haze and gas: the atmosphere (`learn/haze-and-gas.md`) | what the air takes away and what it adds | 600 | `science/README.md` 33 to 48 | Pixels |
| Pixel size, mixed pixels and blur (`learn/pixels.md`) | what survives at 1, 5 and 10 m | 700 | `science/README.md` 66 to 82 | Sun |
| Sun height and shadows (`learn/sun-and-shadow.md`) | what time of day does to a picture | 500 | `getting-started.md` 112 to 134 | Noise |
| Noise (`learn/noise.md`) | the sensor's noise from the simulator's, and what more samples buy | 700 | `running.md` 282 to 324 | Water |
| Water depth and colour (`learn/water-colour.md`) | why shallow water is turquoise and deep water dark | 500 | `guides/water.md` 41 to 55 | Labels |
| Labels, masks and abundance (`learn/labels.md`) | which label suits which task | 600 | `products.md` 40 to 51, `datasets.md` 81 to 169 | Glossary |
| Glossary (`learn/glossary.md`) | any word on the site, in one or two sentences | 1000 | the "Words used here" of every guide; at least the words listed below | How to |

Glossary, at least: abundance, aerosol optical depth, albedo, aperture, at-sensor, band, chip, digital number, FWHM, GSD, instance mask, irradiance, job, layer, MCP, mixed pixel, MTF, nadir, off-nadir, panchromatic, path radiance, preset, project, quick and full, radiance, reflectance, render, run, samples per pixel, scene, seed, semantic class, SNR, spectrum, SWIR, TOA reflectance, transmittance, VNIR, workspace, zenith angle.

**How to** (one task a page)

| Page | At the end the reader has | Length | From | Next |
|---|---|---|---|---|
| Overview (`guides/README.md`) | the page for their task | 250 | itself, in the order of the navigation | |
| Use the Studio (`guides/studio.md`) | taken a scene through all stages of the Studio | 1100 | itself, without 6 to 12 and 27 to 33; the one-command start first | Make a scene |
| Generate a car park, lawn, pool or terminal (new, `guides/make-a-scene.md`) | a scene of their own from a few numbers | 900 | `recipes.md` 1 to 61, 154 to 228 | Own model |
| Use your own 3D model (new, `guides/own-model.md`) | a model file of theirs standing in a scene, with a material | 700 | `specs.md` 383 to 397 and 596 to 609 (.obj, .ply, .gltf and .glb load) | Water |
| Put water in a scene (`guides/water.md`) | a pool or a pond, and knows its limits | 900 | itself | OpenStreetMap |
| Rebuild a place from OpenStreetMap (`guides/osm.md`) | roads and buildings of a real place, credited | 1100 | itself; 132 on into `<details>` | Terrain |
| Put a scene on real terrain (`guides/terrain.md`) | a scene that follows an elevation file | 700 | itself | Own sensor |
| Describe your own sensor (new, `guides/own-sensor.md`) | a sensor file with their bands and pixel size, checked | 900 | `getting-started.md` 135 to 162, `specs.md` 166 to 243 | Command line |
| Run from the command line (new, `guides/command-line.md`) | the same image from one command, and its files | 900 | `getting-started.md` 72 to 134, `running.md` 1 to 14 and 205 to 242 | Large images |
| Make very large images (new, `guides/large-images.md`) | an image larger than memory | 600 | `running.md` 145 to 204 | Read the results |
| Read the results in Python (new, `guides/read-results.md`) | one pixel's spectrum, a mask and a GeoTIFF or ENVI file | 800 | `products.md` 5 to 185, `running.md` 250 to 281 | Training images |
| Make training images (new, `guides/training-images.md`) | 1,000 labelled chips, or knows how long that takes | 1000 | `datasets.md` 170 to 261, 354 to 445. Time, disk and licence come first; then 3 chips, then the set | Language model |
| Use ORSS from a language model (new, `guides/language-model.md`) | a model that makes and shows an image | 800 | `mcp.md` 7 to 56, 139 to 163. A sentence to type first, then the setup, then what the model does | Data |
| Get data and 3D models (`guides/data.md`) | everything a scene needs | 700 | itself; add models; 40 to 55 into `<details>` | Fix a problem |
| Fix a problem (new, `guides/troubleshooting.md`) | the cause and the way out | 900 | `studio.md` 24 to 33, `jobs.md` 202 to 214, `running.md` 383 to 411. Headings are the messages the program shows | Every page |

**Reference** (no limit on length; each starts with one sentence on what it lists, and a link to its task page): `running.md`, `specs.md`, `sensors.md`, `recipes.md`, `datasets.md`, `products.md`, `projects.md`, `jobs.md`, `mcp.md`, `http-api.md`, `openapi.json`, `error-codes.md` (generated).

**Science**: Can I trust the numbers? (new, `science/trust.md`, 900 words: what is tested and against what, how large the deviations are, what is not tested, what limits one picture, how to read **Before you rely on this picture**; from `science/README.md` 85 to 100 and `running.md` 412 to 435; next `science/README.md`), then the present pages.

**Development**: unchanged. It is reached from the last tab, from Contributing in the README and from Every page.

### What is coming in other branches

| Coming | Goes to |
|---|---|
| Scattering water | `learn/water-colour.md` (the figure gains murky water), `guides/water.md` |
| Open ground, tree placement by ground layer | `recipes.md`, one section in `guides/make-a-scene.md` |
| Atmosphere profiles | `specs.md`, one line in `learn/haze-and-gas.md` |
| Terrain files of users | `guides/terrain.md` |
| The Datasets page of the Studio | `guides/training-images.md`: its steps come first, the command line second |
| New pictures | their author replaces them; writers leave every picture that is not in `docs/images/learn/` alone |
| Synthetic against real Sentinel-2 | `science/trust.md`. "No image has been compared" is then wrong in README, `home.md`, `trust.md` and `science/README.md` |
| First release | README, `home.md`, `guides/install.md` ([releases.md](../releases.md)) |

## 4. Figures

Fifteen. All numbers come from ORSS. The first three are finished and are the models: `bands` for a chart, `air` for two panels, `pixel-size` for simulated pictures.

| Name | Question it answers | What is drawn | Computed with | Page |
|---|---|---|---|---|
| **`bands`** (done) | Why do two satellites give different numbers for the same grass? | A measured lawn under the bands of Sentinel-2A, WorldView Legion and Dragonette-004; a dot for what each band records | `band_set_from_spec` on the presets, a spectrum of the pack | `learn/spectral-bands.md` |
| **`air`** (done) | What does the air do to the light on its way to a satellite? | Above, the light that passes; below, the light the air adds; clear and hazy | `resolve_atmosphere`, gas table, measured sun | `learn/haze-and-gas.md` |
| **`pixel-size`** (done) | What can I still see when the pixels get larger? | One car park in pixels of 0.25, 1.25, 5 and 10 m, and what one 10 m pixel holds | a run of the car park recipe; larger pixels are means of its radiance | `learn/pixels.md` |
| `light-path` | Where does the number in a pixel come from? | Sentinel-2's red band over grass, step by step as bars: sun, at the ground, reflected, at the sensor, plus the air's own light; then electrons and digital number for a sensor with an aperture | `AtmosphereTables`, `band_radiance`, `signal_electrons` | `learn/sunlight-to-number.md` |
| `radiance-reflectance` | Why is there reflectance as well as radiance? | The same grass at 10:30 and 17:00: two radiance curves, one reflectance curve | `resolve_atmosphere` at two sun heights | `learn/sunlight-to-number.md` |
| `spectra` | How can a sensor tell grass from green paint? | Reflectance of grass, asphalt, a painted metal and water, 400 to 2500 nm, with the visible range marked | material pack; water from `orss.render.water_column` | `learn/reflectance.md` |
| `blur` | Why are edges soft in a sharp image? | A white line on asphalt as a row of pixels, without blur and with that of two presets | `orss.instrument.psf` | `learn/pixels.md` |
| `sun-height` | What does the time of day change? | One tree and one car at three sun heights (pictures), and the light on flat ground over a day (curve) | three runs; `solar_position`, `resolve_atmosphere` | `learn/sun-and-shadow.md` |
| `sensor-noise` | When is an image too dark to trust? | Signal-to-noise against radiance, with the parts from light, reading and rounding | `analytic_snr` for Dragonette-004 | `learn/noise.md` |
| `samples` | What do more samples buy? | A shadow edge at 8, 32, 128 and 512 samples, and the noise falling with them | four runs with independent seeds | `learn/noise.md` |
| `quick-full` | When is Quick good enough? | The same crop in Quick and Full, each with its time | two runs of the car park | `guides/choose.md` |
| `see-what` | Which sensor can see a car? | Every preset's pixel size on a line from 0.1 to 60 m, and on the same line a white line, a car, a lorry, a house and a field | the presets; sizes of the models in the library | `guides/choose.md` |
| `water-depth` | Why does deep water look dark? | Sand under 0, 1, 3 and 10 m of clear water: spectra, with a patch of the colour of each | `orss.render.water_column` | `learn/water-colour.md` |
| `labels` | What does ORSS know about each pixel? | One crop four times: picture, class, share of asphalt, shadow | one run of the car park | `learn/labels.md` |
| `known-answers` | How far off are the tests with known answers? | One dot for each of the 27 tests: deviation over its allowed deviation | the numbers behind `l1-report.md` | `science/trust.md` |

### Style

The frame, `scripts/plot_figures/_frame.py`, holds all of it; a figure cannot choose another colour or a smaller size without failing a test.

- **Size.** 480 units wide, as high as needed, at most about 620. A phone 390 pixels wide shows it at about 350, where the smallest text (15 units) is 11 pixels.
- **Light and dark**, both on the brand's own background, so the page's colour does not matter: `#f6f6f6` and `#171717`. Ink, muted ink and hairlines are the [brand's](../../assets/brand/README.md).
- **Colours.** One series: the accent (`#4d6b00`, on dark `#b9d65c`). Two or three: the Studio's three, blue, orange and purple, in the frame's order. A fourth is ink. The accent is never beside orange: red-green colour-blind readers cannot tell them apart.
- **Never by colour alone.** Each series also has a dash pattern or its name beside it. Text is ink, never coloured.
- **One unit for each axis**, and never two vertical axes in one panel: use two panels. The y axis is named in the panel's heading, not sideways.
- **In words of a newcomer.** "Light the air adds", not "path reflectance". The exact quantity goes in the caption.
- **No title in the picture.** The page asks the question above it.

### Making one

One module for each figure in `scripts/plot_figures/`, found by itself: `compute` runs ORSS and returns numbers, `draw` turns them into a picture. The numbers are committed as `docs/images/learn/numbers/NAME.json`, so CI redraws and compares without data or a renderer, and a reader can check them.

```bash
mise exec -- uv run python scripts/plots.py NAME --compute   # run ORSS, then draw
mise exec -- uv run python scripts/plots.py NAME             # draw again after a change to draw()
mise exec -- uv run python scripts/plots.py --check
```

On the page, with the figure's `alt` and, where it has one, its `credit` under the caption. `scripts/site.py` turns this into the pair the site's theme button needs:

```html
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/learn/bands-dark.svg">
  <img src="../images/learn/bands-light.svg" alt="The measured reflectance of a lawn …">
</picture>
```

`tests/test_plots.py` checks for every figure: redrawn, it is the committed one to 0.2 units; no text is under 15 units, cut off or on other text (widths are estimated, so also look at it); only the frame's colours; the page has both variants and the credit. Add one test of meaning against something outside ORSS, as `test_the_air_figure_agrees_with_published_optical_depths` does. Then look at it at 350 pixels, in both variants.

## 5. Packages

Two writers at the same time: the first does a then b, the second c then d. No file is in two packages of different writers. Both branch from the commit of this document.

### WP-2.17a Start here (first writer, about half a day)

**Files:** `website/home.md`, `docs/README.md`, `docs/guides/`: `README.md`, `what-orss-does.md`, `install.md`, `getting-started.md`, `mac-app.md`; the README only to add links to new pages; `PENDING` in `tests/test_docs.py`.

**Done when**
1. The two pages marked WP-2.17a are gone from `PENDING`, and `tests/test_docs.py` passes.
2. Every audit row marked a is corrected.
3. *The student's task:* someone, or an agent told to use only the text, goes from an empty folder to a simulated picture and the value of a grass pixel, following Install and First image, and reports each place where they stopped. Nothing they stopped at is left. A terminal is explained before the first command.
4. Every button and heading named in First image is in the Studio's source (a test greps `studio/src` for each bold name).
5. Anchors that disappeared (`getting-started.md#1-install`, `#2-get-the-spectra`) are linked from nowhere: `mise run site` passes. If `osm.md`, `terrain.md` or `studio.md` still link to them, correct those links here; package b rewrites these pages later.

### WP-2.17b How to (first writer, about a day)

**Files:** `docs/guides/`: `studio.md`, `make-a-scene.md`, `own-model.md`, `water.md`, `osm.md`, `terrain.md`, `own-sensor.md`, `command-line.md`, `large-images.md`, `read-results.md`, `training-images.md`, `language-model.md`, `data.md`, `troubleshooting.md`, and the corrections in `running.md`, `mcp.md`, `http-api.md`, `jobs.md`, `projects.md`; `CONTRIBUTING.md` (the notices); `tests/test_guides.py`; `PENDING`.

**Done when**
1. `PENDING` is empty and `tests/test_docs.py` passes.
2. Every audit row marked b is corrected.
3. `own-sensor.md`, `command-line.md` and `read-results.md` are in `PAGES` of `tests/test_guides.py`: their commands run and their output is compared.
4. *The engineer's task:* from `training-images.md` alone, 3 chips are built and checked, and the page has said beforehand how long 1,000 take on 8 cores, how much disk they need, and what may be done with them.
5. *The model user's task:* from `language-model.md` alone, a server is connected, and the sentence on the page leads to a picture. Try it over stdio with a small client if no model is at hand, and say which was done.
6. `git diff` of the reference pages takes out only what this document lists.

### WP-2.17c Learn, first half (second writer, about a day)

**Files:** `docs/learn/`: `sunlight-to-number.md`, `reflectance.md`, `spectral-bands.md`, `haze-and-gas.md`, `pixels.md`, `glossary.md`; the figures `light-path`, `radiance-reflectance`, `spectra`, `blur` in `scripts/plot_figures/` and `docs/images/learn/`; `tests/test_plots.py`.

**Done when**
1. Six pages exist and `tests/test_docs.py` and `tests/test_plots.py` pass; seven figures are on their pages.
2. Each new figure has a test of meaning with a source outside ORSS.
3. The glossary has at least the words listed above, sorted, each with a heading of its own to link to (tested); the pages link a word at its first use.
4. Reading order: no page uses a glossary word that neither it nor an earlier page explains or links (a script in the test lists first uses; exceptions are named in it).
5. Every sentence with a number says where it can be seen in the figure or cites its source.

### WP-2.17d Learn, second half, trust and reference (second writer, about a day)

**Files:** `docs/learn/`: `sun-and-shadow.md`, `noise.md`, `water-colour.md`, `labels.md`; `docs/guides/choose.md`; `docs/science/trust.md`, `docs/science/README.md`; the corrections in `specs.md`, `recipes.md`, `datasets.md`, `products.md`, `sensors.md`, `examples/README.md` and the generator of `l1-report.md`; the figures `sun-height`, `sensor-noise`, `samples`, `quick-full`, `see-what`, `water-depth`, `labels`, `known-answers`; `tests/test_plots.py`.

**Done when**
1. Six new pages exist; both test files pass; fifteen figures are on their pages.
2. Every audit row marked d is corrected; `tests/services/specs/test_examples.py`, `tests/io/test_preservation.py` and `tests/factory/test_terminal_labels.py` pass.
3. The table of scene fields in `specs.md` names every field of `SceneSpec` and of an object (tested against the models, so that it cannot fall behind again).
4. *The scientist's task:* from `trust.md` alone, a reader can say what was tested and against what, the largest deviation, what was never tested, and which three things most limit their own picture.
5. `choose.md` answers for a car, a tree, a field, a ship and a swimming pool: preset, pixel size, quality, minutes. Times are measured and say on which computer.

### For all four

`mise run test-docs`, `mise run site` and `mise run lint` pass. No picture outside `docs/images/learn/` is changed. No page is moved or removed. The report names what was run and what was only read.

**Order of merging:** a, c, b, d. a and c do not touch each other. If b or d finds that another branch has changed a page, that branch's facts win and this structure stays.

## 6. Found in the program

Not for the writers; for the owner to place.

1. **The guide that language models read is out of date** (`src/orss/mcp/content.py`): it says that layered surfaces cannot be rendered, that ground is flat only and that meshes must be primitives, and leaves `new_scene` out of the workflow.
2. **`orss dataset plan` gives no time.** The MCP tool of the same name does.
3. **`orss dataset plan` prints 42 model names to copy**, where one command for "the models of this dataset" would do.
4. **`orss doctor` contradicts `orss run`.** It says that spectra are missing while a run finds them, and suggests variables instead of `orss data get`. `orss serve` likewise says "no spectra" while it uses the fetched pack.
5. **Every user of a checkout without Rust reads** "the Rust core (orss-core) is not installed … slower" on each run.
6. **Help and dataset cards name `docs/guides/….md`**, which a download does not hold. An address on the site would work everywhere.
7. **`orss data list` leaves out the 3D models**, the largest thing it fetches.
8. **Two of the examples are always refused** (`car_park`, `field_spectrometer`), because no published pack has their spectra.
