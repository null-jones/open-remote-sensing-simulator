# Critical review of the project, 2026-12-28

An independent reviewer used ORSS as it was on `main` at `d945fc89`: command line, MCP tools and HTTP. It read the code where that mattered, looked at the pictures and measured. The [review of 2026-12-21](2026-12-21-critical-review.md) came before it. This page changes nothing in the code. It ends with 15 work packages.

**Verdict.** For flat, matt ground under a clear sky the numbers are right: the whole chain, the detector's noise and the sun's place agreed with independent calculations within 0.6 %. The weak side is what lies between that and a useful training image:

1. Every painted surface is matt, although the renderer has a tested gloss model that no scene can reach.
2. Data sets are limited to one kind of camera, 400 to 1000 nm, and to one car park layout.
3. The satellite presets have no noise.
4. Nothing with trees, buildings or shadows has been shown to agree with an independent solution or a real picture. The one attempt, Utrecht, failed.
5. The Rust loop silently does nothing for the scenes people make first.

Grass, tree cover and paving in map scenes, sky lit by the ground, memory limits, larger car parks, hulls in water, licence notices and the newcomer test of the Mac download are being worked on by others and are left out.

## 1. Physics

### Claims checked against independent calculation

The checks use the reviewer's own code: Rayleigh after Bodhaine, a Henyey-Greenstein aerosol, a discrete-ordinates solver called directly, own band integration, own Mie code and own sun position.

| # | Claim | Independent result | Verdict |
|---|---|---|---|
| 1 | The whole chain on flat ground is right (Sentinel-2A example, no gases, grass) | ORSS over own value: B02 0.9974, B03 0.9966, B04 0.9986, B08 0.9995, B8A 1.0001, B11 0.9995, B12 0.9997 | Holds |
| 2 | Digital numbers carry the stated noise (drone camera, reflectance 0.2, no air) | Radiance 0.9999 to 1.0000 of own value. Spread 14.11 / 14.67 / 11.91 / 8.20 / 15.34 DN against 14.10 / 14.66 / 11.85 / 8.21 / 15.30 | Holds |
| 3 | The sun stands where it should (four places and dates) | Zenith within 0.007°, azimuth within 0.01° | Holds; the reviewer's formula is the limit |
| 4 | Sunlight in the Sentinel-2A bands within 4 % of published values | 1.010, 1.025, 1.013, 0.995, 0.964 (B11), 0.952 (B12) of ESA's older values, which were quoted from memory | Holds against the values the docs name. B12 differs by 4.8 % from ESA's, a difference between two solar spectra |
| 5 | The aerosol shape "typically underestimates backscatter" | True, and it matters (next table) | Holds, but no size is given |
| 6 | "No scene that loads is kept out by a feature" of the Rust loop (`rust.md`) | False for the car park, lawn and pool recipes (section 5) | **Wrong** |
| 7 | "Glossy paint cannot be written" (`trust.md`) | True, but not for lack of physics: `orss.render.materials.Gloss` exists and is tested | Holds; easy to lift |

### Most likely wrong or unverified, by effect on a user's data

| Rank | Gap | Size | Who is hit |
|---|---|---|---|
| 1 | **Trees, buildings and shadow have never been shown right.** Utrecht failed six of seven limits. Woods came out too dark in near infrared, and dense crowns have never been compared with an independent solution | Red +56 %, near infrared −21 % over Utrecht, several causes | Everyone with a scene that is not flat |
| 2 | **No glossy paint, no directional ground.** Matt surfaces look equally bright from everywhere | Published average land shape (Ross-Li, Roy et al. 2016), sun 35°, view 20°, red: 1.13 times nadir towards the sun's side, 0.91 on the other. ORSS gives 1.00 for both. At view 30°, sun 50°: 1.25 and 0.91 | Tilted views, change detection, any work with vehicles |
| 3 | **The aerosol's one-parameter scattering shape** | Table below: to −12 % over dark ground | Water, forest, shadow, atmospheric correction |
| 4 | **One quantum efficiency and one transmission for all bands.** `instrument.md` calls it the largest omission for multispectral sensors | Silicon falls several-fold from 600 to 950 nm, so the noise of blue, red edge and near infrared is wrong relative to red | Sensor engineers; noise in training images |
| 5 | Surroundings are one average for the whole picture | Not measured here. The haze over a dark lake beside bright sand has no gradient | Coasts, sharp edges, coarse pixels |
| 6 | No water-vapour continuum, line mixing or NO₂; the 2000 nm CO₂ depth is 0.299 against 0.356 in ASTM G173, still open | Windows and band wings slightly too clear | Hyperspectral SWIR, gas retrieval |
| 7 | No polarisation | To −4.5 % of the air's light in blue (the docs' figure) | Water colour |

Top-of-atmosphere radiance with a realistic aerosol (Dubovik 2002 urban size distribution, own Mie code) set to 100, sun 35°, aerosol optical depth 0.1. ORSS's shape gives:

| Ground reflectance | View | 493 nm | 665 nm | 865 nm |
|---|---|---|---|---|
| 0.02 | nadir | 100.0 | 97.3 | 94.2 |
| 0.02 | 20° to the sun's side | 98.2 | 93.2 | **88.2** |
| 0.05 | nadir | 99.9 | 98.4 | 97.1 |
| 0.05 | 20° to the sun's side | 98.5 | 95.7 | 93.7 |
| 0.3 | either | within 1.2 % | within 1.2 % | within 1.2 % |

The desert comparison (bright ground) could not have shown this.

## 2. Realism

The reviewer looked at the pictures in `docs/images`, a rendered data-set chip, a car park at 1 m, and open aerial photographs at 8 cm. A chip at 256 pixels is convincing at first sight. These things give it away, ranked by gain for a trained model against effort:

| Rank | What gives it away | Why a model cares | Effort |
|---|---|---|---|
| 1 | Car bodies are matt: no bright roof edge, no sky in the bonnet, no glint | Glints and dark reflecting roofs are how real vehicles look in every band | Small: the renderer has the model |
| 2 | One layout. `draws.py` draws only the number of bays and the marking standard of the `rows` car park; the eight layouts of WP-1.13k are not used. `datasets.md` says it openly: any two of the 18 sites share at least 65 % of their bays | The test score measures memory, not skill | Small |
| 3 | Trees are green in January. `draws.py`: "the sun and the air follow it; the plants and the ground do not" | Season is a main shift between sets of real images | Small: models keep `leaves` apart from `bark` |
| 4 | Grain in crowns comes from the renderer: 4.8 % at 840 nm in one chip, against 1.7 % sensor noise. Sunlit ground: 0.6 % against 2.4 % | A model can learn "grainy means tree" | Medium |
| 5 | Vehicle, building and paving spectra are eight hand-typed points (`illustrative_*`): all vehicle pixels and 99 % of building pixels of a default car park. Nine car colours in all | For hyperspectral work the main object has an invented spectrum | Needs measured paint: no spectrum is bound to the `paint.automotive` classes today |
| 6 | Bands lie perfectly on each other. Moving vehicles in the real Utrecht image have coloured fringes | Real push-frame and pushbroom data always have some | Medium |
| 7 | Nothing is out of place: no trolleys, bins, signs, people or litter, no car on the road; every car is within 4° of its bay | False positives come from clutter | Large: needs models |
| 8 | Water is flat; containers and roofs are clean; roads have no markings in map scenes | Ports, rivers, streets | Large |
| 9 | No thin cloud, cloud shadow or haze that varies | Large for satellite sets | Large |

## 3. Function

| Who | Misses first | Seen |
|---|---|---|
| Remote-sensing scientist | Directional ground, a satellite's measured noise, an independent check of canopies | Sentinel-2, Landsat 8 and Legion presets have no aperture, so no digital numbers and no noise at all |
| Sensor engineer | Quantum efficiency, transmission, integration time and gain per band; pushbroom, smile, keystone, stray light | `instrument.md` section 5 lists them. Its entry "tabulated band responses" is out of date: `response` exists |
| Machine-learning engineer | A data set for *their* sensor; varied layouts; proof that it helps on real images | `ChipSensor` accepts bands of 400 to 1000 nm of one framing camera. No document or preset can be named, so no data set in SWIR, hyperspectral or like a satellite's, although single runs do all three |
| Language model | Numbers. No MCP tool returns a pixel's spectrum, a region's average or a class count; only the picture | The same questions take 0.05 to 0.14 s through HTTP (`/layers/{layer}/pixel` and `/region`) |

**Against others** (from search excerpts of 2026-12-28; none of these programs was run). DIRSIG has a surface reflectance model of its own, line-scanning instruments, moving platforms, plumes from OpenVDB files, lidar, and ChipMaker for training data. It is closed. ORSS is ahead in openness, setting up without a course, error messages and MCP. It is behind in directional surfaces, scanning sensors, thermal and proof on real scenes. HySIMU (*Remote Sensing* 2026, 18(6), 943) calls itself an open toolkit that simulates hyperspectral images for user-defined targets, platforms and sensors; the plan's table of prior art does not have it. No public simulator called HYDRAX was found.

**MCP in use.** Creating a project, a scene and a run, checking, estimating and watching all worked at the first or second try, and the errors are excellent: they name the field, suggest the nearest word and list what is valid. A 211-band, 256 × 256 preview took 63 s. Faults are in section 7.

## 4. Structure

`src/` has about 171,000 lines, of which services are 60,000, scene 30,000 and render 16,000. The tests are larger than the code. After eight days of growth the layering is still recognisable, but three things will hurt:

- **The renderer depends on the service layer, and the scene on the renderer.** `render/assets.py` takes file checks and size limits from `orss.services.specs`, `render/setup.py` its acquisition, and `scene/plinth.py`, `drape.py` and `smooth.py` take types from `render`. Neither can be used, tested or moved to Rust alone, and nothing stops the next such import.
- **A few functions hold too much.** `build_app` in `cli/main.py` 632 lines, `compile_scene` 378, `view_of` in `scene3d/view.py` 333, `_compose` 324, `submit` in the job runner 269. Most new features touch `compile_scene`. The largest modules are `scene/spec/models.py` (2,334 lines) and `scene3d/view.py` (2,279).
- **Lists of what is supported are kept by hand** and have drifted: the Rust table, the missing-fields list and `trust.md`. The profiling tool `spikes/rust-core/probe.py` no longer runs, because it imports a class that has gone, so nobody can repeat the numbers in `rust.md`.

Duplication is small: 22 pairs of equal functions of more than a few lines, none a physical rule. Two would be better shared: the "do these boxes overlap" test (three copies) and the bounds of a shape (two). Dead code is small too: 93 functions and classes, 2,400 lines, are called by nothing in the library, and the largest are public functions with tests. One is a gap for users: `write_envi` works but can be reached only from Python, while GeoTIFF has a command.

**Tests.** 19,027 tests took 34 minutes with four workers in the last landing, about 0.43 s each, and 31 to 49 minutes in the eight landings looked at.

| Area | Tests | Remark |
|---|---|---|
| services | 4,662 | The largest single cost to write: 54,500 lines |
| scene | 2,088 | |
| atmosphere | 1,824 | |
| materials | 1,783 | |
| io | 1,634 | More than the renderer |
| render | 1,249 | The numbers in the image |
| osm | 875 | 561 are one parametrised file |

A random 700 of the tests (two workers, no coverage) spent 90 % of their time in 35 tests; most take under a tenth of a second. So the thousands of small tests are not what costs time; the longest 5 % are. One, a check of uniform ground on a tilted map grid, took 162 s, which does not belong in the default run. One other test failed because the Python program was briefly not found; it passed three times alone.

The suite is worth its price as a gate before merging. It is not worth it for a page of documentation, and there is no task that runs only the tests a change can reach.

## 5. Speed

CPU seconds, 128 × 128 pixels, 64 samples, 5 bands, on a shared eight-core laptop. "Auto" is the default (Rust noise functions, Python loop), "Rust" is `ORSS_CORE=rust`.

| Scene | Python | Auto | Rust | Where the time goes (auto) |
|---|---|---|---|---|
| Car park recipe, worn | 34.2 | 26.3 | falls back | Building geometry 22 %, layered surfaces 17 %, splitting camera hits 8 %, sampling 7 %, atmosphere 7 %, noise estimate 6 %, ray hits only 5 % |
| `lawn_worn` | 18 | 16.5 | not measured | Layered surfaces 29 %, sampling 12 %, splitting 10 %, path histories 10 % |
| `car_park_demo` | 14.6 | 11.8 | **6.2** | Atmosphere 31 % (50 % with Rust; the loop itself is 1.1 s) |
| Container terminal, 160 × 160 | 61.6 | 45.4 | 41.6 | Rust gains 8 %: geometry and layers stay in Python |

- **A data-set chip cost 140 CPU seconds** (256 × 256, 96 samples), so 1,000 chips are about 39 CPU hours. A single run keeps only 1.0 to 1.4 cores busy.
- The worn car park holds 4.4 million triangles for a 128 × 128 picture and peaks at 2.8 GB.

### Is the Rust loop ready to be the default? No

It is fast and careful where it runs. Fifteen scenes were compiled and asked:

| Scenes | In the Rust loop? | Kept out by |
|---|---|---|
| Car park recipe: four layouts, matt | No | Ramp covers |
| Car park with `glossy` | No | Ramp covers, glass |
| Lawn recipe | No | Ramp covers |
| Pool | No | Water |
| Container terminal; a town from a map | Yes | |
| Examples `lawn_worn`, `car_park_demo`, `car_park_worn`, `vehicles`, `orchard`, `geolocated_field` | Yes | |

So the first scene a newcomer makes, and every car-park and lawn data set, runs in Python whatever `ORSS_CORE` says. The run's record says so; the terminal does not. What is missing, in order:

1. **Ramps.** They came with WP-1.13p after `rust.md` was written; neither `rust.md` nor the row of WP-1.16d3 names them. The loop already asks Python for the shares at each hit (`answer_layers`), and that function handles ramps, so little may be missing. The reviewer let the loop take the lawn recipe by switching that one check off: tracing fell from 30.0 to 13.4 CPU seconds, the whole run from 34 to 17, and radiance agreed within 1.2 × 10⁻⁷ with every label equal. The car park was not tried this way.
2. **Glass and gloss** (d3), needed the day paint or windows shine by default.
3. **Terrain and water** (d3).
4. **Geometry and atmosphere.** Once the loop is fast they are more than half of a small run. The switch will disappoint without them.
5. Proof on Linux and a repeat of the validation reports (WP-1.16f). Not looked at here.

**Advice:** switch per scene kind, not at once: `auto` takes the Rust loop where the support list is empty, after proof for that kind.

## 6. Documentation and first impression

- **Good:** the README is honest and attractive, `trust.md` says what is wrong before what is right, failed limits are published, and runs name their own weaknesses.
- **"There is no release yet".** The download buttons lead to a page that has only data. A visitor needs git, mise and six commands. This is the largest single loss of users and waits for the owner.
- `STATUS.md` is 257 lines of very long table rows, and says it was updated on 2026-12-24. Someone new cannot find the state of the project in it.
- `orss run examples/car_park.run.yaml` asks for a 19.4 MB download even when `ORSS_ASSET_LIBRARY` already holds the models.
- After a run the CLI lists more than 40 `illustrative_*` names. "All vehicles and buildings have hand-drawn spectra" would say more.

## 7. Small faults to fix directly

| Fault | Where |
|---|---|
| `watch_job` answers with 14,785 characters, starting with nine false `unverified_reference` warnings ("cannot be checked without a material pack") although the run had a pack | `services`, `mcp` |
| `get_schema` says presets have no aperture; Wyvern, Safran and the generic one do | `mcp` |
| `check` does not say when the scene fills only a small part of the picture | `services/run` |
| The first line of `scene new --help` leaves out the container terminal | `cli` |
| `rust.md`: table of supported scenes; `instrument.md` section 5: "tabulated band responses" | docs |
| `spikes/rust-core/probe.py` imports `TerrainGround`, which has gone | spikes |

## 8. Work packages

In order of value. Tiers are those of [ORCHESTRATION.md](../ORCHESTRATION.md). "Together" says which others may run at the same time without touching the same files. Existing packages are named where these are part of them.

### CR-1 Paint that shines
**Files:** `scene/spec/models.py`, `scene/smooth.py`, the vehicle slots of `scene/recipes`, `docs/guides/specs.md`, `docs/science/trust.md`. **Accept:** (1) a scene material takes a `coat` (reflectance at normal incidence, roughness) over its reflectance spectrum and compiles to the renderer's `Gloss`; (2) a flat coated plate matches an independent integral of the GGX lobe in five directions, |z| < 5; (3) a coated white plate under a uniform sky never reflects more than it gets; (4) recipes take `car_paint: coated`, off by default, and without it documents and pictures are unchanged byte for byte; (5) noise of sunlit pixels and time are reported with and without; (6) two pictures for the owner. **Tier A. Needs:** nothing to build it; **owner's decision** to make it the default. **Together:** all but CR-8 and CR-11.

### CR-2 A data set for any frame sensor
**Files:** `factory/spec.py`, `factory/draws.py`, `factory/chip.py`, `docs/guides/datasets.md`. **Accept:** (1) a data-set document may name a sensor document or preset instead of `bands`; (2) one chip each with bands at 1610 and 2200 nm, with the 211-band preset, and with a Sentinel-2 preset has the right number of bands, wavelengths and finite values; (3) a sensor without noise gives images without noise, and the data card says so; (4) the estimate before the build counts bands in memory and disk; (5) existing documents give the same bytes. **Tier A. Needs:** nothing. **Together:** all but CR-3, CR-10 and CR-13.

### CR-3 Car parks of every layout, split by layout
**Files:** `factory/draws.py`, `factory/spec.py`, `factory/assemble.py`. **Accept:** (1) `layouts` draws from the eight of WP-1.13k; (2) a layout and outline never lie in two splits, tested over 1,000 draws; (3) an option holds whole layout kinds out for the test set; (4) the card gives the layouts per split; (5) `datasets.md` gives the overlap between splits as measured by `bay_overlap` in `factory/layouts.py`; (6) old documents give the same bytes. **Tier C** with a scientific look at (2). **Needs:** CR-2 merged first (same files). **Together:** all but CR-2, CR-10 and CR-13.

### CR-4 Ramps in the Rust loop, and a list that cannot go stale
**Files:** `render/rust_loop.py`, `rust/`, `tests/render/test_rust_loop.py`, `docs/development/rust.md`. Part of WP-1.16d3. **Accept:** (1) lawn and car-park recipes trace in the loop; radiance, labels and shares agree with the Python loop within the tolerance of WP-1.16d1; (2) the proof runs over every recipe and example, and a test fails when one of them leaves the loop without being on a named list; (3) the table in `rust.md` is generated from that list; (4) with `ORSS_CORE=rust` a run that falls back prints one line with the reason; (5) CPU time before and after for three scenes. **Tier A. Needs:** nothing. **Together:** all but CR-11 and CR-14.

### CR-5 Numbers for language models
**Files:** `mcp/`, a thin service call shared with the HTTP routes. **Accept:** (1) a tool gives the spectrum at a pixel, and the mean, spread and count of a region or of a class; (2) at most 40 wavelengths by default, with a way to ask for all, and no answer over 6,000 characters by default; (3) units, wavelengths and noise come with the values; (4) values equal those of the HTTP route; (5) wrong rows, layers and classes get the usual errors; (6) a session with a real model answers "what is the NDVI of the grass?" without files. **Tier B. Needs:** nothing. **Together:** all.

### CR-6 Does it help on real pictures?
**Files:** `validation/l6/` (new), `docs/science/validation/`. **Accept:** (1) limits written and committed before the first score; (2) a small vehicle detector trained on 300 ORSS chips, on real chips, and on both, is tested on real aerial chips never used for tuning; (3) at least three seeds each, with the spread; (4) the score is published whatever it is, with the ten worst misses as pictures and their likely cause; (5) the same with one realism feature off, such as CR-1. **Tier A. Needs:** **owner's decision** on the first task (D4), on a training library as a development dependency, and on who labels about 20 approved open aerial cut-outs by hand; **a download** if a labelled public set is preferred. Better after CR-1 and CR-3. **Together:** all.

### CR-7 Noise for the satellite presets
**Files:** `instrument/` (noise model), `instrument/spec/`, the Sentinel-2, Landsat 8 and Legion presets, `docs/guides/sensors.md`. **Accept:** (1) a sensor document may state the noise per band as signal-to-noise ratio at a reference radiance, instead of an aperture; (2) noise grows with radiance as shot plus fixed noise, and the split is stated; (3) a flat scene at the reference radiance gives the stated ratio in every band, |z| < 5; (4) digital numbers use the published bit depth and scale; (5) the presets carry published figures with source and date, and Legion stays without if none is public; (6) `noise: none` gives today's bytes. **Tier A. Needs:** public pages to read, no download. **Together:** all but CR-12.

### CR-8 Ground that depends on direction
**Files:** `render/materials.py`, `render/tracer.py`, `scene/spec/models.py`, `docs/science/physics/`. **Accept:** (1) a material takes `directional: {type: rpv}` or Ross-Li kernels with published parameters; (2) flat ground reproduces the closed form at 20 sun and view pairs, |z| < 5; (3) reciprocity and energy hold, and parameters that would reflect more than arrives are refused by name; (4) nadir reflectance equals the library spectrum, so labels keep their meaning; (5) scenes without it are unchanged byte for byte; (6) the Rust loop lists it as unsupported. **Tier A. Needs:** CR-1 merged (same files). **Together:** all but CR-1, CR-4 and CR-11.

### CR-9 Are crowns right?
**Files:** `validation/l3/` (new), `docs/science/validation/`. **Accept:** (1) a deep layer of randomly placed leaf discs is compared with an independent solution for a layer of leaves, in red and near infrared, for leaf area 1, 3 and 6 and two suns; (2) agreement within 3 % of reflectance or |z| < 5, the limit written first; (3) the same for one tree model of the library, against leaf area and spectrum, says whether the crown or the spectrum makes the woods of Utrecht too dark; (4) the scattering limits of the renderer (path length, one side of a leaf) are varied and reported. **Tier A. Needs:** no download with an own solution; the RAMI scenes **need a download**. **Together:** all.

### CR-10 Trees without leaves in winter
**Files:** `scene/recipes` (planting), `factory/draws.py`, the recipe guide. **Accept:** (1) recipes take `leaves: full, thin or none`; (2) `none` leaves the slot `leaves` out of broadleaf trees and shrubs and keeps conifers; (3) crown shadow and area shrink accordingly, and labels still say tree; (4) data sets draw it by season and latitude, off for old documents; (5) three pictures beside a winter photograph for the reviewer. **Tier B. Needs:** CR-3 merged (same file). **Together:** all but CR-2, CR-3 and CR-13.

### CR-11 Samples where the grain is
**Files:** `render/tracer.py`, `render/renderer.py`, `services/run`. **Accept:** (1) a run may state the largest renderer noise and a ceiling of samples; pixels above it get more in a second pass; (2) the mean over 32 independent renders equals that of a plain render with many samples, |z| < 5, in crowns, shadow and at edges, so choosing pixels adds no bias; (3) in the reference chip, crowns drop from 4.8 % below 2 % at 840 nm for at most 30 % more time; (4) same bytes for any number of workers and tile size; (5) off by default. **Tier A. Needs:** CR-1 merged. **Together:** all but CR-1, CR-4, CR-8 and CR-14.

### CR-12 A detector that differs per band
**Files:** `instrument/`, `instrument/spec/`, `docs/science/physics/instrument.md`. **Accept:** (1) quantum efficiency and transmission may be curves over wavelength; (2) integration time, gain, full well and read noise may be set per band; (3) mean and variance per band match the closed form, |z| < 5; (4) a published worked example of a real sensor is reproduced within a stated tolerance; (5) scalar documents give the same bytes; (6) the list of missing fields in `instrument.md` is brought up to date. **Tier A. Needs:** nothing. **Together:** all but CR-7.

### CR-13 Several pictures from one built scene
**Files:** `services/dataset_jobs.py`, `factory/draws.py`, `factory/spec.py`. **Accept:** (1) `views_per_scene: 1 to 4` draws sun, air and camera anew for a scene that is built once; (2) all views of a scene lie in one split, tested over 1,000 draws; (3) every view equals, byte for byte, the chip made alone; (4) CPU seconds per chip for 1, 2 and 4 views are measured and published, and the option is dropped if 4 views save less than 15 %; (5) stop and resume still work; (6) the card gives the number of scenes beside the number of chips. **Tier C** with a scientific look at (2). **Needs:** CR-3 merged. **Together:** all but CR-2, CR-3 and CR-10.

### CR-14 Boundaries, a working profile and the right tests
**Files:** shared types and limits moved out of `orss.services.specs` and `orss.render.geometry` to a lower package, `scripts/`, `mise.toml`, `spikes/rust-core/probe.py`. **Accept:** (1) `render` imports nothing from `services`, and `scene` nothing from `render` but one named module; a test walks the imports and names each offender; (2) no behaviour, hash or picture changes; (3) `mise run profile <scene>` prints the table of section 5 and has a fast test, so it cannot rot; (4) `mise run test-near` runs the tests that import the changed modules, and says that the full suite still guards merging; (5) its time is reported for three past changes; (6) the 20 slowest tests of the default run are listed and halved in total, by smaller inputs and with no tolerance loosened, or marked `slow` with a fast one of the same kind kept. **Tier C. Needs:** a moment without other work in `render`. **Together:** not with CR-1, CR-4, CR-8 or CR-11.

### CR-15 A realistic aerosol
**Files:** `atmosphere/aerosol.py`, `atmosphere/discrete_ordinates.py`, the atmosphere document, `docs/science/physics/`. **Accept:** (1) an aerosol may have a tabulated phase function per wavelength; tables are computed by own Mie code from published size distributions and kept in the repository; (2) the Mie code meets published test values and the Rayleigh limit; (3) optical depth, albedo and asymmetry stay as stated; (4) single scattering matches the closed form, and the table of section 1 is reproduced within 1 %; (5) `henyey_greenstein` stays the default and gives the same bytes; (6) the docs give the size of the error for dark ground. **Tier A. Needs:** nothing to build it; **owner's decision** to change the default, since results change. **Together:** all.

### What can run at the same time
First wave: CR-1, CR-2, CR-4, CR-5, CR-7, CR-9, CR-15. Second: CR-3, CR-8, CR-12. Third: CR-6, CR-10, CR-11. Last: CR-13, and CR-14 alone in `render`.

## 9. Not verified

No other renderer was run. Linux, Windows, the Studio in a browser and the packaged app were not used. Timings are from a shared, busy computer: compare columns, not absolute seconds. The Mie comparison uses one size distribution. The ESA sunlight values were not read again from a page. The CO₂ depth at 2000 nm is quoted from the docs.
