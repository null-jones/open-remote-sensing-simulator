# Work packages

The backlog. Each package is one development agent's scope. Tags: `science` (gets scientific review), `code`, `ui`. Status lives in [STATUS.md](STATUS.md). Packages beyond the current and next wave are outlines and are specified in full before launch.

## Dependency order

```
WP-0.1 scaffold
  ├─ WP-0.2 spike: Mitsuba 400–2500 nm
  ├─ WP-1.1 spectral core
  │    ├─ WP-1.3 material packs
  │    ├─ WP-1.4 atmosphere interface + analytic backend ── WP-1.9 libRadtran backend
  │    ├─ WP-1.6 instrument model v0
  │    └─ WP-1.7 product I/O
  └─ WP-1.2 config schemas ── WP-1.8 services + jobs
WP-1.5 Mitsuba render backend   (needs 0.2, 1.1, 1.2, 1.3, 1.4)
WP-1.10 end-to-end pipeline     (needs 1.5–1.8)  → M1
WP-2.x interfaces               (need 1.8)       → M2
```

---

### Rust rendering core (WP-1.16)

Owner's decision, 2026-12-22: the rendering core may move to Rust, because very complex scenes are to be built once the project is complete. Python keeps the documents, services, atmosphere and instrument. Today's Python tracer stays in the tree as the independent reference until the Rust core has passed the same validation, and the physics (ADR-0001, 0002, 0004, 0005) does not change.

| Package | Acceptance | Needs | Review |
|---|---|---|---|
| WP-1.16a Study and ADR-0006 | Where the time and memory of real scenes go, measured; target scenes with numbers (triangles, instances, layers, pixels, time, memory); choices for ray hits, Python binding, packaging, GPU path and licences, each with a reason; determinism across threads and platforms defined; order of the steps with a stop rule | none | A |
| WP-1.16b Skeleton | Crates `core` (no `unsafe`) and `python` (PyO3) and the package `orss-core`, built by `mise run setup`; tests, rustfmt and clippy in `mise run check`; Rust pinned by mise in one toolchain folder for all worktrees; wheels for macOS arm64 and Linux x86-64 in CI. Content: `uniform_noise` and warps, within 1e-12 of Python and used by it. Without the package `orss` works and says so once. **Stop** if it needs more than PyO3 and maturin, or makes the check on Linux over 5 minutes longer | a; crates approved | B |
| WP-1.16c1 Layered surfaces: noise covers, paths, masks, markings, mixtures (**paused** on `wp/1.16c1-layers`: too little gain over Python with Rust noise, see ADR-0006, decision 6) | `CompiledSurface.weights` uses Rust where it knows every layer of a surface, Python otherwise; within 1e-12 on the gallery's scenes at 10⁵ points; same bytes on 1, 4 and 8 threads; the lawn's layered time in a run at least 3 times less | b | B |
| WP-1.16c2 Layered surfaces: spots, cracks, patches, clusters, tile shapes | As c1 for every remaining layer kind; tiles kept within a byte limit; hostile parameters give errors. **Stop** if the worn car park's layered time falls by less than 3 times | c1 | B |
| WP-1.16d1 Loop: plain scenes | In this order, each with its own equality test: random streams, nets, camera rays, sun and sky sampling; hit data; Lambertian and leaf throughput and light records; path histories; noise groups and truth sums. Rays answered by Python's intersector in batches. Equality as in ADR-0006 ("The loop: WP-1.16d"): same bytes for random numbers, symbols and path keys; histories equal for at least 99.9 % of paths, weights within 1e-5 relative; \|z\| < 5 on 16 paired seeds; cancelling and live picture as before. For thermal later ([ADR-0007](adr/0007-thermal.md)) the interface keeps signed record weights, any number of channels and more than one record store per trace. The hit point and the lit flag stay available at every vertex. **Stop** if the car park demo's loop is less than 2.5 times faster | 1.16b on main; 1.10h, 1.13h, 1.14d, 1.15c, 1.18 merged | A |
| WP-1.16d2 Loop: layered scenes | Split of the camera hit, surface shares; layer fractions and picks are handed back to Python until layers are in Rust; detail maps (bilinear sampling; scale, tint and mix maps in scatter and truth; "under map" entries), brought forward from d3 because the worn car park carries them and would otherwise stay in the Python tracer whole. Proof as d1 on the lawn and the worn car park | d1 | A |
| WP-1.16d3 Loop: gloss, glass and metal, glint, cut-outs, terrain, unusual skies | Proof as d1 for every material; the list of unsupported features is empty. The interface still keeps signed record weights, any number of channels and more than one record store per trace. The hit point and the lit flag stay available at every vertex ([ADR-0007](adr/0007-thermal.md)). Also: merge the scale_texture and tint_texture of MaterialTable, which differ only in which spectrum they scale, and give the 5-tuple `Part` of the layered surfaces named fields | d2 | A |
| CR-4 (part of 1.16d3) Ramps in the loop, and a list that cannot go stale | Lawn and car-park recipes trace in the loop (radiance, labels and shares as in 1.16d1), proven over every recipe and example; a test fails when one leaves the loop without being on a named list, which writes the table of rust.md; under `ORSS_CORE=rust` a run that falls back prints one line; CPU time before and after for three scenes. Water, gloss, glass and terrain stay in d3 | d2 | A |
| WP-1.16e Native ray hits | **Only if** ray hits take over a quarter of the CPU time after d **and** a prototype is at least 1.5 times faster than Embree on the grove's rays (ADR-0006, decision 1). Same hits as Embree within stated tolerances on hostile and real meshes, several levels of instances, no slower than Embree through Python | d2 | B |
| WP-1.16f Switch | Rust is the default; all validation reports repeated; a target scene of ADR-0006 meets its time and memory; Python tracer kept as the reference for tests | d3, 1.17 | A |
| WP-1.16h Counted memory | A tile's memory is bounded by counting its path histories, not by estimating them (rule in `docs/science/physics/rendering.md`). **Open:** the truth arrays kept for each material are not counted; `Renderer.tiles` with 0 wavelengths keeps histories that are not counted | d, 1.17 | A |
| WP-1.16i An outdated Rust core says so | After a pull that changes the core's interface, a core built earlier fails with "expected tuple of length 11". Compare a version of the interface at import; when it differs, say to run `python scripts/rust.py build` and, under `auto`, use the Python loop | 1.16h | C |
| WP-1.16j A given memory limit is planned for | `ORSS_MEMORY_BUDGET_GB` only refuses: the tiles and histories are sized by the machine's memory, so the car park at Quick is refused under 4 GB on a 24 GB machine though fewer tiles at once would nearly fit. Size them by the smaller of the two | 1.16h | A |
| WP-1.16k Memory of layered ground as it is | The estimate counts far more than a tile of layered ground holds (two spectra for every material, sums of things never held together), so the car park example was refused under 4 GB though it peaks near 2 GB. Count the spectra of the composed surfaces, take the larger of phases that do not overlap, count glTF triangles before a run; the bound stays a bound. Acceptance: measured below planned for every example and recipe at two sizes, with the ratio stated (target 1.5); the car park at Quick runs on an 8 GB machine and under a 4 GB limit; values bit-identical; no slower | 1.16j | A |

Design and reasons: [ADR-0006](adr/0006-rust-rendering-core.md) (accepted); measurements: [spikes/rust-core/RESULT.md](../../spikes/rust-core/RESULT.md).

### Large images and repeated models (WP-1.17, WP-1.18)

| Package | Acceptance | State |
|---|---|---|
| WP-1.17a Refuse early | A run whose product exceeds a reader's limit is refused at planning, by the same rule the writer uses | merged 2026-12-22 |
| WP-1.17 Assembly by tiles | Steps 2 to 8 of [the design](design/streaming-assembly.md): large runs are traced, assembled and written tile by tile, with a frozen first pass for the surroundings; error of the radiance below 1e-3; all other runs unchanged to the byte. The first pass returns a named set of means, not a fixed array of ten channels ([ADR-0007](adr/0007-thermal.md)) | after glint and terrain |
| WP-1.18 Instancing | Repeated models are stored once through Embree's own instances; flat route byte-identical up to 5 million triangles; 300 detailed trees under 4 GB | in progress |

### Large scenes: documents and services (WP-2.11)

Rules and tables beside a short document, for scenes of up to 250,000 objects ([design](design/large-scenes.md), accepted 2026-12-22, with what not to build).
In the order of the table; k can run beside c. Tracing such scenes is WP-1.16 and WP-1.18, assembling them in tiles WP-1.17.

| Package | Acceptance | Needs | Review |
|---|---|---|---|
| WP-2.11b Read once, hashes held | Content and input hashes of every example and of recipe outputs are fixed in a test. One rule leaves out later-added unset fields, replacing the hand-written cases. Each distinct scene text is validated once per process: patching one object validates at most 2 times (now 4), checking a run once (now 3). No consumer changes a cached scene | none | B |
| WP-2.11b2 Fast edits | An edit inside one material, object or scatter entry costs what the entry costs, not what the scene does, where it can: saved bytes, hashes, error texts and undo are as before. A material in use, like any entry named elsewhere in the scene, takes the full way | b | B |
| WP-2.11c Trees by ground layer and among buildings | Obstacles are found through an index: every example expands to the same bytes, and 2,000 trees among 2,900 houses need at most a tenth of today's comparisons (counted, not timed). `on` and `not_on` name ground layers: no copy whose contact with the ground is on an excluded layer (a soft layer shows where it covers at least half), density on the layer as asked (\|z\| < 5), layers that cannot cover half refused. Follow-up: a scene with meshes and `on`/`not_on` is placed twice (check, then load with the mesh outlines); place it once | b, 2.10b | B |
| WP-2.11k Dataset chips from one site | A dataset recipe `site` takes a saved scene and draws camera place, sun and scatter seeds. Chips whose ground overlaps never fall in different splits. 20 chips from one site build, resume and pass `orss dataset check`. The site is read and validated once per process | b, 2.7 | A |
| WP-2.11l Car parks that fill the image | At 1024 px a car park covers a tenth to a quarter of a chip and the rest is open ground. The car park of a chip grows with its footprint (more rows, aisles, islands and a drive), so that at 256 to 1024 px the median share of the chip it covers is at least 0.5, by a test over 60 seeds; labels right; no more build time per pixel than today; documents that name a size keep their images | 2.11k | B |
| WP-2.11d Tables of places | `layout: {type: table, path, sha256}` in `scatter`, `region` then not needed, choices get a `name`. A safe reader: no links, 32 MB, exact columns, finite numbers, unique ids, errors naming row and column, fuzzed. Files are never overwritten; an older revision still loads its table. The same objects as table and as list give the same labels and picture. Command-line import. At most 20,000 objects in all until f | b | A |
| WP-2.11e Tables of outlines | `geometry: outline` for buildings, and a table for `inside_areas`, read by a small linear WKT grammar. Each table is checked once per hash. A made-up town of 8,000 buildings builds, checks and previews. A map scene gives the same scene with and without tables. The map builder writes tables with OSM ids and an `assumed` column. Built for a pixel size, it simplifies outlines by up to a tenth of a pixel and leaves out paths narrower than about a third; the pixel size is recorded at build time only, and the run names it | d, 2.10b | A |
| WP-2.11g Changes and freeze | Remove, move, turn, recolour or change the height of one copy; no other copy changes. After the rule is edited, a change more than 0.5 m from its copy is not applied and is named. `freeze` keeps names, ids and picture. A rebuilt map keeps changes by OSM id and lists the lost ones | d, e | B |
| WP-2.11f Copies as arrays | Split by consumer: expansion and checks; run plan, notes and credits; views; renderer hand-over. Same result as the object path for every example. 200,000 copies check with a stated memory bound; plant pairs skipped before comparison. Names stay valid ids above 99,999 copies. Limit 250,000 | c, d; hand-over with 1.18 or 1.16c | A |
| WP-2.11i Ask about objects | Summary by entry (count, class, in view, problems, heights). `query_objects` by entry, class, box or problem, at most 50 an answer with a cursor, over HTTP and MCP. The size of an answer does not grow with the scene | f (checks part) | B |
| WP-2.11h Labels at size | Boxes, areas and masks from one pass over the mask, equal to today's on the mini dataset. Chips number the instances seen, with `instances.csv`. COCO ids never collide. Products store id ranges, not all names. GeoJSON of outlines on request, checked against the projection | d | A |
| WP-2.11j Plan and 3D view by box | Plan picture of any box, density by class when far away. 3D view: instanced boxes for all, real shapes in a box round the point looked at. 200,000 objects within the 96 MB limit, no list of objects sent. Browser journey with a screenshot | f, i | B |

## Current sequence (from 2026-12-21)

A critical review of the whole project ([docs/development/reviews/2026-12-21-critical-review.md](reviews/2026-12-21-critical-review.md)) found the architecture sound but the order wrong: the riskiest part, rendering, waited behind parts it does not depend on. This table replaces the order below it. Tiers are defined in [ORCHESTRATION.md](ORCHESTRATION.md).

**To M1, the first honest image**

| Package | Testable outcome | Needs | Tier |
|---|---|---|---|
| WP-1.5a Spike S1d: path histories | Trace each path once, record its material sequence and weight, apply all spectra afterwards. Unbiased against Mitsuba's `path` and S1c, sun and sky; bounded memory; cost measured with 30 materials and dense geometry. Ends in an ADR-0001 amendment | nothing | A |
| WP-1.12 Radiance assembly | `assemble_radiance(transfer, tables, spectra)` implements ADR-0001 Amendment 1; a uniform scene matches the closed form within 0.1%; an adapter from the atmosphere spec to an atmosphere state | 1.4 | A |
| WP-1.4j Multiple-scattering atmosphere | A discrete-ordinates backend (PythonicDISORT, MIT) with angular sky radiance and levels inside the atmosphere for airborne sensors; agrees with published values | 1.4 | A |
| WP-1.5b Render backend | Scene spec to transfer; sun and sky; abundance, instance and shadow truth from the same paths; plate, furnace, facing plates and mixed pixel pass; agrees with S1c, \|z\| < 5 | 1.5a | A |
| WP-1.10a Walking skeleton | `orss run examples/...` writes a cube, a picture and labels; an asymmetric scene proves orientation from the sun direction to the written file | 1.12, 1.5b | A |
| WP-1.10b L1 suite and report | One command produces the validation report. **M1: the owner looks at images** | 1.10a | A |
| WP-1.4k Gas and scattering in runs | `orss run` uses the scattering atmosphere with the gas table; absorption bands agree with a hand calculation for a satellite and a drone; results cached safely | 1.4j, 1.9b, 1.10a | A |
| WP-1.4o Sky shapes at every wavelength | A fixed list of ten sky shapes with a gas table, eight without, fitted to the mirrored radiance and the light on walls. Accepted against the sky as it was: nearer in far more cases than farther, for mirrors and for walls, in the absorption bands and outside (to 60°, worst 42 % against 149 % in them, 9 % against 249 % outside; worst wall 16 % against 131 % and 12 % against 129 %). Water renders about 12 % slower with gases. Open: inside water vapour bands with a low sun the sky's pattern is off by up to 60 %; 2200 nm with a low sun up to 12 %; next, shapes chosen by the gases' transmittance at each wavelength | 1.4j, 8.2b | A |
| WP-1.4p The sky lit by the ground | The renderer adds the ground's bounce as a level sky (up to 7 % off to 60° over ground 0.05, 39 % over vegetation at 865 nm, 78 % over snow at 1640 nm). Give the bounce its own angular shape (one more solve or a closed form): within 3 % at ground 0.6, and the change of matt scenes stated | 1.4o | A |
| WP-1.4q Better shapes for the sky without ground | From the review of WP-1.4p: what is left of the sky's error comes from the fitted shapes over black ground: low sun (3 to 7 % at 60 to 70 degrees), single wavelengths inside gas bands, and above 85 degrees, where calm water and mirrors look | 1.4p | A |
| WP-1.9c Measured sun | Runs can use the measured solar spectrum (TSIS-1 HSRS, fetched by each user, never bundled); wavelengths converted from vacuum to air where the rest of the simulator uses air; Fraunhofer lines appear at the right place and depth for a 1 nm and a 5 nm sensor | 1.4k | A |
| WP-1.15 Glass and bare metal | Windows, windscreens and bare metal reflect the sky and the sun by Fresnel's equations with a roughness, checked against closed forms | 1.5b | A |
| WP-1.15e Glass in use | Windows and car glass on library objects, L1 cases, pictures for the owner. **Before `glossy` becomes the default:** from diffuse hits, sample the sun's mirrored lobe too and combine it with the cosine sampling by multiple importance sampling (one or two more rays per diffuse hit), so that the rare bright pixels glass throws go and the noise estimate is right; no clamp, and no lobe wider than 0.1 | 1.15d | A |
| CR-1 Paint that shines | A scene material takes a clear `coat` over its spectrum (compiled to Gloss); recipes take `car_paint: coated`, off by default; a flat coated plate matches an independent integral of the lobe. From the critical review of 2026-12-28 | 1.15 | A |
| WP-1.7d Optical blur of the sensor | A run applies the sensor's point spread function (diffraction, aberrations, motion, jitter; the detector footprint only once) to the radiance of each band before noise; a slanted edge reproduces the configured MTF within 3% at Nyquist; energy conserved; independent of tiles; labels stay the geometric truth. Brought forward from phase 3 because dataset images and comparisons with photographs need it | 1.10a | A |
| WP-1.14 View angle over the frame | Atmosphere and sensor geometry vary over a wide image instead of one angle per frame; pushbroom lines have their own position | 1.10a, 1.4k | A |

**Realism of surfaces** ([ADR-0002](adr/0002-surface-variation.md); owner's request of 2026-12-21, runs beside M2)

| Package | Testable outcome | Needs | Tier |
|---|---|---|---|
| WP-1.13a Fields and markings | `orss.scene.surface`: pure functions from world position to coverage: noise, patches, cracks, markings, paths, spots, masks, wear. Requested coverage met (\|z\| < 5), marking areas match closed forms, independent of tile order and of the scene around them | none | A |
| WP-1.13b Evidence and spectra | Which measured spectra each kind of wear can use, what is missing, and cited typical amounts and sizes (bay dimensions, line widths, crack spacing, worn grass) | none | A |
| WP-1.13c Layered surfaces | Scene schema for layers and per-object variation; the renderer picks one layer per hit; abundance and class labels follow; energy conserved; pixel equals its abundance-weighted mixture | 1.13a, 1.5b, 1.10a | A |
| WP-1.13d Car park and lawn recipes | `car_park(...)` and `lawn(...)` write ordinary scene documents from a few numbers, with one overall age setting; the demo image is rendered new, worn and neglected, and judged against photographs | 1.13b, 1.13c | A |
| WP-1.13f Natural-looking fields | Cover that varies continuously and on several scales, gathered wear, soft edges, paths that vary and fade; brightness variation at 8 cm, 30 cm and 1 m compared with aerial photographs; at most 6 times the plain render time (first set at 3.5, before measuring; about 4.8 measured, ADR-0002) | 1.13c | A |
| WP-1.13g Real models in recipes | With an asset library configured, recipes place real vehicles and plants with a stated mix and paint shares; their files are copied beside the scene, checked against the manifest, with authors credited | 1.13d | B |
| WP-1.13h Detail maps | A scene can use an asset's map of materials over a surface (windows, doors and trim in a facade); the renderer picks the material by surface position; labels and abundances follow | 1.13c, 1.13g | A |
| WP-1.13e Realism measured | Within-class spread and semivariogram against open airborne imagery (data needs the owner's approval) | 1.13d | A |
| WP-1.13p-1 Ramp in the format | `ramp` as base and layer, with `areas`, `stretch` and `direction_deg`: materials in an order, weights in closed form; cost check; shares, labels and abundances as asked ([open ground](design/open-ground.md)) | 1.13j | A |
| WP-1.13p-2 Open ground | `open_ground(kind, condition, wetness, mowing, season)` writes ramp, grain and layers for lawns, meadows and verges, with matched sets of spectra; lawn and car park use it; spread, semivariance and contrast within the design's bounds; a third of today's time per point | 1.13p-1 | A |
| WP-1.13p-6 Grass close up | At 0.1 m the meadow and verge recipes still look like carpet: speckle of one size, a definite edge between species mixes, less tan than the photographs. Accept: grain in at least three sizes from 0.05 to 0.5 m, with the share of variance in each octave within 1.5 of the photographs, in red and in near infrared; the spread between 4 m pixels at least 1.5; a lawn's correlation of red with near infrared negative beyond 0.8 m, as in the photographs | 1.13p-2 | A |
| WP-1.13r Ground cover by example | Experiment done ([result](../../spikes/ground-by-example/RESULT.md)): tiled exemplars grown by our own program, tilt transfer and procedural broad terms. Seven packages follow, in the result's order; 1 to 5 first, and stop after 5 if real renders are told from photographs as easily as today. WP-1.13p-6 is not merged; its measuring script moves into the first package | 1.13p-2 | A |
| WP-1.13p-3 Cover follows terrain | Wetness, slope and height grids from the elevation model, `follow` and the terrain mask; shares unchanged | 1.13p-1 | A |
| WP-1.13p-4 Rows and fields | The `rows` layer; the container terminal's surroundings on one ramp and `rows` with a shared field lookup; worn edges; no more cost than today. Note from the p-1 review: fields on one ramp bleed into each other at the default `mix` (a field holds 57 % of its wanted part at 0.35, 97 % at 0.02), and `from`/`to` count summed shares, so the recipe computes them together. **Built, not merged** (branch `wp/1.13p4-rows`, 2026-12-24): tested, but hardly seen from above, wheel tracks still look ruled close up, 10 % more render time where none was allowed, and the scene no longer runs in the Rust loop. Take it up again with WP-1.13r | 1.13p-1, 1.13p-2, 2.13f | A |
| WP-1.13p-5 Maps and large scenes | The OpenStreetMap builder and terrain examples use `open_ground`; worn edges, invented paths, shrubs; limits of time and layers at 200 m and 10 km | 1.13p-2 to 1.13p-4 | B |

**To M2, usable by people and by language models**

| Package | Testable outcome | Needs | Tier |
|---|---|---|---|
| WP-2.0 Scene authoring | Materials bound by class with a draw rule; mesh material slots; a scatter operation; one `acquisition` block for sun, view and altitude; `reflectance: 0.05` accepted. One edit places 200 cars with sampled paints | 1.10a | B |
| WP-1.9 Gas absorption | Gas bands present, two-way terms resolved: 1.9a run-time from representative wavenumbers, tested on synthetic lines; 1.9b table built from HITRAN lines ([research](../science/research/gas-absorption-and-solar.md)); 1.9c measured solar spectrum loader | 1.4j; 1.9b needs a HITRAN account | A |
| WP-2.1 MCP server | A real model session builds a scene, runs it, looks at it and corrects it | 1.8, 2.0 | B |
| WP-2.2 and 2.3a HTTP and a minimal Studio | Project list, document editor, run button, image with click-for-spectrum | 1.8, 1.10a | B |
| WP-2.1d Plan view polish | Problem labels never overlap each other or hide small objects; the ground is in the legend; heights shown for tall and stacked objects; parts can be grouped into one object so intended overlaps do not warn; clearer overlap message | 2.1c | C |
| WP-2.2b HTTP: checks and hand edits | Run summary, geometry checks and plan over HTTP; take in or discard a hand-edited file; the Studio uses all three | 2.2, 2.3a | B |
| WP-2.3b Interactive 3D view | The Studio shows a scene in 3D in natural colour, for checking (owner's request of 2026-12-21): the same geometry the simulator renders, colours from the spectra, worn ground as a texture, the scene's real sun, a "view from the sensor", click an object to identify it. Marked as a preview, beside the last simulated picture | 2.3a; mesh files need 1.5b | B |
| WP-2.3g The example looks like the simulated picture | The car park example is written by the recipe (real models with a library, simple shapes without), the run says what it lacks before the start, the 3D view draws ground and lawns without patches and is about as bright as the run's picture | 2.3c, 2.3e | B |
| WP-2.7 Mini dataset | 100 labelled chips from one command, throughput measured, then a small train-on-synthetic pilot. Seven parts: camera heading; dataset document and reproducible draws; chip export (TIFF, PNG, COCO); build service with resume; checks, contact sheet and card; job and MCP adapters; the 100 chips built and looked at | 2.0; 1.7d for the final images | A |
| WP-2.8 First real comparison, 10 assets | A uniform Sentinel-2 site compared with the real product; ten assets seen through the renderer | 1.9, 2.0 | A |

**A Studio people enjoy using** (owner's request of 2026-12-21: our own visual style, in the spirit of professional tools such as DaVinci Resolve; an obvious easy path; detail when wanted; tasteful motion; a live view of the render)

| Package | Testable outcome | Needs | Tier |
|---|---|---|---|
| WP-2.4a Visual identity and flow | Two or three distinct directions shown as working screens of our own content, the owner picks one; then a design system (colour, type, spacing, controls, motion, mark and wordmark, light on dark first) and the main flow: open or make a scene, choose a sensor, choose conditions, simulate, look. Contrast at least WCAG AA, reduced motion honoured, usable from 1280 px down to a tablet, monitoring a run on a phone | nothing | owner's choice, then B |
| WP-2.4b Live render preview, service | While a run renders, a picture of the whole frame appears within a few seconds and sharpens until it is finished, in the final picture's colours; available over HTTP as it changes; the final product is byte-identical with and without it; costs at most 3% of the run time; stops with the job | 1.10a | A for the product, B otherwise |
| WP-2.4c Live preview in the Studio | The render view shows the picture filling in, with stage, time left, samples done and noise, and lets the user stop; reconnects after a reload | 2.4a, 2.4b | B |
| WP-2.4d The guided flow | A first-time user gets from an empty workspace to a simulated image without reading documentation; every step has a sensible choice already made and says what it is; the full documents stay one click away and stay in step with the simple controls. Watched with a person, not only tested | 2.4a, 2.3c | B |
| WP-2.4e The style everywhere | Built to `docs/development/design/README.md` and `bench.html`, approved by the owner on 2026-12-22, in this order: **e-1 the frame** (stage rail Set up, Simulate, Look; Documents at its foot; project menu; theme button; old addresses keep working); **e-2 Look** (results: settings line, caveats, three pixels picked, information marks); then WP-2.4d (Set up) and WP-2.4c (Simulate with the live picture); last **e-3** documents, 3D view details, validation report, README and command-line output. Each page: words counted at 1440 px, journeys at 1440, 1024 and 390 px, keyboard only, contrast, reduced motion | 2.4a, 2.3b | B |

**Real places: terrain and OpenStreetMap** (owner's request of 2026-12-21; design starts now, building starts after M1, beside M2)

| Package | Testable outcome | Needs | Tier |
|---|---|---|---|
| WP-2.9a Georeferencing and terrain design | A decision record: how a scene is tied to a place on Earth (origin, coordinate system, local east-north-up frame, size at which curvature matters), heights above geoid or ellipsoid, what "altitude" of a sensor means over uneven ground, how layered surfaces, markings, object placement, labels, surroundings and the atmosphere behave on terrain, and which libraries read the files within the licence rules (Shapely and the usual GDAL wheels carry GEOS, which is LGPL) | nothing | A |
| WP-2.9b Load a DEM | A scene names an elevation file (GeoTIFF, including cloud-optimised), checked against a hash; missing cells, units, vertical datum and cell registration handled explicitly. Rendered as the ground: a tilted plane equals the closed-form plate, a ridge casts the computed shadow, a valley sees the computed share of sky, slopes agree with an independent method. Objects, roads and markings follow the ground | 2.9a, 1.13c | A |
| WP-2.9c Terrain for users | Import, checks and preview on the command line, over HTTP and MCP, in the plan view and the 3D view; the run says which elevation was used and its resolution against the pixel size. Three parts: c-1 command line and import, c-2 HTTP, MCP and plan view, c-3 the 3D view (a thinned ground mesh with its texture, objects on it, camera and surroundings) with a browser journey | 2.9b, 2.3b | B |
| WP-2.10a Read OpenStreetMap | A saved extract (OSM XML, Overpass JSON or PBF) becomes buildings, roads, paths, parking, land use, water and trees in local metres; hostile or broken files refused; attribution and the ODbL notice carried along | 2.9a | B |
| WP-2.10b Scenes from OpenStreetMap | An area becomes an ordinary, editable scene document: buildings with their height, levels and roof shape, roads with width, surface and markings, car parks and lawns through the existing recipes inside their real outlines, trees and cars from the asset library, on flat ground or a DEM. Everything the map does not say (heights, materials, wear) is drawn from stated defaults and marked as assumed. Judged against aerial photographs of the same place | 2.10a, 1.13g, 1.13h; terrain needs 2.9b | A |
| WP-2.10c OpenStreetMap for users | "Make a scene of this place" from a bounding box or a name, on the command line, through MCP and on a map in the Studio; data are fetched only when the user asks, within the service's usage policy, and kept for reuse | 2.10b | B |
| WP-2.10e to n Realistic buildings in map scenes | Roofs with form, eaves and parts, windows and doors, wall colours, roof ageing, shares by region, labels of parts, library houses where they fit. Order, files and tests of each in [the design](design/buildings-in-map-scenes.md) | 2.10b, 2.9d | B |
| WP-2.10c7a A place, from a map file | In the Studio, a person with a map file of their own (OSM XML, PBF or JSON, up to 256 MB, sent in pieces) goes from an empty project to a finished quick simulation by clicks or keys: file, box on the plan with what it holds, scene, run. No outside map, tile or name service is asked | 2.10c2 | B |
| WP-2.10c7b Small things on the place page | From the review of 2.10c7a: unmapped strips between house and street are paved up to 15 m wide (`GAP_M`; 8,114 m² of asphalt in one 200 m box): make them gardens where houses stand; a file dropped beside the target; some gzip files called UTF-16; street names on hover inside the box; `summarise_place` counts area edges of the whole file | 2.10c7a | B |
| WP-2.10o Grass by season and care | From the Utrecht comparison (half of the miss in the near infrared): measured spectra of dense green swards beside dry ones, chosen by climate and month, drawn per field and not once per scene. A rule for any place, never fitted to Utrecht; judged on another place | 2.16d | A |
| WP-2.10p Greenery where there is some | Mapped woods are closed in leaf season with a shaded floor (today half is sunlit litter); trees in streets and gardens from open tree-cover data or typical shares of towns | 2.16d | A |
| WP-2.10q Road surfaces as measured | Paving from measured surfaces in use with a range of ages, no pale granite by default; then water with mirrored sky and a darker body | 2.16d | A |
| WP-2.10r Plants in a table beside the scene | Assumed plants fill the scene document (5,000 objects), so that a town of 800 m keeps about 1,600 trees and no garden plant. Written as a table beside the document, like other large sets of objects, with density falling away from houses | 2.10p | B |
| WP-2.10s The same trees in neighbouring tiles | Since WP-2.10p the plants of woods and gardens are drawn over the ground a scene shows and stop at the stated cover, so that two scenes of neighbouring tiles place different trees in a wood they share (validation/l5 tiles its pictures so). Each place decided from its own seeded numbers and its neighbours within one spacing (a hard-core process), cover as now; the expected failure in tests/validation/test_l5_synthetic.py goes | 2.10r | A |

### Public project (owner's request, 2026-12-22)

The repository becomes public, with a documentation site on GitHub Pages, downloads for Windows, macOS and Linux, one visual identity, and scenes worth showing. Documentation layout: `README.md` (what it is, download, run), `docs/README.md` (index), `docs/guides/` (using it), `docs/science/` (physics, validation, research), `docs/development/` (plan, packages, status, orchestration, decisions, reviews).

| Package | Outcome | Needs | Review |
|---|---|---|---|
| WP-2.13a Documentation | The layout above, moved by a script that can be run again on a newer main and rewrites every link; a new root README with a download section on top; a science README; a development README. No link broken; every claim checked against the code | none | B |
| WP-2.13b Identity and site | One mark and wordmark (from the Studio's), as SVG and PNG, light and dark, favicon and social picture; a static site built from `docs/` in CI and published on GitHub Pages | a for the final navigation | B, looked at in the browser |
| WP-2.13c Release plan | Decision record: what a user downloads on Windows, macOS and Linux, how it is built, signed, tested and updated, and how it gets spectra; then small packages | none | A |
| WP-2.13d Before going public | Audit of history, licences, notices, private data and workflow security | none | audit |
| WP-2.13e Sensors | Wyvern Dragonette (published spectral responses, MIT), WorldView Legion and Safran Seeing 230 Ident as presets; every figure with its public source, everything assumed marked as assumed | none | A |
| WP-2.13f Complex scenes | Several large, varied scenes from recipes and the asset library, each run with several sensors, with time and memory recorded | 1.13h, 1.13j, 1.13m, 1.15d and 2.10b for the final look; 1.17 for the largest | B, and pictures seen by the orchestrator |
| WP-2.13k Terminal labels | Training sets of the container terminal: classes and instances for its objects, dataset documents at 0.3 to 0.5 m and 5 m | 2.13f, 2.7 | tests on the class map against the scene's geometry |
| WP-2.13g Showcase | Beautiful, honest renders for the README, the guides and the site. Every picture and worked example shows real models, never stand-in shapes, and is worth looking at (owner, 2026-12-23); the physics validation figures stay simple, since there the simple shape is the test. Part 1: all present pictures replaced, a script that renders them again, a record of models and credits. Part 2: the further scenes, the same place by several sensors, spectra | 1: 2.14p; 2: e, f | orchestrator looks at every picture |
| WP-2.14a to k Releases | The packages of [ADR-0008](adr/0008-releases.md), section 7. a (an `orss` that works when installed) first; e (Windows) once the repository is public | see there | see there |
| WP-2.14l Data without a terminal: service | One list of all data with size, source and state; one job fetches everything missing, with progress and cancelling, over HTTP and as `orss data get`; it includes the measured sun, ozone and building the gas table; the running server uses new data at once; `run`, `check` and `mcp` find the sun and the gas table as `serve` does. A design study says what may be included or hosted ready-made | 2.14h | B, security |
| WP-2.14m Data in the Studio | On first start one button gets everything that is missing, with sizes, terms under an information icon, progress and cancel; every "missing" notice has a button instead of a command; no text asks for a terminal. Browser journeys from an empty computer to a simulated car park | l (routes) | B, used by hand |
| WP-2.14n Data in the application | Three parts, with acceptance criteria in [the design](design/data-setup.md): n1 the data files with their notices, one file per source that could have to be taken out; n2 the build puts them into the download, which simulates the car park without network; n3 every product credits the sun and the gas table it used | l, the design | A for the arrays, B |
| WP-2.14k Models by need | Every model as two small archives of release `models-v1`; an index comes with the application, recipes choose from it, and only what a scene lacks is fetched; the same seed gives the same scene either way; several libraries at once, private ones included. Then a button in the Studio | l, the design | B, security |
| WP-2.16 Real against simulated Sentinel-2 | The first comparison with a satellite measurement (owner, 2026-12-23): uniform targets first (radiometry without a scene model), then a piece of a real town from OpenStreetMap beside the real image. Pass criteria are written before the results are looked at. Design in `design/sentinel2-comparison.md` | 2.9, 2.10, 1.4 | scientific |
| WP-2.17 README and documentation | An audit against the code, a structure by what people want to do, short pages, plots that explain concepts and are computed by ORSS itself (owner, 2026-12-23). Design in `design/documentation.md`, then two writers | 2.13g for the pictures | four newcomers' tasks, following only the text |
| WP-2.17f Small stumbling blocks | What a tester met as a new user: a refusal that says models are fetched but not beside the scene and names the step; no advice to rewrite a hand-written scene; one name for each thing a Studio button fetches; the guide's example first; one line about data at `orss studio`'s start; the smoke test's box-car scene named as such and not listed; spectrum ids settled by the server's pack; no streak warning for recipe roofs; a taken port said; a short `air:` line | 2.17 | a test per point, named `wp217f` |
| WP-2.18e Datasets people can trust with their disk and time | From the same test: defaults of a new set, the lawn mix, size against free disk and refusal, set sizes and deletion, a Disk use list (`orss disk`), time estimates checked against truth | 2.4, 2.18a | service tests (`tests/api/test_dataset_disk.py`, `tests/test_cli_disk.py`) and `studio/e2e/datasets-disk.spec.ts` |
| WP-2.18a Get results out | From a newcomer's test of the download: Export of a run (GeoTIFF, ENVI, labels, picture; `orss export`; MCP), a Check button for datasets, guides with a "With the download" way | 2.4, 2.17 | the files read back with the product's values; Playwright journeys of export and check |
| WP-2.18c Two results side by side, and plain words | From the same test: Look keeps pixels, zoom and quantity between results; Compare of two; names by what differs; the first page, rename and delete of projects; caveats in plain words | 2.18a | Playwright journeys (`studio/e2e/compare.spec.ts`), unit and service tests |
| WP-2.17g Further stumbling blocks | No Get data button before the run check has arrived; a notice with a button is a warning mark and the button, not the same words twice; the Datasets button named as elsewhere; `scene new` right about a fetched pack; no advice about the Rust core to an installed package; one short `Data:` line from `run` and `check`; `check` without rewrite advice or an empty cost line; no warnings about spectra on a new example before they are fetched | 2.17f | a test per point, named `wp217g` |
| WP-2.18b Set up without surprises | From a newcomer's test of the Mac download: sensors by name; a small scene said before a satellite run, with a crop at the true pixel size; "smaller than a pixel" quiet; a sun below 20° refused before a run; wrong fields said and stopping Simulate; the flat site example in frame; the drone's height kept; one pixel size per card | 2.17 | Playwright journeys `studio/e2e/setup-wp218b.spec.ts`, `tests/api/test_wp218b_setup.py` |
| CR-7 Noise for the satellite presets | From the critical review of 2026-12-28: a sensor states noise as a signal-to-noise ratio at a reference radiance instead of an aperture; shot plus fixed noise; published digital-number scales; published figures in the Sentinel-2 and Landsat 8 presets (Legion has none); `noise: none` as before | 1.6 | scientific |
| CR-2 Datasets for any frame sensor | From the critical review of 2026-12-28: `sensor.preset` or `sensor.document` instead of `bands`; noise by detector or published ratio; digital numbers; closed bands marked; the sensor's sources and assumed values on the card | 2.4, CR-7 | A |
| CR-5 Numbers for language models | A language model can ask a picture for numbers (`get_spectrum`: a pixel, or the mean, spread and count of a region class or materials, at most 40 bands and 6,000 characters by default), with the values of the HTTP routes; a finished run no longer says spectrum ids cannot be checked when it had a material pack; three small faults of the review of 2026-12-28 (section 7) | 2.1 | tests through the protocol client |

Known and left open on Windows (WP-2.14e): starting a job holds the job lock until the worker has imported ORSS (up to 60 s), so status calls wait; a job's process is recognised by its id alone, which Windows may give to another process; Ctrl+C does not interrupt a wait for a lock; a project named by another case, a trailing dot or an 8.3 name counts as another project in job lists.

Skipped on Windows, so never tried there: what needs a signal, `fork`, a process group, a FIFO or POSIX shell script (the end-to-end `orss doctor` tests that fake `uvspec` and `nvidia-smi`, the test browser of the Studio); what needs permissions that Windows does not have (unreadable or read-only folders, root checks, owners and write bits in the search for data, `--allow` modes of the download key); two tests that hold a lock with `flock` itself; guard pages and `ps` in the renderer's tests.

**Deferred until after M2:** editing by dragging in the 3D view, sensor designer and comparison views; OpenUSD (the YAML scene spec and glTF are enough until M3); asset breadth beyond ten. **Cut:** the engine comparison and Godot work, Pyxel integration, and the custom GPU renderer unless WP-1.5a fails.

## Phase 0: foundations

### WP-0.1 Repository scaffold · `code`

**Scope.** Tooling, packaging, CI and the empty package tree. No domain logic.

**Paths.** Repository root config files, `src/orss/`, `tests/`, `.github/`, `CONTRIBUTING.md`. Do not edit `docs/*.md`, `README.md`, `CLAUDE.md` or `LICENSE` except to add a "Getting started" section to `README.md` under the marked placeholder.

**Acceptance criteria.**
1. `mise.toml` pins Python 3.12, uv and ruff, and defines tasks `setup`, `fmt`, `lint`, `typecheck`, `test`, `check` (lint + format check + typecheck + test) and `clean`.
2. From a fresh clone, `mise run setup` then `mise run check` exit 0.
3. `pyproject.toml`: project `orss`, src layout, Python ≥ 3.12, Apache-2.0, version single-sourced, console script `orss`; ruff (lint + format), mypy strict on `src/`, pytest with markers `slow`, `gpu`, `network`, `external` excluded by default, coverage configured with a 90% threshold. `uv.lock` committed.
4. Package tree with an importable, documented `__init__.py` for each subpackage in the plan (core, materials, atmosphere, scene, render, platform, instrument, truth, io, factory, services, cli, api, mcp), plus `orss.errors` with a base `OrssError`.
5. CLI (`typer`): `orss --version` prints the version; `orss doctor` reports Python version, platform, and whether optional components (Mitsuba, libRadtran `uvspec`, a CUDA device) are available, as a table and as `--json`. Exit code 0 when required components are present.
6. Tests cover the CLI and package import; a test asserts that the default pytest run deselects the four markers.
7. GitHub Actions workflow: on push and pull request, Ubuntu, runs the same `check` task. macOS job only on manual dispatch, to save runner minutes.
8. `.gitignore`, `.editorconfig`, `CONTRIBUTING.md` (setup, tasks, branch and commit conventions, how to run markers).

### WP-0.2 Spike S1: Mitsuba 3 across 400–2500 nm · `science`

**Scope.** Establish whether stock Mitsuba 3 from PyPI can render spectrally correct radiance from 400 to 2500 nm on CPU, and how. Time-boxed experiment with a written result.

**Paths.** `spikes/s1_mitsuba_swir/` only, plus a `spike` optional dependency group.

**Acceptance criteria.**
1. `RESULT.md` answers: which variant works on Apple Silicon CPU; how wavelengths outside 360–830 nm are sampled (does `specfilm` with out-of-range response functions work, or is another approach needed); what must be avoided (RGB-upsampled spectra, default illuminants); any need for a custom build. Each answer cites the script and output that shows it.
2. A script renders a Lambertian plate of spectrally varying reflectance (a known non-flat test spectrum) under a directional emitter of known spectral irradiance at a non-zero incidence angle, for at least 20 bands spanning 400–2500 nm, and compares each band with L = ρ·E·cos θ / π.
3. Reported agreement per band, with the Monte Carlo standard error; the result states plainly whether agreement within 1% was reached for every band, including bands beyond 830 nm.
4. Noise versus samples-per-pixel measured for a 30-band and a 300-band sensor; cost per band estimated.
5. A second case with an inter-reflection (two facing plates or a grey furnace) to confirm multi-bounce transport is spectral, compared with the closed-form result.
6. Recommendation for WP-1.5: the exact mechanism to use, with a minimal code sample.
7. One pytest test (marked `slow`) reproduces criterion 2 at low sample count.

### WP-0.3 Spike S1b: spectral sky and spatially varying spectral materials · `science`

**Scope.** Added after S1, which showed stock Mitsuba has no direction-dependent spectral sky emitter (`envmap` is RGB) and no spectral textures. Find the mechanisms the render backend should use for both. Self-contained experiment.

**Paths.** `spikes/s1b_spectral_sky_texture/` only.

**Acceptance criteria.**
1. Sky: at least three candidate mechanisms compared (uniform `constant` emitter, a dome of area emitters or a quadrature of directional emitters, a Python-registered emitter), each with correctness, variance, cost and limits.
2. Closed-form sky checks per band, at least 12 bands spanning 400–2500 nm: uniform sky on a Lambertian plate (L = ρ·L_sky); a zenith- and wavelength-dependent sky with an analytic irradiance; an occluded sky with a known view factor; sun plus sky without double counting.
3. Materials: at least three candidate mechanisms for per-point spectra compared (blended BSDFs with weight textures, geometry split by material, a Python-registered BSDF or texture reading an index map).
4. Material checks per band: K ≥ 4 distinct tabulated spectra each matching ρ_k·E·cos θ / π; pixels straddling regions give the area-weighted mean (linear sub-pixel mixing); a scalar brightness texture combined with a material index; time and memory against K.
5. A recommendation for WP-1.5 with a working code sample of each chosen mechanism, the guard rails needed, and what stock Mitsuba cannot do.
6. One or two `slow` pytest tests reproducing the varying-sky and sub-pixel-mixing checks.

---

### WP-0.4 Spike S1c: common random numbers across wavelengths · `science`

Added after S1b found that Mitsuba's spectral variants do not share Monte Carlo noise between bands for a pixel that mixes materials (adjacent bands correlate at -0.26; 2.8% band-to-band jitter in one 1024-sample render). Hypothesis: because transfer sources are spectrally flat, render the scene once per transfer wavelength in a monochrome variant with the same sampler seed, so every wavelength follows identical paths.

Questions: are paths identical (single and multiple bounce, Russian roulette, `blendbsdf` choice); is noise shared in practice; is it unbiased; does it reproduce the spectral variant; does it work with the directional, constant and textured-dome sources; what does it cost for about 421 wavelengths; which surface models break it. Deliverable: `spikes/s1c_common_random_numbers/RESULT.md` with tests.

## Phase 1: radiometric core

### WP-1.1 Spectral core · `science`

**Scope.** `orss.core`: spectral grids, spectra, resampling, spectral response functions, radiometric constants and conversions.

**Paths.** `src/orss/core/`, `tests/core/`, `docs/science/physics/spectral.md`.

**Acceptance criteria.**
1. `SpectralGrid`: immutable; float64 nm; strictly increasing and finite, else a specific error; `regular(start_nm, stop_nm, step_nm)` and from-array constructors; bin edges and widths; equality and hashing by value.
2. `Spectrum`: values of shape `(..., n)` on a grid with a `quantity` enum (reflectance, transmittance, emissivity, radiance, irradiance, response); NaN marks missing; arithmetic only between matching grids.
3. Two documented resampling methods: `interpolate` (linear, for point-sampled smooth quantities) and `rebin` (integral-conserving bin average, for moving to a coarser grid). Out-of-range targets yield NaN, never extrapolation. NaN handling documented and tested.
4. Property tests: a constant spectrum is unchanged by both methods; `interpolate` is exact for a linear function; `rebin` conserves the integral to 1e-10 relative on nested grids.
5. `SpectralResponse`: Gaussian from centre and FWHM, and tabulated; normalised band average `∫L·R dλ / ∫R dλ`; effective centre and FWHM.
6. `BandSet`: many responses as a weight matrix applied to a `(..., n)` array in one operation; rows sum to 1; supports a per-band centre shift (for smile).
7. Tests against closed forms: a symmetric response on a linear spectrum returns the value at the centre; a Gaussian response applied to a Gaussian line matches the analytic convolution within 1e-6 relative on a 0.1 nm grid; a tabulated copy of a Gaussian matches the analytic one.
8. Conversions with CODATA constants: Planck spectral radiance (per nm), radiance to photon radiance, wavenumber and micrometre to nm. Tests: Wien displacement peak and Stefan–Boltzmann integral for 300 K and 5772 K within 0.1%.
9. `docs/science/physics/spectral.md` states each equation, when to use which resampling method, and references.

### WP-1.2 Config schemas · `code`

**Scope.** The versioned, declarative documents users and LLMs edit: scene spec, sensor spec, atmosphere spec, run spec. Models, validation, serialisation, JSON Schema export. No rendering.

**Paths.** `src/orss/scene/spec/`, `src/orss/instrument/spec/`, `src/orss/atmosphere/spec/`, `src/orss/services/specs/` (run spec), `schemas/` (generated JSON Schema), `examples/`, matching tests.

**Acceptance criteria.**
1. Pydantic v2 models, `extra="forbid"`, each with `schema_version`. Field names carry units.
2. **Scene spec v0:** metadata; geodetic origin and UTC time, or explicit sun angles; a ground plane with a material; objects as primitives (box, plane, sphere, cylinder) or mesh file references, each with a transform, a material reference, and a semantic class and instance id; materials as a named table mapping to either a spectral-library id or an inline constant or tabulated reflectance, with a BRDF model name (`lambertian` only in v0, enum extensible).
3. **Sensor spec v0:** bands as centre and FWHM, or tabulated response references; framing camera geometry (focal length, pixel pitch, array size) or direct GSD and swath; platform altitude and view angles; detector block (QE, full well, read noise, dark current, bit depth, gain) and optics block (aperture diameter, transmission); all optional blocks have documented defaults.
4. **Atmosphere spec v0:** model name, aerosol optical depth at 550 nm, water vapour, ozone, surface pressure or elevation, plus named presets.
5. **Run spec v0:** references to scene, sensor and atmosphere; spectral grid; samples per pixel; seed; outputs requested.
6. Cross-field validation with errors that give the field path, the offending value and what is valid (for example a material reference that is not in the table, an object with zero scale, bands outside the run's spectral grid).
7. YAML and JSON load and dump; round trip is lossless (property test).
8. `orss schema export` writes JSON Schema for every spec to `schemas/`; a test fails if the committed schemas are stale.
9. At least three valid example documents per spec in `examples/`, each loaded by a test; at least ten invalid fixtures, each asserting the exact error path.
10. Sensor presets as data files: Sentinel-2 MSI, Landsat 8/9 OLI and a generic 10 nm VNIR–SWIR spectrometer, built only from publicly documented band centres and widths, each with its source cited in the file.

### WP-1.3 Material packs · `science`

**Scope.** `orss.materials`: build a *material pack* from OpenSpecLib Format v1 collection files: spectra selected by quantity, geometry, coverage and licence, brought onto one spectral grid, grouped into material classes, with full provenance. No rendering.

**Paths.** `src/orss/materials/`, `tests/materials/`, `docs/science/physics/materials.md`. Additions to `src/orss/errors.py`.

**Acceptance criteria.**
1. Reads OpenSpecLib Format v1 collection files with pyarrow only (no dependency on the `openspeclib` package), following the normative specification; validates `format_version` and the required columns, and refuses a non-conformant file with a specific error.
2. Selection by `quantity` (default reflectance), an allowlist of `geometry` values, a required wavelength coverage, and optional category and name patterns.
3. Licence policy on the per-row `license` field: named policies, with a default that admits only licences permitting commercial use and redistribution without share-alike. `NOASSERTION`, non-commercial, share-alike and unrecognised `LicenseRef-` identifiers are excluded by default. The policy and every excluded licence are recorded.
4. Wavelength axes in nm, µm and cm⁻¹ are converted with `orss.core` (reflectance is a point sample, not a density) and sorted ascending.
5. Missing values: NaN gaps no wider than a configurable limit are filled by linear interpolation and recorded per spectrum; wider gaps exclude the spectrum unless explicitly allowed, in which case the NaNs are kept.
6. Physical range: small excursions outside [0, 1] within a configurable tolerance are clipped and recorded; larger ones exclude the spectrum. Percent-scaled data (values far above 1) is refused with a message naming the likely cause.
7. Resampling to the pack grid uses `interpolate` when the source is no finer than the grid and `rebin` when it is much finer, by a documented rule; spectra that do not cover the pack grid are excluded, never extrapolated.
8. Classes: each spectrum is assigned a material class, by default its `material_category`, overridable by ordered user rules on category and name. A class holds many spectra. `sample(class, rng)` draws one with an explicit `numpy.random.Generator`; the same seed gives the same draw.
9. The pack records, per spectrum: source id, class, name, category, geometry, licence, dataset citation, and what was done to it (gap fill, clipping, resampling method). Per pack: the grid, the selection, the policy, source file checksums and software version. Licence definitions and citations from the source footers travel with it.
10. Save and load round-trip exactly. Building twice from the same inputs gives identical content. A render-ready view guarantees values in [0, 1] and no NaN.
11. An exclusion report lists every rejected spectrum with a reason code, and totals by reason.
12. Tests use small synthetic collection files written in the tests; an optional integration test marked `external` runs against a real release directory when one is supplied by environment variable.

**Change of rule: flexible wavelength coverage (owner, 2026-12-20; revised the same day after scientific review).** Criterion 7's "spectra that do not cover the pack grid are excluded" is replaced. A spectrum that lacks some wavelengths is kept when its overall coverage is good:

- **What counts as measured.** A wavelength is missing when the source has no finite value near it. That includes NaN runs and holes in the source's wavelength axis: a source step wider than the gap limit, and more than about 2.5 times the local median step, is a hole, not something to interpolate across. Samples that are not credible are also marked missing, with their ranges recorded: values outside the clip tolerance, runs of three or more exact zeros, and windows whose sample-to-sample noise is far above the instrument's (unremoved water-vapour bands in field spectra).
- **Floor.** A spectrum is kept when its measured share of the pack range, weighted by nanometres, is at least a configurable fraction (default 0.6). A pack may also name regions that must be measured.
- **Missing wavelengths stay NaN.** Gaps are filled only when narrow (default limit 10 nm) and the flanks show no curvature the fill would erase. Nothing is extended beyond the measured range by default.
- **Per-run view.** A run asks the pack for spectra on its own grid and for the wavelengths its sensor needs. A spectrum is used only if it is measured over all of them; others are skipped and counted, and the change in each class's make-up is reported. The "values in [0, 1], no NaN" guarantee applies to this view. The caller may leave out wavelengths where the atmosphere is opaque.

Why 0.6 and not 0.8. Measured on the OpenSpecLib v0.3.0 release (45,027 reflectance spectra): by wavelength extent alone, 80% coverage of 400–2500 nm keeps 35,209 spectra and the count barely moves between 60% and 90%. But that hides holes inside the axis. With holes counted, every DLR urban spectrum measures 77% of the range (holes at 1329–1390 and 1776–2086 nm) and the median GHISA spectrum 60%, so a 0.8 floor would drop all 5,102 DLR spectra and 96% of GHISA. Counts with holes counted: 13,291 at full coverage, 21,066 at 0.8, 28,149 at 0.7, 35,302 at 0.6. The current code interpolates straight across those holes without recording it (review blocker); a 310 nm bridge is wrong by a median 0.15 in reflectance for leaves.

Real data for integration tests: the public release is downloaded to `data/openspeclib/v0.3.0/` (ignored by git; set `ORSS_OPENSPECLIB_DIR` to it).

### WP-1.4 Atmosphere interface, solar model, analytic backend · `science`

**Scope.** `orss.atmosphere`: the backend protocol and table data model that [ADR-0001](adr/0001-render-decomposition.md) requires; solar position and Earth–Sun distance; extraterrestrial solar irradiance; an analytic clear-sky backend with no gas line structure, for tests, previews and the L1 suite; the table cache. The config-document adapter and the libRadtran backend are later packages.

**Paths.** `src/orss/atmosphere/` (not `spec/`), `tests/atmosphere/`, `docs/science/physics/atmosphere.md`. Additions to `src/orss/errors.py`.

**Acceptance criteria.**
1. Solar position (zenith and azimuth, azimuth clockwise from north, geometric and unrefracted) from UTC time, latitude, longitude and height, implemented from a published algorithm with its reference; within 0.01° of an independent implementation (NREL SPA via `pvlib`, a test-only dependency) over 2000–2050 for sites spanning both hemispheres and all seasons, excluding azimuth within 1° of the zenith.
2. Earth–Sun distance in AU within 1e-4 of the same independent implementation; irradiance scales as 1/d².
3. Extraterrestrial solar spectral irradiance: a default synthetic spectrum (5772 K Planck shape scaled so its integral is a stated total solar irradiance) and a loader for a user-supplied measured spectrum; no measured spectrum is bundled.
4. A frozen `AtmosphereState` (surface pressure, aerosol optical depth at 550 nm, Ångström exponent, single-scattering albedo, asymmetry parameter) and a geometry (solar and view zenith and azimuth, Earth–Sun distance), validated, with units in names.
5. `AtmosphereTables` on a `SpectralGrid`, holding what the ADR's assembly equation needs: direct solar irradiance at the surface on a plane normal to the beam; the sky as coefficients `E_sky,j(λ)` over a named set of angular basis functions (the analytic backend supplies an isotropic sky only); upward transmittance for the view geometry; path radiance for the sun–view geometry; spherical albedo; and the two-way products `T_up·E_dir` and `T_up·E_sky,j`, supplied by the backend so that a line-resolving backend can form them at its own resolution.
6. A backend protocol: `compute(state, geometry, grid) -> AtmosphereTables`, with a name and version used in cache keys and provenance.
7. Analytic backend: Rayleigh optical depth from a published formula with pressure scaling; aerosol optical depth by the Ångström law; direct transmittance by Beer–Lambert with a stated air-mass formula; diffuse sky irradiance and path radiance from stated single-scattering expressions with Rayleigh and Henyey–Greenstein phase functions. Every approximation's validity range is documented, and the backend refuses or warns by a documented rule outside it.
8. Tests against independent oracles: Rayleigh optical depth against published tabulated values; direct transmittance against the closed form; limiting cases (no atmosphere gives the extraterrestrial beam, zero sky and zero path radiance; zero aerosol; symmetry in azimuth); energy bounds (direct plus diffuse downward irradiance never exceeds the extraterrestrial horizontal irradiance); phase functions integrate to one; path radiance against direct numerical integration of the single-scattering source function.
9. A table cache keyed by a content hash of backend name and version, state, geometry and grid; a hit returns identical tables; a corrupted or mismatched entry is recomputed, not trusted.
10. `docs/science/physics/atmosphere.md`: every equation, units, validity limits, what the analytic backend omits (gas absorption, multiple scattering, adjacency, polarisation) and the size of those omissions where a published estimate exists.

### WP-1.7 Product I/O · `code`

**Scope.** `orss.io`: the in-memory product container and its writers and readers. No rendering, no instrument physics.

**Paths.** `src/orss/io/`, `tests/io/`, `docs/guides/products.md`. Additions to `src/orss/errors.py`.

**Acceptance criteria.**
1. A `Product` container: named arrays, each `(rows, cols, bands)` or `(rows, cols)`, with units, a kind (radiance, reflectance, digital number, transfer, mask, truth), and per-band metadata (centre and FWHM in nm, names); validated for consistent shapes.
2. A provenance block: content hash of the input documents, seed, software and renderer versions, and the spectrum ids used with their licences and citations; required on every product that is written.
3. Zarr writer and reader (v3, chunked, compressed, float32 by default with dtype preserved on request); round trip is exact.
4. ENVI writer and reader for cubes (BSQ, BIL and BIP; header with wavelengths, FWHM, band names, data type, byte order, interleave); output is read back correctly by an independent reader (`spectral`, a test-only dependency).
5. Quick-look PNG: three chosen bands or one, percentile stretch with stated percentiles, NaN shown distinctly; deterministic bytes for the same input.
6. Writes are atomic (temporary sibling then rename), refuse to overwrite unless asked, and never write outside the target directory; partial outputs are removed on failure.
7. Outputs contain no wall-clock timestamps unless one is supplied, so identical inputs give identical files where the format allows; where it does not, content equality is tested.
8. Large products: a 1024 × 1024 × 200 float32 cube writes and reads in bounded memory (chunked), verified by a test marked `slow`.
9. `docs/guides/products.md` describes each format, the array conventions and the provenance fields.

### WP-1.5 Render interface and Mitsuba backend · `science`

**Outline.** The backend protocol; scene spec to Mitsuba scene; sun and sky emitters from atmosphere tables; framing camera; radiance cube as an xarray dataset; the L1 analytic validation cases from the plan (plate, furnaces, facing plates, shadow edge, mixed pixel).

### WP-1.6 Instrument model v0 · `science`

**Goal.** Turn an at-aperture spectral radiance cube into the detector signal a sensor described by a sensor document would record: band integration, radiance to electrons, noise, fixed-pattern non-uniformity, saturation and quantisation, plus the analytic signal-to-noise ratio. Spatial effects (point spread function, smile, keystone, pushbroom geometry) are WP-3.x.

**Paths.** `src/orss/instrument/` (not `spec/`), `tests/instrument/`, `docs/science/physics/instrument.md`.

**Acceptance criteria.**
1. Band radiance: for each band, the response-weighted mean radiance (W m⁻² sr⁻¹ nm⁻¹) and the band-integrated radiance (W m⁻² sr⁻¹), using `orss.core.BandSet`; the input grid must resolve the bands (the core's guard is not bypassed).
2. Radiance to electrons, from the radiometric equation stated with its assumptions (on-axis, no cos⁴ fall-off, uniform scene over the pixel's field of view): electrons = t · QE · τ_optics · A_aperture · Ω_pixel · ∫ R(λ) L(λ) λ/(h c) dλ, with Ω_pixel from focal length and pitch (framing camera) or from GSD and altitude (GSD camera). Proven against a hand-computed case and against an independent implementation of the equation in the test, for both camera kinds.
3. Noise, all randomness from a `numpy.random.Generator` passed in: photon shot noise (Poisson on signal electrons), dark current (Poisson on dark electrons), read noise (Gaussian), applied in that order; seeds derived with `SeedSequence`; identical outputs for identical inputs and seed.
4. Fixed-pattern noise: photo-response non-uniformity (multiplicative per pixel and band) and dark-signal non-uniformity (additive), each a map generated once from its own seed and reusable across frames.
5. Saturation at the full well, then gain and quantisation to digital numbers with the sensor's bit depth (clipping to the representable range), with an explicit rounding rule.
6. Analytic SNR per band for a given radiance: shot, dark and read terms, and quantisation noise (Δ²/12).
7. Tests: (a) the Monte Carlo mean and variance of electrons and DN against the analytic values with |z| < 5 from independent seeds, across signal levels from read-noise-limited to near full well; (b) a photon-transfer curve recovered from simulated flat fields gives back the configured gain and read noise within stated tolerances; (c) saturation and clipping at the exact limits; (d) a published SNR or noise-equivalent radiance figure for a real sensor reproduced within a stated tolerance, with the citation, or, if none can be reproduced from the parameters available, an explanation of why and a check against a hand calculation instead.
8. Units in every name; docstrings give equation, units, validity and reference; `docs/science/physics/instrument.md` gives the derivations.

### WP-1.8 Services, project store, jobs · `code`

**Goal.** The service layer every interface calls (CLI, HTTP API, MCP server, Web Studio): projects that hold versioned documents, and a local job runner for long operations. No interface logic here; no rendering (jobs run any registered operation).

**Sub-packages.** WP-1.8a project store and document revisions (`src/orss/services/projects/`); WP-1.8b job runner (`src/orss/services/jobs/`). They share only a small interface: a job may name a project and write its outputs inside it.

**Acceptance criteria.**
1. A project is a directory with a documented layout (manifest with `schema_version`, documents, revisions, outputs, cache), created, opened, listed and described through `orss.services`; every path is resolved inside the project root, refusing traversal, symlinks out of the project and names unsafe on any of macOS, Linux and Windows.
2. Scene, sensor, atmosphere and run documents are stored as text (YAML) and validated with `orss.services.specs` on every save; each save creates an immutable revision with a content hash, author string and message; list, get, diff (structured, by JSON pointer, plus a unified text diff) and restore (as a new revision) work; concurrent saves from two processes never lose a revision or corrupt the store.
3. Edit operations for language models: apply a JSON Patch (RFC 6902) or a merge patch to a document, validated before it is saved, returning the issues in the specs' format if invalid, and the new revision if valid; a "dry run" mode returns the result without saving.
4. A job runner with submit (operation name, parameters as a validated model, optional project), status, progress (fraction, stage text, log tail), cancel, result and listing; jobs run in worker processes (spawn), survive the submitting process (state persisted on disk), and a crashed worker is reported as failed with its error; cancellation is cooperative with a hard deadline; a cost estimate (time and disk, with stated confidence) is available before submission for operations that provide one.
5. Every result and error is a typed, JSON-serialisable model, suitable for the HTTP API and MCP server; errors name what was wrong and what would be valid.
6. Tests: concurrency (several processes saving and submitting), crash and cancel, path-safety attacks, round trips; no network; files only under `tmp_path`.

### WP-1.9 libRadtran backend · `science`

**Outline.** Optional external-process backend producing the atmosphere tables; skipped when `uvspec` is absent; cross-checked against the analytic backend in its valid regime and against published values.

### WP-1.10 End-to-end pipeline and L1 suite · `science`

**Outline.** `orss run`; the flat-site example; the L1 validation suite and report generator. **Milestone M1.**

---

## Sub-packages (from 2026-12-20)

Development moved to smaller packages built by Sonnet agents. A package above is now an *integration branch*; each sub-package below is one agent's scope and merges into that branch. The three reviewers review the assembled package once, against the package's acceptance criteria (AC).

| Sub-package | Scope | Covers | Needs |
|---|---|---|---|
| **WP-1.3a** | Reader, licence policy, selection: make `collection.py`, `_spdx.py`, `licence.py`, `selection.py` pass lint and types; a synthetic collection-file factory for tests; tests; fix what the tests find | AC 1–3, class rules of AC 8 | saved implementation |
| **WP-1.3b** | Per-spectrum processing (`processing.py`): unit conversion, gap fill, range check, resampling; tests against independent oracles; fixes | AC 4–7 | saved implementation |
| **WP-1.3c** | Pack, build, exclusion report: tests, public API, determinism, optional integration test, `docs/science/physics/materials.md`, throughput | AC 8–12 | 1.3a, 1.3b |
| **WP-1.4a** | Solar position, Earth–Sun distance, direction vectors | AC 1–2 | — |
| **WP-1.4b** | Solar irradiance; `AtmosphereState`, geometry, `AtmosphereTables`, sky basis, backend protocol | AC 3–6 | — |
| **WP-1.4c** | Analytic clear-sky backend and `docs/science/physics/atmosphere.md` | AC 7, 8, 10 | 1.4b |
| **WP-1.4d** | Table cache | AC 9 | 1.4b |
| **WP-1.7a** | Product container, provenance, canonical JSON, read limits, safe-write helpers: tests and fixes | AC 1, 2, 6 | saved implementation |
| **WP-1.7b** | Zarr store: tests and fixes, large-cube memory test | AC 3, 7, 8 | saved implementation |
| **WP-1.7c** | ENVI writer and reader: tests against an independent reader, hostile inputs, fixes | AC 4 | saved implementation |
| **WP-1.7d** | Quick-look PNG: tests and fixes; `docs/guides/products.md` | AC 5, 9 | saved implementation |

"Saved implementation" means code written by the first development agent before re-scoping: complete or nearly so, untested and unreviewed. Sub-package agents test it against the acceptance criteria and fix what they find; they do not redesign it.

## Phase 2: interfaces (LLM-first and interactive)

| ID | Package | Tag |
|---|---|---|
| WP-2.1 | MCP server over the service layer: tools, resources (schemas, examples, presets), images in results, stdio and HTTP transports, tool-contract tests | `code` |
| WP-2.2 | HTTP API (FastAPI) with OpenAPI, server-sent progress events, static hosting of the Studio | `code` |
| WP-2.3 | Web Studio shell: projects, scene editor (form and document views), sensor designer with band plots, run queue | `ui` |
| WP-2.4 | Web Studio results viewer: band selection, click-for-spectrum, truth overlays, comparison | `ui` |
| WP-2.5 | Web Studio 3D viewport: scene preview, selection, placement, sun and view gizmos | `ui` |
| WP-2.6 | User documentation: tutorials, LLM usage guide, tool reference, `llms.txt` | `code` |

Every package in this phase is verified by using the running app or, for the MCP server, by a real model session completing a task with the tools (see ORCHESTRATION.md). Each gets end-to-end tests against the real backend and a usability review.

**Milestone M2.**

## Later phases (outline)

In the order of work; the numbers are names and stay as they are.

| Phase | Content | Milestone |
|---|---|---|
| 3 | Instrument spatial and geometric model: PSF and MTF, smile, keystone, pushbroom with per-line pose, orbits and flight lines, RPC output; L4 suite | M3 |
| 4 | Scenes and truth: OpenUSD contract and schema, mesh import, geodata scene builder, target library, BRDF models, vegetation, truth layers; L3 (RAMI/ROMC) | M4 |
| 5 | Dataset factory: randomisation, batch runs, ML dataset writers, STAC; L5 real-data comparison; L6 train-on-synthetic pilot | M5 (optical v1.0) |
| 6 | Fast GPU renderer, gated on measured need and GPU access | M6 |
| 9 | Water and bathymetry (owner's request of 2026-12-21; since 2026-12-23 before thermal and the active sensors): waves, turbidity, algae and cyanobacteria, depth, benthic cover, light path through the water; see Phase 8 in [the plan](DEVELOPMENT_PLAN.md) and WP-8 below | M9 |
| 7 | Thermal infrared, 3 to 14 µm: WP-6.1 to WP-6.17, listed in [ADR-0007, section 9](adr/0007-thermal.md#9-packages) | M7 |
| 8 | LiDAR, then SAR scoping | M8 |

## Water and bathymetry (WP-8, milestone M9)

Design, criteria and planted faults: [ADR-0009](adr/0009-water.md) (proposed). About a day each, in this order. Data D1 to D8 wait for the owner's approval; until then the packages use values marked illustrative.

| Package | Acceptance in short | Needs |
|---|---|---|
| WP-8.0 Design | ADR-0009 and [water.md](../science/physics/water.md), after scientific review | none |
| WP-8.1a Closed-form column | Water that only absorbs, behind the final interface; Beer–Lambert | 8.0 |
| WP-8.2 Flat water in the tracer | Reflection, refracted ray, level bottom; Fresnel, absorption and furnace cases; other scenes unchanged to the byte | 8.1a |
| WP-8.2b Mirrored sky without steps | Water, glass and metal look the sky up unbinned: no step above 1 % across flat water; exact nadir independent of the sun's azimuth within 0.5 %; mirrored radiance within 3 % of the solver's to 60° (the accuracy at every wavelength is WP-1.4o's); matt scenes unchanged to the byte | 8.2 |
| WP-8.3 Water in documents and Studio | `water` block and presets, old hashes unchanged; a pool over sand seen in the Studio at 1, 3 and 10 m | 8.2 |
| WP-8.1b Solver | Scattering behind the same interface; Mobley 1 and 6, furnace, bounce order. Histories hold 16-bit symbol numbers, so the full direction grid (29 × 15 = 435 nodes) cannot go to every term at 60 depth nodes (6 terms: 156 600). Way out: only the path light `P` under the sun needs the grid (60 × 435 = 26 100); `P` under the sky and `B_z` (sun, sky), `B_x` (sun) depend on \|u\| alone (4 × 60 × 15 = 3600); the bounces are one row per depth node and bottom spectrum. About 29 700 symbols plus materials and bounces, under 65 535. Needs separate direction nodes for each term. Built that way; still open: the rule for the glow around the sun (ADR-0009, 1.3) | 8.1a |
| WP-8.4a Reference tracer, flat | Agrees with 8.1b at sun 30° and 60°; table of sideways spread with its own test. Built: [note](../science/physics/water-reference.md), `validation/reference_water.py`, table in `validation/reference_water_spread.json`. The review's figures in 8.10a are the light from the bottom alone (`bottom_ratio`) and are all within 0.13 of the table | 8.1b |
| WP-8.5 Constituents | Fresh and sea water, minerals, algae, cyanobacteria with vacuoles, dissolved matter; Secchi depth and `Kd(490)` | 8.3, 8.1b; D2–D4, D8 |
| WP-8.5b Water in the Studio | Set up chooses the kind of water (with swatches from the optics), shows the Secchi depth and adjusts the four amounts; `orss.services.water` and `/water/kinds`, `/water/describe` | 8.5, 8.3b |
| WP-8.6 Truth layers | Depth seen and depth below, bottom elevation with datum, glint, water-leaving light, bottom share; parts add up within 1e-6 | 8.3, 8.1b |
| WP-8.7 Wind and glint | Cox–Munk glint within 1 %, second water hit, whitecaps, warnings and refusals | 8.2 |
| WP-8.8 Waves | Wave spectrum and swell; slope variance independent of pixel size within 2 % | 8.7 |
| WP-8.9a Shape of the bed | Walls at the outline and at steps; sloping bottom; depth and depth below right at steps, walls and slopes (1 mm); tilted bottom within 3 % to 20°; white furnace. Built; the light on walls is approximate, mean error 15 % under a clear sky and 11 % overcast, walls to 20 m ([water.md](../science/physics/water.md)) | 8.3, 8.1b |
| WP-8.9c Hulls in water | A water body fills everything below its level, so an open boat whose floor lies below the waterline shows water inside. The inside of a closed or open hull that reaches above the water stays dry, for objects named as floating; depth, labels and shadow right at the hull; a sunken object still fills; no cost for scenes without floating objects. Tested with `boat_inflatable` and a box with an open top in closed form. Built ([water.md](../science/physics/water.md#floating-hulls-wp-89c)) | 8.9a | B |
| WP-8.9b Depth grids and shore | Gridded depths, datum, tide, outline and shoreline with terrain | 8.9a |
| WP-8.10 Benthic cover | Layered bottoms; edges within 0.06 of the contrast | 8.4a, 8.9a; D5–D7 |
| WP-8.10a Sideways spread of light | The review of WP-8.1b measured a square dark patch (0.05 in sand of 0.4, side equal to the depth, nadir), true over column radiance: (`a` 0.2, `b` 1.0) 2 m 1.45; clear water 5 and 10 m 1.35 and 1.54; coastal (0.15, 2.0) 2 and 5 m 1.95 and 2.61; blue water 10 m 1.13; pure water 1.01. View 40°: to 3.19. Side half the depth 1.8 to 4.6, twice 1.13 to 1.45, four times 1.02 to 1.13. These are ratios of the light from the bottom alone; WP-8.4a's independent tracer finds 0.03 to 0.12 more and stores total light, bottom light and contrast (`validation/reference_water_spread.json`). Accept: the run reproduces the stored `contrast` within 0.03, tested with \|z\| < 5 against both standard errors | 8.4a, 8.9a |
| WP-8.10b Sky glow under water | The light of a sky that is not uniform, against the review's Monte Carlo (bottom 0.3, uniform-sky rule today): CIE clear sky nadir −3 to +4 %, view 60° −12 to +7 %; hazy glow −10.6 to +9 %; brighter or darker horizon at most 3.5 %. A rule that moves the sky's vertical share over tan of the sun's angle in water to the sun's table gets sun 60° to −3.3 to +3.4 % but deep water at sun 30° worse (−5 %): not enough. Accept: every case within 3 % | 8.1b |
| WP-8.4b Reference tracer, waves and walls | Reference images of rough water, ships, walls and edges | 8.4a, 8.8 |
| WP-8.11 Shadows and walls | Ship shadow within 0.03 (clear) and 0.15 (coastal) of open water; the upward ray | 8.4b, 8.10 |
| WP-8.13 Scum | Patches of floating cyanobacteria as a surface material | 8.5 |
| WP-8.14 Studio and guide | Water panel, presets, depth views, warnings, limits in plain words | 8.6, 8.10 |
| WP-8.15 Validation report | All cases of ADR-0009, section 9 | 8.5, 8.8 |
| WP-8.16 Bathymetry study | Known depth recovered in clear water, lost in turbid water, where predicted | 8.6, 8.10, 8.15 |
| WP-8.12 Focus | Light focused by waves on the bottom, seen at 0.05 m pixels | 8.8, 8.9a |
| WP-8.18 Layers in depth | Up to 8 layers of different content | 8.5 |
| WP-8.17 Rust | The water parts of the loop, with the proofs of ADR-0006 | 1.16d3, 8.16 |

## Backlog

- On Simulate, Start run is off while the server is down (for the Simulate developer).
- Terrain files of earlier cuts stay in the folder when `scene new terrain --into` or `import_terrain` cuts again; offer to remove those no scene or revision reads (from the review of WP-2.9c).
