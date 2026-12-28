# WP-2.7 Mini dataset: plan (no code yet)

Goal: one command makes 100 labelled chips from car parks and lawns, with measured throughput.

## Measured (8-core, 24 GB Mac, 5 bands 400-1000 nm, gas table, real assets, 0.125 m pixels, 16 samples)
| Run | Wall | Atmosphere | Render | Peak memory | Load (1 min) |
|---|---|---|---|---|---|
| car park 64², nothing cached (builds packs) | 146 s | 17.2 s | 14.0 s | 2.6 GB | 12 |
| car park 64², caches warm | 16.4 s (14.6 s CPU) | 0.2 s | 9.3 s | 2.5 GB | 26 |
| lawn 64², warm | 15.1 s (11.9 s CPU) | 0.2 s | 7.6 s | 2.2 GB | 22 |

256² at load 190-245 (upper bounds): car park 16 samples 71 s run, 63 s render; 64 samples 124 s run, 117 s render; lawn 16 samples 62 s. Startup adds about 12 s per process (105 s on the first). Peak 3.3-4.1 GB, product 4 MB.
Sunlit median noise (the run's estimate, an upper one): car park 3.0 % at 16 samples, 1.5 % at 64; lawn 6 % at 16. Shadow: car park 16-23 % at 16, 8-13 % at 64.
**Not measured:** 128 and 256 samples (by a line through 16 and 64: about 3 and 5.5 min render at that load), parallel workers, a quiet machine.
## 1. Dataset document (`kind: dataset`, `schema_version: 0`, `extra="forbid"`)
| Varies | Distribution (recommended) |
|---|---|
| recipe | car_park 0.8, lawn 0.2 (vehicle-free negatives) |
| car park | bays uniform 16-48; standard uk/us 50:50; occupancy uniform 0.1-0.95; condition uniform 0-1 |
| lawn | width, depth uniform 20-45 m; trees 0-6; condition uniform 0-1 |
| sun | date uniform over a year, solar hour 8-16, latitude 35-58° N; sun angles computed; redrawn if zenith > 70° |
| air | season's mid-latitude profile; AOD550 log-normal (median 0.12, clip 0.03-0.6); water vapour ±40 %; continental/urban/maritime |
| view | off-nadir uniform 0-20°, azimuth uniform; camera heading uniform 0-360° (needs P1) |
| sensor | one fixed 5-band frame camera in v1 (blue, green, red, red edge, NIR); GSD uniform 0.10-0.15 m |
| seed | one integer in the document |

Reproducibility: every draw is `SeedSequence(seed, spawn_key=(scene_index, purpose))`, purposes {layout, scene, sun, air, view, render, noise}; random access, so scene 57 is the same alone, in any order, with any worker count and when the count grows. Recipe and run seeds are 53-bit words of it. The dataset keeps every drawn value and the three generated documents per scene.
Reason: explicit distributions in the document, no hidden randomness.
## 2. One chip
- 256 x 256 px (32 m at 0.125 m; a 4.5 x 1.8 m car is about 36 x 14 px; one chip holds several bays).
- `images/<id>.tif` float32 TOA reflectance from **noisy** radiance (the run's `dn` chain, calibrated back: an inverse to add in `orss.instrument`), 5 bands; `radiance/<id>.tif` clean; `surface_reflectance/<id>.tif`; `rgb/<id>.png` (one fixed stretch for the whole set, not per image).
- `masks/class/<id>.png`, `masks/surface/<id>.png` (asphalt, concrete, paint, grass, soil, ..., derived from material abundance, since today's class is only "ground" for all pavement and turf), `masks/instance/<id>.png` (16 bit), `shadow/<id>.tif`, `abundance/<id>.npy` over the fixed surface list.
- Class ids differ from scene to scene today (alphabetic per scene): the factory remaps to one fixed taxonomy.
- `annotations/<split>.json`: COCO, vehicles only, box from the visible instance mask, uncompressed RLE, plus `visible_px` and `visible_fraction` for every instance; under 20 px `iscrowd` (pycocotools ignores them; torchvision drops or mislabels some, as the card says). No amodal boxes.
- Optical blur (WP-1.7d) belongs in the run, between radiance and detector, and reaches the chip through the `dn`; until then the card says it is missing. No third-party photo crops in any image.
- TIFF (tifffile, already a dependency) and PNG (Pillow) load without ORSS; no new dependencies. STAC: later (scenes have no real place). TorchGeo: the folder pairs suit a `NonGeoDataset`; a loader comes with the pilot.
## 3. Splits
- Unit of splitting is the **scene**; all crops and any re-imaging of it share a split.
- A car park's layout depends on bays, rows and standard, not on the seed. The unit held out is the site (same rows and outline), interleaved between splits. It does not separate layouts: every val and test car park's bays lie on those of a training car park (docs/guides/datasets.md).
- Scene index maps to a split by a seeded permutation within blocks of 20 (14 train, 2 val, 2 test, 2 test_assets); stable when the set grows.
- 9 of the 37 vehicle models, at least one per kind, listed in the dataset document, appear **only** in `test_assets`; train, val and test never see them. This needs a filtered asset library (no recipe change expected).
- Not held out: library spectra, hand-drawn car paints, building and tree models (stated in the card).
## 4. Cheap chips without dependence
- **Recommend: one scene, one render, one chip in v1.** 100 chips are 100 scenes. Revisit with 2-4 crops once the 256²/512² times show what a crop saves.
- Sun, view and GSD change the traced paths: no reuse. Air changes the fitted sky shapes (read in the code, not tested), so with today's renderer it needs a new trace too; ADR-0001's "re-image under new air" is not available as built.
- A new sensor band set or noise draw could reuse a trace, but the run service does not keep traces and the chips would be copies: not in v1.
- Keep the material pack loaded in each worker and reuse the atmosphere cache; these do not couple chips. `manifest.jsonl` records scene index, split group, draws and hashes for every chip.
## 5. Run time, resources, failure
- Samples: 64 for both. **The lawn's is provisional**: measured at 256², sunlit median 3.2 % (560 nm), 2.2 % (840), 114 s wall at load 140. Cause: each path picks one of the ground's materials; WP-1.10g counts them all by share. Repeat the lawn when it is on main.
- Render noise at most half of the chip sensor's own noise in sunlit pixels, computed from the sensor and checked in P3; shadow noise recorded per chip.
- Chips run one at a time in the queue; the build is a job that stops and resumes by chip.
- At the measured load: about 2 min per car park chip, so 3.5-4 h or more for 100 one at a time; less on a quiet machine.
- With fresh sun and air per scene the atmosphere is computed every time (17 s measured once, loaded).
- Workers: processes, default 2, at most `memory budget / 4.5 GB`; renderer threads compete, so measure 1, 2 and 3.
- Disk: 4 MB per run product at 256², so allow 1 GB per 100 chips with the exports and the cache.
- Resume: each chip is built in a temporary folder and renamed into `<cache>/<document hash>/<id>/`; a rerun skips finished chips. A job's output folder must be empty, so the job assembles it from this project cache with hard links.
- A failing chip is recorded in `failures.jsonl` with its draws and the run continues; no retry with another seed (it would bias the set); over 10 % failed stops the build; an incomplete set is marked so and exits non-zero. A dead worker fails only its chip.
## 6. Is the set usable (`dataset check`)
- Class and surface pixel shares, vehicles per chip and by size, per split; per-band percentiles; histograms of each drawn value.
- Fails on: NaN, constant chip, identical or near-identical pair (8x8 thumbnails), a mask without its image, a split group in two splits, a held-out asset in training. Reports noise and clipped share.
- `contact_sheet.png` (RGB with boxes), and `README.md` dataset card: recipe of generation, asset authors and licences (from each run's credits), spectra with licence and citation, hand-drawn spectra listed, solar and gas sources, versions.
- Known limits for the card: no optics blur or motion (sharper than real), condition near 0.9 not checked against photographs, Lambertian only, one surroundings mean, no terrain, only two site types, illustrative spectra, unvalidated against field data.
## 7. Names
- `orss.factory`: pure draws, chip export, checks. `orss.services.datasets`: `plan_dataset`, `build_dataset`, `check_dataset`, `dataset_chip` (one index).
- CLI: `orss dataset plan|build|check|chip`. Job operation `dataset.build` (existing job system: progress per chip, cancel between chips). MCP: `plan_dataset`, `build_dataset`, `check_dataset`, then `watch_job`. HTTP: the job route.
## 8. Packages (about a day each)
| Id | Scope | Testable outcome |
|---|---|---|
| P1 (done) | `acquisition.image_top_azimuth_deg`, clockwise from north | an asymmetric scene and its shadow turn as computed by hand; unset leaves output byte for byte |
| P2 | dataset document and draws | scene 57 identical alone, shuffled, and with count 60 or 1000; no layout or held-out asset crosses splits |
| P3 | chip export: remap, surface classes, TIFF/PNG/COCO | a tiny scene's boxes and masks match hand geometry; files open with tifffile, Pillow and `json` only |
| P4 | build service, workers, resume, failures, CLI | kill and resume gives identical bytes; 1 and 2 workers identical; an injected failure is recorded; throughput report |
| P5 | checks, contact sheet, card | each planted fault is found; every asset and spectrum is credited |
| P6 | job and MCP adapters | submit, cancel and resubmit through the job runner and MCP |
| P7 | build the 100 chips, measure, look | the set passes `check`; times and contact sheet in the report |

Order: P1 and P2 first, P3, P4, then P5 and P6, then P7.
## Car parks that fill the image (WP-2.11l)

The bays of the first sets (16 to 48) give a car park of about 30 m, too small for images of 100 m
and more. `car_park.fill_image` draws, in place of a bay count, the sides of the lot: the image's
side (`chip_px` times the drawn ground pixel) times 1.05 to 1.35, within 32 to 260 m. The recipe
layout `large` makes it (`orss.scene.recipes.parking.large`). It is a new field, so documents
without it draw as before, and each lot comes from its scene's seed, so splits need no sites.
Chosen, not surveyed. Weakness: the store and street are outside the picture in many images.

## Open
- The lawn's sample count; whether render noise is within half the sensor's (P3).
