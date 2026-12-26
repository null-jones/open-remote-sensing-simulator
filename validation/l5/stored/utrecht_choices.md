# Choices for the synthetic Utrecht (WP-2.16c), written before rendering

Written and committed before any tile was rendered and before anyone opened the Sentinel-2 image
of the place. Nothing here was chosen by looking at that image, another picture of the area or a
web page showing it. A later change is marked "after seeing the image".

The map is © OpenStreetMap contributors (ODbL 1.0), as of 2025-06-12T10:46Z. Angles and band
responses are from the metadata of the product, "contains modified Copernicus Sentinel data 2025".

## Known beforehand, from step A (nothing is corrected for it)

Added after `wp/2.16ab-desert` finished, while the one tile that measures time and noise was
rendering and before the other 35; nothing above changed:

- At the Gobabeb desert site ORSS is 1 to 6 % brighter than the satellite in every judged band.
  The prediction for Utrecht stays as ORSS makes it.
- The real dark water was brighter than the range ORSS predicted from black to grass surroundings.

## Changed after the timing tile, before anyone saw the image: placing on the grid

`acquisition.map_grid` alone does not put a tilted view on its grid. Its camera keeps square
pixels (the geometric mean of the two ground sides), so at 10 degrees off nadir the ground of a
pixel is stretched by 1/cos(10) along the view's azimuth against the other direction: a tile of
420 m is out by 2.3 m (0.23 pixel) at its corners, and neighbouring tiles err in opposite
directions. A seam test on a made-up scene showed it; no real picture was involved.

So each tile is rendered on a grid three times finer (and 1 product pixel wider on every side)
with a ninth of the samples per fine pixel, the same rays in all, and each fine pixel is binned
onto the product's pixels by where its centre meets the flat ground, a fine pixel across a border
shared by area. Each product pixel is covered whole by the render of the one tile it belongs to,
so no pixel is pieced together from two tiles. The fine pixel adds a box of 3.3 m to the pixel's
own of 10 m before the blur (MTF 0.955 at Nyquist): accepted and not corrected. (This said the picture
is therefore softer than the sensor's; the review found its 10 m bands about 0.04 sharper at
Nyquist than the sensor's.)

## Scene

| Choice | Value | Reason |
|---|---|---|
| Picture | 252 x 252 pixels of 10 m, EPSG:32631, from (644760, 5777520) | the design's area, on the product's grid |
| Tiles | 6 x 6 of 420 m; each scene 30 m beyond its render grid on every side (480 m inside) | the design |
| Frame | one local frame, centred on the picture, for all 36 scenes | the importer scatters wood and garden trees on a lattice fixed to the scene frame: with a frame per tile, neighbours would place different trees along a border |
| Placing on the grid | `acquisition.map_grid` on a 3 times finer grid, then binned by true ground position | changed after the timing tile, see below |
| Importer options | defaults, except `pixel_m` 10 (level of detail) and `allow_empty` (a tile of bare fields is still a tile) | nothing is tuned |
| Scene seed | 20250612 for every tile | what is assumed about one element (height, roof) is then the same in every tile |
| 3D models | the owner's library (vehicles, vegetation); published models off; no military models (the importer takes none) | trees matter at 10 m: crowns cover much of a suburb, and leaves are what makes them bright in the near infrared. Cars hardly do (a car is 8 % of a pixel), but cost little at the coarsest level of detail |
| Ground | flat, height 0 | the area is within a few metres of flat |

## Light, air and sensor

| Choice | Value | Reason |
|---|---|---|
| Sun | from the metadata's angle grid at the middle of the picture (zenith 30.64, azimuth 155.81) and the product's Earth-Sun distance | measured |
| View | mean of the ten compared bands at the middle of the picture, detector 1 | the detector masks are part of the sealed image and were not read; the lake's window 4 km away, read by the step-A work, is all detector 1. Detector 2 would differ by 0.4 degrees in zenith and 10 in azimuth, at 10 degrees off nadir: negligible. One view for all bands (they differ by under 1 degree on the ground) |
| Azimuths | taken as clockwise from true north | the grid's north is 1.7 degrees off; the review has since verified that the product means true north |
| Aerosol | AERONET Cabauw 2025-06-12, mean of 10:43 and 10:53, all eight depths | measured, 22 km away |
| Aerosol kind | single-scattering albedo 0.925, asymmetry 0.70 (ORSS's continental values) | Cabauw's file has neither; a rural-to-suburban inland site |
| Water vapour, ozone | the same records (1.39 cm, 357.8 DU) | measured |
| Profile, pressure | mid-latitude summer, 1013.25 hPa at the ground | season and sea level |
| Bands | all 13, with the product's measured responses at 1 nm | the ten compared and three cheap ones |
| Surroundings | one spectrum for all tiles: the mean surface reflectance over the 36 simulated tiles, from a first pass at 18 samples, linear between the band centres | the design's "seams" |
| Blur | the preset's in-flight MTF and native pixel sizes, once, on the joined picture; a margin is rendered beyond the outer sides | the design's "blur" |
| Samples | 1026 per product pixel (114 on each of its 9 fine pixels) | the design's 1024; the timing tile's noise per pixel before the blur was given as 2.3 % at 560 nm and 3.1 % at 840 nm: about 16 times too high (see the last section) |
| Render seeds | `SeedSequence([20250612, pass, row, column])` | independent tiles |
| Registration | none: the picture is made on the nominal grid | the shift is step d's |

## Numbers committed with the picture

Per band, over the 252 x 252 pixels of top-of-atmosphere reflectance after the blur: mean,
standard deviation, 5th and 95th percentile. Land-cover shares from the simulation's `abundance`
(the share of each material, grouped by name). The picture itself stays outside git.

## Changed after a first complete render, before anyone saw the real image: one render seed

The first render gave each tile a run seed of its own. ORSS draws the spectrum of a `class`
material from the run's seed, so each tile had its own grass, paving and soil: square blocks,
seen in the synthetic picture (up to 0.02 in B08 reflectance across a tile border). Its numbers
were never committed. All tiles of a pass now share one seed and both passes were rendered again.
The seam tests had missed it, using constant reflectances; a test with a mapped meadow now covers
it. What one seed does not mend: spectra drawn per object are keyed on the object's position in
its scene's list, so an object cut by a tile border can differ on the two sides. Noise patterns
may also repeat from tile to tile. Neither is corrected.

## The history was rebuilt, 2026-12-24

The branch this one stands on was given a new history, for a licence reason that has nothing to do
with Utrecht. The commits of this work were replayed on the new one, in the same order and with
the same content, after the numbers were committed and before the real image was opened. Their
first hashes, which date them:

| first | now | what |
|---|---|---|
| a4bd3ded | 14f29ed4 | choices, before any rendering |
| a8e024cb | 63b2f01d | what step A had shown |
| 16f584a2 | 3d05bbaa | when that note was added |
| 31e3e169 | 646b47ca | the finer grid, before the 36 tiles |
| 5026d456 | 29e981d8 | test of the whole run |
| a8ec5c61 | 44823b40 | state of the first render |
| 2071a6d2 | 8de61d61 | one render seed |
| 468677ef | cdea9ffe | the numbers |

## Two versions, decided on 2026-12-24 before anyone saw the real image

The picture above was made with ORSS as it was before realistic walls and roofs (WP-2.10e) and
before the sky's light was fitted to walls (WP-1.4o). It stays as it is. A second picture is made
with the same choices and the ORSS that is published with the result, after an independent review
of these choices and of the script, and its numbers are committed before the real image is opened.
A fault the review finds is mended in the second picture only, and named here.

Both are judged by the same limits (`docs/development/design/sentinel2-comparison.md`, B1 to B7)
and both stand in the result. The headline is the second, whichever does better.

### What the review changed for the second picture, before anyone saw the real image

- The noise figures of the first picture (and of the timing tile) were about 16 times too high:
  ORSS's `radiance_noise_*` is already a fraction of the radiance and the script divided it by the
  radiance again. `utrecht_synthetic_noise_note.md` stands beside the first numbers, which are
  otherwise unchanged.
- The first pass, which gives the surroundings, now uses the main pass's render seed; it drew
  other material spectra before.
- A stored tile is now kept under a key that includes the sensor, the atmosphere and a digest of
  ORSS's code, and the script takes the model library with published models off itself, and stops
  without it. The second picture starts from an empty output folder.
- Published models in the first picture: the script itself did not turn them off (ORSS's default
  is on). The first render was started from a shell that set `ORSS_PUBLISHED_MODELS=off` and
  `ORSS_ASSET_LIBRARY` to the owner's library, so it read that library and no published model:
  no difference. This rests on the launch script, which is not in the repository.
- The numbers go to `utrecht_synthetic_2.json`; a stored file is never overwritten.
- The lake 4 km away, from the same product, had been opened (by the step-A work) before these
  choices were committed.
- ORSS is newer: detailed houses (the importer's default: pitched roofs, eaves, windows), the
  sky's light fitted to walls, counted memory. The choices above are otherwise the same.

### Assumptions, stated before the opening and not changed

- One lawn and one pasture spectrum cover 44 % of the picture, and the drawn ones are dark: a
  median draw would raise the mean of B08 by about 11 % (the reviewer's estimate).
- The ground of a wood is half dry litter between the crowns.
- Industrial buildings get light metal by rule.
- Most building heights are guessed.

## Checksums of the second picture (SHA-256; the files stay outside git)

| file | sha256 |
|---|---|
| synthetic_utrecht.npz | fec29449e0bd5872c59067018680d52dc7131078f2b9bf270614777e31f35fa9 |
| synthetic_utrecht_true_colour.png | 07f5cf4b61fdb4ea6520d0a978dc3f79dcff3f4320473f5ec3ae79a34514d35f |
| synthetic_utrecht_near_infrared.png | baf3f7abae60d6e0e2d974900ff9a6c8cc56b1f7f3e9b89640a990814d46bfe6 |

Two tiles of the south row (5,0 and 5,1) went over the importer's limits with detailed houses:
outlines and lines are simplified by up to 0.3 m there and built land uses under the assumed ground
are not painted. Left as it came out.
