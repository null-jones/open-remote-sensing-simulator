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

## Scene

| Choice | Value | Reason |
|---|---|---|
| Picture | 252 x 252 pixels of 10 m, EPSG:32631, from (644760, 5777520) | the design's area, on the product's grid |
| Tiles | 6 x 6 of 420 m; each scene 30 m beyond its render grid on every side (480 m inside) | the design |
| Frame | one local frame, centred on the picture, for all 36 scenes | the importer scatters wood and garden trees on a lattice fixed to the scene frame: with a frame per tile, neighbours would place different trees along a border |
| Placing on the grid | `acquisition.map_grid` | replaces the design's azimuth and pixel-size workaround |
| Importer options | defaults, except `pixel_m` 10 (level of detail) and `allow_empty` (a tile of bare fields is still a tile) | nothing is tuned |
| Scene seed | 20250612 for every tile | what is assumed about one element (height, roof) is then the same in every tile |
| 3D models | the owner's library (vehicles, vegetation); published models off; no military models (the importer takes none) | trees matter at 10 m: crowns cover much of a suburb, and leaves are what makes them bright in the near infrared. Cars hardly do (a car is 8 % of a pixel), but cost little at the coarsest level of detail |
| Ground | flat, height 0 | the area is within a few metres of flat |

## Light, air and sensor

| Choice | Value | Reason |
|---|---|---|
| Sun | from the metadata's angle grid at the middle of the picture (zenith 30.64, azimuth 155.81) and the product's Earth-Sun distance | measured |
| View | mean of the ten compared bands at the middle of the picture, detector 1 | the detector masks are part of the sealed image and were not read; the lake's window 4 km away, read by the step-A work, is all detector 1. Detector 2 would differ by 0.4 degrees in zenith and 10 in azimuth, at 10 degrees off nadir: negligible. One view for all bands (they differ by under 1 degree on the ground) |
| Azimuths | taken as clockwise from true north | the grid's north is 1.7 degrees off; not verified which the product means |
| Aerosol | AERONET Cabauw 2025-06-12, mean of 10:43 and 10:53, all eight depths | measured, 22 km away |
| Aerosol kind | single-scattering albedo 0.925, asymmetry 0.70 (ORSS's continental values) | Cabauw's file has neither; a rural-to-suburban inland site |
| Water vapour, ozone | the same records (1.39 cm, 357.8 DU) | measured |
| Profile, pressure | mid-latitude summer, 1013.25 hPa at the ground | season and sea level |
| Bands | all 13, with the product's measured responses at 1 nm | the ten compared and three cheap ones |
| Surroundings | one spectrum for all tiles: the mean surface reflectance over the 36 simulated tiles, from a first pass at 16 samples, linear between the band centres | the design's "seams" |
| Blur | the preset's in-flight MTF and native pixel sizes, once, on the joined picture; a margin is rendered beyond the outer sides | the design's "blur" |
| Samples | 1024 per pixel | the design's test tile: under 2 % noise before the blur |
| Render seeds | `SeedSequence([20250612, pass, row, column])` | independent tiles |
| Registration | none: the picture is made on the nominal grid | the shift is step d's |

## Numbers committed with the picture

Per band, over the 252 x 252 pixels of top-of-atmosphere reflectance after the blur: mean,
standard deviation, 5th and 95th percentile. Land-cover shares from the simulation's `abundance`
(the share of each material, grouped by name). The picture itself stays outside git.
