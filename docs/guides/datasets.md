# Datasets: the dataset document, its draws and its chips

A dataset is `count` scenes numbered from 0, one chip each. The document says what varies and
by how much; every value of scene *i* follows from the document's `seed` and *i*. `orss dataset
build` renders the scenes and writes the chips as one dataset. The document's JSON Schema is
`schemas/dataset.schema.json`.

```yaml
kind: dataset
schema_version: 0
seed: 2027
count: 100
```

![Ten square chips of car parks seen from above, each car tinted and boxed with its visible fraction](../images/dataset-chips.webp)

*Ten chips of a dataset with their vehicle boxes, simulated: the build's `contact_sheet.png` ([credits](../images/CREDITS.md)).*

Everything else has a default; `orss.factory.spec.DatasetSpec` describes each field. An unknown
or wrong field is refused with its path and what would be valid.

| Varies | Default |
|---|---|
| Recipe | car park; 20 % of the train, val and test scenes are lawns |
| Car park | 16 to 48 bays, UK or US (test_assets: US), occupancy 0.1 to 0.95 (5 % are empty), condition 0 to 1; [made to the image](#car-parks-that-fill-the-image) with `fill_image` |
| Lawn | 20 to 45 m each way, 0 to 6 trees, condition 0 to 1 |
| Sun | a day of 2024, 8 to 16 h at longitude 0, latitude 35 to 58° N (a document may go south), redrawn above 70° zenith |
| Air | mid-latitude summer (April to September north of the equator, October to March south of it) or winter; the tropical profile within 23.44° of the equator; AOD550 log-normal (median 0.12, 0.03 to 0.6); water vapour 1.5 to 3.8 cm or 0.4 to 1.1 cm; continental, urban, maritime |
| View | ground pixel 0.10 to 0.15 m, up to 20° off nadir from any azimuth, any image heading, centre moved by up to a quarter of the paved area |
| Camera | fixed: five bands, 256 x 256 pixels, 120 m up, f/2.2, or [any sensor](#any-frame-sensor) |

None of these distributions is a measurement of real car parks or weather, and the look of a
car park near condition 0.9 is not checked against photographs.

## Any frame sensor

Instead of `bands` and the camera's numbers, name a sensor:

```yaml
kind: dataset
schema_version: 0
seed: 1
count: 100
splits: {train: 14, val: 2, test: 2, test_assets: 0}
held_out_assets: []
lawn: {share: 0}
terminal: {share: 1, surroundings_m: 600}
view: {off_nadir_deg: {min: 0, max: 5}, offset_share: 0.1}
sensor: {preset: sentinel2a_msi, chip_px: 96}
```

`sensor.preset` takes a [shipped sensor](sensors.md), `sensor.document` your own
[sensor document](own-sensor.md) (a path from the dataset document's folder, or the project's).
Only `chip_px` goes beside it: the bands, the detector or the published noise, the blur, the
altitude and the ground pixel are the sensor's. A camera given by its optics (such as
`generic_vnir_swir_10nm`, 211 bands, 1 m from 3000 m) may still draw `view.gsd_m`, keeping its
f-number; a camera given by its ground pixel (the satellites) may not. The set keeps a copy of a
sensor document as `sensor.yaml`.

**Small scenes under a large pixel.** A car park of 48 bays is about 30 m across: three pixels
of Sentinel-2. A set whose car parks, lawns or terminals are narrower than 8 pixels (a chosen
figure) is refused, with the ways out: a finer sensor, `car_park.fill_image: true` (lots up to
260 m) with a larger `chip_px`, or container terminals (with `surroundings_m` 600 to 700 for
land around them). Where a scene is under half of a chip's side, the plan and the card say so.
**The rest of such a chip is bare ground of one material, not a neighbourhood**, and at 10 m or
more few vehicles reach 20 pixels, so nearly all of them are `iscrowd`: train on the class and
surface layers, not on vehicle boxes.

**Noise and digital numbers.** A sensor that states a signal-to-noise ratio (the presets of
Sentinel-2 and Landsat 8 take theirs from their sources; your own document states its own) or
has an aperture and a detector (Dragonette, Safran, the generic spectrometer) gives noise and
digital numbers, `dn.tif`. A sensor that states neither (WorldView Legion, or your document
without them) gives images without sensor noise and no `dn.tif`, and the card says so; the
renderer's own grain remains. The card prints what the sensor's document says of itself, its
sources and what is assumed, and the set keeps the document as `sensor.yaml`. None of it says
how a real instrument performs.

**Coarser bands** (Sentinel-2's 20 and 60 m) are recorded at their own ground pixel and repeated
in blocks of image pixels. `chip.json` gives it as `band_gsd_m`, `image.npz` as `gsd_m`, and the
card has it for every band.

**Bands the air closes**, such as 1375 nm or the water vapour at 1900 nm, are kept and marked:
`chip.json` gives `band_ground_share` (the apparent reflectance a white ground would add at the
sensor) and `bands_without_ground` (bands under 0.05, chosen), and the card lists them. There
`image.tif` holds air and noise, not the ground. Nothing is divided by the small number.

**Files.** Besides those of [one chip](#one-chip), such a chip holds `image.npz` with `image`
`(rows, columns, bands)`, `wavelength_nm`, `fwhm_nm`, `gsd_m` and `band_names`; every TIFF's
description gives `wavelength_nm` and `fwhm_nm`; the card gives the mean and standard
deviation of each band over the training split. With NumPy:

```python
import numpy as np

chip = np.load("mini/chips/00000/image.npz")
image, wavelength_nm = chip["image"], chip["wavelength_nm"]
red = image[:, :, np.argmin(abs(wavelength_nm - 665))]
print(image.shape, chip["fwhm_nm"][:3], np.nanmean(red))
```

With tifffile (installed with ORSS):

```python
import json, tifffile

with tifffile.TiffFile("mini/chips/00000/image.tif") as tiff:
    image, about = tiff.asarray(), json.loads(tiff.pages[0].description)
print(image.shape, about["wavelength_nm"][:3], about["fwhm_nm"][:3])
```

**Samples.** Narrow bands collect little light, so beside the sensor's noise the renderer's is
large: the 211-band example needs far more `samples_per_pixel` to be releasable (about 700 for a
car park instead of 96, from noise falling as 1/sqrt(n); an estimate, not tried). The
renderer's noise is measured at 560 and 840 nm only; for a sensor with no band there it cannot
be judged.

**Cost.** Times for a named sensor are not measured: the estimate is a rough figure. Time, disk
and memory grow with the bands. The plan and the estimate count them, and a
set whose chip does not fit this computer's memory is refused with the ways out. Measured: a
128-pixel chip of the 211 bands takes about 47 MB on disk and 4.7 GB of memory; a 96-pixel
Sentinel-2 chip about 1 MB and 4.2 GB.

**How fine the spectrum is computed.** The run takes a 1 nm grid and computes the scene's light
every 5 nm. Three 64-pixel chips of the 211 bands were computed again with 0.25 nm and 1 nm: in
the open bands, water vapour included, the mean apparent reflectance of a band differed by at
most 0.00013 (0.25 % of the value, at most; largest at the oxygen line, 760 nm), and no pixel
by more than 0.0006. This compares grids, not the gas table itself.

In closed bands a pixel may read below zero: it is noise around nearly no light.

## Car parks that fill the image

A car park of 16 to 48 bays is about 30 m across. At 256 pixels it fills most of an image; at
1024 pixels (100 to 150 m) it is a small island in bare ground. With

```yaml
car_park:
  fill_image: true
```

each car park is made to the size of its image, 1.05 to 1.35 times its side each way (32 to
260 m): a store along one edge with a road before it, drive-throughs with planted strips from
the street, cross aisles, a loop round a big lot, and sections that each draw their own row
direction (or angled rows), islands, occupancy, paint wear and surface; a walkway from the store
to the street with crossings, trolley shelters, charging posts, yellow bays near the door,
accessible bays and a few cars under way in the lanes (labelled as vehicles like the others). `bays` is then not
used, and every chip has a layout of its own. Over 60 seeds the car park's paving covers a
median of 0.86 of the image at 256 and 512 pixels and 0.85 at 1024 (without: 0.86, 0.37 and
0.09). These are medians: images differ, and about 1 in 100 is all car park. All of it is chosen,
not surveyed. The Studio's car park sets switch it on (**Fill
image**). A document without it draws exactly as before.

A car park is at most 260 m a side. Where `chip_px` times the largest `gsd_m` (more, seen at a
tilt) is more ground than that, `orss dataset plan` and `check` and the set's `README.md` say that
open ground will show round the largest ones; the set is still made.

Time and memory for one chip at **4 samples a pixel**, on a busy 8-core Mac (so compare the two
columns, not the figures with yours):

| Image | With `fill_image` | Without |
|---|---|---|
| 256 px | 27 s, 2.9 GB | 29 s, 3.8 GB |
| 512 px | 56 to 71 s, about 4.5 GB | 59 to 78 s, 4.0 to 4.7 GB |
| 1024 px | 180 s, 9.1 GB | 211 s, 8.9 GB |

A chip to use needs many more samples, and takes longer in proportion: at 96 samples, two 512 px
chips with `fill_image` took 365 and 495 s on a loaded Mac.

## Licence and credit

ORSS itself sets no licence for a training set; the set's `README.md` asks you not to publish it
until the project's owner has chosen one. What you must do with credits today:

* Keep each chip's `ATTRIBUTION.md` with the chip. It names who to credit for the chip's 3D
  models and spectra, and what cites the sun and the gas table.
* Read **Licence** and **Credits** in the set's `README.md`: they list the sources used in the
  whole set and what each licence asks.
* Follow those terms in whatever you publish that is made from the set. CC-BY (and EcoSIS's):
  credit the author, link the licence, say what was changed. ODC-By: credit the source wherever
  the data, or works made from it, are used publicly. ECOSTRESS terms: cite its publications
  wherever the spectra, or results derived from them, are published. CC0 and USGS public domain
  ask nothing (USGS asks to be credited).

This is not legal advice.

## Splits

`train`, `val`, `test` and `test_assets`, 14 : 2 : 2 : 2 in every block of 20 scene numbers, so
100 scenes are 70, 10, 10 and 10, and adding scenes moves none.

* With `fill_image` every car park is drawn from its own seed, so the sites below do not apply: no
  two scenes have the same layout.
* A car park's layout follows from its bays and standard, not from its seed, and neighbouring
  bay counts are nearly the same place (31 bays lie inside 32). So the unit held out is the
  **site**: bay counts whose car park has the same number of rows and the same outline, with UK
  or with US bays. There are 18 sites from 16 to 48 bays (ten with three rows, eight with
  four), interleaved between the splits.
* **What this does not separate: the layout.** The recipe builds every car park from the same
  grid of bays, aisles and walkway, with one bay size per standard, so a car park with a row
  more or less, or longer rows, still has its bays in the same places. With the default splits,
  **every val and test car park has all of its bays on bays of one training car park** after a
  shift (test_assets: 98 % or more). Every pair of the 18 sites shares at least 65 % of the bays of one of the two, so no division of the bay counts can give unseen layouts: there is in effect one
  layout for UK bays and one for US bays. Do not read val or test scores as scores on unseen
  car parks: what they test is new cars, wear, cover, sun, air and view on a familiar plan.
* `held_out_assets` lists nine vehicle models: one of each kind that has two or more, and both
  forms of the box truck (with and without deflector). Only `test_assets` scenes park them, and
  they park nothing else.
* `test_assets` holds car parks only, and all with US bays (whatever `uk_share`): UK bays take no
  full-size van, dual-rear-wheel pickup or truck, so on them some held-out models could never
  appear. Compare its scores with those of the US car parks in `test`, not with all of `test`.
  Trucks are never on UK bays in any split.
* Spectra, building and tree models are shared between splits.
* Chips of [one scene of your own](training-images.md#chips-of-one-scene-of-your-own) (`recipe: site`) are split by ground instead: the site is cut into blocks, one split each.

## What the chips do not show

* **Nothing beyond the site**: outside the car park or lawn there is bare ground of one
  material, no roads, buildings or fields (a car park has its own street, and with `fill_image`
  a store).
* **Seasons** follow from the date and hemisphere for the sun and the air only: plants are the
  same in January and July.
* Car paint and glass are flat, and the turf's blotches are uniform.

## Reproducibility

Each purpose (layout, recipe numbers, sun, air, view, the two seeds) has its own generator from
`SeedSequence(seed, spawn_key=(0, i, purpose))` (the lawn-or-car-park choice has its own); the split comes from
`spawn_key=(1, block)`. So scene 57 is the same drawn alone, in any order and with any `count`.
`condition` is drawn to two decimals: with more, the car park recipe can write turf shares that
add to 1.0001, which the scene document refuses.

```python
from orss.factory.draws import describe, draw_scene
from orss.services.datasets import load_dataset

spec = load_dataset("{kind: dataset, schema_version: 0, seed: 2027}")
print(describe(draw_scene(spec, 57)))
```

## One chip

`orss.factory.chip.export_chip` writes these files from a run's output; tifffile, Pillow, NumPy
and `json` read them.

| File | Content |
|---|---|
| `image.tif` | float32 `(rows, columns, bands)`: apparent reflectance of the **noisy** digital numbers |
| `radiance.tif` | float32: the at-sensor radiance without the sensor's noise, **blurred** by the camera, W m⁻² sr⁻¹ nm⁻¹ |
| `surface_reflectance.tif` | float32: truth, the albedo of the surfaces in each pixel, **not blurred** |
| `rgb.png` | red, green, blue of `image.tif`, white at reflectance 0.45 in every chip, gamma 2.2 |
| `mask_class.png` | uint8: 0 ground, 1 vegetation, 2 vehicle, 3 building, 4 tree, 5 shrub, 6 kerb, 7 island, 8 pole, 9 bench, 10 water, 11 road, 12 soil, 13 container, 14 ship, 15 crane, 16 truck, 17 tank, 18 other object; 255 nothing (and ground outside a terminal's scene) |
| `mask_surface.png` | uint8, largest share of the pixel: 0 asphalt, 1 concrete, 2 paint, 3 grass, 4 soil, 5 foliage, 6 roof, 7 other, 8 water, 9 container (the paint of a container's shell); 255 nothing |
| `abundance.npy` | float32 `(rows, columns, 10)`: the share of each surface |
| `mask_instance.png` | uint16: the object in each pixel, numbered from 1 among those the chip shows; 0 the ground or nothing |
| `instances.csv` | `number` (as in the mask), `instance_id` (the scene's), `name`, `class`, `pixels`: every instance the chip shows |
| `shadow.tif` | float32: the shaded share of each pixel |
| `annotations.json` | COCO: `images`, `annotations`, `categories` (`vehicle`, `container`, `ship`, `crane`, `truck`) |
| `chip.json` | the draw (for a dataset), band names and centres, class and surface names, calibration, noise, the camera's blur (`blur`, null for none), saturated share, the run's input hash, seed, versions, core, pack hashes and assets, and a SHA-256 of the values in each image |
| `ATTRIBUTION.md` | the run's credits, and what cites the sun and the gas table: keep it with the chip |

`mask_class.png` and `mask_instance.png` agree on ties (a pixel half a car is a car in both,
[Running a simulation](running.md)). Where another class is strictly more abundant than the vehicle's, a
vehicle's pixel keeps that class; `chip.json` counts them
(`vehicle_pixels_of_another_class`).

Each TIFF's `ImageDescription` is JSON with `quantity`, `unit`, `bands` (names),
`wavelength_nm`, `scale` (1: values are stored as they are) and `nodata` (NaN). Chips have **no
georeference**: pixels are not tied to a map (the ground pixel is `gsd_m` in `chip.json`).
The hashes are of decoded values, so they compare across machines whose compressors differ.

**Ground.** The ground object's pixels are `vegetation` where `mask_surface.png` is grass or
foliage and `ground` elsewhere, in lawns and in car parks alike. Grime counts as asphalt on the
ground and as `other` on objects; bare `dirt` counts as soil.

**Road vehicles.** A library model is `truck` if it is a truck or a trailer and `vehicle`
otherwise, in car parks as in terminals. Sets made before 2026-12-23 called every road vehicle of
a car park `vehicle`; they stay valid and still pass `orss dataset check`, but do not train on
old and new car parks together without renaming. The same sets have eight surface layers (water
was among `other`, and containers' paint among `other` too).

**Instance numbers.** `chip.json` says `format_version: 2`. In chips made before (no such field,
no `instances.csv`) `mask_instance.png` holds the scene's instance ids; they still pass
`orss dataset check`. In both, an annotation's `instance_id` is the value of its pixels in the
mask; since version 2 `scene_instance_id` is the object's id in the scene.

**Vehicles.** An annotation has a unique `id` (`image_id * 65536 + instance_id`: it depends on
the chip alone, so it does not change when a set grows), `image_id`,
`category_id` (1 vehicle, 2 container, 3 ship, 4 crane, 5 truck), the library `asset_id` and `kind` (null for a plain shape), box, uncompressed
RLE, `area` and `iscrowd`. A vehicle is listed only if at least one of its pixels shows: none that lies
outside the image or is wholly hidden. Box, mask and `area` cover the visible pixels only (no
amodal boxes). `visible_fraction` is the visible pixels over the vehicle's whole silhouette as
the camera would see it unobstructed, so trees and the image edge both lower it.
A ship's own cargo is not cover: the containers that stand on it count with its pixels in its
`visible_fraction`, over the silhouette of ship and cargo together. A chip of 0.4 m ground pixel
is 102 m across and never holds a whole ship (the smallest is 127 m), so ships there are always
`truncated`.
`truncated` marks a vehicle cut by the edge and `inside_fraction` says how much of the
silhouette is in the image. Silhouettes are filled from the mesh and are good to about 2 %, so a car with at most that much of
its silhouette outside the image may have `truncated: false`.

**Angles** in `chip.json` are degrees. `solar_zenith_deg` is from straight up,
`solar_azimuth_deg` and `view_azimuth_deg` (the direction of the camera from the target) are
clockwise from north, `off_nadir_deg` is the camera's tilt from straight down, and
`image_top_azimuth_deg` is the direction the top of the image points, clockwise from north.
Bright litter under trees is labelled grass or vegetation.

`iscrowd` is 1 under 20 visible pixels. This is not COCO's meaning (a group of objects): it is
used so that such slivers are not counted. pycocotools ignores them in scoring; torchvision's
detection references drop them from training, and code that reads `iscrowd` otherwise may treat
them differently.

**The image.** The run's detector adds shot, read, dark and quantisation noise; the digital
numbers are turned back into radiance with one linear calibration per band
(`orss.instrument.calibration`, rounding at most half a DN):

    radiance = gain * DN + offset            (gain, offset: chip.json, per band)
    reflectance = radiance * reflectance_per_radiance

where the last factor is the run's own, pi / (E_toa cos(solar zenith)), E_toa being the band's
solar irradiance above the atmosphere. The camera blurs: `sensor.blur` is the diffraction of the
f/2.2 aperture and a Gaussian of 0.45 pixels for the optics. **It is our assumption for a small
aerial camera, not a measurement of one** (the figure of the example UAV sensor). Labels are not
blurred, and there is no motion blur. The renderer's sampling noise comes on top of the sensor's;
`chip.json` gives both for the median pixel of sunlit ground, shadowed ground, vehicles,
containers, trees and shrubs, and other objects (see "Noise and samples" below). `sensor.blur: null` turns blur off.

Blur also correlates the renderer's noise between neighbouring pixels (about 0.4): averaged over
4 x 4 pixels it is 1.7 times what independent pixels would give, while the sensor's noise is
independent. "Blur lowers noise" holds per pixel, much less for a detector that pools pixels.

**Fixed pattern.** If `sensor.detector` sets `prnu_relative_std`, `drnu_relative_std` or `offset_nonuniformity_electrons` above 0 (the default camera does not), every chip of the set has the same per-pixel pattern, as the images of one camera do: a model can learn it. `image.tif` and `rgb.png` hold it; `radiance.tif` and `surface_reflectance.tif` do not; the sensor noise in `chip.json` is the noise from frame to frame and does not count it. `chip.json` says this under `fixed_pattern`. `sensor.detector.pattern_seed` gives another specimen.

**Thin lines** (bay lines, cracks, about 0.1 m wide) rarely have the largest share of a pixel, so
they mostly do not show in `mask_surface.png`; `abundance.npy` keeps their share.

## Building a dataset

```sh
orss data get                              # once: spectra, sun and gas table; then found by themselves
orss dataset plan  dataset.yaml                 # chips by split and recipe, disk
orss dataset build dataset.yaml --out mini      # one chip at a time
orss dataset check mini                         # again, later
orss dataset chip  dataset.yaml --index 7 --out chip7
```

The recipes draw from the [published 3D models](recipes.md#published-models). `plan` names the ones
that are not on this computer, with their size and the command that fetches them
(`orss data get models ID...`), and `build` refuses until they are here. Without a network,
`ORSS_PUBLISHED_MODELS=off` builds from simple shapes (and models of your own).

The same functions are in `orss.services.datasets`. `build` exits 1 if the set is incomplete or
fails a check, 130 or 143 when stopped.

**Sun and gas.** `orss data get` fetches the measured sun and the gas table, and they are then
found by themselves ([data](data.md)). Without the sun a run uses a synthetic black body, and
without the gas table there is no gas absorption: no water vapour or oxygen bands. The build still
runs, and says so in its first lines and at the head of the card; such a set is not for release.

**Resume.** Each finished chip stays in a cache (`--cache`, `$ORSS_DATASET_CACHE`, or the user's
cache directory) under a key of the dataset document, the ORSS sources and package versions,
the asset library (manifests and attributions), the material and leaf packs, the sun and the gas
table, so building again continues from the cache, and `count` may grow. A build into a folder that already
holds a set, finished or not, is refused: delete or rename it, or name a new one. A change
of any of those starts anew. Nothing removes old keys: delete the folder to free the space.
Builds may share a cache: one renders a chip while the others wait and then use it. Only one
build writes to an output folder; a second is refused. The folder must not be a link, the
current folder or the cache; if something appears in it during the build, the set is written
beside it and the command says where.
The dataset's chip files are copies of the cache's (copy-on-write clones on APFS), so editing or
cropping them in place does not touch the cache; `--link` makes hard links instead, and then they
must not be edited. A cached chip whose files changed is rendered again. The build says how long
the rest will take after two chips, and refuses to start when the disk cannot hold the chips
still to be made, twice over (cache and dataset): about 6 MB each at 256 x 256 and five bands.
`orss dataset plan` prints the size of one copy and whether the samples are likely to meet the
noise rule, as an estimate from trial scenes.

**Failures.** A chip that fails is written to `failures.jsonl` with its draw, and the build goes
on; no other seed is tried, which would bias the set. More than a tenth failed stops the build.
A full disk, too little memory or denied access is not a chip's fault: it ends the build. A build
that stops because the disk is nearly full, or because of failed chips, says why in `check.json`,
the card and the report.
`orss dataset build` renders one chip at a time in a process of its own, which is sent the
command's SIGHUP, SIGINT and SIGTERM. If that process dies
(a crash in the renderer, too little memory, a kill), the last line says so and gives the command
that resumes. A chip that always crashes it stops every run. `build_dataset` called from Python
runs in the caller's process.

The folder:

| File | Content |
|---|---|
| `chips/<id>/` | the files of one chip, above, and `attributions.json` |
| `annotations/<split>.json` | COCO for the split; `file_name` is relative to the folder |
| `manifest.jsonl` | id, split, recipe, input hash, value hashes and file hashes of each chip |
| `failures.jsonl` | the chips that failed |
| `check.json` | checks and statistics; `for_release` says whether the set may be released |
| `contact_sheet.png` | up to 40 chips with their vehicle boxes |
| `README.md` | the dataset card: splits, how good the numbers are (samples, noise per band, spectra completed by estimate), labels, limits, credits by publication |
| `dataset.yaml`, `dataset.json` | the document, and the cache key |

**Checks.** A chip fails if a file cannot be read, a value is not finite, a band is constant,
sizes or ids are wrong, or an annotation's mask, box, area or ids do not follow from
`mask_instance.png`, or a vehicle there has no annotation. The set fails if a site or a recipe
seed is in two splits, a held-out model is in train, val or test (seen or hidden), two chips are
the **same scene** (equal recipe and parameters, seed included) or the **same picture**.
`orss dataset check` also compares the manifest with the chips, both ways, with the hashes of
every image and mask and of `chip.json`, `annotations.json`, `attributions.json` and
`ATTRIBUTION.md`, and the split annotation files with the chips'. A damaged file is reported and
the rest is checked. These hashes find damage and mistakes. They do not stop a forger who
rewrites the manifest too.

The picture test (16 x 16 thumbnails of `rgb.png`, also turned by quarter turns, mean difference
under 2 of 255 levels, chosen) finds only near-identical pictures. Distances measured on real
chips:

| Change | Distance | Found |
|---|---|---|
| 3 % noise | 0.2 | yes |
| 5 % brighter | 2.6 to 3.3 | no |
| shifted about 1 m | 4 to 29 | no |
| mirrored | 8 to 35 | no |
| turned 10 degrees | 3.5 to 24 | no |

`check.json` also gives, per split, the class and surface shares, image percentiles per band,
chips without vehicles, and the green part of the grass.

## Container terminals

`terminal.share` turns that share of the train, val and test scenes into container terminals
(the `container_terminal` recipe). Two whole documents, at 0.3 to 0.5 m and at 5 m (the
Dragonette's ground pixel, with the generic five bands, not the satellite's):

```yaml
# A training set of container terminals seen by a small aerial camera at 0.3 to 0.5 m.
kind: dataset
schema_version: 0
metadata:
  name: Container terminal chips
  description: Container terminals at 0.3 to 0.5 m ground pixel.
seed: 1
count: 100
splits: {train: 14, val: 2, test: 2, test_assets: 0}
held_out_assets: []
lawn: {share: 0}
terminal:
  share: 1
  surroundings_m: 200
view:
  gsd_m: {min: 0.3, max: 0.5}
  # far enough from the middle of the yard that chips also show the quay, the ship and the gate
  offset_share: 0.45
sensor:
  altitude_m: 2000
```

```yaml
# Container terminals at 5 m ground pixel, the scale of the Dragonette satellites, with the
# generic five-band camera (not the Dragonette's bands). Each chip is 640 m across.
kind: dataset
schema_version: 0
metadata:
  name: Container terminal chips at 5 m
  description: Container terminals at 5 m ground pixel.
seed: 1
count: 100
splits: {train: 14, val: 2, test: 2, test_assets: 0}
held_out_assets: []
lawn: {share: 0}
terminal:
  share: 1
  surroundings_m: 600
view:
  gsd_m: {min: 5, max: 5}
  off_nadir_deg: {min: 0, max: 10}
  offset_share: 0.1
sensor:
  altitude_m: 10000
  chip_px: 128
```

Seed, sun, air, `fill`, `max_tiers`, `traffic`, `ship_share` and wear vary, and so does the plan
of the terminal: how many blocks of stacks and how long, the aisles, the ship (three models), its
place and which way it points along the quay, the cranes, and the side of the warehouse and car
park. Each split uses block grids of its own (`parameters.site` in `chip.json`, of 72), and
`orss dataset check` fails a set where one is in two splits. `terminal.quay_share` (default 0.3)
of each split's chips look at the berth, with a ship there, so that every split has ships. With
`surroundings_m` 200 to 700 there is land beyond the terminal. The water always reaches past what
a chip sees; ground outside the scene (beyond the fence with `surroundings_m: 0`) has no class and
no surface (255), and is never `ground`.

**Val and test are not wholly new places.** The quay line, perimeter road, fence, gate and public
road are at the same places in every terminal, and the warehouse, car park and depot are drawn
from a few places. Measured over the 100 scenes of each document above: of the containers in a val
or test chip, 42 % (0.3 to 0.5 m; 27 % at 5 m) stand where the closest single training scene also
has one, on average (with the one plan of before, all did); taking all training scenes together it
is 91 % (96 % at 5 m), because the sites share a few column places. A detector can learn where
containers stand in general, not which stand where in a particular scene; judge it on more than
these splits before trusting it on a new port.

```bash
orss dataset build terminal.yaml --out terminals   # the first document above
```

The classes are those of the table above: `ground` is the quay and the yards, `vegetation`
grass and crops, `vehicle` cars, vans and fork-lifts, `truck` trucks and trailers, `tree` trees
and hedges, `other object` fences, barriers and pallets. There is no railway in the recipe, so
no class for one. Containers, ships, cranes, trucks and vehicles are annotated one by one
(`iscrowd` under 20 visible pixels, which at 5 m is nearly every one of them). At 5 m most
pixels are mixed: `abundance.npy` has the share of each surface in a pixel (water and containers'
paint have their own; hulls and glass are in `other`); `mask_class.png` has only the largest
class, and there are no shares by class: the renderer gives shares by material, and one material
is shared by objects of several classes. Ship, trees and the storage tank
need an asset library. Markings have the class of the ground they are painted on. The samples
(`samples_per_pixel.terminal`, default 32) rest on trial chips at 0.3 to 0.5 m with the default
blur: sunlit ground needs about 14, vehicles about 200 and containers about 160 at 0.3 to 0.4 m and 180 to 290 at 5 m (neither held to
the rule; containers are dark paint and thin edges), and `test_assets` scenes are always car parks, so set `splits.test_assets: 0` in a set
of terminals only.

## Noise and samples

**The rule.** The aim is renderer noise at most the sensor's. A set is not for release if, in any
chip, the root mean square of the recorded noise is above **0.85** of the sensor's (judged bands) in
sunlit ground, or in a car park's shadowed ground or vehicles. A lawn's shade, and trees and
shrubs in either recipe (4 to 6 times in two chips made after this rule), are named on the card
but do not hold a set back. A region of under 100 pixels is not judged, sunlit
ground always is. The rule does not fail a build. Chips whose noise is not known are counted apart.
It is judged in the bands for which the run has noise layers (560 and 840 nm for the default
camera); the renderer's noise is correlated between bands.

**Why the root mean square and 0.85.** A chip's run draws each of the four groups of its noise
estimate as its own set of samples (`noise_independent: true` in the run document). The image is
their mean, so no sample is spent twice, and their scatter is the noise. `chip.json` gives the
median of the per-pixel figures divided by 0.888 (`render`) and their root mean square
(`render_rms`). A path tracer's errors are heavy tailed, so both read a little low, the median by
much more where few light paths carry the noise (sunlit vehicles at 840 nm: 0.70 of the true
noise, the root mean square 0.91 to 0.97). The regions that hold a set back are judged by the root
mean square, the others (named on the card) by the median. The image is a little noisier than with
samples stratified all together.

A median pixel within the rule hides a tail: with vehicles at 0.40 of the sensor's noise, 16 % of
their pixels are above it, and with shade at 1.05, 45 %.

**Terminal figures** are with the default blur (the tables below, of car parks and lawns, are
without it).

**Measured figures** (2026-12-22; 8 renders per sample count, 128 pixels, one car park and one
lawn scene, without blur, which only lowers noise). Renderer noise over the sensor's, worst of
five bands:

| scene | region | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| car park | sunlit ground | 0.50 | 0.35 | 0.23 | 0.16 |
| car park | shadowed ground | 3.69 | 2.47 | 1.70 | 1.13 |
| car park | vehicles | 1.70 | 1.08 | 0.69 | 0.43 |
| lawn | sunlit ground | 0.67 | 0.48 | 0.34 | 0.24 |
| lawn | shadow under trees (35 pixels) | 11.7 | 8.4 | 5.5 | 3.7 |
| lawn | trees, bench | 16.1 | 11.5 | 8.1 | 5.5 |

The worst band is 840 nm, except in the car park's sunlit ground at 32 samples and above. CPU
seconds per render of 128 pixels: car park 11, 16, 23, 54; lawn 8, 13, 20, 42 (machine load 50
to 90).

**With the camera's blur the noise is lower.** The figures above are without it. In a trial of 12
chips at 64 and 32 samples (the defaults then), blur on, judged at 0.85, **two of eight car park chips
are above** (shadowed ground 0.87 and 0.91 times the sensor's noise), so that set is not for
release; the other six car parks had 0.48 to 0.84, vehicles 0.33 to 0.57, sunlit ground of both
kinds at most 0.30. Lawn shade (1.1 to 2.5) and in one chip the lawn's objects (4.6, trees hidden
behind roofs in the region's median as it was then) were above and accepted. Twelve chips are few,
and the table has not been measured with blur.

**By the root mean square** (2026-12-23, with the shadow split; one car park chip at 64 samples and
one lawn chip at 32, dataset seed 2027), renderer noise over the sensor's in the worst band of the
regions that hold a set back. The tables above are older, by a typical pixel, and read lower.

| scene | region | with blur | without blur | samples for 0.85 without blur |
|---|---|---|---|---|
| car park, 64 | sunlit ground | 0.33 | 0.64 | 36 |
| car park, 64 | shadowed ground | 0.55 | 1.12 | 110 |
| car park, 64 | vehicles | **0.97** | 2.03 | 370 |
| lawn, 32 | sunlit ground | 0.40 | 0.79 | 28 |

At 64 samples that car park chip is above the rule by its vehicles: with blur it needs about 85, so
**the default is 96**. One chip of each recipe is very little to set a default by.

**What to set** for the 100 chips of the default dataset (CPU time scaled from 128 to 256
pixels, not measured at 256 or again since the shadow split):

| `samples_per_pixel` | CPU time | |
|---|---|---|
| `{car_park: 64, lawn: 32}` | about 2.6 h | quicker; car park chips can be above the rule by their vehicles |
| `{car_park: 96, lawn: 32}` | about 3.7 h | the default; a small margin for the measured chip, with blur |
| `{car_park: 370, lawn: 32}` | about 13 h | car park vehicles at the limit even without blur (extrapolated) |

The 12 trial chips took 17 CPU minutes, which would be about 2.3 h for 100.

A lawn's shade would need about 1800 samples and its trees about 3900. The figures the plan
quotes are in `orss/factory/noise.py`; measure them again, there and here, when the renderer's
noise changes. A trap when doing so: **the run's seed also draws the lawn's grass**, so renders
that differ only in it differ by much more than noise; build the scene with one seed and vary
only that of the light paths.

## Through the server (HTTP and MCP)

A dataset is also a project document (kind `dataset`), with history, schema and editing like any
other. The job operation `dataset.build` takes `{"dataset": "<name>", "confirm_long": false}`;
the runner pins the document's current revision. The asset library and material pack are the
server's (`ORSS_ASSET_LIBRARY`, `ORSS_MATERIAL_PACK`), the chip cache is the project's
`cache/datasets`, and the output is the job's `outputs/<job>/dataset`. A client never gives a
path, and cannot link chips to the cache.

| | HTTP (under `/api/v1`) | MCP tool |
|---|---|---|
| plan (nothing rendered) | `GET /projects/{slug}/datasets/{name}/plan` | `plan_dataset` |
| build | `POST /projects/{slug}/jobs` | `start_dataset` |
| watch, cancel | the job routes | `watch_job`, `cancel_job` |
| report and contact sheet | `GET /jobs/{id}/dataset`, `.../contact-sheet.png` | `get_dataset_report` |
| chips | `.../chips`, `.../chips/{chip}/overlay.png` | `view_dataset_chip` |

**Sets** (what [the Studio's Datasets page](studio.md#datasets) is made of). `GET /dataset-kinds` gives the kinds (car
parks, lawns, container terminals) with their sensors, controls (a JSON Pointer of the document each), label layers and
classes. `GET /projects/{slug}/datasets` lists the sets with their state; `POST` it with
`{"kind": "car-parks"}` or `{"copy_of": "<name>"}` (and optionally `name`) for a new one: the
service picks a free name and a seed above the highest in the project, so two sets never show the
same images. `DELETE .../datasets/{name}` removes a set, its builds and the images kept for it
alone; a set being built is not removed.

A build estimated over 24 hours, or needing more than half of the free disk, is refused until
`confirm_long` is true; the refusal gives the figures. Above 2000 chips the plan's counts are
those of the first 2000 scenes, scaled.

**The plan.** `GET .../datasets/{name}/plan` also gives `made` (images a build would reuse: they
were made from this document with the data there is now; if the data changed, a warning says how
many are made again), `time` `{low_s, high_s, measured_here}` for the images left, `needs`
(missing data and published models, with size, licence and whether the build refuses without
them) and `waits_for` (a build that runs or waits ahead). `POST .../get-data` gets everything in
`needs` as one job (`dataset.get_data`).

**Time.** Every image a build or preview renders is noted, for the computer, in
`chip-timings.jsonl` in the ORSS cache folder (`ORSS_TIMINGS` names another file, or `off`). The
estimate has a fixed part and one that grows with pixels times samples; both are fitted when the
timed images differ in their shares. `measured_here` is false, and the range wider, while only
previews at fewer samples have been timed. The plan, the warning above 24 hours and the check at
submission use the same figure.

`GET .../datasets/{name}/objects` gives the expected objects and images per class and split. The
scenes are drawn, not rendered, and a vehicle counts when its middle is in the image: in trials
of 12 images this was within 1 of the labelled vehicles at least half inside the frame. Objects
cut by the edge are left out; the finished set has the real counts. Each kind has one main class
(`vehicle` for car parks, `container` for terminals, none for lawns): it is marked `few` for
`test` below 100 expected test objects (the standard error of a rate from n objects is at most
0.5/sqrt(n)), and `images_needed` is the smallest multiple of 20, up to 1000, that passes. Other
classes with boxes are only counted. Classes without boxes are marked below 20 training or test
images (a chosen figure). The finished set's report uses the same rule.

**A preview.** The job `dataset.preview` `{"dataset": "<name>", "images": 4}` (1 to 8) renders
the first images of the set at 16 samples per pixel, or the set's own if fewer, into its own
output folder. They are the same scenes as those of the full set, so their boxes are the same to
a pixel; they are noisier. The `.../dataset/chips` addresses answer for the preview job as for a
build, while it runs too. A preview that succeeds removes the files of the set's earlier ones;
the set's `preview_job_id` names the latest one with images.

**A build one can see into.** The list, the report and the pictures answer while the build runs,
after it was cancelled or failed, and after the server was restarted. The build writes a line per
image to `outputs/<job>/chips.jsonl`; a line that is not finished is not read, and only images
whose files are complete are listed.

| HTTP (under `/api/v1/jobs/{id}/dataset`) | |
|---|---|
| `GET .../chips?split=&class=&state=&after=&limit=` | the images made: split, objects per class, `made` or `reused`, seconds, noise over the rule; `state=failed` for those that failed |
| `GET .../chips/{chip}` | its boxes, what was drawn for it, its noise and its files |
| `GET .../chips/{chip}/picture.png?layer=&size=` | layer `none`, `objects`, `classes`, `materials` or `shadow`, 16 to 2048 px; with an ETag |
| `GET` (the report itself) | also `made`, `finishable`, `left_s` (after two images) and counts per class |
| `POST .../resume` `{"made_only": false}` | a new job for the same document revision, whatever the document says by now; images made are not rendered again |

With `made_only` nothing is rendered: the set is finished from the images of the first scenes that
have all theirs (`finishable` says how many), its `count` set to match, and `orss dataset check`
passes it. Same document and seed give the same images however the build got there.

One build of a dataset runs at a time, over all projects of the workspace; the next one waits
(queued) while simulations go on. The computer is kept from sleeping while a build runs (macOS
and Windows).
