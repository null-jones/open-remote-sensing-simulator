# Spec documents

This page lets you write the YAML files of a simulation and find out what is wrong with them.

## Do this first

Three small files and a check. Nothing is rendered.

Save as `scene.yaml`:

<!-- file: scene.yaml -->
```yaml
kind: scene
schema_version: 0
sun: {type: angles, solar_zenith_deg: 35, solar_azimuth_deg: 150}
ground: {material: asphalt}
materials:
  asphalt: {reflectance: 0.08}
  roof: {reflectance: 0.35}
objects:
  hut:
    geometry: {type: box, size_m: [12, 8, 5]}
    transform: {translation_m: [0, 0, 2.5]}
    material: roof
    semantic_class: building
    instance_id: 1
```

Save as `sensor.yaml`:

<!-- file: sensor.yaml -->
```yaml
kind: sensor
schema_version: 0
bands: {type: regular, start_nm: 450, stop_nm: 900, step_nm: 50, fwhm_nm: 20}
camera: {type: framing, focal_length_mm: 5.5, pixel_pitch_um: 3.75, columns: 640, rows: 480}
platform: {altitude_m: 120}
```

Save as `run.yaml`:

<!-- file: run.yaml -->
```yaml
kind: run
schema_version: 0
scene: {path: scene.yaml}
sensor: {path: sensor.yaml}
atmosphere: {preset: midlatitude_summer_clear}
seed: 1
```

<!-- run -->
```bash
orss check run.yaml
```

<!-- output -->
```text
Summary (east, north, up in metres; azimuths clockwise from north)
  camera: (0, 0, 120), view zenith 0 deg, from azimuth 0 deg, range 120 m
  image centre on the ground: (0, 0)
  image: 640 x 480 pixels; top points to azimuth 0.0, right to 90.0
  pixel on the ground (left-right x top-bottom): centre 0.0818 x 0.0818 m, from 0.0818 x 0.0818 m to 0.0818 x 0.0818 m
  footprint: top-left (-26.182, 19.636), top-right (26.182, 19.636), bottom-right (26.182, -19.636), bottom-left (-26.182, -19.636)
  bands: 10, centres 450 to 900 nm, FWHM 20 to 20 nm
  spectral grid: 420 to 930 nm, step 1 nm (511 points)
  transfer grid: 420 to 930 nm, step 5 nm (103 points)
  air: profile midlatitude_summer; water vapour 2.92 cm (of the profile), ozone 332 DU (of the profile)
  sun: zenith 35, azimuth 150; shadows fall towards azimuth 330, 0.7 m per metre of height
  outputs: radiance
Objects: 1 (1 in view, 0 partly, 0 out of view)
  extent: east -6 to 6, north -4 to 4, up 0 to 5 m
No geometry problems.
```

To get the image, `orss run run.yaml --preview -o out` ([running](running.md)). In a checkout, `orss` is `mise exec -- uv run orss`. The atmosphere here is a preset, so there are three files; you can write your own ([Atmosphere](#atmosphere)).

## The documents

| Document | `kind` | Says |
|---|---|---|
| [Scene](#scene) | `scene` | Ground, objects, materials, sun |
| [Sensor](#sensor) | `sensor` | Bands, camera, platform, detector, optics |
| [Atmosphere](#atmosphere) | `atmosphere` | Air: profile, aerosol, water vapour, ozone |
| [Run](#run) | `run` | Which three to simulate, with which seed and outputs |

A [dataset](datasets.md) is a fifth kind, with its own page. Every document starts with `kind` and `schema_version: 0`. It may have `metadata` (`name`, `description`, `references`).

You, a language model ([MCP](mcp.md)) and the [Studio](studio.md) edit the same documents. Working examples are in [`examples/`](../../examples/), JSON Schemas in [`schemas/`](../../schemas/).

## Conventions

- **Units are in the names:** `altitude_m`, `center_nm`, `solar_zenith_deg`, `pixel_pitch_um`, `integration_time_s`, `ozone_du`. Reflectance, transmission and efficiency are fractions from 0 to 1.
- **Frame:** metres east (x), north (y), up (z). The ground is z = 0, or follows [terrain](#terrain).
- **Azimuths** are degrees clockwise from north (0 north, 90 east). The sun's points from the scene to the sun; the view's from the scene to the sensor.
- **Zenith angles** are from straight up, below 90 degrees. Above 80 you get a `high_zenith` warning.
- **Camera distance:** `altitude_m` and `view_zenith_deg` place the camera. Where a round Earth makes the distance more than 0.1 % longer than a flat one, the round one is used; the ground stays flat (or terrain).
- **Images** are not mirrored: row 0 is the top. At nadir north is up unless [`image_top_azimuth_deg`](#acquisition) turns the image.
- **Numbers** are numbers: `"1.5"`, `NaN`, infinity and `12.0` for an integer field are refused.
- **Optional blocks** have defaults. `optics: null` means "use the default".

## Scene

```yaml
kind: scene
schema_version: 0
metadata:
  name: Car park
sun:                          # either angles ...
  type: angles
  solar_zenith_deg: 50        # 0 (inclusive) to 90 (exclusive)
  solar_azimuth_deg: 220      # 0 (inclusive) to 360 (exclusive), clockwise from north
  earth_sun_distance_au: 1.0  # 0.97 to 1.03; default 1.0; irradiance scales as 1/d^2
ground:
  type: flat                  # the default; or terrain, see below
  material: asphalt           # an id from the materials table below
  semantic_class: road        # default "ground"; the ground's instance id is always 0
objects:                      # keyed by object id
  car_1:
    geometry: {type: box, size_m: [4.5, 1.8, 1.5]}
    transform:
      translation_m: [10, 5, 0.75]                # [east, north, up]; boxes are centred, so z = height / 2
      rotation_deg: [0, 0, 30]                    # about fixed x, then y, then z
      scale: [1, 1, 1]                            # each > 0
    material: red_paint
    semantic_class: vehicle                       # written to the class mask
    instance_id: 1                                # written to the instance mask; unique, >= 1
  shed:
    geometry: {type: mesh, path: meshes/shed.obj} # relative to this file's directory
    material: white_paint
    semantic_class: building
    instance_id: 5
materials:                    # keyed by material id
  asphalt:
    reflectance: {type: constant, value: 0.08}
  red_paint:
    reflectance:
      type: tabulated
      wavelength_nm: [350, 550, 600, 650, 1100]   # strictly increasing
      values: [0.05, 0.06, 0.25, 0.55, 0.60]      # one value per wavelength, 0 to 1
  white_paint:
    reflectance:
      type: library
      spectrum_ids: ["usgs_splib07:paint_white_1", "usgs_splib07:paint_white_2"]
    brdf: {type: lambertian}                      # the default; the only model in v0
```

**Geometry** is `box`, `plane`, `sphere`, `cylinder`, `mesh` or `extruded_polygon` (a building). Each object has a `material`, a `semantic_class` (written to the class mask) and an `instance_id` (written to the instance mask). The fields are in [Geometry](#geometry).

**Materials** have a `reflectance`, and a plain number is a flat spectrum: `reflectance: 0.05`. To take measured spectra by class, write:

```yaml
materials:
  roof: {reflectance: {type: class, class: roof.clay_tile}}
```

**Sun** is either angles, as above, or a time and place:

```yaml
origin: {latitude_deg: 35.2, longitude_deg: -115.6, height_m: 1500}
sun: {type: time, time_utc: "2024-06-21T19:00:00Z"}
```

More: [many copies or rows of objects](#scatter), [real terrain](terrain.md), [an OpenStreetMap place](osm.md), [glass and bare metal](#glass-and-bare-metal), [worn and marked surfaces](#layered-surfaces), [ready-made recipes](recipes.md).

## Sensor

Based on [`examples/sensors/airborne_spectrometer.yaml`](../../examples/sensors/airborne_spectrometer.yaml):

```yaml
kind: sensor
schema_version: 0
metadata:
  name: Airborne VNIR-SWIR spectrometer, 5 nm
bands:
  type: regular               # evenly spaced bands
  start_nm: 400               # first centre
  stop_nm: 2500               # last centre: start_nm plus a whole number of steps
  step_nm: 5
  fwhm_nm: 6
  shape: {type: gaussian}     # the default
camera:
  type: framing
  focal_length_mm: 60
  pixel_pitch_um: 30
  columns: 640                # across track, 1 to 65 536
  rows: 640                   # along track, 1 to 65 536
platform:
  type: fixed                 # the default and only platform in v0
  altitude_m: 2000            # above the scene's ground plane
  view_zenith_deg: 10         # 0 (nadir, default) to below 90
  view_azimuth_deg: 90        # scene-to-sensor direction, clockwise from north; default 0
detector:                     # optional; defaults (a silicon VNIR class) except where set
  quantum_efficiency: 0.7     # (0, 1]
  integration_time_s: 0.01
  full_well_electrons: 100000
  read_noise_electrons: 10    # must be below the full well
  dark_current_electrons_per_s: 10
  bit_depth: 14               # 1 to 32
  gain_electrons_per_dn: null # default: full well / (2**bit_depth - 1)
  bias_dn: null               # offset level in DN, 0 to below the largest DN; default from the dark noise (below)
  prnu_relative_std: 0        # per-pixel gain non-uniformity, 0 to 0.1; default 0
  drnu_relative_std: 0        # dark-current non-uniformity (log-normal), 0 to 2; default 0
  offset_nonuniformity_electrons: 0  # additive per-pixel offset std in e-; default 0
  pattern_seed: 0             # which specimen of the sensor: another gives another pattern
optics:                       # optional
  aperture_diameter_mm: 25    # needed for DN; f-number must be >= 0.5
  transmission: 0.9           # (0, 1]
  blur: {type: parts, diffraction: true, gaussian_px: 0.3}  # below; left out: none, and the run says so
```

**Bands** are `regular` (evenly spaced, as above) or a `list`:

```yaml
bands:
  type: list
  items:
    - {id: red, center_nm: 660, fwhm_nm: 30}
    - {id: nir, center_nm: 860, fwhm_nm: 40}
```

**Fixed pattern.** `prnu_relative_std`, `drnu_relative_std` and `offset_nonuniformity_electrons` above 0 give the detector an uneven response, and the digital numbers of a run carry it. Nothing corrects it: there is no flat-field step.

- A `framing` camera has its own value for each pixel and band. A `gsd` camera is taken to be a pushbroom (one detector row reads every line), so it has one value for each column and band: stripes along the track.
- The pattern belongs to the sensor, not to the run. Runs that differ in `seed` have the same pattern, so the chips of one dataset share it, as the images of one real camera do. `pattern_seed` (default 0) gives another specimen of the same sensor. Two sensor documents with the same columns, rows and bands and the same `pattern_seed` draw the same pattern. A preview has larger pixels, so its pattern is not that of the full run.
- Radiance, reflectance and the renderer's noise layers do not hold the pattern. `summary.json` says so under `fixed_pattern`, which a uniform detector does not have.
- No shipped sensor preset sets any of the three, so preset runs are unchanged. A sensor document of your own that sets one gives other digital numbers than it did before runs applied it.

**Camera** is `framing` (focal length and pixel pitch, as above) or `gsd` (`gsd_m` and `swath_m`). A framing camera's ground pixel at nadir is `altitude_m × pixel_pitch_um / focal_length_mm / 1000` metres.

**Or use a preset** from a run, `sensor: {preset: <id>}`. List them with `orss presets`.

| Preset | Instrument |
|---|---|
| `sentinel2a_msi`, `sentinel2b_msi`, `sentinel2c_msi` | Sentinel-2 MSI |
| `landsat8_oli` | Landsat 8 OLI |
| `wyvern_dragonette_001` to `_005` | Wyvern Dragonette |
| `worldview_legion` | WorldView Legion |
| `safran_seeing230_ident` | Safran SEEING 230 |
| `generic_vnir_swir_10nm` | Synthetic: 211 bands, 400 to 2500 nm |

What each preset rests on, and what is assumed, is in [sensor presets](sensors.md) and [below](#preset-sources). The Sentinel-2 and Landsat presets have no aperture and give `dn` from published signal-to-noise ratios ([sensors](sensors.md#noise-and-digital-numbers-of-sentinel-2-and-landsat-8)); Legion has neither, so it cannot output `dn`.

## Atmosphere

Use a preset from a run (`atmosphere: {preset: midlatitude_summer_clear}`), or write your own. [`examples/atmospheres/high_altitude_site.yaml`](../../examples/atmospheres/high_altitude_site.yaml):

```yaml
kind: atmosphere
schema_version: 0
metadata:
  name: High desert site
model:
  type: standard_profile
  profile: us_standard_1976   # tropical | midlatitude_summer | midlatitude_winter |
                              # subarctic_summer | subarctic_winter | us_standard_1976
  aerosol_type: desert        # continental (default) | maritime | urban | desert
  aod_550nm: 0.05             # 0 to 5; default 0.1
  water_vapour_cm: 0.6        # column above the surface, 0 to 10; default: the profile's
  ozone_du: 290               # column above the surface, 0 to 1000; default: the profile's
  surface_elevation_m: 1500   # ground above mean sea level, -500 to 9000;
                              # or surface_pressure_hpa (300 to 1100), not both
```

Presets: `midlatitude_summer_clear`, `midlatitude_summer_hazy`, `midlatitude_winter_clear`, `tropical_maritime`, `us_standard_clear` and `none`. `model: {type: none}` means no atmosphere at all.

### Air that was measured

A sun photometer of the AERONET network reports the aerosol optical depth at several wavelengths, and from its inversions the single-scattering albedo and asymmetry. Give those numbers instead of a preset. [`examples/atmospheres/measured_aerosol.yaml`](../../examples/atmospheres/measured_aerosol.yaml) (its numbers are invented):

```yaml
kind: atmosphere
schema_version: 0
metadata:
  name: Measured aerosol (invented numbers)
model:
  type: standard_profile
  profile: midlatitude_summer
  aod_measured:                        # instead of aod_550nm
    - {wavelength_nm: 440, aod: 0.21}
    - {wavelength_nm: 500, aod: 0.18}
    - {wavelength_nm: 675, aod: 0.12}
    - {wavelength_nm: 870, aod: 0.085}
    - {wavelength_nm: 1020, aod: 0.071}
  single_scattering_albedo: 0.93       # one value for all wavelengths
  asymmetry_parameter: 0.68            # likewise
  water_vapour_cm: 1.8                 # AERONET "Precipitable_Water(cm)"
  ozone_du: 310                        # AERONET "Ozone(Dobson)"
```

With one measurement, add the Ångström exponent AERONET gives with it:

```yaml
  aod_measured:
    - {wavelength_nm: 500, aod: 0.18}
  angstrom_exponent: 1.3
```

- **Between measurements** the logarithm of the optical depth is linear in the logarithm of the wavelength, so each measurement is reproduced.
- **Outside them** the depth continues from the nearest end with one Ångström exponent, fitted to all the measurements. AERONET ends at 1020 nm (1640 nm at some sites), and bands go beyond 2200 nm: there the depth is an extrapolation. At 1610 and 2200 nm it can be 30 to 50 % too low with coarse particles (dust, sea salt) and too high with purely fine ones. This matters over dark ground: at a reflectance of 0.02 the result is 6 to 9 % too dark, at 0.1 less than 2 %.
- **Albedo and asymmetry** are one number for every wavelength, or a list of values as AERONET's inversions give them (below).
- **All three of exponent (or two measurements), albedo and asymmetry** are needed: no preset fills in what was not measured. Naming an `aerosol_type` whose numbers differ is refused, and so is `aod_550nm` beside `aod_measured`.

**Per wavelength.** Dust absorbs blue light far more than infrared, so one albedo is a real error over a desert. Give both, or either, as a list (these numbers are invented):

```yaml
  single_scattering_albedo:
    - {wavelength_nm: 440, value: 0.89}
    - {wavelength_nm: 675, value: 0.95}
    - {wavelength_nm: 870, value: 0.96}
    - {wavelength_nm: 1020, value: 0.965}
  asymmetry_parameter:
    - {wavelength_nm: 440, value: 0.74}
    - {wavelength_nm: 675, value: 0.70}
    - {wavelength_nm: 870, value: 0.69}
    - {wavelength_nm: 1020, value: 0.69}
```

Between the listed wavelengths a value is linear in wavelength; outside them it stays that of the nearest one, and the run names the bands where that happens. How much it matters: with these numbers, an optical depth of 0.4 at 550 nm and an Ångström exponent of 0.3, a run that takes the values at 550 nm for every wavelength instead is off, seen from space, by these amounts (sun 40° from overhead, looking down, no gases):

| Wavelength, nm | 440 | 490 | 560 | 665 | 865 | 1610 | 2200 |
|---|---|---|---|---|---|---|---|
| Ground of reflectance 0.1 | +3.1 % | +1.9 % | -0.3 % | -3.9 % | -5.6 % | -5.1 % | -4.6 % |
| Ground of reflectance 0.4 | +3.0 % | +1.6 % | -0.3 % | -2.8 % | -3.7 % | -3.4 % | -3.1 % |

The light of the air alone, which matters over dark ground, is off by up to 21 %. Past 1020 nm the held values are a choice, not a measurement.

## Run

[`examples/vehicles_uav.run.yaml`](../../examples/vehicles_uav.run.yaml):

```yaml
kind: run
schema_version: 0
metadata:
  name: Car park, UAV camera, hazy
scene: {path: scenes/vehicles.yaml}                 # relative to this file's directory
sensor: {path: sensors/uav_multispectral.yaml}      # a path ... or {preset: sentinel2a_msi}
atmosphere: {path: atmospheres/hazy_urban.yaml}     # exactly one of path and preset
spectral_grid: {type: regular, start_nm: 400, stop_nm: 1000, step_nm: 1}   # optional
transfer_step_nm: 5           # default 5; at least the grid step
samples_per_pixel: 128        # 1 to 65 536; default 64
shadow_splits: 4              # 1, 2, 4, 8 or 16; default 4 (below)
strict_spectra: false         # true: refuse spectra that need estimated values (physics/gap-filling.md)
seed: 7                       # required; 0 to 2**63 - 1
outputs: [radiance, dn, material_id, class_mask, instance_mask]   # default [radiance]
```

Only `scene`, `sensor`, `atmosphere` and `seed` are required. The same seed gives the same image.

**Outputs** (default `radiance`):

| Kind | Names |
|---|---|
| Image | `radiance`, `dn`, `toa_reflectance`, `surface_reflectance` |
| Labels | `material_id`, `class_mask`, `instance_mask` (same layer as `instance_id`), `abundance` (material fraction per pixel), `shadow_fraction`, `height` |
| Water | `water_depth`, `water_depth_below`, only for a scene with [water](water.md) |
| Geometry per pixel | `view_zenith_deg`, `view_azimuth_deg`, `sun_zenith_deg`, `sun_azimuth_deg`, `slant_range_m`, `gsd_across_m`, `gsd_along_m` |

`dn` needs the sensor's `optics.aperture_diameter_mm`, or its `noise` (published signal-to-noise ratios).

**Change the time, place or view for one run** with [`acquisition`](#acquisition), without editing the scene or sensor:

```yaml
acquisition: {time_utc: "2024-06-21T10:30:00Z", view_zenith_deg: 10, view_azimuth_deg: 90}
```

## Find out what is wrong

`orss check run.yaml` reads all the documents and renders nothing. Every problem is an **issue** that says where it is (`path`) and what would be valid (`message`). Errors stop a run; warnings do not.

A scene with four mistakes:

```yaml
kind: scene
schema_version: 0
sun: {type: angles, solar_zenith_deg: 123.0, solar_azimuth_deg: 150}
ground: {material: grass}
objects:
  car_1:
    geometry: {type: box, size_m: [4.5, 1.8]}
    material: red_pain
    semantic_class: vehicle
    instance_id: 1
    colour: red
materials:
  grass: {reflectance: {type: constant, value: 0.2}}
  red_paint: {reflectance: {type: constant, value: 0.4}}
```

```json
{"document": "scene", "source": "scene.yaml", "path": "/objects/car_1/colour", "line": 11, "severity": "error", "code": "unknown_field", "message": "'colour' is not a field here; valid fields are geometry, transform, material, slots, detail, semantic_class, instance_id, group, seat, plinth_material, level_with, dirt, floating", "value": "red"}
{"document": "scene", "source": "scene.yaml", "path": "/objects/car_1/geometry/size_m", "line": 7, "severity": "error", "code": "wrong_length", "message": "must be a list of exactly 3 numbers [x, y, z]; got 2 items", "value": "[4.5, 1.8]"}
{"document": "scene", "source": "scene.yaml", "path": "/objects/car_1/material", "line": 8, "severity": "error", "code": "unknown_reference", "message": "material 'red_pain' is not in the materials table; defined materials are 'grass', 'red_paint'; did you mean 'red_paint'?", "value": "red_pain"}
{"document": "scene", "source": "scene.yaml", "path": "/sun/solar_zenith_deg", "line": 3, "severity": "error", "code": "out_of_range", "message": "must be at least 0 and less than 90 degrees; got 123.0", "value": 123.0}
```


The camera, footprint and layout warnings `orss check` prints are listed in [Checks before rendering](#checking-a-run-before-rendering). `--plan plan.png` draws a top-down plan and `--json` prints the result for programs.

---

## Reference

[Scene](#scene-fields) · [geometry](#geometry) · [terrain](#terrain) · [materials](#materials-by-class) · [layered surfaces](#layered-surfaces) · [extruded polygons](#extruded-polygons) · [mesh slots](#material-slots-of-a-mesh) · [scatter](#scatter) · [sensor](#sensor-fields) · [atmosphere](#atmosphere-fields) · [run](#run-fields) · [text and paths](#ids-paths-and-text) · [checks across documents](#checks-across-documents) · [before rendering](#checking-a-run-before-rendering) · [issues](#issues) · [reading YAML](#reading-and-writing) · [versions](#versioning-and-additive-growth) · [JSON Schema](#json-schema) · [Python](#python-api)

### Scene fields

| Field | Meaning |
|---|---|
| `kind`, `schema_version` | `scene` and `0` |
| `metadata` | `name` (one line, up to 200 characters), `description` (up to 4000), `references` (up to 50) |
| `origin` | `latitude_deg`, `longitude_deg`, `height_m` (of the ground above the WGS 84 ellipsoid, default 0). Required for a `time` sun and for terrain |
| `sun` | `type: angles`: `solar_zenith_deg`, `solar_azimuth_deg`, `earth_sun_distance_au` (0.97 to 1.03, default 1). `type: time`: `time_utc` (ISO 8601 with seconds, `Z` or `+00:00`) |
| `seed` | Seed for random surfaces and per-object draws, default 0 |
| `ground` | `material`, `semantic_class` (default `ground`), `type`: `flat` (default) or [`terrain`](#terrain). Its instance id is 0 |
| `objects` | By object id (or scatter id, for what a scatter entry placed), at most 5000; 250 000 with the copies of `scatter` |
| `scatter` | [Many copies](#scatter) |
| `details` | Named sets of maps over the surfaces of models, one for each model; an object's `detail` may name one. `none` draws the whole scene without maps |
| `water` | A level body of water over a bottom, pure or with things in it ([water](water.md)). Without it there is no water |
| `materials` | By material id, 1 to 1000 |
| `provenance` | Credit for content made from a data set (`source`, `attribution`, `licence`, `licence_url`, `extract_time`, `origin`, `objects`, `layers`). It changes no image and no input hash; products credit it |

An **object** has `geometry`, `transform`, `material` (and/or `slots`), `semantic_class`, `instance_id` (1 or more, unique), and optionally `detail` (maps over the surfaces of a mesh with texture coordinates, or the name of a set in the scene's `details`), `group`, `seat`, `level_with`, `plinth_material`, `floating` (the water stays out of its hull: [boats](water.md#boats)) and `dirt`.

**Groups:** objects with the same `group` are one thing, such as the hull and cabin of a boat. They share `instance_id` and `semantic_class` (materials may differ), may overlap, and are counted once.

```yaml
objects:
  hull: {geometry: {type: box, size_m: [10, 3, 2]}, transform: {translation_m: [0, 0, 1]},
         material: white_paint, semantic_class: boat, instance_id: 7, group: boat_1}
```

**Transform:** scale, then rotate, then translate. `translation_m: [east, north, up]`, `rotation_deg: [x, y, z]` about the fixed axes, x first (each within ±360), `scale: [x, y, z]`. A positive z rotation turns east towards north, the opposite sense to azimuth. All optional.

**Reflectance** is a spectrum source:

| `type` | Fields | Notes |
|---|---|---|
| `constant` | `value` | 0 to 1. A plain number means this |
| `tabulated` | `wavelength_nm`, `values` | 2 to 10 000 points, wavelengths strictly increasing; linear between, never extrapolated |
| `library` | `spectrum_ids` | `collection:local_id`, several for a set. Not checked without a material pack (`unverified_reference`) |
| `class` | `class`, `draw` | [Materials by class](#materials-by-class) |

`brdf` is `{type: lambertian}`, the default and only model.

### Geometry

Primitives are centred on the object's origin. Sizes are above 0 and at most 1 000 000 m.

| `type` | Fields | Shape |
|---|---|---|
| `box` | `size_m: [x, y, z]` | Box |
| `plane` | `size_m: [x, y]` | Rectangle facing up |
| `sphere` | `radius_m` | Sphere |
| `cylinder` | `radius_m`, `height_m` | Closed cylinder along z |
| `mesh` | `path` | `.obj`, `.ply`, `.gltf` or `.glb`, in metres |
| `extruded_polygon` | `outer_m`, `holes_m`, `base_m`, `top_m`, `roof`, `facade` | [Building](#extruded-polygons). Objects only, not scatter choices |

A box on flat ground has `z` = half its height.

### Terrain

Ground that follows an elevation file. A worked example, and what to credit, is in [a scene on real terrain](terrain.md).

```yaml
origin: {latitude_deg: 39.95, longitude_deg: -105.29}   # required; no height_m
ground:
  type: terrain
  material: soil
  elevation:
    path: dem/USGS_1_n40w106.tif     # beside the scene document, as meshes are
    sha256: cdc09ccee50f0f4f2c7d69e044f4dc91c667d6563a53bb39462cc3c276e2755f
    vertical_datum: NAVD88           # and unit: m, when the file does not say
    unit: m
    credit: usgs-3dep                # or copernicus-glo-30, or your own text
```

| Field of `elevation` | Meaning |
|---|---|
| `path`, `sha256` | The GeoTIFF and its SHA-256 (`shasum -a 256 <file>`) |
| `vertical_datum`, `unit` | Needed when the file does not say; the unit is `m` |
| `credit` | Written to `ATTRIBUTION.md` |
| `nodata`, `fill_holes_m` | Missing posts: their value, and the widest hole to fill (without it, a missing post that is needed is refused) |
| `surface` | `smooth` (default) or `facets`, the shape between posts when pixels are smaller than half their spacing |
| `max_triangles` | Thin the posts to at most this many (default 4 million) |
| `extent_m` | `[x_min, y_min, x_max, y_max]` that the ground must cover |

**Heights are above the ground** under each thing. `seat` says how an object is put down:

| `seat` | Placed | Default for |
|---|---|---|
| `lowest` | Upright on the lowest ground under its footprint | box, cylinder, extruded polygon |
| `centre` | Upright on the ground under its position | mesh, sphere |
| `tilt` | Turned to the plane fitted to the ground under it | plane |
| `drape` | Base and top follow the ground, for kerbs, walls and hedges | never |
| `plinth` | Upright, its floor at the median ground height under it, on a plinth down to the lowest ground (`plinth_material`, or else the walls') | buildings of the `car_park` and `lawn` recipes |

`top_m` of a building counts from the lowest ground it meets, or from the floor on a `plinth`. `drape` takes an upright box or extruded polygon, not in a `group` or `level_with`; the `car_park` recipe sets it on kerbs and islands, and `tilt` on cars. Flat paint (tarmac, markings, tracks) belongs in [layered surfaces](#layered-surfaces), not in objects.

`level_with: <object>` puts an object (an extruded polygon, or a box on a plinth) on the level of an extruded polygon, for the parts of one building. The object named may not have `level_with` itself. The `group` of either one stands on the same level too.

#### Levelled ground

`ground.graded` lists areas cut and filled for what is built on them:

```yaml
ground:
  type: terrain
  # material, elevation ...
  graded:
    - outer_m: [[725, -192], [771, -192], [771, -164], [725, -164]]
      max_slope_percent: 5     # 0-15; default 5
      batter_percent: 50       # the bank back to the natural ground; default 50 (1 up in 2)
```

- Inside the outline the ground is one plane: the natural ground's best fit, no steeper than `max_slope_percent`, cutting about as much as it fills.
- A level shoulder 3 m wide runs round it. A smooth mesh is split fine enough that a check and a run level the same ground; on a mesh that stays coarser (`surface: facets`, or `max_triangles` reached) the shoulder is a cell's diagonal wide, and both say so.
- A bank at `batter_percent` returns to the natural ground. It is rounded and slightly irregular, so locally up to 1.2 times as steep.
- A later area may not move the ground of an earlier one by more than 2 cm.
- A bank that runs off the elevation file is refused. `check` states each area's largest cut and fill.

In a run:

- `platform.altitude_m` is above the ground at the point looked at. A frame that sees past the file is refused (`frame_past_terrain`).
- The atmosphere is computed for the mean ground height in view. An explicit `surface_elevation_m` must be within 200 m of it. The summary names bands that are off by more than 1 % elsewhere ([rendering](../science/physics/rendering.md)).
- The `height` output is above the ground under each point, with a `ground_elevation` layer.
- Ground towards the sun is read as far as it can shade the image, at most 5 km.
- `summary.json` has `terrain` and `georeference`. The image is not orthorectified; over gentle relief it has a map transform, else corners only ([QGIS](products.md#open-the-image-in-qgis)).
- The 3D view draws the relief from at most 500,000 ground triangles and states the largest height error of any reduction.

Limits: the origin is in the file and within 85 degrees of the equator; the scene is within 50 km of it in x and y; the file is beside the scene document or below it, not through a symbolic link.

### Materials by class

```yaml
materials:
  roof: {reflectance: {type: class, class: roof.clay_tile, draw: per_scene}}
  paint: {reflectance: {type: class, class: "paint.automotive.*"}}   # quote the '*'
```

`class` is a dotted class id, or `branch.*` for every class below it. `draw` is `per_instance` (default: each object gets its own spectrum; the ground is instance 0) or `per_scene`. Draws come from the run's seed. The classes are listed in [`taxonomy.yaml`](../../src/orss/materials/catalog/taxonomy.yaml); a pack of your own may add more, once `ORSS_MATERIAL_PACK` names it, or with `--pack` on `orss check` and `orss run`. Any other class is refused, by `orss check`, the Studio, the HTTP API and MCP alike, with the nearest names.

### Coated paint

```yaml
materials:
  body: {reflectance: {type: library, spectrum_ids: ["usgs_splib07:paint_red_1"]}, coat: {}}
  trim: {reflectance: 0.05, coat: {roughness: 0.2}}
```

| `coat` field | Meaning | Default |
|---|---|---|
| `normal_reflectance` | the clear coat's reflectance at normal incidence, 0 to 0.2 | 0.04 |
| `roughness` | GGX alpha, 0.02 to 1 | 0.03 |
| `in_spectrum` | whether `reflectance` includes the coat's own reflection | `true` |

The surface glints and shows the sky. `reflectance` is the whole reflectance of the coated paint, as a spectrophotometer reads it (light 8° off the normal, the coat's reflection included): the coat's share is taken out of the spectrum, not added to it, and `surface_reflectance` is the spectrum. Where a spectrum is darker than the coat's reflection (some blacks and dark blues here), the surface is brighter than the spectrum, and the run says by how much. Give `in_spectrum: false` for a spectrum read without the reflection. Metallic flakes are not modelled. Without `coat` the material is matt. Dirt takes the gloss off the share it covers. Not for water bottoms; a slot whose map mixes in a second material stays matt. The Rust loop does not trace coats, so such a run uses the Python one ([method](../science/physics/rendering.md#coated-paint)).

### Glass and bare metal

```yaml
materials:
  windscreen: {type: glass, thickness_mm: 5}
  window:     {type: glass, glass: green}
  greenhouse: {type: glass, glass: low_iron, roughness: 0.03, interior: 0.2}
  roof:       {type: metal, metal: aluminium, roughness: 0.25}
```

| Field | Values | Default |
|---|---|---|
| `glass.glass` | `clear`, `low_iron`, `green`, `grey` (soda-lime, Rubin 1985) | `clear` |
| `glass.thickness_mm` | above 0, at most 100 | 4 |
| `glass.interior` | reflectance behind the pane: a number or a `tabulated` spectrum | 0.05 |
| `glass.roughness` | 0, or 0.01 to 1 (GGX alpha) | 0.01 |
| `metal.metal` | `aluminium`, `stainless_steel`, `chromium`, `iron` | required |
| `metal.roughness` | 0, or 0.01 to 1 | 0.2 |

They work wherever a material id does, layers and dirt included. A bare metal is right only for polished, unweathered metal; no recipe or model uses one unless a document asks. Weathered metal (galvanised steel, rust, anodised or oxidised sheet) is a known gap: keep it a measured spectrum, as painted metal. The optical constants are tables of the package ([optics](../science/physics/optics.md)); a run cites them in `ATTRIBUTION.md`. A sensor band outside a table (green glass below 320 nm, stainless steel above 2500 nm) is refused. In `surface_reflectance` and the 3D view the material stands as its reflectance at normal incidence (glass: pane and interior).

**Roughness.** Float glass is very flat: a specification for solar-mirror glass allows about ±1 mrad of slope (Sandia report CSP-1598, seen only in a search summary), against the 4.7 mrad radius of the sun. The default of 0.01, the smallest rough value, is a choice and not a measurement, probably rougher than flat window glass: a flat window larger than a pixel then glints several times too dim, over a wider range of angles. `roughness` can be set. Use 0 for a mirror-flat pane, which glints only at the exact angle.

**Assumed, not measured:** 4 mm for windows, 5 mm for windscreens, green car side windows. The recipes use these only with `glossy: true` ([recipes](recipes.md)).

### Layered surfaces

A material can be a base covered by layers: paint markings, repairs, cracks, stains, dirt, worn grass. Full examples: [`car_park_worn.yaml`](../../examples/scenes/car_park_worn.yaml), [`lawn_worn.yaml`](../../examples/scenes/lawn_worn.yaml). Or let a [recipe](recipes.md) write one.

```yaml
seed: 11
materials:
  asphalt: {reflectance: 0.11}
  paint: {reflectance: 0.55}
  grit: {reflectance: 0.22}
  car_park:
    type: layered
    area: {type: rectangle, center_m: [11, 7.8], size_m: [22, 15.6]}   # optional, for checks
    base: {material: asphalt, brightness: {cv: 0.15, scales_m: [15, 2]}}
    layers:                    # bottom first
      - {type: markings, name: bays, material: paint, paint_left: 0.7,
         strokes: [{type: bays, start_m: [1.4, 0], count: 8}]}
      - type: noise
        name: kerb_grit
        material: grit
        coverage: 0.3
        masks: [{type: near_edge, distance_m: 0.3, polygon_m: [[0, 0], [22, 0], [22, 15.6], [0, 15.6]]}]
```

Each layer covers a fraction of every point and hides that much of what lies below. The fractions add to 1 and are the `abundance` truth. Positions are metres (east, north). Unlike the sun, `rotation_deg`, `start_deg` and `sweep_deg` turn counter-clockwise from **east**.

`base` is one `material` or `class`, a `blend` of 2 to 8, each with a `share`, or a `ramp`. A layer names a `material` or `class`. `brightness: {cv, scales_m}` varies how bright it is over the ground. A surface has at most 64 layers.

| Layer `type` | Main fields | For |
|---|---|---|
| `noise` | `coverage`, `scales_m`, `softness`, `warp` | Dirt, moss, bare patches |
| `blend` | `blend`, `coverage`, `scales_m` | Mixtures that drift |
| `ramp` | `stops`, `scales_m`, `mix`, `stretch`, `direction_deg`, `warp`, `areas` | Materials in an order: grass, thin, dry, soil |
| `patches` | `coverage` or `density_per_m2`, `size_m`, `shape`, `seam` | Repairs. A coverage near 0.6 can come out up to 0.006 short |
| `cracks` | `pattern` (`linear` or `block`), `spacing_m`, `width_m` | Cracks, sealed joints |
| `markings` | `strokes`, `wear` or `paint_left`, `factor` | Paint |
| `paths` | `polylines_m`, `width_m`, `strength`, `gauge_m` | Tyre tracks, desire lines |
| `spots` | `centers_m` or `density_per_m2`, `diameter_m`, `share`, `factor` | Oil, litter, weeds |

`factor` (above 0, below 1) draws the material that much darker: a seam or a damp patch made from the surface's own spectrum.

A ramp's own `brightness` is one light and shade over all its stops, so that the hue stays (give it on the ramp or on the stops, not both).

A **ramp** orders 2 to 8 `stops` (`material` or `class`, `share`, optionally `brightness` and `semantic_class`), so that soil lies inside dry grass and dry inside thin:

```yaml
base:
  type: ramp
  stops:                     # in order; the shares add to 1
    - {material: lush, share: 0.55}
    - {material: thin, share: 0.33}
    - {material: dry, share: 0.11}
    - {material: soil, share: 0.01, semantic_class: soil}
  scales_m: [48, 16, 5, 1.6, 0.5]   # lattice spacings of the noise, not patch sizes
  mix: 0.35                  # 0.02 sharp patches, 1 the same mixture everywhere
  stretch: 2                 # patches longer along direction_deg
  direction_deg: 25
  areas: []                  # outlines, each with its own part of the ramp: from and to, 0 to 1
```

The shares hold over ground several times the largest of `scales_m`; on a smaller surface one seed can differ much from them, so give a small place smaller scales. The default levels off at about 20 m; on large ground use a largest scale of 100 m or more.

On a `terrain` ground, `follow: {type: terrain, quantity: wetness, strength: 0.45}` draws the pattern towards the shape of the ground: `wetness` makes hollows greener, `slope` and `height` make steep and high ground barer. The shares you ask for are those of the whole elevation file (or `elevation.extent_m`), not of the part in the picture. See [cover that follows terrain](../science/physics/terrain-cover.md).

Strokes: `segment`, `polyline`, `arc`, `rectangle`, `arrow`, `crossing`, `bays`.

**Masks** limit where a layer may be. A layer may have up to 8, all of which must hold; `invert` flips one.

| Mask `type` | Covers |
|---|---|
| `inside_polygon` | Inside `polygon_m` |
| `near_edge`, `near_polyline` | Within `distance_m` of a polygon's edge or of lines |
| `near_footprints`, `near_objects` | Around rectangles, or around objects of `semantic_classes` (not meshes or extruded polygons) |
| `terrain` | Where the scene's terrain is steep, high or wet (`quantity`, and `from_deg`/`to_deg`, `from_m`/`to_m` or `from_rank`/`to_rank`); terrain ground only |
| `inside_areas` | Many outlines (`areas`, with holes) and lines with a width (`lines`); at most 20 000 points |
| `of_layer` | The same region as an earlier layer's masks (`layer`), which may not use `of_layer` |

Further options, all off by default:

| Option | On | Effect |
|---|---|---|
| `cluster: {scale_m, contrast}` | noise, patches, spots, linear cracks | Gathers them in some places; mean cover unchanged |
| `strength` | noise, patches | Below 1, the ground shows through |
| `grain_m`, `edge_m` | noise; patches, spots | Soft edges that break into grain |
| `spread`, `modulation` | noise | Cover that varies smoothly, not on or off |
| `stretch`, `direction_deg` | noise | Streaks: longer along the direction than across |
| `offset_m` | noise | The pattern moved, for a lit and a shaded side from one seed |
| `factor` | noise | The same material, darker |
| `warp` | noise, ramp | Ragged shapes; in a ramp, a direction that drifts |
| `fade_m`, `vary`, `wander_m` | paths | Fading ends, uneven width, a curved track |
| `semantic_class` | any layer | Labels what the layer covers, for example `road_marking` |
| `name`, `seed` | any layer | Keeps the random pattern while you tune or insert layers. Changing density or size still moves patches, spots and cracks |

**Checks** report unknown materials, hidden layers, markings outside the surface, brightness above 1 and surfaces too costly to evaluate. A layered surface on anything but a plane or box warns. A class or library spectrum brightened above 1 is an error at `orss run`. Worn surfaces take several times longer to render.

In the product, `abundance` holds each material's fraction, `material_id` the most abundant one, and `surface_reflectance` the mixture. `class_mask` and `instance_id` are the object's or ground's unless a layer has a `semantic_class` ([label masks](running.md)). Programs can read a compiled surface with `orss.scene.layered.compile_scene`.

### Extruded polygons

```yaml
block:
  geometry:
    type: extruded_polygon
    outer_m: [[0, 0], [20, 0], [20, 8], [8, 8], [8, 20], [0, 20]]
    holes_m: [[[2, 2], [5, 2], [5, 5], [2, 5]]]   # optional courtyards
    top_m: 6.2                                    # base_m defaults to 0
  material: brick
  slots: {roof: clay_tiles}                       # optional: `walls` and `roof`
  semantic_class: building
  instance_id: 1
```

| Rule | |
|---|---|
| Corners | `[x, y]` in the object's frame, either winding; edges may not cross or touch; 1 mm apart at least |
| Height | `top_m` at least 1 cm above `base_m` |
| Limits | 2 000 corners and 100 holes and 10 km wide per object; 60 000 corners per scene (a document holds at most 200 000 values, a corner being three) |
| Layered surfaces | On the roof only. Every other slot needs a `reflectance` material, or glass or metal |
| Overlap check | Judged by footprint: more than 5 cm of shared height and more than 0.5 m² of shared ground (or 10 % of the smaller footprint if less). Tilted polygons are judged by their boxes |

#### Roofs and facades

`roof` and `facade` are optional. With either, the polygon has more material slots: `windows`, `doors`, `trim` (the eaves' edge and underside) and `chimneys`, each only if the solid has that part.

```yaml
house:
  geometry:
    type: extruded_polygon
    outer_m: [[0, 0], [9, 0], [9, 7], [0, 7]]
    top_m: 5.6                      # the eaves
    roof:
      form: hipped                  # flat, gabled or hipped
      ridge_deg: 0                  # counter-clockwise from east
      rise_m: 3.1                   # ridge above the eaves
      eave_m: 0.4
      verge_m: 0.2                  # overhang at gable ends
      parts:
        - {type: chimney, at_m: [3, 3.6], height_m: 0.7}
        - {type: roof_window, at_m: [5, 1.7]}
    facade:
      storeys: 2
      window_m: [1.2, 1.3]          # left out: no windows
      sill_m: 0.9
      spacing_m: 2.8
      doors: [[0, 3.1]]             # [edge of outer_m, metres along it]
      blank: [1]                    # edges without openings or overhang: party walls
      glass: false                  # true: panes of glass, see below
  material: brick
  slots: {roof: tiles, windows: glass, doors: paint, trim: paint, chimneys: brick}
  semantic_class: building
  instance_id: 1
```

| | Rule |
|---|---|
| Roof | Covers the smallest rectangle along `ridge_deg` that holds the outline, plus the overhangs, at one pitch; it is a slab 0.12 m thick. `gabled` and `hipped` need an outline without courtyards |
| Edges | Numbered as in `outer_m`: edge `i` runs from point `i` to the next |
| Windows | A wall of length `l` has `floor((l - 0.8) / spacing_m)` a storey, spread equally. One too high for its storey is made lower, or left out under 0.3 m. At most 5 000 openings |
| Panes | Flush in the wall: no recess and no frame. They take the `windows` slot's material |
| `glass: true` | The panes (roof windows too) are clear glass that mirrors sun and sky, whatever the slot says: it needs more samples (rare bright specks at the default 64) and traces the whole run in Python, which is slower |
| Chimneys, roof windows | The whole foot lies inside the outline, on the roof; a roof window in one slope; no two share ground |
| Corners under a roof | A gabled or hipped roof, or one with an overhang, takes an outline of at most 1960 points |
| A scene | At most 200 000 windows and doors asked for, and 5 000 000 triangles (by an upper bound) of objects with a roof or facade, both checked before anything is built |
| Seats | Not `drape` |

#### Houses of map scenes

`orss scene new osm` builds a house (a house value, or `building=yes` of 40 to 1000 m²) as one object with a roof and facade, unless `--buildings plain` (`options: {buildings: plain}`).

| | |
|---|---|
| Roof | A mapped `gabled`, `hipped` or `flat`; else 70 % gabled, 25 % hipped, 5 % flat (guesses), one draw for a row of joined houses. A pitched roof fits an outline that fills 95 % of its rectangle and is 4.5 to 14 m deep; else the house is flat and the report says why |
| Walls | Three colours of brick (measured), painted render (`illustrative_render`, hand drawn) and some timber. Party walls are blank; the door faces the nearest mapped road. Garages and sheds get one door and no windows |
| Windows | Dark matt panes (a black plastic stands in); `glass_windows` (`--glass-windows`) makes them `facade.glass` |
| Chimneys, roof windows | On about half and a third of houses, only where their whole foot is on the house; none at a `pixel_m` of 5 m or more |
| Slate | Drawn with a slate-grey concrete tile: the material pack has no slate |
| Limits | A scene over its limits gives up chimneys and roof windows, then windows and doors, then pitched roofs |

The summary says how many windows and doors are invented, that painted render is hand drawn, and that slate is drawn as concrete tile.

### Material slots of a mesh

```yaml
objects:
  car:
    geometry: {type: mesh, path: meshes/car.glb}
    slots: {paint: car_paint, glazing: glass}   # slot name in the file: material id
    material: trim                              # optional: for every other slot
    semantic_class: vehicle
    instance_id: 1
```

A slot is an OBJ `usemtl` or glTF material name (PLY has none). Loading a run checks them: a slot that the file does not have is an error, and so is a slot with no material.

### Scatter

One entry places many copies. Copies are named `cars-0001` and so on.

```yaml
scatter:
  cars:
    count: 200                # or density_per_ha
    region: {type: rectangle, center_m: [0, 0], size_m: [120, 90], rotation_deg: 0}
    # or  {type: polygon, vertices_m: [[0, 0], [100, 0], [0, 80]]}
    min_spacing_m: 5.5
    rotation_deg: [0, 360]
    scale: [0.95, 1.05]
    seed: 7
    choices:
      - {geometry: {type: box, size_m: [4.5, 1.8, 1.5]}, material: car_paint,
         semantic_class: vehicle, weight: 4}
      - {geometry: {type: box, size_m: [5.2, 2, 2.1]}, material: car_paint,
         semantic_class: van}
```

| Field | Meaning |
|---|---|
| `count` / `density_per_ha` | One of them (random layout) |
| `region` | `rectangle` or `polygon` (up to 100 corners) |
| `min_spacing_m` | Between copies; default the largest footprint; required for a mesh choice |
| `rotation_deg`, `scale` | Ranges `[min, max]` |
| `seed` | Default 0 |
| `on`, `not_on` | [Ground layers](#trees-on-grass-not-on-paths-and-roofs) where copies may and may not stand |
| `choices` | Each: `geometry`, `material` and/or `slots` (or `materials: [{material, weight}]` to draw one per copy), `semantic_class`, `weight`, `z_m`, `seat`, `floating`, `dirt` |
| `layout` | `{type: random}` (default), `rows` or [`table`](#tables-of-places) |

**Rows** place copies in order, for parked cars, orchards or solar arrays:

```yaml
    layout:
      type: rows
      spacing_along_m: 2.7    # between places in a row
      spacing_between_m: 5.6  # between rows
      direction_deg: 0        # counter-clockwise from east
      aisle_every_rows: 2     # optional, with aisle_width_m
      aisle_width_m: 6.5
      headings_deg: [90, -90] # one drawn per copy
      jitter_m: 0.1
      jitter_deg: 2
      empty_fraction: 0.12
```

Without `count` every free place is filled. `density_per_ha`, `min_spacing_m` and `rotation_deg` are refused with rows.

Random copies avoid boxes, spheres, cylinders, extruded polygons and meshes (not planes or flat meshes). A region too full is an error. Raising `count` leaves earlier copies where they were. At most 100 entries and 250 000 objects and copies (above 99 999 copies the numbers in the names grow a digit, and a scatter id of 58 characters is refused). A run of so many is limited by the renderer and by planning, which still make an object for every copy: 200 000 spheres took 41 s and 2.2 GB for an image of 128 x 96 pixels.

#### Trees on grass, not on paths and roofs

`on` and `not_on` name [layers of the ground's material](#layered-surfaces). Roofs need nothing: copies keep off buildings and other solid objects anyway.

<!-- file: park.yaml -->
```yaml
kind: scene
schema_version: 0
sun: {type: angles, solar_zenith_deg: 35, solar_azimuth_deg: 150}
ground: {material: park}
materials:
  grass: {reflectance: 0.3}
  gravel: {reflectance: 0.25}
  soil: {reflectance: 0.15}
  brick: {reflectance: 0.2}
  leaves: {reflectance: 0.25}
  park:
    type: layered
    base: {material: soil}
    layers:
      - type: blend
        name: lawn
        blend: [{material: grass, share: 0.5}, {material: grass, share: 0.5}]
        masks: [{type: inside_polygon, polygon_m: [[-30, -20], [30, -20], [30, 20], [-30, 20]]}]
      - type: blend
        name: paths
        blend: [{material: gravel, share: 0.5}, {material: gravel, share: 0.5}]
        masks: [{type: inside_areas, lines: [{points_m: [[-40, 0], [40, 0]], width_m: 3}]}]
objects:
  house: {geometry: {type: box, size_m: [10, 8, 6]}, transform: {translation_m: [12, 10, 3]},
          material: brick, semantic_class: building, instance_id: 1}
scatter:
  trees:
    density_per_ha: 150
    region: {type: rectangle, center_m: [0, 0], size_m: [80, 50]}
    on: [lawn]
    not_on: [paths]
    choices:
      - {geometry: {type: sphere, radius_m: 2}, material: leaves, semantic_class: tree}
```

<!-- run -->
```python
from pathlib import Path

from orss.scene.scatter import expand_scatter
from orss.services.specs.documents import load_file

objects = expand_scatter(load_file(Path("park.yaml"))).objects
trees = [o.transform.translation_m for n, o in objects.items() if n.startswith("trees")]
# every trunk is on the lawn and off the 3 m path; crowns may reach over it
foot = 1.32  # half width of a 2 m sphere below 0.5 m above its lowest point
print(
    len(trees), all(abs(x) <= 30 - foot and 1.5 + foot <= abs(y) <= 20 - foot for x, y, z in trees)
)
print(any(abs(y) - 2 < 1.5 for x, y, z in trees))
```

<!-- output -->
```text
30 True
True
```

- A copy stands where **what of it touches the ground** is allowed: the part below 0.5 m above its lowest point, after `scale`. A tree counts with its trunk, so its crown may reach over a path; a car or a container counts with nearly its whole outline. For a mesh it is the turned rectangle around the vertices that low, for a sphere the circle its lowest half metre covers. With `on`, every point of it must be on one of those layers; with `not_on`, none on any of them. Spacing between copies and keeping clear of objects still use the whole footprint.
- A layer *shows* at a point where its coverage (strength, softness and fades included) is at least 0.5 and no higher `blend`, `noise`, `ramp`, `patches` or `paths` layer covers as much. Cracks, markings and spots can be named but hide nothing, so a copy on one is still refused if `not_on` names the ground under it. Where no layer shows is the base, which has no name: `on` leaves it out.
- With `density_per_ha` the places are drawn over the whole `region` and those off the ground are dropped, so the density holds on the ground where a copy fits. With `count`, and in rows, other places are tried.
- A layer that can never reach 0.5 is refused, naming the field and the most it covers: a `strength`, or a `blend` or `ramp` `coverage`, below 0.5, or a `noise` layer whose `spread` thins it too far. So is a named layer masked by the classes of scattered copies. A higher layer that is masked that way hides the ground around the listed objects only, and the entry gets a warning: scattered copies are not counted.
- Only what the model draws counts: a tree's roots or a building's foundations keep nothing off a path unless the model has them in its lowest 0.5 m.
- The outline is looked at in points 0.25 m apart (coarser above about 250 m²), so a narrower strip of other ground can pass between them. `orss check` does not open mesh files and judges a mesh copy at its origin; loading a run uses its real outline.
- `orss check` places such a scene once and keeps the result for loading it (mesh files are read only then, so a scene with meshes is placed twice). 20,000 copies take a few seconds. A scene that would need more than about 40 s of looking at the ground (many layers, many or very large copies) is refused.

#### Tables of places

Places that are mapped or measured (from a GIS, a survey, a script) can come from a CSV file
beside the scene, one object a row:

<!-- file: places.csv -->
```csv
id,choice,x_m,y_m,heading_deg
v1,van,12.3,-4.2,87.5
v2,van,18.9,-4.0,92
c1,car,-8,6.5,0
```

The header is exactly `id,choice,x_m,y_m,heading_deg`: a unique id of lower-case letters, digits
and `_` (the copy is named `<entry>-<id>`), the `name` of one of the entry's choices, metres east
and north, and degrees counter-clockwise from east. This checks the file and copies it beside the
scene under a name that holds its hash:

<!-- run -->
```bash
orss scene import-table places.csv --beside .
```

<!-- output -->
```text
wrote tables/places.80622cfe04487d65.csv: 3 places; choices: car, van
layout: {type: table, path: tables/places.80622cfe04487d65.csv, sha256: 80622cfe04487d65fd3f884899315460ebeb8cc3de35aa2c3303f9eb24f593a2}
```

Put the printed `layout` in a scatter entry. It needs no `region`, and every choice a `name`:

<!-- file: yard.yaml -->
```yaml
kind: scene
schema_version: 0
sun: {type: angles, solar_zenith_deg: 35, solar_azimuth_deg: 150}
ground: {material: soil}
materials: {soil: {reflectance: 0.2}, paint: {reflectance: 0.5}}
scatter:
  yard:
    layout: {type: table, path: tables/places.80622cfe04487d65.csv, sha256: 80622cfe04487d65fd3f884899315460ebeb8cc3de35aa2c3303f9eb24f593a2}
    choices:
      - {name: van, geometry: {type: box, size_m: [5.2, 2, 2.1]}, material: paint, semantic_class: van}
      - {name: car, geometry: {type: box, size_m: [4.5, 1.8, 1.5]}, material: paint, semantic_class: car}
```

<!-- run -->
```python
from pathlib import Path

from orss.services.specs.crosscheck import expand_scene
from orss.services.specs.documents import load_file

for name, obj in expand_scene(load_file(Path("yard.yaml")), Path(".")).objects.items():
    print(name, obj.instance_id, obj.semantic_class)
```

<!-- output -->
```text
yard-c1 3 car
yard-v1 1 van
yard-v2 2 van
```

- `count`, `density_per_ha`, `min_spacing_m`, `rotation_deg`, `scale` and `weight` do not apply.
- Rows are placed as written and may overlap; random and `rows` entries keep clear of them.
- Instance ids follow the order of the rows: reordering the file renumbers the instance mask.
- The scene's input hash covers the path and the SHA-256, so renaming the file or changing its
  line ends changes the hash, though not the pixels.
- A table is never edited in place: change a copy and import it again. It gets a new name, so old
  revisions of the scene still find their table. No file is ever overwritten.
- The file is read when a run is checked or loaded, as meshes are. It is refused if missing,
  linked, changed (the SHA-256 differs), over 32 MB a scene, or wrong in any value, which names
  the row and column.

### Sensor fields

| Block | Fields |
|---|---|
| `bands` (`list`) | `items` (1 to 4096), each `id`, `center_nm`, `fwhm_nm`, and optionally `name`, `shape`, `response`, `native_gsd_m`; `shape` for all |
| `bands` (`regular`) | `start_nm`, `stop_nm` (start plus a whole number of steps), `step_nm`, `fwhm_nm`, `shape`. Ids `b001`, `b002`, ... |
| `camera` (`framing`) | `focal_length_mm`, `pixel_pitch_um`, `columns`, `rows` (1 to 65 536) |
| `camera` (`gsd`) | `gsd_m`, `swath_m`, `along_track_m` (default: the swath) |
| `platform` | `altitude_m`, `view_zenith_deg` (default 0), `view_azimuth_deg` (default 0); `type: fixed` |
| `detector` | `quantum_efficiency`, `integration_time_s`, `full_well_electrons`, `read_noise_electrons`, `dark_current_electrons_per_s`, `bit_depth`, `gain_electrons_per_dn`, `bias_dn`, `prnu_relative_std`, `drnu_relative_std`, `offset_nonuniformity_electrons`, `pattern_seed` |
| `optics` | `aperture_diameter_mm` (for `dn` without `noise`; f-number at least 0.5), `transmission`, `blur` |
| `noise` | `none` (default), or `type: signal_to_noise`, `fixed_share`, `bands` (`reference_radiance_w_m2_sr_nm`, `snr`, `fixed_share`, `pixel_size_m` for each band), `digital_numbers` (`type: toa_reflectance`, `bit_depth`, `dn_per_unit_reflectance`, `offset_dn`, `sun_zenith_in_reflectance`); instead of an aperture |

The detector defaults are a generic silicon camera. They are wrong beyond about 1000 nm, so give a short-wave infrared detector its own values. Without `bias_dn` the bias is set so that fewer than 0.5 % of dark pixels read 0; DN 0 means no data ([instrument](../science/physics/instrument.md), section 3b).

**Band shapes** are 1/2 at centre ± FWHM/2:

| `shape` | Meaning |
|---|---|
| `{type: gaussian}` | Default |
| `{type: super_gaussian, order: n}` | 2 to 32; flatter and steeper than a Gaussian. Filter bands are near 8 |
| `response: {wavelength_nm, relative_response}` | A table of 2 to 20 000 points, zero outside and below half its peak at both ends; instead of `shape`. `center_nm` and `fwhm_nm` must agree with it within a tenth of its width ([spectral](../science/physics/spectral.md)) |

A band must fit between 100 and 100 000 nm down to 2⁻⁹ of its peak, and be at least 0.003 nm wide.

**`native_gsd_m`** is for a band with larger pixels than the camera's (Sentinel-2's 20 and 60 m bands). It must be a whole multiple of the camera's pixel size. The band is averaged over its own pixels and repeated on the image grid; labels stay on the image grid.

**Blur** adds to the pixel's own footprint. Without it the run says there is none ([design](../development/design/sensor-blur.md), [errors](../science/physics/instrument.md)).

| `blur.type` | Fields |
|---|---|
| `mtf_at_nyquist` | `across_track`, `along_track`: system MTF at Nyquist, pixel included, above 0 and at most 2/π |
| `parts` | `diffraction` (needs the aperture), `gaussian_px`, `jitter_px`, `smear_px` (along track); 0 to 16 pixels |

Both take `bands: {id: {...}}` to set one band (`null`: no optical blur) and `mtf_tolerance` (default 0.06): the run warns when the MTF reached differs from the stated one by more.

**Warnings:** view zenith above 80 degrees; dark current filling the full well (`detector_saturation`); full well over gain above the bit depth (`dn_range_exceeded`).

#### Preset sources

Band centres are the Sentinel-2 response barycentres and the Landsat FWHM midpoints, both with order-8 super-Gaussians. These are nominal shapes, not the measured responses. Preset cameras cover a 256-pixel chip, not the full swath. The details and the files are in [Sensor presets](sensors.md) and in each preset's own description.

| Preset | Source |
|---|---|
| Sentinel-2 | ESA SentiWiki, S2 spectral resolution (reflecting COPE-GSEG-EOPG-TN-15-0007 issue 4.0); MTF measured in flight, ESA L1C Data Quality Report, issue 128.0, Table 9 (B10 is a stand-in) |
| Landsat 8 | Barsi et al. (2014), *Remote Sensing* 6(10):10232, Table 4; blur derived, not published |
| Generic | Synthetic, with illustrative blur |
| Wyvern, Legion, SEEING | Published figures, with detector and shapes assumed |

### Atmosphere fields

| Field of `model` (`standard_profile`) | Meaning |
|---|---|
| `profile` | `tropical`, `midlatitude_summer`, `midlatitude_winter`, `subarctic_summer`, `subarctic_winter`, `us_standard_1976` (Anderson et al. 1986, AFGL-TR-86-0110). The surface pressure where none is given. With a gas table also the temperature and pressure of the gases against height, the heights of water vapour and ozone, and their columns when not given. See the note on profiles below |
| `aerosol_type` | `continental` (default), `maritime`, `urban`, `desert` |
| `aod_550nm` | 0 to 5, default 0.1 |
| `aod_measured` | 1 to 32 of `{wavelength_nm, aod}`, wavelengths increasing, 250 to 2600 nm; instead of `aod_550nm` ([measured air](#air-that-was-measured)) |
| `angstrom_exponent` | -0.5 to 3; with one measurement or with `aod_550nm` |
| `single_scattering_albedo`, `asymmetry_parameter` | 0 to 1 and -0.95 to 0.95, one number or a list of `{wavelength_nm, value}` (two or more, increasing); with `angstrom_exponent` or several measurements of the depth |
| `aerosol_scale_height_m` | 100 to 20 000; default 2000 m assumed |
| `water_vapour_cm` | 0 to 10, above the surface; default the profile's, less over high ground: at sea level 4.11 (`tropical`), 2.92 and 0.85 (mid-latitude summer, winter), 2.08 and 0.42 (subarctic summer, winter), 1.42 (`us_standard_1976`) |
| `ozone_du` | 0 to 1000; default the profile's: 277, 332, 377, 345, 376 and 344 in the same order |
| `surface_elevation_m` | -500 to 9000, above mean sea level; or `surface_pressure_hpa` (300 to 1100), not both |

**Which profile, and the water.** Each profile is a typical air of one latitude and season: `tropical` 15° N, the year's mean; `midlatitude_summer` and `midlatitude_winter` 45° N in July and January; `subarctic_summer` and `subarctic_winter` 60° N in July and January; `us_standard_1976` a mid-latitude year's mean. The water vapour column changes a picture far more than the choice of profile, and on any one day it can be half or twice the profile's: if you know it (a weather station, a radiosonde, a sun photometer), give `water_vapour_cm`.

With neither, the surface is at the scene origin's height, else sea level, and its pressure is the profile's at that height. Carbon dioxide and other well-mixed gases have the same mole fraction in every profile, and the way scattering by molecules is spread over height (which matters to a sensor inside the atmosphere) follows the US Standard 1976 atmosphere ([gas absorption](../science/physics/gas-absorption.md#profiles)). Aerosol types are broad classes; the backend states the optical properties it used ([assembly](../science/physics/assembly.md)). The presets' aerosol loads are chosen, not measured.

### Run fields

| Field | Meaning |
|---|---|
| `scene` | `{path}`, relative to the run's folder |
| `sensor`, `atmosphere` | `{path}` or `{preset}`, exactly one |
| `seed` | Required, 0 to 2⁶³ - 1 |
| `outputs` | Default `[radiance]`, each at most once |
| `samples_per_pixel` | 1 to 65 536, default 64 |
| `shadow_splits` | 1, 2, 4 (default), 8 or 16: how often a camera hit in shadow is followed ([below](#shadow-splits)) |
| `spectral_grid` | `{start_nm, stop_nm, step_nm}`; default from the sensor |
| `transfer_step_nm` | Default 5, at least the grid step |
| `strict_spectra` | `true`: refuse spectra that need estimated values ([gap filling](../science/physics/gap-filling.md)) |
| `surroundings` | `{reflectance, name}`: the ground outside the image, which lights it. Without it the image's own mean is used, with a warning for small images ([assembly](../science/physics/assembly.md)) |
| `noise_estimate` | Default `true`: write each pixel's likely noise as layers ([sampling noise](running.md#sampling-noise)) |
| `noise_independent` | Default `false`: measure the noise instead of estimating it high over a region, at a slightly noisier image |
| `acquisition` | [Below](#acquisition) |

#### Shadow splits

`shadow_splits` follows a camera hit that gets no direct sun (it faces away, or something is in the
way) that many times, each with its share of the weight
([the rendering notes](../science/physics/rendering.md#shadow-split)). It buys less noise in shadow for
more rays there and changes nothing in pixels that are wholly sunlit; 1 turns it off. Like
`strict_spectra`, it is left out of the input hash at the value that means "as before it existed",
which here is 1, not the default.

**The spectral grid.** When omitted it runs from the lowest to the highest band support with a step of min(1 nm, narrowest FWHM / 3). Sentinel-2A gives 428 to 2321 nm at 1 nm. More than 100 000 points is an error: give your own grid. How the transfer and spectral grids are used is in [ADR-0001](../development/adr/0001-render-decomposition.md).

#### Acquisition

Every field is optional and overrides the scene or sensor for this run.

```yaml
acquisition:
  time_utc: "2024-06-21T10:30:00Z"     # or solar_zenith_deg and solar_azimuth_deg
  place: {latitude_deg: 51.5, longitude_deg: -0.1, height_m: 40}
  view_zenith_deg: 10
  view_azimuth_deg: 90
  image_top_azimuth_deg: 30            # compass direction of the image's top
  sensor_altitude_m: 180
  scene_centre_offset_m: [20, -5]      # [east, north]
  image_size_px: [64, 64]              # [rows, columns] of the sensor's image to simulate
```

`image_size_px` cuts the sensor's image to this many rows and columns around the point it is centred on, and keeps the pixel size. It may not exceed the sensor's own image, nor go with `map_grid`.

A sun more than 70° from the zenith is refused with a scattering atmosphere, when a run is submitted or started.

`map_grid` puts the image on a given UTM grid instead (see [products](products.md#put-the-image-on-a-map-grid)).

`earth_sun_distance_au` may be given with solar angles. Errors: a time with angles or a distance; one angle without the other; a time with no place anywhere; a distance when the scene's sun is a time; `place.height_m` more than 200 m from the atmosphere's `surface_elevation_m`. When the run's sun differs from the scene's, `orss run` warns with both.

### Ids, paths and text

| Thing | Rule |
|---|---|
| Ids (material, object, band, class, preset) | 1 to 64 of `a-z 0-9 _ -`, starting with a letter |
| Spectrum ids | `collection:local_id`, the local id being parts separated by `/`, up to 256 characters, no `..` |
| Paths | Relative POSIX paths from the folder of the document. No `..`, `~`, URLs, backslashes, leading `.` or Windows device names; up to 1024 characters |
| `name`, `description` | Any language; at least one visible character; no control or invisible characters |

Errors for paths are `absolute_path`, `url_not_allowed`, `path_traversal` and `invalid_path`. A symbolic link anywhere in a path is refused, and so is a name whose letter case differs from the file's (`path_case_mismatch`). A hard link to a file outside the folder cannot be detected, so do not load files from a folder you do not control.

### Checks across documents

When a run is loaded with its documents:

| Code | Error | Warning |
|---|---|---|
| `band_outside_grid` | A band's core (±1 FWHM Gaussian) is outside the grid; a tabulated band has less than 0.999 of its response inside | Its full support (2⁻⁹) is outside |
| `grid_too_coarse` | Step above half the narrowest FWHM | Step above a third |
| `spectrum_outside_grid` | A tabulated material misses the bands' cores | It misses part of the grid |
| `thermal_not_simulated` | A band or the grid ends beyond 2600 nm ([ADR-0007](../development/adr/0007-thermal.md)) | |
| `missing_dependency` | `dn` without an aperture or `noise` | |
| `missing_spectra` | a run of measured materials with no spectra installed | |
| `elevation_mismatch` | | Scene origin and atmosphere surface more than 200 m apart |
| `aerosol_profile_sensitive` | | Sensor below 3000 m, `aod_550nm` above 0.3, no scale height given: up to 14 % difference |

Choosing a backend can add `not_honoured`, `approximated` and `unsupported_by_backend` ([assembly](../science/physics/assembly.md)).

### Checking a run before rendering

`orss check <run.yaml>` prints the camera, footprint, pixel size, bands, grids and sun, and these warnings:

| Code | Reported when |
|---|---|
| `camera_inside_object`, `object_above_camera` | The camera is inside an object, or an object reaches its height |
| `below_ground`, `partly_below_ground` | An object is under the ground (partly: more than 2 cm and 2 % of its height) |
| `coplanar_with_ground` | A plane or flat mesh within 0.5 mm of the ground |
| `under_water` | An object with [water](water.md) under its footprint lies wholly below `level_m`; a run refuses it. Over water, the water at `level_m` is what objects stand on, float on or hang above |
| `floating` | A gap over 10 cm and 2 % of the height, with nothing holding it. Aircraft, birds, clouds, vegetation and solar panels on posts are allowed some |
| `objects_overlap` | Solids reach into each other (more than 5 cm and 10 % of the smaller side; 25 % for meshes) |
| `nothing_in_view`, `out_of_view` | Objects outside the image |
| `smaller_than_a_pixel` | An object under one pixel |
| `scene_much_larger_than_image`, `scene_much_smaller_than_image` | Objects span over 5 times the image's longer side, or under 1/50 of its shorter |
| `shadow_across_image` | A shadow crosses 90 % of the image and reaches past it |
| `horizon_in_view`, `sun_below_horizon` | Unbounded footprint; dark image |
| `frame_past_terrain`, `camera_target_off_terrain`, `camera_below_terrain` | Terrain: the camera sees past the file, looks outside it, or is not above the ground |
| `buried_by_slope`, `steep_terrain` | Terrain: ground rises over an object, or is steeper than 30 degrees |
| `floats_over_terrain`, `sinks_into_terrain` | Terrain: an object's side is more than 0.5 m above the ground, or in it. Tilted, draped and plinthed objects are not judged |

Occlusion is not considered, and a mesh counts as its bounding box.

### Issues

| Field | Meaning |
|---|---|
| `document` | `scene`, `sensor`, `atmosphere` or `run` (empty if the kind is unknown) |
| `source` | File path or `preset:<id>` |
| `path` | JSON Pointer to the value; `""` is the whole document. Very long ones are shortened |
| `line` | Line in the YAML, or `null` |
| `severity` | `error` or `warning` |
| `code` | Stable code ([`IssueCode`](../../src/orss/specs/codes.py)) |
| `message` | What is valid and what was found (at most 1000 characters) |
| `value` | The offending value, at most 120 characters |

Issues are sorted by document and path. At most 1000 are returned; the last then says how many more there were.

### Reading and writing

YAML is read safely, with decimal integers only: `no`, `on` and `yes` are strings, `1e3` is a number, dates are strings.

| Refused input | Code |
|---|---|
| Over 4 MiB or 200 000 values | `too_large` |
| Nesting deeper than 32 | `too_deep` |
| Anchors and aliases | `alias_not_allowed` |
| Tags other than `!!str` | `tag_not_allowed` |
| Repeated key; a list or mapping as a key | `duplicate_key`, `invalid_key` |
| Integer over 30 digits; unpaired surrogate | `number_too_long`, `invalid_unicode` |
| Empty text or several documents | `not_a_document` |
| Anything else | `syntax_error` |

ORSS writes documents in one canonical form (fields in order, defaults left out, maps sorted by id). A [project](projects.md#comments-and-layout) keeps the YAML you wrote, comments included.

### Versioning and additive growth

`schema_version` is 0 for all kinds. A new optional field, a new `type`, a new output or a new issue code keeps every valid document valid and does not change the version. A change that would make a valid document invalid or change its meaning increments it and adds a migration (`orss.services.specs.migrations`). There are none yet. An unknown version is refused (`unsupported_version`). How new fields leave old hashes alone is described in `orss.specs.hashing`.

### JSON Schema

```bash
orss schema export                 # writes schemas/*.schema.json
orss schema export --out DIR       # somewhere else
orss schema export --check         # writes nothing; exit 1 if a file is missing, stale or extra
```

The schemas (JSON Schema 2020-12) give every property a `title` and `description`. They do not express every rule across fields or documents; `orss check` does.

### Python API

```python
from pathlib import Path
from orss.services.specs.documents import (
    check_text,
    check_file,
    load_file,
    dump_text,
    validate_data,
)
from orss.services.specs.crosscheck import load_run_bundle, validate_run_documents
from orss.services.specs.presets import list_presets, load_preset

result = check_text(text, source="scene.yaml")  # never raises for a bad document
if not result.ok:  # ok: no errors (warnings allowed)
    for issue in result.issues:
        print(issue.to_dict())

scene = load_file(
    Path("examples/scenes/flat_site.yaml"), "scene"
)  # raises SpecLoadError / SpecValidationError
print(dump_text(scene, "yaml"))

bundle = load_run_bundle(Path("examples/flat_site_sentinel2.run.yaml"))
print(bundle.spectral_grid, bundle.warnings)
sensor = load_preset("sensor", "sentinel2a_msi")
print(list_presets("atmosphere"))
```

`SpecLoadError` and `SpecValidationError` (both `OrssError`) carry the same `issues` list.
