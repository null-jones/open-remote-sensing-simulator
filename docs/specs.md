# Spec documents

ORSS simulations are described by four small, versioned documents written in YAML or JSON:

| Document | `kind` | Describes |
|---|---|---|
| Scene | `scene` | The ground, the objects on it, their materials, and where the sun is |
| Sensor | `sensor` | Spectral bands, camera geometry, platform, detector and optics |
| Atmosphere | `atmosphere` | The atmospheric state (profile, aerosol, water vapour, ozone, surface) |
| Run | `run` | Which scene, sensor and atmosphere to simulate, on what spectral grid, with which seed and outputs |

People, LLMs (through the MCP server) and the Web Studio (through forms generated from the
JSON Schemas) all edit these documents. Every document is checked before anything uses it, and
every problem comes back as a structured issue that says where it is and what would be valid.

Valid examples of every document are in [`examples/`](../examples/). Generated JSON Schemas are in
[`schemas/`](../schemas/).

Contents: [conventions](#conventions) · [scene](#scene) · [sensor](#sensor) ·
[atmosphere](#atmosphere) · [run](#run) · [ids, paths and text](#ids-paths-and-text) ·
[checks across documents](#checks-across-documents) · [errors](#errors) ·
[reading and writing](#reading-and-writing) · [versioning](#versioning-and-additive-growth) ·
[JSON Schema](#json-schema) · [Python API](#python-api)

---

## Conventions

**Every document** starts with `kind` and `schema_version` (currently `0` for all four) and may
have a `metadata` block:

```yaml
kind: scene              # scene | sensor | atmosphere | run
schema_version: 0        # an integer; `false` is not accepted
metadata:                # optional, has no effect on the simulation
  name: Flat calibration site          # one line, at most 200 characters
  description: |-                      # may span lines, at most 4000 characters
    Free text.
  references:                          # sources for the values, one per entry
    - "Author, Title, https://..."
```

**Units are in field names.** `altitude_m` is metres, `center_nm` nanometres,
`solar_zenith_deg` degrees, `pixel_pitch_um` micrometres, `integration_time_s` seconds,
`ozone_du` Dobson units, `surface_pressure_hpa` hectopascals. Fields without a unit suffix are
dimensionless: reflectance, transmission and quantum efficiency are fractions from 0 to 1,
`aod_550nm` is an optical depth (550 nm is where it is measured, not a unit), `scale` is a ratio.

**Frame.** A scene uses a local east-north-up (ENU) Cartesian frame in metres: x east, y north,
z up. The ground plane is z = 0. When the scene has a geodetic `origin`, that point is the
frame's origin.

**Angles.** Zenith angles are measured from the local vertical (+z): 0 is straight up (sun
overhead, or a sensor looking straight down). Azimuths are degrees **clockwise from north**:
0 north, 90 east, 180 south, 270 west. Solar azimuth is the direction from the scene to the
sun; view azimuth is the direction from the scene to the sensor.

**Numbers** must be finite: NaN and infinity are rejected everywhere. A number is never
accepted as a string (`"1.5"`), and `true`/`false` are never numbers. Integer fields
(`bit_depth`, `columns`, `seed`, ...) reject `12.0`. Every numeric field has bounds; the error
message states them.

**Optional blocks have defaults**, documented in the field descriptions and in the JSON
Schemas. When a document is written back, fields equal to their default are left out.

---

## Scene

A flat ground (z = 0) with one material, any number of objects, a table of materials, and the
sun. Based on [`examples/scenes/vehicles.yaml`](../examples/scenes/vehicles.yaml):

```yaml
kind: scene
schema_version: 0
metadata:
  name: Car park
sun:                          # either angles ...
  type: angles
  solar_zenith_deg: 50        # 0 to 90
  solar_azimuth_deg: 220      # 0 (inclusive) to 360 (exclusive), clockwise from north
ground:
  material: asphalt           # an id from the materials table below
  semantic_class: road        # default "ground"; the ground's instance id is always 0
objects:
  - id: car_1                                     # unique object id
    geometry: {type: box, size_m: [4.5, 1.8, 1.5]}
    transform:
      translation_m: [10, 5, 0.75]                # [east, north, up]; boxes are centred, so z = height / 2
      rotation_deg: [0, 0, 30]                    # about fixed x, then y, then z
      scale: [1, 1, 1]                            # each > 0
    material: red_paint
    semantic_class: vehicle                       # written to the class mask
    instance_id: 1                                # written to the instance mask; unique, >= 1
  - id: shed
    geometry: {type: mesh, path: meshes/shed.obj} # relative to this file's directory
    material: white_paint
    semantic_class: building
    instance_id: 5
materials:                    # keyed by material id; kept sorted
  asphalt:
    reflectance: {type: constant, reflectance: 0.08}
  red_paint:
    reflectance:
      type: tabulated
      wavelength_nm: [350, 550, 600, 650, 1100]   # strictly increasing
      reflectance: [0.05, 0.06, 0.25, 0.55, 0.60] # one value per wavelength, 0 to 1
  white_paint:
    reflectance: {type: library, spectrum_id: "usgs_splib07:paint_white"}
    brdf: {type: lambertian}                      # the default; the only model in v0
```

**Sun.** Give it one of two ways:

- `type: angles` with `solar_zenith_deg` and `solar_azimuth_deg`.
- `type: time` with `time_utc`, an ISO 8601 UTC instant such as `"2024-06-21T19:00:00Z"`
  (seconds required, `Z` or `+00:00`; local times and other offsets are rejected). The angles
  are computed later from this time and the scene's `origin`, which is then required:

```yaml
origin:
  latitude_deg: 38.5          # -90 to 90, north positive
  longitude_deg: -121.8       # -180 to 180, east positive
  height_m: 20                # WGS 84 ellipsoidal height of the ground plane; default 0
sun:
  type: time
  time_utc: "2024-06-21T19:00:00Z"
```

Giving fields of both forms is an `unknown_field` error on the extra field.

**Geometry.** All primitives are centred on the object's local origin.

| `type` | Fields | Shape |
|---|---|---|
| `box` | `size_m: [x, y, z]` | Box with edges along the local axes |
| `plane` | `size_m: [x, y]` | Rectangle in the local xy plane, facing +z |
| `sphere` | `radius_m` | Sphere |
| `cylinder` | `radius_m`, `height_m` | Closed cylinder, axis along local +z |
| `mesh` | `path` | Triangle mesh file: `.obj`, `.ply`, `.gltf` or `.glb`, coordinates in metres |

Sizes are > 0 and at most 1 000 000 m; coordinates are within ±1 000 000 m.

**Transform.** Scale, then rotate, then translate. `rotation_deg: [x, y, z]` rotates about the
fixed scene axes in the order x, then y, then z (R = Rz·Ry·Rx), each angle within ±360.
Positive is counter-clockwise looking down the axis towards the origin, so a positive z
rotation turns east towards north: the opposite sense to azimuth. Every part of the transform is
optional; the default is the identity.

**Materials.** Each material has a `reflectance` and a `brdf` (default `{type: lambertian}`).

| `reflectance.type` | Fields | Notes |
|---|---|---|
| `library` | `spectrum_id` | An opaque spectral-library id (printable ASCII, no spaces, at most 256 characters). Whether it exists is checked when material packs are built, not here |
| `constant` | `reflectance` | The same fraction at every wavelength |
| `tabulated` | `wavelength_nm`, `reflectance` | 2 to 10 000 points; wavelengths strictly increasing; linearly interpolated, never extrapolated |

**Checks within a scene:** every `material` reference (ground and objects) is in the table
(`unknown_reference`, with a suggestion); object ids are unique (`duplicate_id`); instance ids
are unique (`duplicate_value`); `sun.type: time` requires `origin` (`missing_dependency`).

---

## Sensor

This is [`examples/sensors/airborne_spectrometer.yaml`](../examples/sensors/airborne_spectrometer.yaml)
with the optional blocks written out:

```yaml
kind: sensor
schema_version: 0
metadata:
  name: Airborne VNIR-SWIR spectrometer, 5 nm
bands:
  type: regular               # evenly spaced Gaussian bands
  start_nm: 400               # first centre
  stop_nm: 2500               # last allowed centre (included when on a step)
  step_nm: 5
  fwhm_nm: 6
camera:
  type: framing
  focal_length_mm: 60
  pixel_pitch_um: 30
  columns: 640                # across track, 1 to 65 536
  rows: 640                   # along track, 1 to 65 536
platform:
  altitude_m: 2000            # above the scene's ground plane
  view_zenith_deg: 10         # 0 (nadir, default) to 89
  view_azimuth_deg: 90        # scene-to-sensor direction, clockwise from north; default 0
detector:                     # optional; defaults shown
  quantum_efficiency: 0.7     # (0, 1]
  integration_time_s: 0.001
  full_well_electrons: 100000
  read_noise_electrons: 10    # must be below the full well
  dark_current_electrons_per_s: 10
  bit_depth: 12               # 1 to 32
  gain_electrons_per_dn: null # default: full well / (2**bit_depth - 1)
optics:                       # optional; defaults shown
  aperture_diameter_mm: null  # needed for electrons and DN; f-number must be >= 0.5
  transmission: 0.9           # (0, 1]
```

**Bands** are given one of three ways:

| `bands.type` | Fields | Notes |
|---|---|---|
| `list` | `items: [{id, center_nm, fwhm_nm, name?}, ...]` | 1 to 4096 bands with unique ids, in any order; they may overlap and have different widths |
| `regular` | `start_nm`, `stop_nm`, `step_nm`, `fwhm_nm` | Centres `start + k·step` up to `stop`; ids `b001`, `b002`, ... (wider when there are more than 999 bands); at most 4096 |
| `response_file` | `path` | Tabulated response functions in a file next to the sensor document; read later, not here |

Listed and generated bands are Gaussian responses with the given centre and FWHM. Centres are
100 to 100 000 nm, widths > 0 and at most 10 000 nm. The document keeps bands in the order
written; `SensorSpec.band_table()` returns them sorted by centre (then id).

**Camera** is one of:

- `type: framing`: `focal_length_mm`, `pixel_pitch_um`, `columns`, `rows`. The nadir GSD is
  `altitude_m × pixel_pitch_um / focal_length_mm` (in consistent units).
- `type: gsd`: `gsd_m`, `swath_m` and optionally `along_track_m` (default: equal to the
  swath). The image has `swath_m / gsd_m` columns and `along_track_m / gsd_m` rows, rounded
  half up, each 1 to 65 536.

**Checks within a sensor:** band ids are unique; a regular generator has `start_nm < stop_nm`
and at most 4096 bands; a GSD camera gives 1 to 65 536 pixels per side; the aperture is at most
twice the focal length (f-number ≥ 0.5, the limit for an imaging system in air); the read noise
is below the full well.

**Presets** (use them from a run as `sensor: {preset: <id>}`):

| Preset | Source |
|---|---|
| `sentinel2a_msi`, `sentinel2b_msi`, `sentinel2c_msi` | ESA SentiWiki, S2 Mission, Spectral Resolution, Tables 3 and 4 |
| `landsat8_oli` | Barsi et al. (2014), *Remote Sensing* 6(10):10232, Table 4 (FWHM band edges) |
| `generic_vnir_swir_10nm` | Synthetic: 211 bands, 400 to 2500 nm every 10 nm, 10 nm FWHM |

Preset band widths are nominal FWHM values used for Gaussian approximations. They are not the
measured spectral response functions, and broad flat-topped bands (for example the OLI
panchromatic band) have Gaussian tails that extend beyond the real band edges. Preset cameras
cover a 256-pixel chip, not the full swath; each preset's description says so.

---

## Atmosphere

[`examples/atmospheres/high_altitude_site.yaml`](../examples/atmospheres/high_altitude_site.yaml):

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
  water_vapour_cm: 0.6        # precipitable water, 0 to 10; default: the profile's value
  ozone_du: 290               # 0 to 1000; default: the profile's value
  surface_elevation_m: 1500   # -500 to 9000; or surface_pressure_hpa (300 to 1100), not both
```

`model.type: none` means no atmosphere at all (unattenuated sun, no sky light, no path
radiance), for analytic validation cases. The profiles are those of Anderson et al. (1986),
AFGL-TR-86-0110. The document describes the atmospheric state only; which radiative-transfer
backend computes it is chosen elsewhere, and each backend maps the aerosol type to its nearest
model.

**Presets:** `midlatitude_summer_clear`, `midlatitude_summer_hazy`, `midlatitude_winter_clear`,
`tropical_maritime`, `us_standard_clear` and `none`. Their aerosol loads are nominal scenario
choices, not measurements.

---

## Run

[`examples/flat_site_sentinel2.run.yaml`](../examples/flat_site_sentinel2.run.yaml):

```yaml
kind: run
schema_version: 0
metadata:
  name: Flat site, Sentinel-2A, clear
scene: {path: scenes/flat_site.yaml}              # relative to this file's directory
sensor: {preset: sentinel2a_msi}                  # a preset id ...
atmosphere: {preset: midlatitude_summer_clear}    # ... or {path: atmospheres/x.yaml}, not both
spectral_grid:
  type: regular
  start_nm: 380
  stop_nm: 2520               # start + a whole number of steps
  step_nm: 1
samples_per_pixel: 64         # 1 to 65 536; default 64
seed: 20241221                # required; 0 to 2**63 - 1
outputs: [radiance, surface_reflectance, class_mask]   # default [radiance]; each at most once
```

Outputs: `radiance`, `dn`, `toa_reflectance`, `surface_reflectance`, `material_id`,
`class_mask`, `instance_mask`.

**Checks within a run:** a sensor or atmosphere reference has exactly one of `path` and
`preset`; the grid has `start_nm < stop_nm`, a whole number of steps (to within 1e-6 of a step)
and at most 100 000 wavelengths; outputs are not repeated.

---

## Ids, paths and text

**Id rule.** Material, object, band, semantic class and preset ids: 1 to 64 characters of
lowercase ASCII letters, digits, `_` and `-`, starting with a letter (`^[a-z][a-z0-9_-]{0,63}$`).
ASCII only, so look-alike characters (a Cyrillic `а` in `grаss`) cannot create two ids that
print the same. Duplicates are reported at the second occurrence, naming the first.

**Path rule.** Mesh files, response files and run references are relative POSIX paths, resolved
against the directory of the document that contains them. Each component uses only
`A-Z a-z 0-9 . _ -` and starts with a letter, digit or `_`; at most 1024 characters. Rejected:

| Example | Code |
|---|---|
| `/home/me/car.obj`, `~/car.obj`, `C:/car.obj` | `absolute_path` |
| `https://host/car.obj`, `file:car.obj`, `s3://b/car.obj` | `url_not_allowed` |
| `../car.obj`, `meshes/../../car.obj` | `path_traversal` |
| `meshes\car.obj`, `./car.obj`, `a//b.obj`, `a/`, `.hidden/x.obj`, `a b.obj`, NUL or control characters | `invalid_path` |

Files are never opened during validation. When a run is loaded with its documents, a reference
that resolves outside the run's directory (for example through a symbolic link) is refused.

**Text rule.** `name` (one line, ≤ 200 characters) and `description` (≤ 4000, newlines and
tabs allowed) may use any language, but not control characters or Unicode bidirectional
overrides, which make text display differently from what it is.

---

## Checks across documents

When a run is loaded with the documents it references (`load_run_bundle`), or the loaded
documents are passed to `validate_run_documents`, three more rules apply:

| Code | Rule | Why |
|---|---|---|
| `band_outside_grid` | Every Gaussian band's support, centre ± 1.5 FWHM, lies inside the run's spectral grid | At ±1.5 FWHM (±3.53 σ) the response is 2⁻⁹ of its peak and 99.96% of its area is inside |
| `grid_too_coarse` | Grid step ≤ FWHM / 2 of the narrowest band | Every band gets at least two samples across its half-maximum width |
| `spectrum_outside_grid` | Every inline tabulated reflectance covers the whole grid | Spectra are never extrapolated |

Bands in a response file and library spectra are checked later, when those are read.

---

## Errors

Every problem is an **issue**:

| Field | Meaning |
|---|---|
| `document` | `scene`, `sensor`, `atmosphere` or `run` (empty if the kind is unknown) |
| `path` | JSON Pointer (RFC 6901) to the offending value; `""` is the whole document |
| `code` | A stable machine-readable code (see `orss.services.specs.codes.IssueCode`) |
| `message` | What is valid and what was found |
| `value` | The offending value as a JSON scalar, truncated to 120 characters |
| `line` | 1-based source line when the document was read from YAML, else `null` |

Issues are sorted by document, then path (list indices numerically), then code. All
problems in fields are reported together. Rules that relate several fields (references,
duplicates, ranges) run once every field of their block is valid, and then all of them are
reported together.

A scene with three mistakes:

```yaml
kind: scene
schema_version: 0
sun: {type: angles, solar_zenith_deg: 123.0, solar_azimuth_deg: 150}
ground: {material: grass}
objects:
  - id: car_1
    geometry: {type: box, size_m: [4.5, 1.8]}
    material: red_paint
    semantic_class: vehicle
    instance_id: 1
    colour: red
materials:
  grass: {reflectance: {type: constant, reflectance: 0.2}}
```

```json
{"document": "scene", "path": "/objects/0/colour", "code": "unknown_field", "message": "'colour' is not a field here; valid fields are id, geometry, transform, material, semantic_class, instance_id", "value": "red", "line": 11}
{"document": "scene", "path": "/objects/0/geometry/size_m", "code": "wrong_length", "message": "must be a list of exactly 3 numbers [x, y, z]; got 2 items", "value": "[4.5, 1.8]", "line": 7}
{"document": "scene", "path": "/sun/solar_zenith_deg", "code": "out_of_range", "message": "must be between 0 and 90 degrees; got 123.0", "value": 123.0, "line": 3}
```

After those are fixed, the reference rules run:

```json
{"document": "scene", "path": "/objects/0/material", "code": "unknown_reference", "message": "material 'red_pain' is not in the materials table; defined materials are 'grass', 'red_paint'; did you mean 'red_paint'?", "value": "red_pain", "line": 6}
{"document": "scene", "path": "/objects/1/id", "code": "duplicate_id", "message": "object id 'car_1' is already used at /objects/0/id; each object id must be unique", "value": "car_1", "line": 7}
```

Across documents:

```json
{"document": "sensor", "path": "/bands/items/1", "code": "band_outside_grid", "message": "band 'b02' (centre 492.7 nm, FWHM 65 nm) needs 395.2 to 590.2 nm (centre ± 1.5 FWHM), but the run's spectral grid covers 400 to 2520 nm; widen the run's spectral_grid or remove the band", "value": "b02", "line": null}
```

---

## Reading and writing

**YAML is read with the YAML 1.2 core schema** on PyYAML's safe parser (libyaml when it is
installed, which is about ten times faster; both give the same results), so values mean what
they look like: `no`, `yes`, `on` and `off` are strings; `1e3` is the number 1000.0; `012` is 12;
`0x1F` and `1_000` are strings; dates and timestamps are strings (the models parse them). The
reader refuses, each with its own code:

| Input | Code |
|---|---|
| More than 4 MiB | `too_large` |
| Mappings and lists nested more than 32 deep | `too_deep` |
| Anchors (`&a`) and aliases (`*a`) | `alias_not_allowed` |
| Tags other than `!!str` on a scalar (`!!python/...`, `!!binary`, `!!set`, `!custom`) | `tag_not_allowed` |
| The same key twice in one mapping (message names both lines) | `duplicate_key` |
| A list or mapping used as a key | `invalid_key` |
| An integer longer than 30 digits | `number_too_long` |
| Several documents in one text, or an empty text | `not_a_document` |
| Anything else that is not YAML, or bytes that are not UTF-8 | `syntax_error` |

Keys are always strings, exactly as written. A merge key `<<` is an ordinary (unknown) key.
JSON gets the same size, depth, duplicate-key and integer checks. `NaN` and `Infinity` in JSON
and `.nan` and `.inf` in YAML are read as numbers, so the models report them as `not_finite`
at their path.

**Writing is canonical**: fields in model order, fields equal to their defaults left out,
materials sorted by id, no anchors, strings that another reader might retype (`"yes"`, `"1e3"`,
`"null"`) quoted, lists of numbers on one line, and floats written with Python's `repr`, so they
read back exactly. Reading a dump and dumping it again gives identical text, and YAML and JSON
dumps read back to equal documents.

---

## Versioning and additive growth

Each document has `schema_version`. Version 0 covers Phase 1 of the
[development plan](DEVELOPMENT_PLAN.md#62-what-is-modelled-by-phase).

Changes that keep every valid version-0 document valid and meaning the same do **not** change
the version. These are:

- a new optional field with a default (for example per-band GSD);
- a new variant in a `type` union (a new BRDF model such as `rpv`, a new geometry, a pushbroom
  camera, a spectral grid read from a file, a new atmosphere model);
- a new enum value (a new aerosol type or output product);
- a new issue code.

This is why every choice between kinds of thing is a mapping with a `type` field, even where
v0 has only one kind (`brdf: {type: lambertian}`, `spectral_grid: {type: regular}`).

A change that would make a valid document invalid or change its meaning (renaming or removing
a field, changing a unit, a default or a convention) increments `schema_version`, and ORSS will
provide a migration from the previous version. Documents written for a newer version than the
running ORSS supports are rejected (`invalid_choice` at `/schema_version`) rather than half
understood.

---

## JSON Schema

```bash
orss schema export                 # writes schemas/{scene,sensor,atmosphere,run}.schema.json
orss schema export --out DIR       # somewhere else
orss schema export --check         # writes nothing; exits 1 if any file is missing or stale
```

The schemas are JSON Schema 2020-12 in validation mode. Every property has a `title` (a form
label with its unit, such as "Solar zenith (degrees)") and a `description`; enums, bounds,
defaults and the `type` discriminator of every union are present. Id-keyed tables use
`additionalProperties` with a `propertyNames` pattern. Output is deterministic byte for byte,
and a test fails if the committed files are stale.

The schemas describe shapes and single-field bounds only. The rules that relate fields or
documents are enforced by ORSS validation, whose issues say what to change.

---

## Python API

```python
from pathlib import Path
from orss.services.specs.documents import check_text, load_file, dump_text, validate_data
from orss.services.specs.crosscheck import load_run_bundle, validate_run_documents
from orss.services.specs.presets import list_presets, load_preset

result = check_text(text)  # never raises for a bad document
if not result.ok:
    for issue in result.issues:
        print(issue.to_dict())

scene = load_file(
    Path("examples/scenes/flat_site.yaml"), "scene"
)  # raises SpecLoadError / SpecValidationError
print(dump_text(scene, "yaml"))

bundle = load_run_bundle(Path("examples/flat_site_sentinel2.run.yaml"))
sensor = load_preset("sensor", "sentinel2a_msi")
print(list_presets("atmosphere"))
```

`SpecLoadError` and `SpecValidationError` (both `OrssError`) carry the same `issues` list.
