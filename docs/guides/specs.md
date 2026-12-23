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
  sun: zenith 35, azimuth 150; shadows fall towards azimuth 330, 0.7 m per metre of height
  outputs: radiance
  size: 64 samples per pixel, 1.97e+07 camera rays (no cost estimate yet)
Objects: 1 (1 in view, 0 partly, 0 out of view)
  extent: east -6 to 6, north -4 to 4, up 0 to 5 m
No geometry problems.
```

To get the image, `orss run run.yaml --preview -o out` ([running](running.md)). In a checkout, `orss` is `mise exec -- uv run orss`. The atmosphere here is a preset, so there are three files; you can write your own ([Atmosphere](#atmosphere)).

## The four documents

| Document | `kind` | Describes |
|---|---|---|
| Scene | `scene` | The ground, the objects on it, their materials, and where the sun is |
| Sensor | `sensor` | Spectral bands, camera, platform, detector and optics |
| Atmosphere | `atmosphere` | Profile, aerosol, water vapour, ozone, surface |
| Run | `run` | Which scene, sensor and atmosphere to simulate, on what spectral grid, with which seed and outputs |

You, a language model ([MCP](mcp.md)) and the [Studio](studio.md) edit the same documents. Every one is checked before use, and every problem says where it is and what would be valid. Valid examples are in [`examples/`](../../examples/), generated JSON Schemas in [`schemas/`](../../schemas/).

Contents: [conventions](#conventions) · [scene](#scene) · [sensor](#sensor) ·
[atmosphere](#atmosphere) · [run](#run) · [ids, paths and text](#ids-paths-and-text) ·
[checks across documents](#checks-across-documents) · [issues](#issues) ·
[reading and writing](#reading-and-writing) · [versioning](#versioning-and-additive-growth) ·
[JSON Schema](#json-schema) · [Python API](#python-api)

---

## Conventions

**Every document** starts with `kind` and `schema_version` (the integer `0` for all four) and
may have a `metadata` block:

```yaml
kind: scene              # scene | sensor | atmosphere | run
schema_version: 0        # the integer 0; false, 0.0 and "0" are wrong_type, 1 is unsupported_version
metadata:                # optional, has no effect on the simulation
  name: Flat calibration site          # one line of visible text, at most 200 characters
  description: |-                      # may span lines, at most 4000 characters
    Free text.
  references:                          # sources for the values, one per entry, at most 50
    - "Author, Title, https://..."
```

A scene may also carry `provenance`, for content made from a data set: `source`, `attribution`,
`licence`, `licence_url`, `extract_time`, `origin`, and per object and per ground layer
(`objects`, `layers`) the source's element ids and the assumed properties. It changes neither
the image nor the input hash, and products credit it.

**Units are in field names.** `altitude_m` is metres, `center_nm` nanometres,
`solar_zenith_deg` degrees, `pixel_pitch_um` micrometres, `integration_time_s` seconds,
`ozone_du` Dobson units, `surface_pressure_hpa` hectopascals, `earth_sun_distance_au`
astronomical units. Fields without a unit suffix are dimensionless: `value`, `values`,
`transmission` and `quantum_efficiency` are fractions from 0 to 1, `aod_550nm` is an optical
depth (550 nm is where it is measured, not a unit), `scale` is a ratio, `order` an exponent.

**Image orientation.** Row 0 is the top of the image and columns run to the right. Images are never mirrored: they show the scene as seen from the sensor. At nadir up is north and right is east unless the run turns the image with `acquisition.image_top_azimuth_deg`. This holds for every image, label layer and written file.

**Frame.** A scene uses a local east-north-up (ENU) Cartesian frame in metres: x east, y north,
z up. The ground plane is z = 0. When the scene has a geodetic `origin`, that point is the
frame's origin.

**Angles.** Zenith angles are geometric (unrefracted), measured from the local vertical (+z),
and must be below 90 degrees: 0 is straight up (sun overhead, or a sensor looking straight
down). Above 80 degrees a `high_zenith` warning is given because plane-parallel geometry
degrades (sec θ is 2% from a spherical shell at 80 degrees and 7.6% at 85). Azimuths are degrees
**clockwise from north**: 0 north, 90 east, 180 south, 270 west. Solar azimuth is the direction
from the scene to the sun; view azimuth is the direction from the scene to the sensor. The
sensor's `altitude_m` with `view_zenith_deg` places the camera: its distance is that on a
spherical Earth where a flat one would be more than 0.1 % longer. The Earth's curve changes only that distance: the ground stays in the local
frame, a flat plane or [terrain](#terrain).

**Numbers** must be finite: NaN and infinity are rejected everywhere. A number is never
accepted as a string (`"1.5"`), and `true`/`false` are never numbers. Integer fields
(`bit_depth`, `columns`, `seed`, ...) reject `12.0`. Every numeric field has bounds, stated in
the error message; quantities used as divisors (steps, widths, GSD, pixel pitch, focal length,
gain) have physical minimums such as 0.001 nm, so a tiny value cannot overflow a calculation.
Integers have at most 30 digits.

**Optional blocks have defaults**, documented in the field descriptions and in the JSON
Schemas. Writing an optional block as `null` (for example `optics: null`) means "use the
default". When a document is written back, fields equal to their default are left out.

**Maps** (`materials`, `objects`) are keyed by id and kept sorted by id. Models that contain
maps are not hashable.

---

## Scene

A ground (the flat plane z = 0, or [terrain](#terrain)) with a material, any number of objects, a table of materials, and the
sun. Based on [`examples/scenes/vehicles.yaml`](../../examples/scenes/vehicles.yaml):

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

**Groups.** Several objects can be one thing, such as a boat of hull, bow and cabin, or a crane:

```yaml
objects:
  hull: {geometry: {type: box, size_m: [10, 3, 2]}, transform: {translation_m: [0, 0, 1]},
         material: white_paint, semantic_class: boat, instance_id: 7, group: boat_1}
  cabin: {geometry: {type: box, size_m: [3, 2, 2]}, transform: {translation_m: [-2, 0, 2.5]},
          material: white_paint, semantic_class: boat, instance_id: 7, group: boat_1}
```

Members of a group must have the same `instance_id` and `semantic_class` (materials may
differ); no other objects may use that id. The group is named by its own id, which must not be
the id of an object outside it. In geometry checks and the plan a group is one thing: its parts
may overlap, it is counted and drawn once, and messages name a part as `boat_1 (part cabin)`.
`group` is optional and additive to schema version 0, so older scenes are unchanged. Scatter
copies are never grouped.

**Sun.** Give it one of two ways:

- `type: angles` with `solar_zenith_deg`, `solar_azimuth_deg` and optionally
  `earth_sun_distance_au` (default 1.0; the true value spans 0.983 to 1.017 over the year).
- `type: time` with `time_utc`, an ISO 8601 UTC instant such as `"2024-06-21T19:00:00Z"`
  (seconds required, up to 6 fractional digits, `Z` or `+00:00`; local times and other offsets
  are rejected). UTC is treated as UT1 for solar position (they differ by under a second). The
  angles and the Earth-sun distance are computed later from this time and the scene's
  `origin`, which is then required:

```yaml
origin:
  latitude_deg: 35.2          # -90 to 90, north positive
  longitude_deg: -115.6       # -180 to 180, east positive
  height_m: 1500              # WGS 84 ellipsoidal height of the ground plane; default 0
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
| `extruded_polygon` | `outer_m`, `holes_m`, `base_m`, `top_m` | A solid with vertical walls and a flat roof over an outline, such as a building; see below. Objects only, not `scatter` choices |

Sizes are > 0 and at most 1 000 000 m; coordinates are within ±1 000 000 m. A scene has at most
5000 objects (larger scenes will use instancing in the scene contract) and 1000 materials.

**Transform.** Scale, then rotate, then translate. `rotation_deg: [x, y, z]` rotates about the
fixed scene axes in the order x, then y, then z (R = Rz·Ry·Rx), each angle within ±360.
Positive is counter-clockwise looking down the axis towards the origin, so a positive z
rotation turns east towards north: the opposite sense to azimuth. Every part of the transform is
optional; the default is the identity.

**Materials.** Each material has a `reflectance` and a `brdf` (default `{type: lambertian}`;
`brdf: {}` also means Lambertian). The reflectance is a *spectrum source*:

| `type` | Fields | Notes |
|---|---|---|
| `class` | `class`, `draw` | A material class or pool; see [materials by class](#materials-by-class) |
| `library` | `spectrum_ids` | One or more spectral-library ids `collection:local_id`, each once. Several ids give a set of spectra for within-class variability. Without a material pack they cannot be checked (`unverified_reference` warning); with one, a missing id is an error |
| `constant` | `value` | The same fraction at every wavelength |
| `tabulated` | `wavelength_nm`, `values` | 2 to 10 000 points; wavelengths strictly increasing; linearly interpolated, never extrapolated |

A Lambertian reflectance is an albedo, so values lie in [0, 1]; slightly negative values from
noisy measurements are rejected in v0 (clip them before use).

A plain number is a constant: `reflectance: 0.05` means `{type: constant, value: 0.05}`.

### Terrain

`ground` is the plane z = 0 unless it has `type: terrain`, and then the ground follows an
elevation file ([ADR-0003](../development/adr/0003-georeferencing-and-terrain.md)). A worked example,
and what to credit, is in [a scene on real terrain](terrain.md).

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

Optional: `nodata`, `fill_holes_m`, `max_triangles`, `extent_m` and `surface`. Where pixels are
smaller than half the spacing of the posts, the ground between them is by default a `smooth`
cubic surface through every post, which shades without facets and adds no real detail;
`surface: facets` keeps flat triangles, which is for exact comparison with other work, not for
scenes with objects: across the edge between two facets a tilted car stands clear or sinks by
tens of centimetres. `summary.json` says which was used. **Heights in the document
are above the ground** under each thing: a box resting on the ground has `z` = half its height,
as on flat ground. Objects are placed by `seat`:

| `seat` | Placed | Default for |
|---|---|---|
| `lowest` | upright, on the lowest ground under the footprint, so no corner stands clear | box, cylinder, extruded polygon |
| `centre` | upright, on the ground under its position | mesh, sphere |
| `tilt` | turned to the plane fitted to the ground under it | plane |

A building's `top_m` is therefore measured from the lowest point where it meets the ground, as
OpenStreetMap's
[`height`](https://wiki.openstreetmap.org/wiki/Key:height) is. `level_with: <object>` puts an
object on the level of an extruded polygon, for the other parts of one building: the level is
the lowest ground under all of them that reach the ground. The named object may not itself have
`level_with`. Objects of one `group` are seated as one thing.

Limits: the origin must be in the elevation file and within 85 degrees of the equator; nothing
in the scene is farther than 50 km from it in x or y; the file is beside the scene document or
below it and not reached through a symbolic link, so copy a tile there.

A terrain scene can be validated, checked, drawn as a plan and run; the 3D view refuses it
(`terrain_unsupported`). In a run:

- `platform.altitude_m` is the height above the ground at the point looked at. The camera only
  has to be above the ground beneath it. A frame that sees past the elevation file is refused
  before anything is computed (`frame_past_terrain`).
- The atmosphere is computed for the mean ground elevation in view; an explicit
  `surface_elevation_m` must be within 200 m of it. Where the ground is so far from that height
  that a band is off by more than 1 %, the summary names the bands (the figures were measured for
  one case, so they indicate the size; [rendering](../science/physics/rendering.md)).
- The `height` layer is above the ground under each point, and comes with `ground_elevation`.
- Elevation is read towards the sun as far as ground there can shade the image, at most 5 km.
  Where the file ends sooner, the summary says how far it was read and how high ground beyond
  would have to stand to shade the image.
- `summary.json` has `terrain` and `georeference` (the frame, the camera and the corners in
  latitude and longitude). The image is not orthorectified.
- `credit` is written to `ATTRIBUTION.md`.

### Materials by class

```yaml
materials:
  roof: {reflectance: {type: class, class: roof.clay_tile, draw: per_scene}}
  paint: {reflectance: {type: class, class: "paint.automotive.*"}}   # quote the '*'
```

`class` is a dotted class id of at least two parts, or a pool `branch.*` (every class below it),
the syntax of the asset repository's manifests. `draw` is `per_instance` (default: each object
instance using the material gets its own spectrum; the ground is instance 0) or `per_scene`
(one spectrum for every use). Draws come from the run's seed. Whether a class exists is checked
when a taxonomy or material pack is supplied (`catalog=MaterialCatalog.of(classes=pack.classes,
spectrum_ids=pack.ids)` to `check_data`, `check_text`, `check_file` or `load_run_bundle`), with
near matches suggested; without one only the syntax is checked.

### Layered surfaces

A material may instead be a surface of a base and layers that cover it (ADR-0002): markings,
repairs, cracks, stains, dirt, worn grass. [`examples/scenes/car_park_worn.yaml`](../../examples/scenes/car_park_worn.yaml)
and [`lawn_worn.yaml`](../../examples/scenes/lawn_worn.yaml) are complete (both written by a
[recipe](recipes.md)).

```yaml
seed: 11                       # scene level: all random surfaces and per-object draws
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

Each layer covers a fraction `c` of every point and hides that much of what lies below, so the
area fraction of layer `k` is `c_k prod_{j>k} (1 - c_j)` and the base has the rest. The
fractions add to 1 and are the abundance truth. Positions are metres (x east, y north); every
`rotation_deg`, `start_deg` and `sweep_deg` is counter-clockwise from **east** (not the sun's
clockwise-from-north).

`base` is one `material` or `class`, or a `blend` of 2 to 8, each with a `share` (adding to 1),
`scales_m` and `sharpness`. A layer names its `material` or `class` (not both), and may have
`brightness: {cv, scales_m}`, which splits the material into copies `1 - sqrt(3) cv` and
`1 + sqrt(3) cv` times as bright in proportions that vary over the ground.

| `type` | Main fields | For |
|---|---|---|
| `noise` | `coverage`, `scales_m`, `softness`, `warp` | dirt, moss, dry or bare patches |
| `blend` | `blend`, `coverage`, `scales_m` | mixtures that drift (age, species) |
| `patches` | `coverage` or `density_per_m2`, `size_m`, `shape`, `seam` | repairs |
| `cracks` | `pattern` (`linear`/`block`), `spacing_m`, `width_m` | cracks, sealed joints |
| `markings` | `strokes`, `wear` or `paint_left` | paint |
| `paths` | `polylines_m`, `width_m`, `strength`, `gauge_m` | tyre tracks, desire lines |
| `spots` | `centers_m` or `density_per_m2`, `diameter_m`, `share` | oil, litter, weeds |

A `patches` `coverage` near 0.6 with a soft edge or a `cluster` can come out up to about 0.006 short.

Strokes are `segment`, `polyline`, `arc`, `rectangle`, `arrow`, `crossing` and `bays` (a row of
`count` bays that opens to the left of `rotation_deg`). Any layer may have `masks` (all must
hold; `invert` flips one): `inside_polygon`, `near_edge`, `near_polyline`, `near_footprints`,
and `near_objects` (`semantic_classes`, for stains under parked vehicles; not meshes).

`inside_areas` covers many outlines and lines at once, for mapped places: `areas`, each with
`outer_m` and optional `holes_m`, and `lines`, each with `points_m` and `width_m`; it is 1 inside
any area or within half a width of any line, with hard edges and round line ends. A point is in
an area when it is inside the outline and inside no hole; a hole outside the outline is accepted
and adds nothing (an `extruded_polygon` object refuses one). Where two areas of an `inside_areas`
mask share a side (the same two corners, to the last digit), each point of it is in exactly one.
One mask holds at most 20 000 corners and line points.
Give a layer `coverage: 1` and a `semantic_class` to label what it covers; `orss check --plan`
draws the ground's labelled layers in class colours. A surface has at most 64 layers.

`of_layer` (`layer: <name>`) stands for the region of an earlier layer's masks, with their
inversion: not its noise, strength or cover. Write a large region once and let several layers
use it. The named layer must have masks and use no `of_layer` itself; the result is the same,
value for value, as writing its masks again.

**Randomness.** A layer's pattern comes from the scene `seed`, the surface's id and the layer's
`name` (or, unnamed, its content other than brightness), never its position, so inserting a
layer changes no other. Naming a layer (or setting `seed`) keeps its seed while you tune it:
noise, paths and markings then keep their pattern, but random patches, spots and cracks sit on a
lattice that depends on their density and size, so changing those places them anew.

**Checks** (`orss check`, the service layer): unknown or nested materials, a layer hidden by
one above with coverage 1, a marking outside the surface (error if wholly, warning if partly),
brightness above reflectance 1, `near_objects` with no objects, and cost: at most 100 shapes
near a point, 1 000 000 shapes over `area`, and an estimated 30 s per million points per
surface. A layered surface on anything but a plane or box warns (it is evaluated at the
horizontal position).

**Rendering and truth.** `orss run` draws layered surfaces and dirt: at every hit, camera ray
and each later bounce, one material is picked with probability equal to its area fraction, and
its spectrum times the brightness factor is used. The sun and sky light a camera ray gets
straight from its first hit is not left to the pick: it is recorded for every diffuse material
there, by its fraction, so it carries none of that noise. A layered surface is opaque. In the
product:

- `abundance` `(rows, cols, materials)` is the mean *fraction* (not the picks) over each pixel's
  camera samples; its names are in the provenance labels. Brightness copies share their
  material's name, a class named in a surface appears as `class:<id>`, and dirt and drawn paints
  appear under their materials. At most 128 names in a scene with layered surfaces or dirt.
- `material_id` is the most abundant material of the pixel; `class_mask` and `instance_id` are
  those of the object or ground, except where a layer has a `semantic_class` (below). A tie of classes is
  settled as [running.md](running.md) says ("Label masks").
- `surface_reflectance` is the mixture by the fractions, over the same camera samples.

A class or library spectrum that a brightness factor takes above 1 is an error at `orss run`
naming the material and layer. Evaluating a worn surface costs several times the ray tracing
itself (the worn examples render in about 4.8 times the time of plain materials); the job cost
estimate includes it. `surface_reflectance` comes from the same camera samples as the labels
and costs no extra rays.

**Natural variation** (all off by default; leaving them out keeps older scenes' patterns):

- `cluster: {scale_m, contrast}` on noise, patches, random spots and linear cracks gathers them
  into some places. The mean coverage or density stays as asked. A noise layer's contrast is
  limited to `(1/coverage - 1)/3`; make `scale_m` several times the size of what is gathered.
- `strength` on noise (one number) and patches (a range): below 1 the ground shows through, so
  a dry area or a faint repair is a mixture. A noise layer's mean fraction is then
  `coverage x strength`.
- Soft edges that break into grain: `grain_m` on noise (the band's width comes from
  `softness`), `edge_m` in metres on patches and spots.
- Continuous cover on noise: `spread` above 0 makes the local cover rise smoothly over that
  range of the noise value instead of at a threshold (1 gives every degree of cover, 3 mostly
  partial cover), with the mean still `coverage`. `modulation: {scale_m, contrast}` adds a broad
  even rise and fall over fine `scales_m`, so no two places look alike.
- Paths: `fade_m` (both ends fade out), `vary` (width and strength along the track), `wander_m`
  (a curved track).

**A class of its own:** `semantic_class` on a layer (`road_marking` on painted lines, say) labels
the share of a pixel where that layer shows with that class, instead of the class of the ground
or object; `class_mask` is the largest share. It changes neither the layer's pattern nor any
material. Even dirt on an object takes the object's class.

**Compiled form** (for renderers): `orss.scene.layered.compile_scene(spec)` returns a
`CompiledScene` with `materials` (a spectrum source and brightness `factor` each, without
repeats), `surface(instance_id, slot)` (`object_id=` for a member of a group whose members differ), and per surface `indices` and
`weights(points_m) -> (len(indices), n)`. Both are immutable, picklable and safe to call from
several threads; see the module docstring.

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

Corners are `[x, y]` metres in the object's own frame, in either winding order; repeating the
first at the end is allowed. Edges may not cross or touch, within a ring or between rings, not
even at one point. Neighbouring corners are at least 1 mm apart, `top_m` at least 1 cm above
`base_m`. An object has at most 2 000 corners and 100 holes and is at most 10 km wide; a scene
has at most 60 000 corners (a document also holds at most 200 000 values, a corner being three,
so about 2 400 buildings of 20 corners). Neighbours that share a wall give the same corners.

The roof takes a layered surface like the top of a box. The walls take a material with a
`reflectance` for now (layered surfaces on walls are refused), and so does `material` when
`slots` names no `walls`. A `near_objects` mask cannot select extruded polygons.

Geometry checks judge a polygon by the ground it covers, not by its bounding box: two objects
overlap when their heights share more than 5 cm and their footprints more than 0.5 m² (or, if
less, 10% of the smaller footprint; 25% for a mesh). A shared wall covers no area, and a car in
the yard of an L-shaped block is clear of it. A polygon that is tilted (turned about x or y)
is checked by its bounding box instead. Holes must lie inside the outline; the ground mask
`inside_areas` accepts a hole outside its outline and ignores it, polygons refuse it. The 3D view draws the triangles
the renderer traces, with the walls and the roof in their own colours; a layered roof is baked
to a texture, as the top of a box is. Polygons of one shape share one mesh, and a view over its
size limits shows the smallest and farthest as their boxes, as with meshes. A shape the view
cannot draw is shown as its box (or, if its size is unknown, a pin) with a note.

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

A slot is the name of an OBJ `usemtl` or of a glTF material used by the mesh (PLY has none).
`material` is optional only with `slots`. Loading a run (or `crosscheck.check_mesh_slots`) reads
each mesh whose slots are mapped: a slot the file does not have is an error; a slot left out is a
warning when `material` covers it and an error otherwise.

### Maps over mesh slots (`detail`)

A mesh slot (or a scatter choice's) may carry greyscale maps over its texture coordinates. An
object's `detail` is one of: a mapping of its slots, as below; the name of a set in the scene's
top-level `details:` (the same mapping, written once for all the copies of a model); or `none`.
`details: none` draws the whole scene without maps. `none` is not a set's name. A material
named in a set (`mix`) is one of the scene's materials.

```yaml
details:
  saloon:
    interior:
      brightness: {max_change: 0.2, map: {path: assets/vehicles/saloon.1a2b3c4d5e/maps/interior.png, sha256: <64 hex>}}
objects:
  car_001: {geometry: {...}, detail: saloon, ...}
  car_002: {geometry: {...}, detail: none, ...}
```

```yaml
objects:
  block:
    geometry: {type: mesh, path: block/l0.glb}
    slots: {brick: wall_brick, metal: steel}
    detail:
      brick:
        mix: {material: window_glass, map: {path: block/maps/brick_mix.png, sha256: <64 hex>}}
        brightness: {max_change: 0.2, map: {path: block/maps/brick.png, sha256: <64 hex>}}
      metal:
        brightness: {max_change: 0.2, map: {path: block/maps/metal.png, sha256: <64 hex>}}
    semantic_class: residential
    instance_id: 1
```

A map is an 8-bit single-channel PNG of at most 4096 pixels on a side, beside the document; its
SHA-256 must be the one named. `orss check` reads the hash and the header; the pixels are checked
when the scene is built. Transparency (`tRNS`), gamma (`gAMA`) and other such chunks are
ignored: the stored levels are what counts. A map is looked up with the mesh's first texture
coordinates (glTF `TEXCOORD_0`; image row 0 is v = 1 of an OBJ and v = 0 of a glTF file),
bilinear, repeating; every face of the slot needs them, within 1000 repeats of the image. The renderer reads only what the document
names, not a glTF file's `extras`.

Each entry has `mix`, `brightness` or both; each stands alone:

| Key | At a point of level `v` of its map |
|---|---|
| `mix: {material, map}` | area fraction `w = v/255` of `material`, the rest the slot's own: windows, doors, trim |
| `brightness: {max_change, map}` (`max_change` at most 0.3) | the slot's reflectance times `1 + max_change (v - 128)/127`, at every wavelength alike, and at most `1/max R` |

- Both materials need a `reflectance`; layered materials and leaf spectra cannot be mapped.
- With both, the brightness changes the slot's own material only: bricks beside their windows.
- **A brightness map changes the slot's mean reflectance by the mean of its factor over the
  slot's surface.** A map made for another mesh, or averaged over its pixels and not over the
  surfaces that use them, can be several percent off 1. The maps of the asset library are made to
  average 1 over the surface area of their model.

**Deriving a brightness map from a base-colour texture** (the author's step, not the renderer's):
decode sRGB to linear and take the luminance (0.2126, 0.7152, 0.0722); divide it by its mean over
a window 1/8 of the image, counting only texels this material uses (leave out those of the `mix`
material); compress smoothly into `1 +- b` with `1 + b tanh((ratio - 1)/b)`; rescale until the
mean factor over those texels, each weighted by the surface area that shows it, is 1, so the
spectrum stays the average; encode
`v = round(128 + 127 (f - 1)/b)` in 1 to 255. The window removes large-scale shading and colour
blocks. **Shading baked into the texture at a smaller scale (mortar relief, the shadow of a sill
or a reveal) stays, and darkens a second time under the rendered sun**; nothing detects it. Only
the pattern of the texture is used, never its colour.
- A window is a matt material of the spectrum you give it (name it `illustrative_...` if you
  drew it): there is no glint and no change with view angle. A glass model is a later package.
- Labels: `material_abundance` and `surface_reflectance` follow the map; the class and instance
  masks do not (a window belongs to its building).
- Object `dirt` covers both materials of a mixed slot alike. Over a brightness map the pattern
  applies to the dirty surface.

### Scatter

One entry places many copies of a few objects:

```yaml
scatter:
  cars:                       # copies are cars-0001, cars-0002, ...
    count: 200                # or density_per_ha
    region: {type: rectangle, center_m: [0, 0], size_m: [120, 90], rotation_deg: 0}
    # or  {type: polygon, vertices_m: [[0, 0], [100, 0], [0, 80]]}
    min_spacing_m: 5.5        # between origins; default: the largest footprint diameter
    rotation_deg: [0, 360]    # heading range (the default); [90, 90] aligns them
    scale: [0.95, 1.05]       # uniform scale range
    seed: 7                   # default 0
    choices:
      - {geometry: {type: box, size_m: [4.5, 1.8, 1.5]}, material: car_paint,
         semantic_class: vehicle, weight: 4}
      - {geometry: {type: box, size_m: [5.2, 2, 2.1]}, material: car_paint,
         semantic_class: van}
```

**Rows** (parked cars, orchards, crops, container yards, solar arrays) replace random points
with ordered places:

```yaml
    layout:
      type: rows              # default layout: {type: random}
      spacing_along_m: 2.7    # between places in a row
      spacing_between_m: 5.6  # between row centre lines
      direction_deg: 0        # the rows run this way, counter-clockwise from east
      aisle_every_rows: 2     # optional, with aisle_width_m
      aisle_width_m: 6.5
      headings_deg: [90, -90] # relative to the row, one drawn per copy; default [0]
      jitter_m: 0.1           # position, each way
      jitter_deg: 2
      empty_fraction: 0.12    # chance a place is empty
```

Places start half a spacing inside the region and are walked row by row, from the right of the
row direction to its left. With `count`, copies fill places in that order and it is an error if
too few are free; without it every free place is filled. `density_per_ha`, `min_spacing_m` and
`rotation_deg` belong to the random layout and are refused with rows. Rows closer than a
choice's footprint warn `overlap_possible`; at most 100 000 places.

A choice takes `geometry`, `material` and/or `slots`, `semantic_class`, `weight` (default 1) and
`z_m` (height of the origin; default: resting on the ground). Instead of `material` it may give
`materials: [{material: white, weight: 3}, {material: grey}]`, from which each copy draws one, and
`dirt: {material: grit, amount: [0, 0.15]}` (the share of its surface that is dirt, evenly mixed;
drawn per copy; an explicit object takes one number). Both come from the scene `seed`, the
entry's `seed` and the copy's id; the copy keeps its drawn material as its label. `orss.scene.scatter.expand_scatter`
turns entries into ordinary objects, deterministically: instance ids follow the largest in
`objects`, entry by entry in id order, and raising `count` leaves earlier copies where they were.
Random copies of spacing `s` stay `(s + s_other)/2` apart, and their footprint clear of
obstacles. **Obstacles** are the explicit boxes, spheres, cylinders, extruded polygons (by their outlines, so copies can stand in a yard) and meshes (the mesh's
bounding box on the ground); planes, and meshes flatter than 1 cm, are painted patches and are
not. Mesh extents need the files, so they apply when a run is loaded
(`bundle.expanded_scene`) or through `crosscheck.expand_scene(scene, base_dir)`; checking a
scene alone ignores them. glTF files are Y up and mapped `(x, y, z) -> (x, -z, y)`; OBJ and PLY
are read as z up. `min_spacing_m` is required with a mesh choice in the random layout; below the
footprint diameter it warns `overlap_possible`. A region too full is an error when the scene is
checked. Limits: 100 entries, 5000 instances in all (objects and copies), 100 polygon vertices;
placement work is bounded.

**Checks within a scene:** every `material` reference (ground and objects) is in the table
(`unknown_reference`, with a suggestion); instance ids are unique (`duplicate_value`, naming the
first); `sun.type: time` requires `origin` (`missing_dependency`). Duplicate object ids are
duplicate keys and rejected when the text is read.

---

## Sensor

This is [`examples/sensors/airborne_spectrometer.yaml`](../../examples/sensors/airborne_spectrometer.yaml)
with the optional blocks written out:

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
optics:                       # optional
  aperture_diameter_mm: 25    # needed for DN; f-number must be >= 0.5
  transmission: 0.9           # (0, 1]
  blur: {type: parts, diffraction: true, gaussian_px: 0.3}  # below; left out: none, and the run says so
```

**Bands** are given one of two ways:

| `bands.type` | Fields | Notes |
|---|---|---|
| `list` | `items: [{id, center_nm, fwhm_nm, name?, shape?}, ...]`, `shape?` | 1 to 4096 bands with unique ids, in any order; they may overlap and have different widths. The list's `shape` is the default for every band without its own |
| `regular` | `start_nm`, `stop_nm`, `step_nm`, `fwhm_nm`, `shape?` | Centres `start + k·step` up to and including `stop`, which must be a whole number of steps from `start` (the same rule as the run's grid); ids `b001`, `b002`, ... (wider beyond 999 bands); at most 4096 |

**Band shapes.** Each band is 1/2 at centre ± FWHM/2:

- `{type: gaussian}`: R(λ) = exp(−ln 2 · (2(λ − c)/FWHM)²), the default.
- `{type: super_gaussian, order: n}` with 2 ≤ n ≤ 32: R(λ) = exp(−ln 2 · |2(λ − c)/FWHM|ⁿ),
  flat-topped and steep-sided for large n. Filter bands of multispectral imagers are much closer
  to order 8 than to a Gaussian: a Gaussian with the published bandwidth as FWHM biases band
  averages over vegetation against a flat-topped band by about +17% for the Landsat
  panchromatic band, −5 to −7% for Sentinel-2 B12 and +7% for B02; order 8 stays within 0.3%.

A band's *support* at response level 2⁻ᴸ is c ± (FWHM/2)·L^(1/n): ±1.5 FWHM for a Gaussian and
±0.66 FWHM for order 8 at 2⁻⁹ (the full support), ±1 FWHM for a Gaussian at 2⁻⁴ (the core
support). Widths (FWHM) are 0.003 to 10 000 nm, and a band's *full* support must lie within
100 to 100 000 nm (the range of a spectral grid), so a Gaussian centre is at least 1.5 FWHM from
either end (`out_of_range` at the centre otherwise; the message gives the allowed range for that
band's shape). The minimum FWHM is 3 times the run's minimum grid step (0.001 nm), so that the
grid derived for any accepted band (step FWHM / 3) is valid. The document keeps bands in
the order written; `SensorSpec.band_table()` returns them sorted by centre (then id), each with
its shape order. 
**Tabulated response.** A listed band may give `response: {wavelength_nm: [...],
relative_response: [...]}` instead of a shape: linear between the entries, zero outside, 2 to 20 000
points, at least 0 everywhere and below half its maximum at both ends. `center_nm` and `fwhm_nm`
are still required; they label the band and must be within a tenth of its width of the table's
half-maximum midpoint and width. Its support runs from the first to the last point at 2⁻ᴸ of the
peak or more, widened so that each side leaves out at most 2⁻⁽ᴸ⁺²⁾ of the integral, so that a low
floor of leakage is inside the grid. Band averages use the projected rule on such bands
([spectral](../science/physics/spectral.md)). A run whose `spectral_grid` holds less than 0.999 of such a band's
response is refused (`band_outside_grid`, by `orss check` too).

**Native pixel size.** A listed band may give `native_gsd_m`, the ground size of its own pixel
where it is coarser than the camera's (Sentinel-2's 20 and 60 m bands on a 10 m image): the band is
blurred, averaged over its own pixels on a grid starting at the frame's top left corner, detected
once per such pixel, and repeated on the image grid. For a `gsd` camera it must be a whole multiple
of `gsd_m` (a `framing` camera: of the pixel at the platform's altitude, checked at planning).
Products record it per band. Labels and surface reflectance stay on the image grid. A pixel `n` image pixels wide collects `n^2` times the light into the same full well, so its digital numbers are larger and it saturates sooner.

**Blur** (`optics.blur`). The pixel's own footprint is always there; this adds the rest, to the
radiance before noise and quantisation ([design](../development/design/sensor-blur.md), errors in
[instrument.md](../science/physics/instrument.md) section 7). The weights are never negative, so a blur
narrower than about a pixel is only approached. The run's plan, summary and provenance give the MTF
reached beside the stated one; the run and `orss check` warn where they differ by more than
`mtf_tolerance` (a field of either blur type, default 0.06). A warning also says when a stated MTF is above what the pixel and the aperture can give. Widths are in the band's own pixels. A
`bands` entry replaces the statement for that band id; `null` there means no optical blur.

| `blur.type` | Fields |
|---|---|
| `mtf_at_nyquist` | `across_track`, `along_track`: the system MTF at the band's Nyquist frequency, pixel included, in (0, 2/π]; `bands: {id: {across_track, along_track} or null}` |
| `parts` | `diffraction` (true needs the aperture), `gaussian_px`, `jitter_px` (Gaussian standard deviations), `smear_px` (motion during the integration, along track); each 0 to 16; `bands: {id: {...} or null}` |

**Camera** is one of:

- `type: framing`: `focal_length_mm` (at least 0.01), `pixel_pitch_um` (at least 0.1),
  `columns`, `rows`. The nadir GSD is `altitude_m × pixel_pitch_um / focal_length_mm` (in
  consistent units).
- `type: gsd`: `gsd_m` (at least 0.001), `swath_m` and optionally `along_track_m` (default: equal
  to the swath). The image has `swath_m / gsd_m` columns and `along_track_m / gsd_m` rows,
  rounded half up, each 1 to 65 536.

**Detector.** The defaults describe a generic silicon VNIR area-array class; they are not
appropriate beyond about 1000 nm, where silicon stops responding. Give a SWIR detector its own
values.

**Default bias.** When `bias_dn` is null it is `ceil(0.5 + 3 σ / gain)` DN, at least 2 and below the
largest DN (0 for a 1-bit detector), with `σ = sqrt(read_noise² + dark_current × integration_time +
offset_nonuniformity² + (drnu × dark_current × integration_time)²)` electrons and `gain` the conversion
gain in electrons per DN (EMVA 1288 Release 4.0, sections 2.7 and 6.5: fewer than 0.5% of dark
pixels at DN 0). The earlier fixed default of 2 DN clipped 18% of dark pixels at 14 bits and 41% at
16 bits. **The DN of existing documents change**: a document without `bias_dn` gets a larger bias
above 12 bits (the default 12-bit detector keeps 2). An explicit `bias_dn` is unchanged. DN 0 is
reserved for no-data in the simulator's output, so valid readings are at least 1
(`docs/science/physics/instrument.md`, section 3b).

**Checks within a sensor:** band ids are unique (also reported alongside field errors); a
regular generator has `start_nm < stop_nm`, whole steps and at most 4096 bands; a GSD camera
gives 1 to 65 536 pixels per side; the aperture is at most twice the focal length (f-number ≥
0.5, the limit for an imaging system in air); the read noise is below the full well.
**Warnings:** view zenith above 80 degrees (`high_zenith`); dark current × integration time at
or above the full well (`detector_saturation`); full well / gain above 2^bits − 1
(`dn_range_exceeded`).

**Presets** (use them from a run as `sensor: {preset: <id>}`):

| Preset | Source |
|---|---|
| `sentinel2a_msi`, `sentinel2b_msi`, `sentinel2c_msi` | ESA SentiWiki, S2 Mission, Spectral Resolution, Tables 3 and 4 (reflecting S2-SRF COPE-GSEG-EOPG-TN-15-0007 issue 4.0) |
| `landsat8_oli` | Barsi et al. (2014), *Remote Sensing* 6(10):10232, Table 4 (centre and bandwidth columns) |
| `generic_vnir_swir_10nm` | Synthetic: 211 Gaussian bands, 400 to 2500 nm every 10 nm, 10 nm FWHM, illustrative SWIR-capable detector |
| `wyvern_dragonette_001` to `_005` | Wyvern's published response curves; detector and blur assumed ([sensor presets](sensors.md)) |
| `worldview_legion` | Published band edges, GSD and orbit; shapes assumed ([sensor presets](sensors.md)) |
| `safran_seeing230_ident` | Published optics; multispectral bands and detector assumed ([sensor presets](sensors.md)) |

Sentinel-2 centres are response barycentres ("equivalent wavelengths"); Landsat centres are
FWHM midpoints. The Sentinel-2 and Landsat presets use order-8 super-Gaussians. They are nominal
approximations, not the measured spectral response functions; ESA's published bandwidths for B8
and B12 differ between its own tables. Preset cameras cover a 256-pixel chip, not the full
swath. The Sentinel-2, Landsat 8 and WorldView Legion presets have no aperture, so a run cannot
ask them for `dn`.

**Blur and pixel sizes in the presets.** For Wyvern, Legion and SEEING see
[sensor presets](sensors.md). Sentinel-2A, B and C: system MTF at Nyquist per band and
direction as measured in flight in 2025 (ESA, L1C Data Quality Report, October 2026, issue 128.0,
Table 9; accuracy of a measurement 6 % of the value); B10 is not measured, its 0.38 is a
representative stand-in. Landsat 8: derived, not published: 0.41 across and 0.40 along track (pan
0.41 and 0.51), from an edge slope of 0.030 per metre and the integration smear; the preset file
says what that rests on. The images are a little sharper at Nyquist than these values (up to about
0.05). The generic spectrometer's diffraction and 0.3 pixel Gaussian are illustrative.

---

## Atmosphere

[`examples/atmospheres/high_altitude_site.yaml`](../../examples/atmospheres/high_altitude_site.yaml):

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

`model.type: none` means no atmosphere at all (unattenuated sun, no sky light, no path
radiance), for analytic validation cases.

- **Profiles** are the six standard atmospheres of Anderson et al. (1986), AFGL-TR-86-0110.
  Carbon dioxide and the other well-mixed gases take the profile's values in v0.
- **Aerosol types** (continental, maritime, urban, desert) are broad classes. No particular
  code's model is promised; the backend states the optical properties it used (see
  [physics/assembly.md](../science/physics/assembly.md)).
- **Surface.** `surface_elevation_m` is the ground's height above mean sea level. If neither it
  nor `surface_pressure_hpa` is given, it defaults to the scene origin's height when a scene is
  present, else to sea level. Water vapour and ozone are total columns above that surface.

The document describes the atmospheric state only; which radiative-transfer backend computes it
is chosen elsewhere.

**Presets:** `midlatitude_summer_clear`, `midlatitude_summer_hazy`, `midlatitude_winter_clear`,
`tropical_maritime`, `us_standard_clear` and `none`. Their aerosol loads are nominal scenario
choices, not measurements.

---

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
strict_spectra: false         # true: refuse spectra that need estimated values (physics/gap-filling.md)
seed: 7                       # required; 0 to 2**63 - 1
outputs: [radiance, dn, material_id, class_mask, instance_mask]   # default [radiance]
```

### Acquisition

One optional block says when, where and from where, overriding the scene's sun and origin and the
sensor's platform for this run. Every field is optional.

```yaml
acquisition:
  time_utc: "2024-06-21T10:30:00Z"     # or solar_zenith_deg and solar_azimuth_deg
  place: {latitude_deg: 51.5, longitude_deg: -0.1, height_m: 40}
  view_zenith_deg: 10
  view_azimuth_deg: 90
  image_top_azimuth_deg: 30            # compass direction of the image's top; default 0 (north)
  sensor_altitude_m: 180
  scene_centre_offset_m: [20, -5]      # [east, north]; default [0, 0]
```

`image_top_azimuth_deg` turns the image about the line of sight. It is a compass azimuth,
clockwise from north like the sun's and the view's (0 north, 90 east); an object's
`rotation_deg` counts the other way, counter-clockwise from east. The sun, the view direction and
the scene stay where they are on the ground, so only the picture and its labels turn.

`earth_sun_distance_au` may be given with a sun by angles. Errors, each naming both places:
`time_utc` with solar angles or a distance; one solar angle without the other; a time with no
place in either document; a distance when the scene's sun is a time; and `place.height_m` more
than 200 m from the atmosphere's `surface_elevation_m` (between the scene origin and the
atmosphere this stays a warning).

`services.specs.acquisition.effective_acquisition(run.acquisition, scene, sensor)` returns the
values a run uses and the source of each; `load_run_bundle` records it as `bundle.acquisition`.
Renderers, the atmosphere and product metadata read these, not the documents. When the run's time,
place or angles give another sun than the scene states, `orss run` warns with both.

Outputs: `radiance`, `dn`, `toa_reflectance`, `surface_reflectance`, `material_id`,
`class_mask`, `instance_mask`, `instance_id`, `abundance` (material fractions per pixel),
`shadow_fraction`, `height`, `view_zenith_deg`, `view_azimuth_deg`, `sun_zenith_deg`,
`sun_azimuth_deg`, `slant_range_m`, `gsd_across_m`, `gsd_along_m`; each at most once. `instance_id` and `instance_mask` name the same
layer. `dn` needs the sensor's
`optics.aperture_diameter_mm`.

### Surroundings

What lies outside the image lights the scene and scatters into the view. A run may say what it is:

```yaml
surroundings:
  name: farmland                      # optional, recorded in the product
  reflectance: 0.15                   # a number, or any spectrum source a material takes
```

`reflectance` is a constant, a table, a library spectrum or a class (drawn once from the run
seed). It is taken as flat, open and Lambertian. Without the block, the image's own mean is used
and the run warns that this is poor for small images ([assembly.md](../science/physics/assembly.md)).

**Spectral sampling** follows [ADR-0001](../development/adr/0001-render-decomposition.md). The renderer
computes scene transfer (K_dir for the sun, K_sky for the sky) on a *transfer grid* with step
`transfer_step_nm`, chosen from the smoothness of the material spectra. The at-sensor signal is
assembled and integrated against the band responses on the *spectral grid*, onto which transfer
is interpolated; the atmosphere backend forms its two-way gas terms at its own resolution before
they are sampled there. When `spectral_grid` is omitted it is derived from the sensor: from the
lowest to the highest full band support, with step min(1 nm, narrowest FWHM / 3), on multiples
of the step (counted back from the limit if the last multiple would pass it: 2600 nm for a sensor
whose bands end by then, which every run needs, otherwise 100 000 nm). Sentinel-2A gives
428 to 2321 nm at 1 nm. If the span and the narrowest band together need more than 100 000 grid
points, `run:/spectral_grid` gets one `too_many` issue giving the span, the narrowest band, the
step and the number of points; give the run an explicit `spectral_grid` with a larger step.

**Checks within a run:** a sensor or atmosphere reference has exactly one of `path` and
`preset`; a preset must exist (`reference_not_found` at `/sensor/preset` or
`/atmosphere/preset`, listing the available presets); the grid has `start_nm < stop_nm`, whole
steps (to within 1e-6 of a step) and at most 100 000 wavelengths; `transfer_step_nm` is at least
the grid step; outputs are not repeated.

`noise_estimate` (default `true`) writes an estimate, usually high, of each pixel's sampling noise as truth
layers; the image does not depend on it ([running.md](running.md#sampling-noise)).
`noise_independent: true` (default `false`) draws each of the estimate's four groups of samples
as its own set: the layers then measure the noise instead of overstating it (one pixel's value is
uncertain by about 40 %, and a median reads 0.89 of the true one), and the image is a little
noisier.

---

## Ids, paths and text

**Id rule.** Material, object, band, semantic class and preset ids: 1 to 64 characters of
lowercase ASCII letters, digits, `_` and `-`, starting with a letter (`^[a-z][a-z0-9_-]{0,63}$`).
ASCII only, so look-alike characters (a Cyrillic `а` in `grаss`) cannot create two ids that
print the same.

**Spectrum id rule.** `collection:local_id`: the collection uses lowercase letters, digits and
`_` (up to 64, starting with a letter); the local id is one or more parts separated by `/`, each
using `A-Z a-z 0-9 . _ -`, starting with a letter, digit or `_` and not ending in `.`; no `..`,
no URL; at most 256 characters.

**Path rule.** Mesh files and run references are relative POSIX paths, resolved against the
directory of the document that contains them. Each component uses only `A-Z a-z 0-9 . _ -`,
starts with a letter, digit or `_`, does not end in `.` and is not a Windows device name (`CON`,
`PRN`, `AUX`, `NUL`, `COM0`–`COM9`, `LPT0`–`LPT9`, with or without an extension); at most 1024
characters. Rejected:

| Example | Code |
|---|---|
| `/home/me/car.obj`, `~/car.obj`, `C:/car.obj` | `absolute_path` |
| `https://host/car.obj`, `file:car.obj`, `s3://b/car.obj` | `url_not_allowed` |
| `../car.obj`, `meshes/../../car.obj` | `path_traversal` |
| `meshes\car.obj`, `./car.obj`, `a//b.obj`, `a/`, `.hidden/x.obj`, `a b.obj`, `car.obj.`, `nul.obj`, control or invisible characters | `invalid_path` |

Files are never opened during validation. When a run is loaded with its documents, each
referenced file is opened once, component by component, without following any symbolic link
(a link anywhere in the path is `invalid_path`), non-blocking, and must be a regular file (a
directory or FIFO is `invalid_path`); problems are reported at the referencing path, for example
`run:/sensor/path`. At most 4 MiB + 1 byte of a file is read, however large it is.

Two limits of the file checks. A reference whose letter case differs from the file's real name
(`Scenes/Flat_Site.yaml` for `scenes/flat_site.yaml`, which the default macOS file system opens)
is `path_case_mismatch`, so a bundle that loads on macOS also loads on Linux. And a *hard link*
inside the directory to a file outside it cannot be detected (it is a second name for the same
data, not a link that can be read) and is followed: only symbolic links are refused. Do not load
bundles from a directory you do not control.

**Text rule.** `name` (one line, at most 200 characters) and `description` (at most 4000, newlines
and tabs allowed) may use any language, but must contain at least one visible character (after removing
whitespace, combining marks and the invisible fillers U+115F, U+1160, U+3164, U+FFA0 and U+2800
nothing must be left empty, so `ㅤ`, `⠀` and a lone `◌́` are refused) and may not contain
control, format (zero-width, bidirectional override, BOM), line or paragraph separator,
surrogate, private-use or unassigned characters (which include the noncharacters).

---

## Checks across documents

When a run is loaded with the documents it references (`load_run_bundle`), or the loaded
documents are passed to `validate_run_documents`, these rules apply:

| Code | Error | Warning |
|---|---|---|
| `band_outside_grid` | a band's core support (2⁻⁴; ±1 FWHM for a Gaussian) is not covered by the grid | its full support (2⁻⁹; ±1.5 FWHM Gaussian, ±0.66 FWHM order 8) is not covered |
| `grid_too_coarse` | grid step > FWHM / 2 of the narrowest band | grid step > FWHM / 3 |
| `spectrum_outside_grid` | a tabulated material does not cover the bands' core supports | it does not cover the whole grid |
| `thermal_not_simulated` | a band's full support (2⁻⁹), or the run's `spectral_grid`, ends beyond 2600 nm: the scene's own heat radiation is not simulated yet ([ADR-0007](../development/adr/0007-thermal.md)) | |
| `missing_dependency` | `dn` requested, the sensor has no aperture | |
| `elevation_mismatch` | | scene origin height and atmosphere surface elevation differ by more than 200 m |
| `aerosol_profile_sensitive` | | sensor below 3000 m and `aod_550nm` above 0.3, and no `aerosol_scale_height_m` given: the aerosol scale height can change at-sensor radiance by up to 14 % |

Resolving an atmosphere for a backend (`orss.services.atmosphere.resolve_atmosphere`) adds
`not_honoured` and `approximated` warnings and `unsupported_by_backend` errors; see
[physics/assembly.md](../science/physics/assembly.md).

An omitted grid is derived so that the band rules hold. When a band of a *preset* sensor is not
covered, one more issue at `run:/spectral_grid` says what range is needed, since a preset cannot
be edited. Material classes and library spectra are checked when a catalog is given. Mesh files
are read only for objects that map slots.

---

## Issues

Every problem is an **issue**:

| Field | Meaning |
|---|---|
| `document` | `scene`, `sensor`, `atmosphere` or `run` (empty if the kind is unknown) |
| `source` | Where that document came from: a file path or `preset:<id>` (empty if not known) |
| `path` | JSON Pointer (RFC 6901) to the offending value; `""` is the whole document. A segment (a mapping key) longer than 128 characters is abbreviated to its first 64 characters, `…` and `(N chars)` with its original length N, for example `/objects/kkkk…(400000 chars)/size`; a path longer than 1024 characters drops its middle segments (`…(3 segments omitted)`) |
| `line` | 1-based source line when the document was read from YAML, else `null` |
| `severity` | `error` or `warning`; a document with only warnings is valid |
| `code` | A stable machine-readable code (see `orss.specs.codes.IssueCode`) |
| `message` | What is valid and what was found; at most 1000 characters, a longer one is cut and ends in ` … [truncated]`. Listings of names (defined materials, valid fields, presets) show at most 20 names of at most 64 characters, then `... (N in all)` |
| `value` | The offending value as a JSON scalar; lists and mappings as JSON text; at most 120 characters |

Issues are sorted by document, then path (list indices numerically), then errors before
warnings, then code. At most 1000 are returned; the last then has code `too_many_issues` and
says how many more there were (`at least N` when a check was itself stopped early). Work stops
at the cap: errors past it are counted, not converted. A collection longer than its limit
(`objects` 5000, `materials` 1000, bands 4096, ...) is reported once as `wrong_length` and its
entries are not validated. Every issue is therefore small (at most about 2.4 KB as JSON) and the
whole list at most about 2.5 MB, for any document under the 4 MiB limit. Every text field is
valid UTF-8. Field errors and the rules that
relate fields (references, duplicates, conflicts) are reported in the same pass: a bad angle
does not hide an unknown material.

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
{"document": "scene", "source": "scene.yaml", "path": "/objects/car_1/colour", "line": 11, "severity": "error", "code": "unknown_field", "message": "'colour' is not a field here; valid fields are geometry, transform, material, slots, detail, semantic_class, instance_id, group, seat, level_with, dirt", "value": "red"}
{"document": "scene", "source": "scene.yaml", "path": "/objects/car_1/geometry/size_m", "line": 7, "severity": "error", "code": "wrong_length", "message": "must be a list of exactly 3 numbers [x, y, z]; got 2 items", "value": "[4.5, 1.8]"}
{"document": "scene", "source": "scene.yaml", "path": "/objects/car_1/material", "line": 8, "severity": "error", "code": "unknown_reference", "message": "material 'red_pain' is not in the materials table; defined materials are 'grass', 'red_paint'; did you mean 'red_paint'?", "value": "red_pain"}
{"document": "scene", "source": "scene.yaml", "path": "/sun/solar_zenith_deg", "line": 3, "severity": "error", "code": "out_of_range", "message": "must be at least 0 and less than 90 degrees; got 123.0", "value": 123.0}
```

A warning, across documents:

```json
{"document": "sensor", "source": "sensors/uav.yaml", "path": "/bands/items/1", "line": null, "severity": "warning", "code": "band_outside_grid", "message": "band 'blue' (centre 475 nm, FWHM 30 nm) should be covered from 430 to 520 nm (response down to 2^-9), but the run's spectral grid covers 440 to 1000 nm; widen the run's spectral_grid or omit it to derive one", "value": "blue"}
```

---

## Reading and writing

**YAML is read** with PyYAML's safe parser (libyaml when installed, which is about ten times
faster; both give the same results) and the YAML 1.2 core schema's `null`, `true`/`false` and
float forms, with *decimal integers only*: `no`, `yes`, `on` and `off` are strings; `1e3` is
1000.0; `012` is 12; `0x1F`, `0o17` and `1_000` stay strings (the safe direction); dates and
timestamps are strings (the models parse them). The reader refuses, each with its own code:

| Input | Code |
|---|---|
| More than 4 MiB, or more than 200 000 values (counted before anything is built) | `too_large` |
| Mappings and lists nested more than 32 deep | `too_deep` |
| Anchors (`&a`) and aliases (`*a`) | `alias_not_allowed` |
| Tags other than `!!str` on a scalar (`!!python/...`, `!!binary`, `!!set`, `!custom`) | `tag_not_allowed` |
| The same key twice in one mapping (message names both lines) | `duplicate_key` |
| A list or mapping used as a key | `invalid_key` |
| An integer longer than 30 digits | `number_too_long` |
| An unpaired UTF-16 surrogate, raw or escaped | `invalid_unicode` |
| Several documents in one text, or an empty text | `not_a_document` |
| Anything else that is not YAML, or bytes that are not UTF-8 | `syntax_error` |

Keys are always strings, exactly as written. A merge key `<<` is an ordinary (unknown) key.
JSON gets the same size, value-count, depth, duplicate-key, integer and surrogate checks, with a
single linear pre-scan before parsing. `NaN` and `Infinity` in JSON and `.nan` and `.inf` in
YAML are read as numbers, so the models report them as `not_finite` at their path. A file is
read through one descriptor, at most 4 MiB + 1 byte, and must be a regular file.

**Writing is canonical**: fields in model order, fields equal to their defaults left out, maps
sorted by id, no anchors, strings that another reader might retype (`"yes"`, `"1e3"`, `"null"`)
quoted, lists of numbers in flow style, and floats written with Python's `repr`, so they read
back exactly. Reading a dump and dumping it again gives identical text, and YAML and JSON dumps
read back to equal documents. A [project](projects.md#comments-and-layout) stores the YAML a
person wrote, comments and layout included, and uses this canonical form only to say what the
document means.

---

## Versioning and additive growth

Each document has `schema_version`. Version 0 covers Phase 1 of the
[development plan](../development/DEVELOPMENT_PLAN.md#62-what-is-modelled-by-phase).

Changes that keep every valid version-0 document valid and meaning the same do **not** change
the version:

- a new optional field with a default (for example per-band GSD, or tabulated band responses);
- a new variant in a `type` union (a new BRDF model such as `rpv`, terrain ground, an orbit
  platform, a pushbroom camera, a new atmosphere model);
- a new enum value (a new aerosol type or output product);
- a new issue code.

This is why every choice between kinds of thing is a mapping with a `type` field. Where v0 has
only one kind (`brdf`, `ground`, `platform`, `spectral_grid`), `type` has a default and may be
omitted; where it has several, `type` is required.

A change that would make a valid document invalid or change its meaning (renaming or removing a
field, changing a unit, a default or a convention) increments `schema_version`, and a
**migration** is registered in `orss.services.specs.migrations.MIGRATIONS` under `(kind,
old_version)`: a function from plain data of the old version to plain data of the next. Every
document is migrated to the current version before validation. There are no migrations yet.
Documents for a version this ORSS does not know are rejected with `unsupported_version` rather
than half understood.

### Hashes and new fields

A saved document's `content_hash` is taken over its canonical form, which leaves every field at
its default out, so a new optional field changes no hash. By the same rule a changed default does
not change the `content_hash` of a document that leaves the field out, although the document then
means something else and its input hash changes. The **input hash** of a run and the
**pattern seed** of a surface layer are taken over all fields, defaults included. A field added
after they were fixed therefore carries a mark in its model:

```python
seat: Annotated[Seat | None, Added(NEW_FIELD, neutral=None)] = Field(default=None, ...)
```

It is left out of those hashes while it holds `neutral`, the value that means what a document
without the field meant. If a later version changes the default, `neutral` stays, and the new
default enters the hash. A new required field has no such value and is not marked (on a model
that older documents use it needs a new `schema_version`). A field that changes nothing in the
image (a record of a scene's source) is marked `NOT_IN_IMAGE` and is in neither hash. `tests/specs/test_hashed_fields.py`
fails on an unmarked new field, and `tests/specs/test_pinned_hashes.py` pins the hashes of the
examples and recipes. See `orss.specs.hashing`.

---

## JSON Schema

```bash
orss schema export                 # writes schemas/{scene,sensor,atmosphere,run,material_pack_build_request}.schema.json
orss schema export --out DIR       # somewhere else
orss schema export --check         # writes nothing; exit 1 if any file is missing, stale or extra
```

An unusable output directory (a file, a symbolic link, a read-only directory, a directory named
like a schema file) gives a one-line `error:` and exit code 2. Each file is written to a
temporary file and renamed, so a failure never leaves a half-written schema.

The schemas are JSON Schema 2020-12 in validation mode. Every property has a `title` (a form
label with its unit, such as "Solar zenith (degrees)", "BRDF", "AOD at 550 nm") and a
`description`; enums, bounds, defaults and the `type` discriminator of every union are present.
They also carry the cross-field rules JSON Schema can express: unique outputs, exactly one of
`path` and `preset`, not both surface pressure and elevation, and `origin` required for a `time`
sun. Id-keyed maps use `additionalProperties` with a `propertyNames` pattern. Output is
deterministic byte for byte, and a test fails if the committed files are stale.

The other cross-field and cross-document rules are enforced only by ORSS validation, whose
issues say what to change.

---

## Python API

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

`SpecLoadError` and `SpecValidationError` (both `OrssError`) carry the same `issues` list. The
model base, rules and issue types are in `orss.specs`; the service functions above are in
`orss.services.specs`.

---

## Checking a run before rendering

`orss check <run.yaml>` (services: `orss.services.geometry`) prints what a run will see and
warns about layout mistakes; `--plan plan.png` draws a top-down plan and `--json` prints the
result for programs. Warnings never stop a save or a run, and the exit code is 0 with them.

The summary gives the camera position, the ground point at the image centre, the view angles,
where "up" in the image points, the pixel size on the ground at the centre and its range over
the image, the footprint corners, bands, grids, sun and shadows, outputs and the number of
camera rays (there is no cost estimate yet). The camera is the one the level L1 validation uses,
with north at the top of the image as nearly as the line of sight allows.

| Code | Reported when |
|---|---|
| `camera_inside_object`, `object_above_camera` | The camera is inside an object, or an object reaches its height |
| `below_ground`, `partly_below_ground` | An object is under z = 0; partly means deeper than 2 cm and 2% of its height |
| `coplanar_with_ground` | A plane or flat mesh within 0.5 mm of the ground |
| `floating` | A gap over 10 cm (and 2% of the height) with nothing touching that reaches the ground. `aircraft`, `drone`, `bird`, `cloud` and similar classes are exempt; `tree`, `canopy` and similar are exempt while the gap is at most their height, and `solar`/`pv` panels up to 3 m |
| `objects_overlap` | Solid objects reach into each other by more than 5 cm and 10% of the smaller one's smallest side (25% for a mesh). Touching, stacking, sitting up to 20% into the object below, parts of one group and interlocking vegetation are not reported. The message says which of the two to move (the smaller), which way and how far. A pair with an extruded polygon is judged by shared footprint area (see Extruded polygons) |
| `nothing_in_view`, `out_of_view` | Objects entirely outside the image; scattered copies only when most of their entry is outside. In a scene much larger than the image they are counted, not marked |
| `smaller_than_a_pixel` | An object whose outline is under one pixel |
| `scene_much_larger_than_image`, `scene_much_smaller_than_image` | Objects span over 5 times the footprint's longer side, or under 1/50 of its shorter side |
| `shadow_across_image` | A shadow crosses at least 90% of the image and reaches past it |
| `horizon_in_view`, `sun_below_horizon` | The footprint is unbounded; the image is dark |
| `frame_past_terrain` | Terrain: the camera sees past the ground the elevation file holds |
| `buried_by_slope` | Terrain: the ground under an object rises above its top |
| `steep_terrain` | Terrain: ground round the objects is steeper than 30 degrees |
| `camera_target_off_terrain`, `camera_below_terrain` | Terrain: the elevation file does not cover the point looked at; the camera is not above the ground beneath it |

Occlusion is not considered. Boxes, planes and the footprints of extruded polygons are exact, spheres and upright cylinders are round
where two of them or the camera are concerned, and meshes are their oriented bounding boxes.
Band coverage of the materials is checked with the documents (`spectrum_outside_grid`).
