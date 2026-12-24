# A scene from OpenStreetMap

**At the end:** you have the roads and buildings of a real place as a scene, with the credit the map asks for.

![A simulated view from above of a made-up hamlet: two small houses with gardens, a large flat building with parked cars, a road, a patch of grass and a pond](../images/osm-hamlet.png)

You bring an extract of OpenStreetMap, a file cut from the free world map. ORSS builds its ground, roads, buildings, trees and car parks.

## Do this first

1. Save an extract of a small area as `area.osm` (for example with **Export** on openstreetmap.org). ORSS does not download maps.
2. Build the scene. The box is south, west, north, east, in degrees; change it to your area:

<!-- run -->
```bash
orss scene new osm area.osm --bbox 44.9993,-30.0012,45.0007,-29.9988 --seed 7 -o scene.json
```

<!-- output -->
```text
32 objects from 8 ways
the bbox reaches past the extract's data, 44.99951 -30.00114 45.00063 -29.99886 (south west north east)
assumed for buildings: level height (1 of 1), roof material (3 of 3), roof pitch (1 of 1), roof shape (3 of 3) and 1 more
assumed elsewhere: car parks bay positions (1 of 1), car parks cars (1 of 1), leisure areas surface (1 of 1), parking areas surface (1 of 1) and 2 more
unmapped ground is assumed: 1780 m2 paving taken from beside it, 593 m2 commercial yard, 1185 m2 garden; the rest rough grass with bare soil
-v lists all 20 lines
Credit © OpenStreetMap contributors (ODbL 1.0, https://opendatacommons.org/licenses/odbl/1-0/) wherever you show or share what is made from it.
note: 12 3D models of this scene are not here (79.3 MB to download); `orss data get models --scene scene.json` gets them
```

The report says what the map did not state and ORSS assumed, and how much that is mapped is not drawn. Read it; `-v` lists every item. The credit line is what you owe (see below). The last line says which of the published 3D models (cars, trees) the scene still needs; step 4 gets them.

`-o` takes `.json` or `.yaml`; an existing file is replaced only with `--overwrite`. The extract may be OSM XML, `.osm.pbf` or Overpass JSON. A box outside the extract is refused, and `--allow-empty` writes bare ground where nothing is mapped. To change widths and heights (`BuilderOptions`), call `orss.services.osm_scene.scene_from_extract` from Python.

3. Copy [`examples/sensors/aerial_rgbn.yaml`](../../examples/sensors/aerial_rgbn.yaml) to `sensor.yaml`, and save this as `run.yaml`:

<!-- file: run.yaml -->
```yaml
kind: run
schema_version: 0
scene: {path: scene.json}
sensor: {path: sensor.yaml}
atmosphere: {preset: midlatitude_summer_clear}
seed: 1
```

4. Get the 3D models the scene draws (step 2 said how large). The command lists them with their authors and licences and asks before it downloads:

<!-- models -->
```bash
orss data get models --scene scene.json
```

Without a network, build the scene with simple box cars and no plants instead: run step 2 again with `ORSS_PUBLISHED_MODELS=off` before the command and `--overwrite` after it.

5. Check, without rendering:

<!-- run -->
```bash
orss check run.yaml
```

<!-- output -->
```text
Summary (east, north, up in metres; azimuths clockwise from north)
  camera: (0, 0, 500), view zenith 0 deg, from azimuth 0 deg, range 500 m
  image centre on the ground: (0, 0)
  image: 640 x 480 pixels; top points to azimuth 0.0, right to 90.0
  pixel on the ground (left-right x top-bottom): centre 0.3409 x 0.3409 m, from 0.3409 x 0.3409 m to 0.3409 x 0.3409 m
  footprint: top-left (-109.091, 81.818), top-right (109.091, 81.818), bottom-right (109.091, -81.818), bottom-left (-109.091, -81.818)
  bands: 4, centres 475 to 840 nm, FWHM 30 to 40 nm
  spectral grid: 430 to 900 nm, step 1 nm (471 points)
  transfer grid: 430 to 900 nm, step 5 nm (95 points)
  sun: zenith 40, azimuth 160; shadows fall towards azimuth 340, 0.839 m per metre of height
  outputs: radiance
  size: 64 samples per pixel, 1.97e+07 camera rays (no cost estimate yet)
Objects: 29 (29 in view, 0 partly, 0 out of view)
  extent: east -68.6349 to 62.108, north 7.45225 to 58.9687, up 0 to 7.03979 m
  note: meshes are judged by their oriented bounding box, so approximately
No geometry problems.
Document warnings (6):
  [unverified_reference] scene/materials/aggregate/reflectance/spectrum_ids: library spectrum ids cannot be checked without a material pack, so they may not exist; check the run with a pack, or bind a material class {type: class, class: ...}
  [unverified_reference] scene/materials/asphalt/reflectance/spectrum_ids: library spectrum ids cannot be checked without a material pack, so they may not exist; check the run with a pack, or bind a material class {type: class, class: ...}
  [unverified_reference] scene/materials/concrete_paver/reflectance/spectrum_ids: library spectrum ids cannot be checked without a material pack, so they may not exist; check the run with a pack, or bind a material class {type: class, class: ...}
  [unverified_reference] scene/materials/concrete_tile_r006/reflectance/spectrum_ids: library spectrum ids cannot be checked without a material pack, so they may not exist; check the run with a pack, or bind a material class {type: class, class: ...}
  [unverified_reference] scene/materials/metal_light/reflectance/spectrum_ids: library spectrum ids cannot be checked without a material pack, so they may not exist; check the run with a pack, or bind a material class {type: class, class: ...}
  [unverified_reference] scene/materials/plant_leaves/reflectance/spectrum_ids: library spectrum ids cannot be checked without a material pack, so they may not exist; check the run with a pack, or bind a material class {type: class, class: ...}
```

These warnings go away when the spectra are there.

6. Render a small picture. The materials are measured spectra, so get them first with `orss data get` ([data](data.md)):

```bash
orss run run.yaml --preview -o out
```

Open `out/quicklook.png`. In a checkout, `orss` is `mise exec -- uv run orss`.

The run also writes `out/quicklook.tif`, which [opens in QGIS](products.md#open-the-image-in-qgis)
over a map of the same place.

## The scene of a place, in a project

From Python, or as the job `scene.from_map`, a map file of a project becomes a scene and a run in that project. There is no Studio button or command for it yet. Nothing is downloaded and no network is used.

<!-- run -->
```python
from orss.services.place_job import PlaceParameters, make_place_scene
from orss.services.place_map import PlaceBox, keep_map, summarise_place
from orss.services.projects import create_project

create_project("town", "town")
kept = keep_map("town", "area.osm")  # a copy in documents/scenes/maps, named by its hash
box = PlaceBox(latitude_deg=45.0, longitude_deg=-30.0, width_m=200, height_m=200)
print(summarise_place("town", kept.name, box).counts)  # nothing is built
result = make_place_scene("town", PlaceParameters(map=kept.name, box=box, seed=7))
print(result.objects, f"{result.heights_guessed} of {result.buildings} heights guessed")
```

- **The box** is given by its corners (`south_deg`, `west_deg`, `north_deg`, `east_deg`) or its centre with `width_m` and `height_m`. It is 300 m a side unless said, 100 m at least and 600 m at most. `box.shrunk()` is 0.7 of each side round the same middle, for a box that is too full.
- **The summary** counts what the box holds, how many building heights the map does not give, the outlines, and how long building may take, without building a scene.
- **Time** is a range. The summary works it out from what the box holds: a 300 m box of a town took 5 to 6 s and a full 600 m box 34 to 43 s on a busy laptop. Submitting a job never reads the map, so its estimate comes from the box's area and the file's size only, and is wider. When an upper end passes a minute, the warning names a box that would take under 30 s. The job reads the map first, and refuses a box or a file that asks too much (`orss.osm.limits`).
- **The same scene.** The scene records the map file's SHA-256, the box, seed, options and the ORSS version (`provenance.build`). The same input gives the same bytes.
- **All or nothing.** If the job fails or is cancelled, the project is left as it was. If its process is killed, what it had written is taken back at the next attempt, or when the project is opened or checked; what anyone else saved meanwhile is left. A scene or run of the same name is not overwritten; `replace: true` adds a revision of both.
- **The run** looks straight down on 21 June (21 December south of the equator) at 10:30 local solar time, with the drone camera `uav_multispectral`. Of all the places it could look at, it takes the one whose picture holds the most mapped buildings, then the most other mapped things, then the most road and water; the nearest to the middle where several are equal. Assumed grass and trees do not count. The camera is high enough for the picture to be at least 150 m across, or half the box's longer side, and to clear the tallest building. `sensor_altitude_m` sets another height. `result.camera` says what was chosen, `result.simplified` what was given up to fit the limits of a scene, and `result.warnings` what saving warned of.
- **3D models** not fetched yet are counted in the result (`models_missing`). With none to choose from, no cars are placed, trees and street lamps are simple shapes, and `result.models_note` and the scene's description say so; `orss data get models` gets them.

As a job: `start_place_scene(runner, PlaceParameters(...), project=slug)`, with progress and cancel.

## Credit OpenStreetMap

The data is © OpenStreetMap contributors, under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Say so wherever you show or share what is made from it. The scene records the source, licence and extract time, and the run's products carry the credit. What the licence asks of your own product is for you to decide ([ADR-0003](../development/adr/0003-georeferencing-and-terrain.md), section 7).

## What is built, and what is not

Everything the map does not say is assumed, and the report names it (`services/osm_scene/assumptions.py` holds each value with its basis).

**From the map**

- The flat ground, painted: land use, parks, paved and green areas, water, pavements, paths and roads.
- Buildings. A house with no mapped roof shape gets a gable (`pitched_roofs`); other roofs are flat. Each building that reaches the ground has `seat: plinth`, so that on [terrain](terrain.md) it stands level with a plinth down the slope.
- Hedges, mapped trees, tree rows and street lamps.
- Parking areas, with bays limited by `capacity` and turned by `orientation`.

**Invented**

- Ground the map says nothing about: paving, yard, garden or rough grass, after what is near (`unmapped_ground`).
- Trees in woods and gardens.
- Road wear, kerbs, the rim of water, the joints and grime of metal roofs.
- Parking bays (Dutch sizes), their lines, the cars (`occupancy`, default half) and their stains. Rows stand against a hedge, wall, kerb or car park edge along the aisle. Vehicle and plant models are the published 3D models, with those of your own library (`ORSS_ASSET_LIBRARY`) over them; with `ORSS_PUBLISHED_MODELS=off` and no library of your own, cars are boxes.
- With `assume_planting`, a strip between rows of bays that touch back to back.

**Not built yet**

- Walls, fences and other standing things, which are counted. Tunnels are left out.
- A Studio button, an MCP tool, or a command for the scene of a place: the command writes a scene file, and Python and the job build one in a project.

A car, stem or hedge does not stand on a building, water, a road, a path or a pavement (mapped trees and lamps may stand on a pavement). What the map places there is left out and reported. A car across the edge of the box stays whole, like a building.

**Size.** The practical limit is about 0.5 km across for a dense place. A larger box gives up detail and says so, or is refused: first fine detail of the ground, then all the assumed trees at once, the pitched roofs, element ids and building outlines. About 3 500 plain houses fit one scene.

<details markdown="1">
<summary>Reading extracts</summary>

## Reading extracts

`read_osm` accepts OSM XML, Overpass JSON (`out body`, `out geom` or `out center`) and PBF. Missing nodes and relation members are kept and counted by `extract.report()`; nothing is filled in. For complete areas in Overpass, query with `out geom;` or `(._;>;); out body;`.

The files are treated as untrusted: there are size and count limits (file size 256 MiB, 2 million elements; see `orss.osm.limits`). Escape tag text before you show it, and never use it in file names. Cut a large area down first, for example with `osmium extract`.

OSM XML has been read from one real extract. PBF has not been read from a file that other software wrote, and Overpass JSON not from a real reply.

</details>

**Next:** [Terrain from an elevation file](terrain.md)
