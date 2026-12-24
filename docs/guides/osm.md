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

A map file of a project becomes a scene and a run. No network is used. Not every step is in every interface yet:

| Step | Python | HTTP API | Command line, MCP, Studio |
|---|---|---|---|
| Put a map file into the project | `keep_map` | no | no |
| Preview a box before building | `summarise_place` | no | no |
| Build the scene and run | `make_place_scene`, or `start_place_scene` as a job | the job `scene.from_map` | no |

So over HTTP, the map has to be put into the project from Python first. (`orss scene new osm`, above, writes a scene file from an extract; it is not this.)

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

- **The box:** four corners (`south_deg` and so on) or a centre with `width_m` and `height_m`; 300 m a side unless said, 100 to 600 m. `box.shrunk()` makes a smaller one.
- **The summary** counts what the box holds and says how long building may take, without building.
- **Time** is a range: 5 to 6 s for a 300 m box of a town, 34 to 43 s for a full 600 m one. Submitting a job does not read the map, so the figure it gives is by the box's area and the file's size alone ("at most about"). Past a minute the summary names a quicker box.
- **The same scene:** the same input gives the same bytes; `provenance.build` records it.
- **All or nothing:** a job that fails or is cancelled leaves nothing; a killed one is undone when the project is next opened or checked. A name that is taken needs `replace: true`, which adds a revision.
- **The run** looks down at 10:30 on 21 June (December in the south) with a drone camera, at the part with the most mapped buildings, then other mapped things, then roads and water, avoiding one that a single building fills. It is at least 150 m across; `sensor_altitude_m` changes the height. See `result.camera`, `simplified` and `warnings`.
- **3D models** not fetched are counted in `models_missing`. With none, there are no cars and trees are simple shapes (`orss data get models`).

As a job: `start_place_scene(runner, PlaceParameters(...), project=slug)`, with progress and cancel.

## Credit OpenStreetMap

The data is © OpenStreetMap contributors, under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Say so wherever you show or share what is made from it. The scene records the source, licence and extract time, and the run's products carry the credit. What the licence asks of your own product is for you to decide ([ADR-0003](../development/adr/0003-georeferencing-and-terrain.md), section 7).

## What is built, and what is not

Everything the map does not say is assumed, and the report names it (`services/osm_scene/assumptions.py` holds each value with its basis).

**From the map**

- The flat ground, painted: land use, parks, paved and green areas, water, pavements, paths and roads.
- Buildings, as below. Each building that reaches the ground has `seat: plinth`, so that on [terrain](terrain.md) it stands level with a plinth down the slope.
- A mapped `roof:shape` of `gabled`, `hipped` or `flat` on a house, `roof:material` (`slate` included), `building:material` and `building:levels`.
- Hedges, mapped trees, tree rows and street lamps.
- Parking areas, with bays limited by `capacity` and turned by `orientation`.

**Invented**

- Ground the map says nothing about: paving, yard, garden or rough grass, after what is near (`unmapped_ground`).
- Trees in woods and gardens.
- Of houses: the roof shape, windows, doors, chimneys, roof windows and wall colours the map does not give (see [Buildings](#buildings)).
- Road wear, kerbs, the rim of water, the joints and grime of metal roofs.
- Parking bays (Dutch sizes), their lines, the cars (`occupancy`, default half) and their stains. Rows stand against a hedge, wall, kerb or car park edge along the aisle. Vehicle and plant models are the published 3D models, with those of your own library (`ORSS_ASSET_LIBRARY`) over them; with `ORSS_PUBLISHED_MODELS=off` and no library of your own, cars are boxes.
- With `assume_planting`, a strip between rows of bays that touch back to back.

### Buildings

The option `buildings` is `detailed` (the default) or `plain`: `orss scene new osm --buildings plain`, or `options: {buildings: plain}` in Python and the job.

`detailed` builds a house (a house value, or `building=yes` of 40 to 1000 m²) as one object with a [roof and facade](specs.md#roofs-and-facades):

- **Roof:** where the map says nothing, 70 % gabled, 25 % hipped and 5 % flat (guesses); a row of joined houses draws once. A roof fits an outline that fills 95 % of its rectangle and is 4.5 to 14 m deep. Else the house is flat, and the report says why.
- **Walls:** three colours of brick (measured), painted render (`illustrative_render`, hand drawn) and some timber. Garages and sheds get one door and no windows. Party walls are blank, and the door faces the nearest mapped road.
- **Chimneys and roof windows** on about half and a third of houses; left out at a `pixel_m` of 5 m or more.
- **Slate** is drawn with a slate-grey concrete tile: the material pack has no slate yet.

`plain` builds flat or gabled boxes. Other buildings are the same in both. A scene over its limits gives up chimneys and roof windows, then windows and doors, then pitched roofs. Glass keeps a render on the Python tracer.

**Not built yet**

- Walls, fences and other standing things, which are counted. Tunnels are left out.
- A Studio page, an MCP tool or a command for the scene of a place (see the table above).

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
