# A scene from OpenStreetMap

**At the end:** you have the roads and buildings of a real place as a scene, with the credit the map asks for.

![A village seen from above: brick houses with pitched roofs along two streets, parked cars and trees](../images/village.webp)

*A made-up village in OpenStreetMap's format, simulated, 17 cm pixels ([credits](../images/CREDITS.md)).*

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
320 objects from 8 ways
the bbox reaches past the extract's data, 44.99951 -30.00114 45.00063 -29.99886 (south west north east)
assumed for buildings: level height (1 of 1), roof material (3 of 3), roof pitch (1 of 1), roof shape (3 of 3) and 1 more
assumed elsewhere: car parks bay positions (1 of 1), car parks cars (1 of 1), leisure areas surface (1 of 1), parking areas surface (1 of 1) and 2 more
houses built flat, as a pitched roof does not fit them: 1 too narrow or too deep
unmapped ground is assumed: 1174 m2 paving taken from beside it, 593 m2 commercial yard, 1791 m2 garden; the rest rough grass with bare soil; plants in gardens and streets are assumed
invented on 2 houses: 63 windows, 2 doors, 1 chimney; none are mapped
painted render on 2 house(s) has a hand-drawn spectrum, not a measured one
-v lists all 27 lines
Credit © OpenStreetMap contributors (ODbL 1.0, https://opendatacommons.org/licenses/odbl/1-0/) wherever you show or share what is made from it.
note: 14 3D models of this scene are not here (91.5 MB to download); `orss data get models --scene scene.json` gets them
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

## In the Studio

**A place**, on the start page or in [Set up](studio.md):

1. Choose or drop a map file (OSM XML, PBF or Overpass JSON, up to 256 MB).
2. Find the place by a street's name, or zoom and drag the plan.
3. Move and size the box (100 to 600 m).
4. **Make scene**, then **Simulate**.

## The scene of a place, in a project

A map file of a project becomes a scene and a run, without the network:

| Step | Python | HTTP API | Studio | Command line, MCP |
|---|---|---|---|---|
| Put a map file into the project | `keep_map` | the upload routes | yes | no |
| Preview a box before building | `summarise_place` | the box route | yes | no |
| Build the scene and run | `make_place_scene`, or `start_place_scene` as a job | the job `scene.from_map` | yes | no |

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
- **Time** is a range: 5 to 6 s for a 300 m box of a town, 34 to 43 s for a full 600 m one, plus a large map's reading. Submitting a job does not read the map, so the figure it gives is by the box's area and the file's size alone ("at most about"). Past a minute the summary names a quicker box.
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
- Buildings. Each building that reaches the ground has `seat: plinth`, so that on [terrain](terrain.md) it stands level with a plinth down the slope.
- A house's mapped roof shape and material, wall material and levels.
- Hedges, mapped trees, tree rows and street lamps.
- Parking areas, with bays limited by `capacity` and turned by `orientation`.

**Invented**

- Ground the map says nothing about: paving, yard, garden or rough grass, after what is near (`unmapped_ground`).
- [Trees, shrubs and gardens](../science/research/urban-greenery.md).
- Roof shapes, windows, doors, chimneys and wall colours of houses.
- Road wear, kerbs, the rim of water, the joints and grime of metal roofs.
- [Surface spectra](../science/paving-survey.md).
- Parking bays (Dutch sizes), their lines, the cars (`occupancy`, default half) and their stains. Rows stand against a hedge, wall, kerb or car park edge along the aisle. Vehicle and plant models are the published 3D models, with those of your own library (`ORSS_ASSET_LIBRARY`) over them; with `ORSS_PUBLISHED_MODELS=off` and no library of your own, cars are boxes.
- With `assume_planting`, a strip between rows of bays that touch back to back.

<details markdown="1">
<summary>Plants and grass by season and care</summary>

The library's trees are small (street trees 4.7 to 7 m). Deciduous trees are bare from November to March north of 35° N, and from May to September south of 35° S. A large box gets assumed plants in steps: woods first, then street trees, gardens, front hedges and the shrubs under woods.

Each mapped area of grass draws its own state, green, mixed or dry, from the latitude, the month, the climate and how it is kept ([the rule](../science/physics/grass-by-season.md)); the scene's description says what was assumed. `month` (`--month`: 1 to 12, unset is early summer), `climate` (`--climate`: forest, grassland, desert) and `grass` (`--grass`: green, mixed or dry everywhere) change it. Gardens and rough ground take the likeliest state for the place and month.

</details>

### Buildings

`buildings: detailed` (the default, `--buildings`) gives [houses](specs.md#houses-of-map-scenes) roofs and facades; `plain` builds flat or gabled boxes. Windows are dark and matt unless `glass_windows` (`--glass-windows`) is set: that needs more samples and renders in Python, which is slower.

**Not built yet**

- Walls, fences and other standing things, which are counted. Tunnels are left out.
- An MCP tool or a command for the scene of a place in a project.

A car, stem or hedge does not stand on a building, water, a road, a path or a pavement (mapped trees and lamps may stand on a pavement). What the map places there is left out and reported. A car across the edge of the box stays whole, like a building.

**Size.** The practical limit is about 0.5 km across for a dense place. A larger box gives up detail and says so, or is refused: first fine detail of the ground, then assumed plants in steps, the pitched roofs, element ids and building outlines. About 3 500 plain houses fit one scene.

<details markdown="1">
<summary>Reading extracts</summary>

## Reading extracts

`read_osm` accepts OSM XML, Overpass JSON (`out body`, `out geom` or `out center`) and PBF. Missing nodes and relation members are kept and counted by `extract.report()`; nothing is filled in. For complete areas in Overpass, query with `out geom;` or `(._;>;); out body;`.

The files are treated as untrusted: there are size and count limits (file size 256 MiB, 1 million elements; reading takes up to about 1.2 GiB; see `orss.osm.limits`). Escape tag text before you show it, and never use it in file names. Cut a large area down first, for example with `osmium extract`.

OSM XML has been read from one real extract. PBF has not been read from a file that other software wrote, and Overpass JSON not from a real reply.

</details>

**Next:** [Terrain from an elevation file](terrain.md)
