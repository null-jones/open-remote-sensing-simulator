# A scene from OpenStreetMap

You bring an OpenStreetMap extract of a place; you get a scene of its ground, roads, buildings, trees and car parks, and a spectral image of it.

## Do this first

1. Save an extract of a small area as `area.osm` (for example with **Export** on openstreetmap.org). ORSS downloads nothing.
2. Build the scene. The box is south, west, north, east, in degrees; change it to your area:

<!-- run -->
```python
import json
import pathlib

from orss.osm import read_osm
from orss.services.osm_scene import scene_from_extract

extract = read_osm("area.osm")  # or .osm.pbf, or an Overpass JSON file
built = scene_from_extract(extract, (44.9993, -30.0012, 45.0007, -29.9988), seed=7)
pathlib.Path("scene.json").write_text(json.dumps(built.document))
print(len(built.document["objects"]), "objects from", len(extract.ways), "ways")
print(*built.report, sep="\n")
```

For a made-up hamlet of eight ways in place of a real extract, it prints:

<!-- output -->
```text
32 objects from 8 ways
the bbox reaches past the extract's data, 44.99951 -30.00114 45.00063 -29.99886 (south west north east)
1 of 1 buildings: level height assumed
3 of 3 buildings: roof material assumed
1 of 1 buildings: roof pitch assumed
3 of 3 buildings: roof shape assumed
3 of 3 buildings: wall material assumed
1 of 1 car parks: bay positions assumed
1 of 1 car parks: cars assumed
1 of 1 leisure areas: surface assumed
1 of 1 parking areas: surface assumed
2 of 2 roads and paths: surface assumed
1 of 2 roads and paths: width assumed
way 105: 31 parking bays laid out (as many as fit, along assumed aisles); bays and cars are invented, not mapped
parking bays are of the Dutch size, whatever the country
the terrain is flat: heights of the ground are not read
the wear of the roads (patches, cracks) is invented
unmapped ground is assumed: 1780 m2 paving taken from beside it, 593 m2 commercial yard, 1185 m2 garden; the rest rough grass with bare soil
kerbs and water rims are assumed
assumed roofs built as gables: 1, the rest flat
10 tree(s): species and size assumed (a mapped height or crown is used), and for those not mapped one by one, their number and places
```

The report says what the map did not state and ORSS assumed. Read it.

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

4. Check, without rendering:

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
  extent: east -67.599 to 62.108, north 8.34 to 59.0006, up 0 to 7.03979 m
No geometry problems.
Document warnings (5):
  [unverified_reference] scene/materials/aggregate/reflectance/spectrum_ids: library spectrum ids cannot be checked without a material pack, so they may not exist; check the run with a pack, or bind a material class {type: class, class: ...}
  [unverified_reference] scene/materials/asphalt/reflectance/spectrum_ids: library spectrum ids cannot be checked without a material pack, so they may not exist; check the run with a pack, or bind a material class {type: class, class: ...}
  [unverified_reference] scene/materials/concrete_paver/reflectance/spectrum_ids: library spectrum ids cannot be checked without a material pack, so they may not exist; check the run with a pack, or bind a material class {type: class, class: ...}
  [unverified_reference] scene/materials/concrete_tile_r006/reflectance/spectrum_ids: library spectrum ids cannot be checked without a material pack, so they may not exist; check the run with a pack, or bind a material class {type: class, class: ...}
  [unverified_reference] scene/materials/metal_light/reflectance/spectrum_ids: library spectrum ids cannot be checked without a material pack, so they may not exist; check the run with a pack, or bind a material class {type: class, class: ...}
```

These warnings go away when the spectra are there.

5. Render a small picture. The materials are measured spectra, so set `ORSS_OPENSPECLIB_DIR` ([getting the spectra](getting-started.md#2-get-the-spectra)):

```bash
orss run run.yaml --preview -o out
```

Open `out/quicklook.png`. In a checkout, `orss` is `mise exec -- uv run orss`.

For the made-up hamlet it looks like this:

![A simulated view from above: two small houses with gardens, a large flat building with parked cars, a road, a patch of grass and a pond](../images/osm-hamlet.png)

## Credit OpenStreetMap

The data is © OpenStreetMap contributors, under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Say so wherever you show or share what is made from it. The scene records the source, licence and extract time, and the run's products carry the credit. What the licence asks of your own product is for you to decide ([ADR-0003](../development/adr/0003-georeferencing-and-terrain.md), section 7).

## What is built, and what is not

Everything the map does not say is assumed, and the report names it (`services/osm_scene/assumptions.py` holds each value with its basis).

**From the map**

- The flat ground, painted: land use, parks, paved and green areas, water, pavements, paths and roads.
- Buildings. A house with no mapped roof shape gets a gable (`pitched_roofs`); other roofs are flat.
- Hedges, mapped trees, tree rows and street lamps.
- Parking areas, with bays limited by `capacity` and turned by `orientation`.

**Invented**

- Ground the map says nothing about: paving, yard, garden or rough grass, after what is near (`unmapped_ground`).
- Trees in woods and gardens.
- Road wear, kerbs, the rim of water, the joints and grime of metal roofs.
- Parking bays (Dutch sizes), their lines, the cars (`occupancy`, default half) and their stains. Rows stand against a hedge, wall, kerb or car park edge along the aisle. Vehicle models come from the asset library given to the builder, else boxes.
- With `assume_planting`, a strip between rows of bays that touch back to back.

**Not built yet**

- Walls, fences and other standing things, which are counted. Tunnels are left out.
- A command or a Studio button: Python only for now.

A car, stem or hedge does not stand on a building, water, a road, a path or a pavement (mapped trees and lamps may stand on a pavement). What the map places there is left out and reported. A car across the edge of the box stays whole, like a building.

**Size.** The practical limit is about 0.5 km across for a dense place. A larger box gives up detail and says so, or is refused: first fine detail of the ground, then all the assumed trees at once, the pitched roofs, element ids and building outlines. About 3 500 plain houses fit one scene.

## Reading extracts

`read_osm` accepts OSM XML, Overpass JSON (`out body`, `out geom` or `out center`) and PBF. Missing nodes and relation members are kept and counted by `extract.report()`; nothing is filled in. For complete areas in Overpass, query with `out geom;` or `(._;>;); out body;`.

The files are treated as untrusted: there are size and count limits (file size 256 MiB, 2 million elements; see `orss.osm.limits`). Escape tag text before you show it, and never use it in file names. Cut a large area down first, for example with `osmium extract`.

OSM XML has been read from one real extract. PBF has not been read from a file that other software wrote, and Overpass JSON not from a real reply.
