# A scene from OpenStreetMap

You bring an OpenStreetMap extract of a place; you get a scene of its ground, roads and buildings, and a spectral image of it.

## Do this first

1. Save an extract of a small area as `area.osm` (for example with **Export** on openstreetmap.org). ORSS downloads nothing.
2. Build the scene. The box is south, west, north, east, in degrees; change it to your area:

<!-- run -->
```bash
orss scene new osm area.osm --bbox 44.9993,-30.0012,45.0007,-29.9988 --seed 7 -o scene.json
```

<!-- output -->
```text
3 objects from 8 ways
the bbox reaches past the extract's data, 44.99951 -30.00114 45.00063 -29.99886 (south west north east)
assumed for buildings: level height (1 of 1), roof material (3 of 3), wall material (3 of 3)
assumed elsewhere: leisure areas surface (1 of 1), parking areas surface (1 of 1), roads and paths surface (2 of 2), roads and paths width (1 of 2)
unmapped ground within 15 m of 2 parking area(s) and commercial building(s) is assumed paved
-v lists all 9 lines
Credit © OpenStreetMap contributors (ODbL 1.0, https://opendatacommons.org/licenses/odbl/1-0/) wherever you show or share what is made from it.
```

The report says what the map did not state and ORSS assumed, and how much that is mapped is not drawn. Read it; `-v` lists every item. The last line is the credit you owe (see below).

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
Objects: 3 (3 in view, 0 partly, 0 out of view)
  extent: east -60.097 to 62.108, north 12.002 to 33.996, up 0 to 7 m
No geometry problems.
Document warnings (1):
  [unverified_reference] scene/materials/concrete_paver/reflectance/spectrum_ids: library spectrum ids cannot be checked without a material pack, so they may not exist; check the run with a pack, or bind a material class {type: class, class: ...}
```

The warning goes away when the spectra are there.

5. Render a small picture. The materials are measured spectra, so set `ORSS_OPENSPECLIB_DIR` ([getting the spectra](getting-started.md#2-get-the-spectra)):

```bash
orss run run.yaml --preview -o out
```

Open `out/quicklook.png`. In a checkout, `orss` is `mise exec -- uv run orss`.

For the made-up hamlet it looks like this:

![A simulated view from above: two small houses, a large flat building with a car park, a road, a patch of grass and a pond](../images/osm-hamlet.png)

## Credit OpenStreetMap

The data is © OpenStreetMap contributors, under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Say so wherever you show or share what is made from it. The scene records the source, licence and extract time, and the run's products carry the credit. What the licence asks of your own product is for you to decide ([ADR-0003](../development/adr/0003-georeferencing-and-terrain.md), section 7).

## What is built, and what is not

- The ground is flat and painted: land use, parks, paved and green areas, water, pavements, paths and roads with wear.
- Buildings are flat-roofed solids. Where the map gives no height, level count or material, one is assumed and reported; `BuilderOptions` changes widths and heights.
- Trees, hedges, walls, fences, standing things and car parks are read but not built yet. Tunnels are left out.
- No Studio button, HTTP route or MCP tool builds the scene yet; the command does.
- About 3 500 plain houses fit one scene. A larger box gives up detail and says so, or is refused.

## Reading extracts

`read_osm` accepts OSM XML, Overpass JSON (`out body`, `out geom` or `out center`) and PBF. Missing nodes and relation members are kept and counted by `extract.report()`; nothing is filled in. For complete areas in Overpass, query with `out geom;` or `(._;>;); out body;`.

The files are treated as untrusted: there are size and count limits (file size 256 MiB, 2 million elements; see `orss.osm.limits`). Escape tag text before you show it, and never use it in file names. Cut a large area down first, for example with `osmium extract`.

OSM XML has been read from one real extract. PBF has not been read from a file that other software wrote, and Overpass JSON not from a real reply.
