# A scene on real terrain

**At the end:** you have a scene whose ground follows an elevation file of a place.

![A simulated view from above of a made-up grassy hill with a low sun from the west-south-west: its far side in shadow, and a small white building with its shadow](../images/terrain-hill.png)

You bring the elevation file. The hills shade and slope in the picture as they do there.

## From a file to a picture

You need an elevation file that covers your place: a GeoTIFF, for example a USGS 3DEP or Copernicus GLO-30 tile. ORSS does not download it. Call it `dem.tif` here.

1. Take the ground you want out of it. Say where (latitude, longitude in degrees) and how large (metres, east-west by north-south):

<!-- run -->
```bash
orss scene new terrain dem.tif --centre 45.0,-30.0 --size-m 300x220 --unit m --vertical-datum EGM2008 --credit "a made-up hill" -o scene.yaml
```

This writes `scene.yaml` and, beside it, the terrain file it reads. It prints the extent, the lowest and highest ground, the steepest slope, how far apart the file's posts are, the credit line, and the sensor height that sees all of the area with this camera. A camera that stays at its own 500 m sees about 220 by 165 m, which of a large area is a small patch.

| If | Give |
|---|---|
| the file does not name its height unit or datum | `--unit m` and `--vertical-datum` (3DEP: `NAVD88`; GLO-30: `EGM2008`) |
| you have a box, not a centre | `--box south,west,north,east` instead of `--centre` and `--size-m` |
| you have a scene already | `--into scene.yaml` instead of `-o` |
| posts are missing | `--fill-holes-m 100` |

Lowest, highest and steepest are of the file's own posts. A large area is thinned in the render, and the report says so. Heights are metres above the file's vertical datum. In the scene, x is east and y north of the centre, and an object's height is above the ground under it. A refusal names what to change, and everything that is missing at once.

2. Copy [`examples/sensors/aerial_rgbn.yaml`](../../examples/sensors/aerial_rgbn.yaml) to `sensor.yaml`, and save this as `run.yaml`:

<!-- file: run.yaml -->
```yaml
kind: run
schema_version: 0
scene: {path: scene.yaml}
sensor: {path: sensor.yaml}
atmosphere: {preset: midlatitude_summer_clear}
seed: 1
acquisition: {sensor_altitude_m: 770}   # step 1 prints the height that sees your whole area
```

3. Check, then render a small picture:

<!-- run -->
```bash
orss check run.yaml
```

```bash
orss run run.yaml --preview -o out
```

Open `out/quicklook.png`. In a checkout, `orss` is `mise exec -- uv run orss`. The new scene's ground is a flat grey (reflectance 0.2) and its sun is a placeholder: change them in `scene.yaml`, or give `--ground-class surface.lawn` for a measured spectrum ([`orss data get`](data.md)).

Over HTTP (`POST /api/v1/projects/{slug}/terrain`) and MCP (`import_terrain`) it is the same, with the elevation file copied into the project's folder (the one that holds `project.yaml`) first. The Studio's plan view shows the relief with contour lines.

## By hand, with things on the ground

1. Put the file in a folder as `dem.tif` and get its hash, so that a run is tied to exactly this file:

   ```bash
   shasum -a 256 dem.tif      # sha256sum on Linux
   ```

2. Save this as `scene.yaml`. Set `origin` to a point inside the file, `sha256` to the hash (from step 1), and `vertical_datum` and `credit` to your provider's. USGS 3DEP is `NAVD88` and `usgs-3dep`; Copernicus GLO-30 is `EGM2008` and `copernicus-glo-30`.

<!-- file: scene.yaml -->
```yaml
kind: scene
schema_version: 0
origin: {latitude_deg: 45.0, longitude_deg: -30.0}
sun: {type: angles, solar_zenith_deg: 60, solar_azimuth_deg: 250}
ground:
  type: terrain
  material: grass
  elevation:
    path: dem.tif
    sha256: <the hash from step 1>
    vertical_datum: EGM2008
    unit: m
    credit: a made-up hill
materials:
  grass: {reflectance: {type: class, class: surface.lawn}}
  roof: {reflectance: 0.35}
objects:
  hut:
    geometry: {type: box, size_m: [12, 8, 5]}
    transform: {translation_m: [75, -40, 2.5]}   # z: half its height above the ground under it
    material: roof
    semantic_class: building
    instance_id: 1
    seat: plinth     # level on a plinth; a solid that only stands there is cut into the slope
```

3. Check, without rendering, with the same `run.yaml`:

<!-- run -->
```bash
orss check run.yaml
```

For a made-up 45 m hill in place of a real file, it prints:

<!-- output -->
```text
Summary (east, north, up in metres; azimuths clockwise from north)
  camera: (0, 0, 770), view zenith 0 deg, from azimuth 0 deg, range 770 m
  image centre on the ground: (0, 0)
  image: 640 x 480 pixels; top points to azimuth 0.0, right to 90.0
  pixel on the ground (left-right x top-bottom): centre 0.525 x 0.525 m, from 0.525 x 0.525 m to 0.548 x 0.5496 m
  footprint: top-left (-175.183, 131.387), top-right (175.183, 131.387), bottom-right (175.183, -131.387), bottom-left (-175.183, -131.387)
  bands: 4, centres 475 to 840 nm, FWHM 30 to 40 nm
  spectral grid: 430 to 900 nm, step 1 nm (471 points)
  transfer grid: 430 to 900 nm, step 5 nm (95 points)
  air: profile midlatitude_summer sets the surface pressure where none is given, and with a gas table the gas temperatures, pressures, gas heights and default columns; water vapour 2.92 cm (of the profile), ozone 332 DU (of the profile) above sea level, less over high ground
  sun: zenith 60, azimuth 250; shadows fall towards azimuth 70, 1.732 m per metre of height
  outputs: radiance
  size: 64 samples per pixel, 1.97e+07 camera rays (no cost estimate yet)
Objects: 1 (1 in view, 0 partly, 0 out of view)
  extent: east 69 to 81, north -44 to -36, up 0 to 5 m
  Terrain on the plan, heights above EGM2008: highest 145.0 m at east -30, north 10; lowest 100.0 m at east 108, north 193. Contour lines every 2 m, relief shaded as lit from the north-west.
  note: 1.11 m elevation under 0.525 m pixels (dem.tif, EGM2008): slopes are smooth between the posts; banks or ditches narrower than 2.22 m are not in the ground
No geometry problems.
```

4. Render a small picture first. The lawn is a measured spectrum, so get them first with `orss data get` ([data](data.md)):

```bash
orss run run.yaml --preview -o out
```

The image knows where it is: `out/quicklook.tif` [opens in QGIS](products.md#open-the-image-in-qgis).
Over relief that moves a pixel's ground by more than half a pixel it has corner points instead of a transform.

Open `out/quicklook.png`. In a checkout, `orss` is `mise exec -- uv run orss`.

## Credit the elevation data

A run writes your `credit` to `out/ATTRIBUTION.md`. Keep that file with the picture. The two names above write the notice each provider asks for; any other text is written as you give it. Read your provider's terms: `check` warns when `credit` is missing, not when it is wrong.

## What you should know

- Copernicus GLO-30 is a surface model: buildings and trees are already in it, so do not add them again (`check` warns).
- The atmosphere is computed for one height, the mean ground in view.
- The 3D view draws the relief with what stands on it, from at most 500,000 ground triangles. A larger model is drawn from every Nth point of the grid; the view says how far the drawn ground can then be from the simulated one, and objects may float or sink by that much. A scene's view does not smooth the ground between elevation points; the view of a run with fine pixels does, as its simulation does.
- Adding terrain again with `--into` keeps the ground's graded areas, `surface`, `max_triangles`, `fill_holes_m` and `credit` unless you give others. The old terrain file stays beside the scene: delete it when no scene or revision reads it.
- `check` warns of objects that float above or sink into a slope by more than 0.5 m.
- Water on terrain is not supported yet: a scene with both is refused.

Fields, object seating and the accepted file formats: [terrain in a scene](specs.md#terrain) and [elevation files](../science/physics/geodesy.md#elevation-files-read_elevation).

**Next:** [Describe your own sensor](own-sensor.md)
