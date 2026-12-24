# A scene on real terrain

**At the end:** you have a scene whose ground follows an elevation file of a place.

![A simulated view from above of a made-up grassy hill with a low sun from the west-south-west: its far side in shadow, and a small white building with its shadow](../images/terrain-hill.png)

You bring the elevation file. The hills shade and slope in the picture as they do there.

## Do this first

1. Get an elevation file that covers your place: a GeoTIFF, for example a USGS 3DEP or Copernicus GLO-30 tile. ORSS does not download it. Put it in a folder as `dem.tif`.
2. Get the file's hash, so that a run is tied to exactly this file:

   ```bash
   shasum -a 256 dem.tif      # sha256sum on Linux
   ```

3. Save this as `scene.yaml`. Set `origin` to a point inside the file, `sha256` to the hash, and `vertical_datum` and `credit` to your provider's. USGS 3DEP is `NAVD88` and `usgs-3dep`; Copernicus GLO-30 is `EGM2008` and `copernicus-glo-30`.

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
    sha256: <the hash from step 2>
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
```

4. Copy [`examples/sensors/aerial_rgbn.yaml`](../../examples/sensors/aerial_rgbn.yaml) to `sensor.yaml`, and save this as `run.yaml`:

<!-- file: run.yaml -->
```yaml
kind: run
schema_version: 0
scene: {path: scene.yaml}
sensor: {path: sensor.yaml}
atmosphere: {preset: midlatitude_summer_clear}
seed: 1
```

5. Check, without rendering:

<!-- run -->
```bash
orss check run.yaml
```

For a made-up 45 m hill in place of a real file, it prints:

<!-- output -->
```text
Summary (east, north, up in metres; azimuths clockwise from north)
  camera: (0, 0, 500), view zenith 0 deg, from azimuth 0 deg, range 500 m
  image centre on the ground: (0, 0)
  image: 640 x 480 pixels; top points to azimuth 0.0, right to 90.0
  pixel on the ground (left-right x top-bottom): centre 0.3409 x 0.3409 m, from 0.3409 x 0.3409 m to 0.3802 x 0.3758 m
  footprint: top-left (-116.123, 87.092), top-right (116.272, 87.204), bottom-right (116.273, -87.205), bottom-left (-116.224, -87.168)
  bands: 4, centres 475 to 840 nm, FWHM 30 to 40 nm
  spectral grid: 430 to 900 nm, step 1 nm (471 points)
  transfer grid: 430 to 900 nm, step 5 nm (95 points)
  air: profile midlatitude_summer sets the gas temperatures, pressures, gas heights and default columns of a run with a gas table, and nothing without one; water vapour 2.92 cm (of the profile), ozone 332 DU (of the profile) above sea level, less over high ground
  sun: zenith 60, azimuth 250; shadows fall towards azimuth 70, 1.732 m per metre of height
  outputs: radiance
  size: 64 samples per pixel, 1.97e+07 camera rays (no cost estimate yet)
Objects: 1 (1 in view, 0 partly, 0 out of view)
  extent: east 69 to 81, north -44 to -36, up 0 to 5 m
  note: elevation posts are 1.11 m apart and pixels 0.34 m: the ground between posts is smoothed, and banks or ditches narrower than 2.22 m are not in it
No geometry problems.
```

6. Render a small picture first. The lawn is a measured spectrum, so get them first with `orss data get` ([data](data.md)):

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
- The 3D view does not draw terrain yet; `check`, `run` and the plan picture do.

Fields, object seating and the accepted file formats: [terrain in a scene](specs.md#terrain) and [elevation files](../science/physics/geodesy.md#elevation-files-read_elevation).

**Next:** [Describe your own sensor](own-sensor.md)
