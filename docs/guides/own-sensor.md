# Describe your own sensor

**At the end:** you have a sensor file with your bands and pixel size, and ORSS has checked it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/learn/bands-dark.svg">
  <img src="../images/learn/bands-light.svg" alt="The measured reflectance of a lawn from 400 to 1000 nanometres, three times, under the bands of Sentinel-2A, WorldView Legion and Dragonette-004. The grass is dark in visible light and rises steeply near 700 nanometres. Each dot is the mean of the grass over one band.">
</picture>

Each dot is what one band records. Your bands decide which of these details you see. Grass spectrum: P. E. Dennison and M. E. Gardner (EcoSIS), ODC-By 1.0.

A **sensor** is the camera. A **[band](../learn/glossary.md#band)** is one slice of light that it records. You give each band its centre and its width in nanometres (nm). The **pixel size** is how much ground one pixel covers.

## Before you start

Open a terminal in the folder of ORSS ([Install ORSS](install.md)). Type this once. After it, the command `orss` works:

```bash
source .venv/bin/activate
```

On Windows type `.venv\Scripts\activate` instead. Work in a new, empty folder.

## Three files

Save as `sensor.yaml`. It has four bands (blue, green, red and near infrared), a pixel of 0.5 m, and a picture 100 m wide from 500 m up:

<!-- file: sensor.yaml -->
```yaml
kind: sensor
schema_version: 0
bands:
  type: list
  items:
    - {id: blue, center_nm: 480, fwhm_nm: 60}
    - {id: green, center_nm: 560, fwhm_nm: 40}
    - {id: red, center_nm: 660, fwhm_nm: 30}
    - {id: nir, center_nm: 850, fwhm_nm: 100}
camera: {type: gsd, gsd_m: 0.5, swath_m: 100}
platform: {altitude_m: 500}
```

`fwhm_nm` ([FWHM](../learn/glossary.md#fwhm)) is the width of a band, measured at half its height.

A scene to point it at, as `scene.yaml`:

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

And `run.yaml`, which names them:

<!-- file: run.yaml -->
```yaml
kind: run
schema_version: 0
scene: {path: scene.yaml}
sensor: {path: sensor.yaml}
atmosphere: {preset: midlatitude_summer_clear}
seed: 1
```

## Check it

This renders nothing:

<!-- run -->
```bash
orss check run.yaml
```

<!-- output -->
```text
Summary (east, north, up in metres; azimuths clockwise from north)
  camera: (0, 0, 500), view zenith 0 deg, from azimuth 0 deg, range 500 m
  image centre on the ground: (0, 0)
  image: 200 x 200 pixels; top points to azimuth 0.0, right to 90.0
  pixel on the ground (left-right x top-bottom): centre 0.5 x 0.5 m, from 0.5 x 0.5 m to 0.5 x 0.5 m
  footprint: top-left (-50, 50), top-right (50, 50), bottom-right (50, -50), bottom-left (-50, -50)
  bands: 4, centres 480 to 850 nm, FWHM 30 to 100 nm
  spectral grid: 390 to 1000 nm, step 1 nm (611 points)
  transfer grid: 390 to 1000 nm, step 5 nm (123 points)
  air: profile midlatitude_summer sets the surface pressure where none is given, and with a gas table the gas temperatures, pressures, gas heights and default columns; water vapour 2.92 cm (of the profile), ozone 332 DU (of the profile)
  sun: zenith 35, azimuth 150; shadows fall towards azimuth 330, 0.7 m per metre of height
  outputs: radiance
  size: 64 samples per pixel, 2.56e+06 camera rays (no cost estimate yet)
Objects: 1 (1 in view, 0 partly, 0 out of view)
  extent: east -6 to 6, north -4 to 4, up 0 to 5 m
No geometry problems.
```

Read the lines `bands`, `pixel on the ground` and `image`: they are your sensor. A mistake in a file is answered with the line, what is wrong and what would be valid.

```bash
orss run run.yaml --preview -o out
```

Open `out/quicklook.png`.

## Change it

| To | Change |
|---|---|
| many even bands, as a spectrometer | `bands: {type: regular, start_nm: 450, stop_nm: 900, step_nm: 10, fwhm_nm: 10}` |
| describe a camera by its lens | `camera: {type: framing, focal_length_mm: 5.5, pixel_pitch_um: 3.75, columns: 640, rows: 480}` |
| look sideways | `platform: {altitude_m: 500, view_zenith_deg: 20, view_azimuth_deg: 90}` |
| add blur, noise or raw numbers | the blocks `optics` and `detector` ([all fields](specs.md#sensor)) |

A camera with a short-wave infrared detector needs its own `detector` values: the ones assumed are for visible light and near infrared.

To start from a satellite or drone that exists, use a [ready-made sensor](sensors.md) instead: `sensor: {preset: sentinel2a_msi}` in the run.

**Next:** [Run from the command line](command-line.md)
