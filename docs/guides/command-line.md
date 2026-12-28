# Run from the command line

**At the end:** you make a picture with one command, and know what the files are.

![The Studio showing the simulated car park from above, with a chart and table of three marked pixels under it](../images/first-run-car-park.webp)

*The same run in the Studio: the car park example, simulated ([credits](../images/CREDITS.md)).*

The command line makes the same picture as the Studio's **Simulate** button. It suits scripts and repeated runs.

## With the download

The download has the command `orss` inside it. Nothing to install. In a terminal:

| System | Type once in each new terminal |
|---|---|
| macOS | `alias orss=/Applications/ORSS.app/Contents/Resources/orss/orss` |
| Linux | `alias orss="$PWD/orss/orss"`, in the folder where you unpacked it |
| Windows (PowerShell) | `Set-Alias orss "$PWD\orss\orss.cmd"`, in the folder where you unpacked it |

Then `orss --help` works. Your Studio projects are in the folder `ORSS` in your home folder. To write the files of a run of one of them, as **Export** does in the Studio:

```sh
orss export ~/ORSS/example/outputs/JOB --format envi --labels --to ~/Desktop
```

`JOB` is the folder of the run in `outputs`. The example files of the pages below are in a source checkout, not in the download.

## Before you start

With a source install, open a terminal in the folder of ORSS ([Install ORSS](install.md)). Type this once in each new terminal. After it, the command `orss` works:

```bash
source .venv/bin/activate
```

On Windows type `.venv\Scripts\activate` instead.

## Check, then run

ORSS comes with example files. This one has a few box cars and needs no data. `check` reads them and renders nothing:

<!-- run -->
```bash
orss check examples/vehicles_uav.run.yaml
```

<!-- output -->
```text
Summary (east, north, up in metres; azimuths clockwise from north)
  camera: (0, 0, 120), view zenith 0 deg, from azimuth 0 deg, range 120 m
  image centre on the ground: (0, 0)
  image: 1280 x 960 pixels; top points to azimuth 0.0, right to 90.0
  pixel on the ground (left-right x top-bottom): centre 0.0818 x 0.0818 m, from 0.0818 x 0.0818 m to 0.0818 x 0.0818 m
  footprint: top-left (-52.364, 39.273), top-right (52.364, 39.273), bottom-right (52.364, -39.273), bottom-left (-52.364, -39.273)
  bands: 5, centres 475 to 840 nm, FWHM 10 to 40 nm
  spectral grid: 400 to 1000 nm, step 1 nm (601 points)
  transfer grid: 400 to 1000 nm, step 5 nm (121 points)
  air: profile midlatitude_summer; water vapour 3.5 cm (from the document), ozone 332 DU (of the profile)
  sun: zenith 50, azimuth 220; shadows fall towards azimuth 40, 1.192 m per metre of height
  outputs: radiance, dn, material_id, class_mask, instance_mask
Objects: 5 (5 in view, 0 partly, 0 out of view)
  extent: east -21 to 12.3986, north -20.5 to 16, up 0 to 4 m
  note: meshes are judged by their oriented bounding box, so approximately
No geometry problems.
```

A **run file** (`.run.yaml`) names a scene (what is on the ground), a sensor (the camera), an atmosphere (the air) and a seed. The seed fixes the randomness: the same files give the same picture. Now render it:

<!-- run -->
```bash
orss run examples/vehicles_uav.run.yaml --preview -o out/vehicles
```

`--preview` is small and quick. Without it the picture is full size and takes much longer. At the end it lists what to keep in mind, and where the files are.

## What you get

<!-- run -->
```python
from pathlib import Path

print(*sorted(p.name for p in Path("out/vehicles").iterdir()), sep="\n")
```

<!-- output -->
```text
product.zarr
quicklook.png
summary.json
```

| File | What it is |
|---|---|
| `quicklook.png` | a picture to look at |
| `product.zarr` | the numbers: one image for each band, and the labels ([Read the results](read-results.md)) |
| `summary.json` | what to keep in mind, and what went in |
| `ATTRIBUTION.md` | who to credit, when the run used data that asks for it: keep it with the picture |

A folder that holds a run is not written over. Add `--overwrite`, or name another folder.

## Files for other software

`orss export` writes a run into a new folder beside it: a GeoTIFF of the radiance, or ENVI with `--format envi`, the labels with `--labels`, the picture with `--picture`. It never writes over anything.

<!-- run -->
```bash
orss export out/vehicles --format envi --labels --to out/export
```

<!-- run -->
```python
from pathlib import Path

import numpy as np

header = next(Path("out/export").glob("*/radiance.hdr"))
fields = dict(line.split(" = ", 1) for line in header.read_text().splitlines() if " = " in line)
rows, columns, bands = (int(fields[key]) for key in ("lines", "samples", "bands"))
# band-interleaved by line ("bil"), 4-byte little-endian floats
cube = np.fromfile(header.with_suffix(".img"), "<f4").reshape(rows, bands, columns)
print(cube.shape)
```

<!-- output -->
```text
(240, 5, 320)
```

## Run your Studio project

A project from the Studio is ordinary files, in `~/ORSS/<project>/documents`. A run file expects the scene and the sensor beside it, so copy them into one folder. For the car park example:

```bash
mkdir -p mywork
cp -r ~/ORSS/example/documents/scenes ~/ORSS/example/documents/sensors mywork/
cp ~/ORSS/example/documents/runs/car_park.yaml mywork/car_park.run.yaml
orss run mywork/car_park.run.yaml --preview -o mywork/car_park
```

It needs the data and models that the Studio fetched, and the command line finds them.

## Change one thing

In `mywork/car_park.run.yaml`, add a time. The sun then stands lower, and the shadows grow:

```yaml
acquisition: {time_utc: "2024-06-21T17:00:00Z", place: {latitude_deg: 51.5, longitude_deg: -0.1}}
```

A sun more than 70 degrees from straight up is refused. All settings: [Spec documents](specs.md). All options and limits: [Running a simulation](running.md).

**Next:** [Make very large images](large-images.md)
