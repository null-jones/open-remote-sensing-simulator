# Getting started

One path from a fresh clone to a picture with a spectrum: first in the browser, then the same run from the command line, then with another sensor and another sun.

Times are from an eight-core Mac that was busy with other work. Yours will differ.

Words used here:

- A **scene** is what is on the ground, a **sensor** is the camera, and a **run** names a scene, a sensor, an atmosphere, a time and a place. Each is a small YAML file.
- A **workspace** is a folder that holds your **projects**; a project holds these files and their results.
- A **material pack** is the set of measured spectra that scenes draw materials from.

## 1. Install

You need git and [mise](https://mise.jdx.dev). mise installs everything else at pinned versions.

```bash
git clone https://github.com/null-jones/open-remote-sensing-simulator.git
cd open-remote-sensing-simulator
mise trust
mise run setup
mise run studio-setup
mise run studio-build
```

`studio-setup` and `studio-build` prepare the Web Studio, the browser interface. A line saying that the Rust core (`orss-core`) was not built is fine: ORSS uses its Python version, which is slower ([rust.md](../development/rust.md)).

## 2. Get the spectra

The quickest way is `mise exec -- uv run orss data get` ([data on request](data.md)), which fetches, checks and places the spectra, the measured sun and the gas table (22 MB); then go to step 3 and leave out the `export` in step 4.

By hand instead: the car park takes its materials from [OpenSpecLib release v0.3.0](https://github.com/null-jones/openspeclib/releases/tag/v0.3.0). Download these files from that page into `data/openspeclib/v0.3.0/` inside the checkout (git ignores it):

| File | Size |
|---|---|
| `ecosis.parquet` | 86 MB |
| `ecostress.parquet` | 20 MB |
| `madlib.parquet` | 27 MB |
| `slum.parquet` | 0.3 MB |
| `usgs_splib07.parquet` | 15 MB |
| `checksums.txt` | 1 kB, to check the downloads |

Check them (on Linux, use `sha256sum` in place of `shasum -a 256`):

```bash
(cd data/openspeclib/v0.3.0 && shasum -a 256 -c --ignore-missing checksums.txt)
```

You should see `OK` beside each of the five `.parquet` files. Their licences differ; see [Licence and data](../../README.md#licence-and-data).

No time to download? Skip this and choose **Flat site example** in step 3. It needs no spectra. The rest of this page assumes the car park.

## 3. A picture in the Studio

```bash
mise exec -- uv run orss serve --workspace ~/orss-workspace
```

The terminal prints `Web Studio: http://127.0.0.1:8000/`. Ctrl+C stops the server. If port 8000 is taken, add `--port 8010`.

1. Open <http://127.0.0.1:8000/>. You should see **No projects yet**.
2. Press **Car park example**. A 3D view of a car park appears, after a wait while it is prepared. This view is a quick drawing, not a simulation. It says **Some 3D models are not here**: press **Get models** (about 121 MB, once), or, if the site cannot be reached, **Use simple shapes** beside **Try again**.
3. Press **Simulate**, top right. A progress bar shows the stages. This took about one minute.
4. Press **Open image**. You see the simulated car park from above:

   ![The car park example in low evening sun: parked cars of many shapes throw long shadows on worn asphalt](../images/car-park-evening.webp)

   *The car park example as step 5 lights it, simulated, full size, cropped ([credits](../images/CREDITS.md)).*

5. Click a pixel of the grass. A chart of its radiance in five bands appears below the image: low at 475 nm and 670 nm, much higher at 720 nm and 840 nm, as vegetation is.

**Limits of this picture**, beside the image, lists what to keep in mind. More about the Studio: [studio.md](studio.md).

## 4. The same from the command line

The Studio's project is ordinary files. Copy them to a folder of your own and run them. In a second terminal, in the checkout:

```bash
export ORSS_OPENSPECLIB_DIR=$PWD/data/openspeclib/v0.3.0
mkdir -p ~/orss-first-run
cp -r ~/orss-workspace/example/documents/scenes ~/orss-workspace/example/documents/sensors ~/orss-first-run/
cp ~/orss-workspace/example/documents/runs/car_park.yaml ~/orss-first-run/car_park.run.yaml
mise exec -- uv run orss run ~/orss-first-run/car_park.run.yaml --preview -o ~/orss-first-run/car_park
```

The command line finds the spectra as the server does, so the `export` is only needed for spectra kept elsewhere. `example` is the name of the car park's project folder in a new workspace.

After about 40 seconds you see `Simulated preview: 320 x 240 pixels, 5 bands`, a list headed **Before you rely on this picture**, and the paths of the cube (`product.zarr`) and the picture (`quicklook.png`). With only the spectra beside the checkout, the picture is the one you saw in the Studio.

To read the spectrum of one pixel, here on the grass (row 198, column 33):

```bash
mise exec -- uv run python -c '
import os
from orss.io import read_zarr
cube = read_zarr(os.path.expanduser("~/orss-first-run/car_park/product.zarr"))
layer = cube["radiance"]
for wavelength_nm, value in zip(layer.bands.centre_nm, layer[198, 33]):
    print(f"{wavelength_nm:.0f} nm  {value:.4f} {layer.unit}")
'
```

```text
475 nm  0.0173 W m-2 sr-1 nm-1
560 nm  0.0364 W m-2 sr-1 nm-1
670 nm  0.0241 W m-2 sr-1 nm-1
720 nm  0.0717 W m-2 sr-1 nm-1
840 nm  0.1105 W m-2 sr-1 nm-1
```

`--preview` is small and noisy. Without it the run gives 1280 x 960 pixels, as in the pictures on this page, and takes much longer. What else is written is in [running.md](running.md#what-is-written).

## 5. Change the sun

```bash
cp ~/orss-first-run/car_park.run.yaml ~/orss-first-run/evening.run.yaml
```

In `evening.run.yaml`, change the time under `acquisition` from `"2024-06-21T10:30:00Z"` to:

```yaml
  time_utc: "2024-06-21T17:00:00Z"
```

```bash
mise exec -- uv run orss run ~/orss-first-run/evening.run.yaml --preview -o ~/orss-first-run/evening
```

The summary says the sun is at zenith 62, azimuth 274 degrees: low in the west. Shadows are longer and point east, and the picture is darker (it is the one shown at step 3):

![The same car park with the morning sun: short shadows beside the cars](../images/car-park-day.webp)

*For comparison, the morning run of step 3, simulated, full size, cropped.*

A sun more than 70 degrees from overhead is refused.

## 6. Change the sensor

Make a second sensor with 46 narrow bands on the same camera:

```bash
cp ~/orss-first-run/car_park.run.yaml ~/orss-first-run/spectrometer.run.yaml
cp ~/orss-first-run/sensors/uav_multispectral.yaml ~/orss-first-run/sensors/spectrometer.yaml
```

In `sensors/spectrometer.yaml`, replace the whole `bands:` block (down to, not including, `camera:`) with:

```yaml
bands: {type: regular, start_nm: 450, stop_nm: 900, step_nm: 10, fwhm_nm: 10}
```

In `spectrometer.run.yaml`, change the sensor line to:

```yaml
sensor: {path: sensors/spectrometer.yaml}
```

```bash
mise exec -- uv run orss run ~/orss-first-run/spectrometer.run.yaml --preview -o ~/orss-first-run/spectrometer
```

You should see `320 x 240 pixels, 46 bands` after about a minute, and a note that one spectrum was completed by estimate for bands 31 to 33. The picture looks much the same; each pixel now holds 46 values. Here are four pixels as apparent reflectance (the `toa_reflectance` layer):

![Spectra of grass, concrete, asphalt and a blue car from 450 to 900 nm; the grass rises steeply near 700 nm](../images/car-park-spectra.svg)

The curves are smooth partly because there is no gas absorption: see [What does not work yet](../../README.md#what-does-not-work-yet).

## Next

- [All the fields of a sensor, a scene and a run](specs.md)
- [Car parks and lawns from a few numbers](recipes.md)
- [Let a language model do this](mcp.md)
- [Every documentation page](../README.md)
