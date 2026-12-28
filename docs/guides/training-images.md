# Make training images

**At the end:** you have a few labelled images, and you know what 1,000 cost.

A **[chip](../learn/glossary.md#chip)** is one small image with its labels. A **dataset** is a set of chips, each a different scene: car parks and lawns, with another sun, air and camera angle each time.

## Before you start: time, disk, use

| For 1,000 chips | |
|---|---|
| Time | about **40 hours** on a busy 8-core laptop. This is an estimate: `plan` says 29 to 84 hours |
| Disk | about 12 GB: 6 GB for the set and as much again for its cache |
| Downloads | 22 MB of data, and 3D models of about 230 MB |
| Credit | required by some sources: see [below](#licence-and-credit) |

To make it shorter:

- **Smaller chips.** `sensor: {chip_px: 128}` gives 128 pixels a side, not 256: 10 to 29 hours.
- **Fewer chips.** The time grows with the number: 200 chips take 6 to 17 hours.

You can stop with Ctrl and C and start again: finished chips are kept.

## Licence and credit

ORSS itself sets no licence for a training set; the set's `README.md` asks you not to publish it until the project's owner has chosen one.

What you must do today:

- Keep each chip's `ATTRIBUTION.md` with the chip.
- Read **Licence** and **Credits** in the set's `README.md`, and do what they ask wherever you publish something made from the set. For example, CC-BY sources ask for the author's name, a link to the licence and a note of changes.

[More on each licence](datasets.md#licence-and-credit).

## With the download

No terminal is needed for this. Press **New dataset** on the first screen (or **Datasets** in a project), choose the **Scene** and the number of **Images**, and press **Make**. When the set is ready, **Check** says whether it is complete and fit to release, and **Copy folder path** gives its folder. The labels are COCO files under `annotations/`; each image is a folder under `chips/` with `rgb.png`, `image.tif` (the values) and masks. Any Python reads them:

```python
import tifffile  # or rasterio

image = tifffile.imread("chips/00000/image.tif")
```

The download's command line does the rest of this page too ([how to start it](command-line.md#with-the-download)). The steps below are for a [source install](install.md).

## 1. Set up

[Install ORSS](install.md). Then, in the folder of ORSS:

```bash
source .venv/bin/activate
orss data get
```

On Windows the first line is `.venv\Scripts\activate`. The second lists what it fetches, and asks.

## 2. Describe three chips

Save this as `dataset.yaml`. The `seed` fixes all the draws: the same file gives the same set.

```yaml
kind: dataset
schema_version: 0
seed: 2027
count: 3
```

```bash
orss dataset plan dataset.yaml
```

`plan` renders nothing. It says how many chips, how long they take, how much disk, and whether 3D models are missing. If they are, fetch them:

```bash
orss data get models --dataset dataset.yaml
```

It lists them with their authors and licences, and asks.

## 3. Build and check

```bash
orss dataset build dataset.yaml --out three
orss dataset check three
```

`plan` says 5 to 14 minutes for three chips. `check` says whether the set is complete and fit to release. Open `three/README.md`: it describes the set and its limits.

`check` may say `not for release: the renderer's noise is above …`. It means that some chip is grainier than the camera's own noise would make it, here the vehicles of a car park. Such chips are fine to try out. For a set you will rely on, [more samples per pixel](datasets.md#noise-and-samples) lower the noise and make the build several times longer.

Each chip is a folder of files, among them:

| File | What it is |
|---|---|
| `rgb.png` | a picture to look at |
| `image.tif` | the values the camera would give, with noise |
| `surface_reflectance.tif` | the truth about the ground |
| `mask_class.png` | what each pixel is (0 ground, 1 vegetation, 2 vehicle, and so on) |
| `annotations.json` | boxes round the vehicles, in the COCO format |
| `ATTRIBUTION.md` | who to credit |

All files are listed in [Datasets](datasets.md#one-chip).

### Your own camera

The dataset file has a `sensor:` part. A sensor file or a preset (such as Sentinel-2) cannot be used there yet: you write the camera in the dataset file itself. This one has four bands, 100 m up, with 10 cm pixels and chips of 128 pixels:

<!-- file: dataset.yaml -->
```yaml
kind: dataset
schema_version: 0
seed: 2027
count: 3
sensor:
  bands:
    type: list
    items:
      - {id: blue, center_nm: 475, fwhm_nm: 30}
      - {id: green, center_nm: 560, fwhm_nm: 30}
      - {id: red, center_nm: 668, fwhm_nm: 10}
      - {id: nir, center_nm: 842, fwhm_nm: 40}
  altitude_m: 100
  chip_px: 128
view:
  gsd_m: {min: 0.1, max: 0.1}
```

Bands must lie between 400 and 1000 nm. What else `sensor:` takes (detector, blur) is in the dataset's [schema](https://github.com/null-jones/open-remote-sensing-simulator/blob/main/schemas/dataset.schema.json).

### Boxes for YOLO

ORSS writes boxes in the COCO format, not YOLO's. Save this as `coco_to_yolo.py` and run `python coco_to_yolo.py three yolo`. It copies `rgb.png` of each chip and writes YOLO's label files and `data.yaml`. Slivers under 20 pixels (`iscrowd`) are left out.

<!-- file: coco_to_yolo.py -->
```python
import json
import shutil
import sys
from pathlib import Path

source, out = Path(sys.argv[1]), Path(sys.argv[2])
names = []
for file in sorted((source / "annotations").glob("*.json")):
    coco = json.loads(file.read_text())
    names = [c["name"] for c in coco["categories"]]
    images, labels = out / "images" / file.stem, out / "labels" / file.stem
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    for image in coco["images"]:
        lines = []
        for a in coco["annotations"]:
            if a["image_id"] == image["id"] and not a["iscrowd"]:
                x, y, w, h = a["bbox"]
                wide, high = image["width"], image["height"]
                lines.append(
                    f"{a['category_id'] - 1} {(x + w / 2) / wide:.6f} {(y + h / 2) / high:.6f} "
                    f"{w / wide:.6f} {h / high:.6f}\n"
                )
        name = Path(image["file_name"]).parent.name
        shutil.copy(source / image["file_name"], images / f"{name}.png")
        (labels / f"{name}.txt").write_text("".join(lines))
shutil.copy(source / "README.md", out / "CREDITS.md")
(out / "data.yaml").write_text(
    f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames: {names}\n"
)
```

## 4. Make the whole set

Change `count: 3` to `count: 1000`, run `plan` again, fetch the models (the same command as above), and build into a new folder:

```bash
orss dataset build dataset.yaml --out set
```

The first three chips are not made again.

Before you train and score a model, read [how the splits are drawn](datasets.md#splits). All car parks share one layout, so test scores are not scores on unseen layouts.

## Chips of one scene of your own

A dataset can also draw many chips from one scene that you saved, such as a yard or a farm you [made](make-a-scene.md). This example uses a large car park:

```sh
orss scene new car-park --bays 300 --out scenes/yard.yaml
orss data get models --scene scenes/yard.yaml
```

and this `dataset.yaml` beside the `scenes` folder:

```yaml
kind: dataset
schema_version: 0
seed: 2027
count: 20
recipe: site
site:
  scene: scenes/yard.yaml
sensor: {chip_px: 128}
```

`orss dataset plan dataset.yaml`, `build` and `check` are as above. In a project, or with a language model, the scene is the saved scene of that name.

Of each chip the camera's place, turn and tilt are drawn (`view`), the date and hour of the sun, the air, and new places for the scene's `scatter` entries. Objects you placed by hand or by table stay where they are. `vary_sun`, `vary_scatter` and `vary_air` under `site` set to `false` keep one sun, one scatter or one air. `manifest.jsonl` says what each chip drew.

**The splits.** The site's ground is cut into blocks and each block belongs to train, val or test. A chip sees ground of one block only, and blocks of different splits are `site.buffer_m` apart (5 m; 0 allowed). Ground near a block's edge is seen less often than ground in its middle. `plan` shows what each split holds and warns when a class is missing from one; `check` lists hand-placed objects seen in two splits.

**What the splits do not separate.** Large objects and their shade can reach over the buffer. The same car models occur in all splits. Chips within a split may overlap: in this example, ground that is seen is in 1.8 of 20 chips on average, and in 9.5 of 200. Scores say nothing about other places.

**Size.** No chip sees beyond the site's ground: the bounds of the objects and scatter regions, or `site: {area_m: [west, south, east, north]}`. A site that is too small is refused, with a `chip_px` or ground pixel that would fit. The ground must be flat (not terrain).

## Ask a language model instead

With [the MCP server connected](language-model.md), type:

> Make a project called training with a dataset of 3 chips, tell me how long and how large it is, then build it and show me one chip.

The model saves the dataset, plans it, fetches the models, starts the build and shows a chip. For a build of more than 24 hours it must ask you first.

## Or use the Studio

Press **New dataset** on the first screen of `orss studio` ([how to open it](studio.md)), or **Datasets** in a project. Choose the **Scene** (car parks, lawns or container terminals), the number of **Images** and what **Varies**. **Preview** makes four with more noise, so that you can see the labels. **Make** builds the set. **Check** reads every file of a finished set again. If anything is missing, one button fetches it: **Get data and models**, or **Get data** or **Get models** alone. Times marked **≈** are a guess until you have made images on this computer.

**Next:** [Let a language model do it](language-model.md)
