# Make training images

**At the end:** you have a few labelled images, and you know what 1,000 cost.

A **[chip](../learn/glossary.md#chip)** is one small image with its labels. A **dataset** is a set of chips, each a different scene: car parks and lawns, with another sun, air and camera angle each time.

## Before you start: time, disk, use

| For 1,000 chips | |
|---|---|
| Time | about **40 hours** on a busy 8-core laptop. This is an estimate: `plan` says 29 to 84 hours |
| Disk | about 12 GB: 6 GB for the set and as much again for its cache |
| Downloads | 22 MB of data, and 3D models of about 230 MB |
| Use | `ATTRIBUTION.md` in the set lists what each source used asks for |

To make it shorter:

- **Smaller chips.** `sensor: {chip_px: 128}` gives 128 pixels a side, not 256: 10 to 29 hours.
- **Fewer chips.** The time grows with the number: 200 chips take 6 to 17 hours.

You can stop with Ctrl and C and start again: finished chips are kept.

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

Three chips take 10 to 20 minutes on a busy laptop. `check` says whether the set is complete and fit to release. Open `three/README.md`: it describes the set and its limits.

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

## 4. Make the whole set

Change `count: 3` to `count: 1000`, run `plan` again, fetch the models (the same command as above), and build into a new folder:

```bash
orss dataset build dataset.yaml --out set
```

The first three chips are not made again.

Before you train and score a model, read [how the splits are drawn](datasets.md#splits). All car parks share one layout, so test scores are not scores on unseen layouts.

## Chips of one scene of your own

A dataset can also draw many chips from one scene that you saved, such as a yard or a farm you [made](make-a-scene.md). Save the scene as `scenes/yard.yaml` beside this `dataset.yaml`:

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

`plan`, `build` and `check` are the commands above. In a project, or with a language model, the scene is the saved scene of that name.

Of each chip the camera's place, turn and tilt are drawn (`view`), the date and hour of the sun, and new places for the scene's `scatter` entries. Objects you placed by hand or by table stay where they are. `site: {vary_air: true}` draws the air too; `vary_sun` and `vary_scatter` set to `false` keep the scene's own. `manifest.jsonl` says what each chip drew.

**The splits.** The site's ground is cut into blocks and each block belongs to train, val or test. A chip sees ground of one block only, so no two splits share ground. They are still the same place: a test score says nothing about other places.

**Size.** No chip sees beyond the site's ground: the bounds of the objects and scatter regions, or `site: {area_m: [west, south, east, north]}`. A site that is too small is refused, with the size it needs. With the chips above (128 pixels of 10 to 15 cm) a chip needs about 35 m a side, and train, val and test need three such blocks. The ground must be flat (not terrain).

## Ask a language model instead

With [the MCP server connected](language-model.md), type:

> Make a project called training with a dataset of 3 chips, tell me how long and how large it is, then build it and show me one chip.

The model saves the dataset, plans it, fetches the models, starts the build and shows a chip. For a build of more than 24 hours it must ask you first.

## Or use the Studio

Press **New dataset** on the first screen of `orss studio` ([how to open it](studio.md)), or **Datasets** in a project. Choose the **Scene** (car parks, lawns or container terminals), the number of **Images** and what **Varies**. **Preview** makes four with more noise, so that you can see the labels. **Make** builds the set. If data is missing, one **Get data** button fetches it. Times marked **≈** are a guess until you have made images on this computer.

**Next:** [Let a language model do it](language-model.md)
