# Generate a car park, lawn, pool or terminal

**At the end:** you have a scene of your own, made from a few numbers.

![A street seen at a slant in evening sun: parked cars in bays and a row of houses with pitched roofs, porches and paths](../images/car-park-street.webp)

*The car park recipe's `roadside` layout, simulated: 7 cm pixels ([credits](../images/CREDITS.md)).*

A **recipe** is a generator: you give it a few numbers, and it writes a scene file that you can read and change. The same numbers give the same file.

## Before you start

[Install ORSS](install.md). Open a terminal, go into the folder of ORSS, and type this once in each new terminal. After it, the command `orss` works:

```bash
source .venv/bin/activate
```

On Windows type `.venv\Scripts\activate` instead. Then fetch the data that scenes use (22 MB). It lists what it fetches and asks first:

```bash
orss data get
```

## Make a scene

```bash
mkdir mywork
orss scene new car-park --bays 40 --condition 0.6 --seed 3 --out mywork/scene.yaml
```

The last line says which 3D models (cars, trees, a building) the scene needs that you do not have yet. This fetches them:

```bash
orss data get models --scene mywork/scene.yaml
```

Without a network, put `ORSS_PUBLISHED_MODELS=off` before the `scene new` command. The cars are then boxes.

## The four recipes

| Recipe | You get | Numbers you can choose |
|---|---|---|
| `car-park` | bays, cars, markings, a building, a kerb | `--bays`, `--rows`, `--occupancy` (share of bays with a car), `--standard uk` or `us` |
| `lawn` | grass, walks, worn paths | `--width-m`, `--depth-m` |
| `pool` | water over sand, three depths ([Water](water.md)) | `--deep-m`, `--deck-m` |
| `container-terminal` | a quay, cranes, stacks of containers | `--fill`, `--max-tiers`, `--traffic` |

All but the pool take `--condition`, from 0 (new) to 1 (neglected). All take `--seed`: another number gives another arrangement. `--set NAME=VALUE` changes one detail, such as `--set bare_soil=0.15` on a lawn. A wrong name is answered with the list.

For a lawn, `--set season=drought` (or `spring`, `summer`, `autumn`) changes the grass, and `--set wetness=0.5` wets the ground.

## Take a picture of it

Copy a sensor (the camera) next to your scene:

```bash
cp examples/sensors/uav_multispectral.yaml mywork/sensor.yaml
```

Save this as `mywork/run.yaml`. A **[run](../learn/glossary.md#run)** names the scene, the sensor, the air and a number that fixes the randomness:

```yaml
kind: run
schema_version: 0
scene: {path: scene.yaml}
sensor: {path: sensor.yaml}
atmosphere: {preset: midlatitude_summer_clear}
seed: 1
```

```bash
orss run mywork/run.yaml --preview -o mywork/out
```

Open `mywork/out/quicklook.png`. `--preview` is small and quick. Without it you get the full picture, which takes much longer.

All settings of each recipe are in [Recipes](recipes.md).

**Next:** [Use your own 3D model](own-model.md)
