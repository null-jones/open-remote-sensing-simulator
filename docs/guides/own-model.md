# Use your own 3D model

**At the end:** a model file of yours stands in a scene, with a material. Read this to answer “how do I add my own 3D model?”.

A **mesh** is a 3D model made of triangles. ORSS reads `.obj`, `.ply`, `.gltf` and `.glb` files. It takes the shape from the file. The colours come from your scene, not from the file.

## Before you start

Check two things about your file, in the program you made it with:

- **Lengths are in metres.** A car is about 4.5 long.
- **Up is z** in `.obj` and `.ply` files. In `.gltf` and `.glb` files up is y, as the format says, and ORSS turns it.

Then open a terminal in the folder of ORSS and type this once. After it, the command `orss` works:

```bash
source .venv/bin/activate
```

On Windows type `.venv\Scripts\activate` instead.

## Put it in a scene

Make a folder, and put your model and the camera in it. The example model, a small shed, comes with ORSS:

```bash
mkdir -p mywork/meshes
cp examples/scenes/meshes/shed.obj mywork/meshes/
cp examples/sensors/uav_multispectral.yaml mywork/sensor.yaml
```

Save this as `mywork/scene.yaml`:

```yaml
kind: scene
schema_version: 0
sun: {type: angles, solar_zenith_deg: 40, solar_azimuth_deg: 150}
ground: {material: asphalt}
materials:
  asphalt: {reflectance: 0.08}
  paint: {reflectance: 0.3}
objects:
  shed:
    geometry: {type: mesh, path: meshes/shed.obj}
    transform: {translation_m: [0, 0, 0], scale: [6, 6, 4], rotation_deg: [0, 0, 30]}
    material: paint
    semantic_class: building
    instance_id: 1
```

- `translation_m` is where the file's origin goes: metres east, north and up. The ground is at 0.
- `scale` stretches the model. The shed file is 1 m wide, so this makes it 6 m.
- `rotation_deg` turns it: the third number turns it about the vertical.
- `reflectance` is the share of light the material sends back, from 0 to 1. A number is a made-up colour. For a measured one, see [Spec documents](specs.md#materials-by-class).

A file with several parts, such as a car with paint and glass, can have a material for each, under [`slots`](specs.md#material-slots-of-a-mesh).

## Check, then look

Save this as `mywork/run.yaml`:

```yaml
kind: run
schema_version: 0
scene: {path: scene.yaml}
sensor: {path: sensor.yaml}
atmosphere: {preset: midlatitude_summer_clear}
seed: 1
```

```bash
orss check mywork/run.yaml
orss run mywork/run.yaml --preview -o mywork/out
```

`check` renders nothing. It says how many objects are in view and how far they reach, and warns if one floats, is buried or is out of view. Then open `mywork/out/quicklook.png`.

A mesh file must lie in the scene's folder or below it.

**Next:** [Put water in a scene](water.md)
