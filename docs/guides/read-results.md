# Read the results in Python

**At the end:** you have one pixel's values, a list of what is in the picture, and a file for other software.

![Spectra of tree crowns, a concrete kerb, asphalt and a blue car from 450 to 900 nm; the trees rise steeply near 700 nm](../images/car-park-spectra.svg)

*Mean apparent reflectance in the simulated car park example, 46 bands.*

A run writes a **product**: `product.zarr`, a folder that holds **layers**. A [layer](../learn/glossary.md#layer) is an image: one value, or one for each band, in every pixel.

## Make a product

Open a terminal in the folder of ORSS. Type this once. After it, the commands `orss` and `python` work:

```bash
source .venv/bin/activate
```

On Windows type `.venv\Scripts\activate` instead. Save this as `myrun.yaml` in the same folder. It runs an example with box cars, and asks for three layers:

<!-- file: myrun.yaml -->
```yaml
kind: run
schema_version: 0
scene: {path: examples/scenes/vehicles.yaml}
sensor: {path: examples/sensors/uav_multispectral.yaml}
atmosphere: {preset: midlatitude_summer_clear}
seed: 7
outputs: [radiance, surface_reflectance, class_mask]
```

<!-- run -->
```bash
orss run myrun.yaml --preview -o out/myrun
```

## One pixel

Save this as `look.py` and run it with `python look.py`:

<!-- run -->
```python
import json
from pathlib import Path

from orss.io import read_zarr

cube = read_zarr("out/myrun/product.zarr")
print(cube.names[:3], cube["radiance"].shape)

row, column = 105, 190  # a pixel on a car
truth = cube["surface_reflectance"]
for wavelength_nm, value in zip(truth.bands.centre_nm, truth[row, column]):
    print(f"{wavelength_nm:.0f} nm  {value:.3f}")

summary = json.loads(Path("out/myrun/summary.json").read_text())
names = summary["labels"]["class_mask"]
print("class:", names[str(cube["class_mask"][row, column])])
```

<!-- output -->
```text
('radiance', 'surface_reflectance', 'class_mask') (240, 320, 5)
475 nm  0.056
560 nm  0.104
670 nm  0.552
720 nm  0.558
840 nm  0.571
class: vehicle
```

`(240, 320, 5)` is rows, columns and bands. Row 0 is the top. `surface_reflectance` is the truth about the ground: the [reflectance](../learn/glossary.md#reflectance), the share of light the material sends back, without sun, shadow or air.

For what the camera sees, use `cube["radiance"]` in the same way. Its unit is W m⁻² sr⁻¹ nm⁻¹. It depends on the sun and the air.

## A file for other software

ENVI is a format that many remote-sensing programs open:

<!-- run -->
```python
from orss.io import read_zarr, write_envi

cube = read_zarr("out/myrun/product.zarr")
folder = write_envi(cube, "radiance", "out/myrun", "radiance.envi")
print(*sorted(p.name for p in folder.iterdir()), sep="\n")
```

<!-- output -->
```text
radiance.hdr
radiance.img
radiance.provenance.json
```

It does not overwrite unless you pass `overwrite=True`. The picture `quicklook.png` is already in the output folder.

The names of all layers, and more formats, are in [Products](products.md).

**Next:** [Make training images](training-images.md)
