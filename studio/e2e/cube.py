"""Products whose every value says where it is, for checking positions against what is shown.

Run from the repository root: ``python studio/e2e/cube.py <project-dir>``. Writes

* ``probe``: 40 x 60 pixels, 5 bands. radiance = band * 100000 + row * 1000 + col,
  reflectance = band * 0.1 + row * 0.002 + col * 0.00001, height = row + col / 100 (one plane);
  all three are NaN in rows 5-9, columns 10-19. ``cover`` = col // 20 (0, 1, 2).
* ``masks``: a mask alone.
* ``labelled``: all three label layers, so that the switch between them has its four parts.
* ``wide``: 8 x 8201, one band: 0, then 500, then 1000 from column 8190.
"""

import sys
from pathlib import Path

import numpy as np

from orss.io import BandTable, Layer, LayerKind, Product, Provenance, write_zarr

RADIANCE = "W m-2 sr-1 nm-1"


def provenance(**extra: object) -> Provenance:
    return Provenance(
        renderer_name="studio-e2e",
        renderer_version="0",
        input_documents_hash="sha256:" + "0" * 64,
        seed=0,
        extra=dict(extra),
    )


def bands(count: int) -> BandTable:
    return BandTable(np.linspace(450.0, 850.0, count), np.full(count, 10.0))


def write(project: Path, name: str, product: Product) -> None:
    directory = project / "outputs" / name
    directory.mkdir(parents=True, exist_ok=True)
    write_zarr(product, directory, "cube.zarr", overwrite=True)


def main() -> None:
    project = Path(sys.argv[1])
    rows, cols, count = 40, 60, 5
    row, col = np.mgrid[0:rows, 0:cols]
    band = np.arange(count)
    radiance = (band * 100000 + (row * 1000 + col)[:, :, None]).astype(np.float32)
    reflectance = (band * 0.1 + (row * 0.002 + col * 0.00001)[:, :, None]).astype(np.float32)
    height = (row + col / 100).astype(np.float32)
    for array in (radiance, reflectance, height):
        array[5:10, 10:20] = np.nan
    cover = (col // 20).astype(np.int32)
    names = {"cover": {"0": "soil", "1": "grass", "2": "water"}}
    mask = Layer("cover", cover, LayerKind.MASK, "1")
    write(
        project,
        "probe",
        Product(
            (
                Layer("radiance", radiance, LayerKind.RADIANCE, RADIANCE, bands(count)),
                Layer("reflectance", reflectance, LayerKind.REFLECTANCE, "1", bands(count)),
                Layer("height", height, LayerKind.TRUTH, "m"),
                mask,
            ),
            provenance(class_names=names),
        ),
    )
    write(project, "masks", Product((mask,), provenance(class_names=names)))
    labels = tuple(
        Layer(name, cover, LayerKind.MASK, "1")
        for name in ("instance_mask", "class_mask", "material_id")
    )
    write(
        project,
        "labelled",
        Product(
            (Layer("radiance", radiance, LayerKind.RADIANCE, RADIANCE, bands(count)), *labels),
            provenance(class_names=names["cover"], material_id=names["cover"]),
        ),
    )

    wide = np.zeros((8, 8201, 1), dtype=np.float32)
    wide[:, 4000:8190] = 500
    wide[:, 8190:] = 1000
    write(
        project,
        "wide",
        Product((Layer("radiance", wide, LayerKind.RADIANCE, RADIANCE, bands(1)),), provenance()),
    )


if __name__ == "__main__":
    main()
