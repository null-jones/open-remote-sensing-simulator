"""Write a synthetic demonstration cube into a project's ``outputs/``.

Until the renderer lands there is nothing that produces imagery, so the Studio's viewer is
developed and tested against this: an invented nadir scene (fields, a road, a pond, buildings,
reference panels) with smooth illustrative spectra, written with the library's own Zarr writer.
None of it is physics. Run from the repository root::

    mise exec -- uv run python studio/scripts/make_sample_products.py <project-dir> \
        [--name demo] [--rows 512] [--cols 640] [--bands 120] [--seed 7]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from orss.io import BandTable, Layer, LayerKind, Product, Provenance, write_zarr

# Illustrative curves only: (wavelength_nm, reflectance) knots.
_MATERIALS: tuple[tuple[str, tuple[float, ...]], ...] = (
    ("soil", (0.06, 0.10, 0.17, 0.24, 0.30, 0.34, 0.36, 0.30)),
    ("vegetation", (0.03, 0.10, 0.05, 0.46, 0.48, 0.24, 0.30, 0.14)),
    ("crop", (0.04, 0.14, 0.08, 0.55, 0.52, 0.30, 0.34, 0.18)),
    ("asphalt", (0.06, 0.07, 0.08, 0.10, 0.11, 0.13, 0.14, 0.13)),
    ("water", (0.07, 0.06, 0.03, 0.01, 0.008, 0.004, 0.003, 0.002)),
    ("roof", (0.12, 0.14, 0.34, 0.36, 0.38, 0.33, 0.30, 0.22)),
    ("panel", (0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60)),
)
_KNOTS_NM = (400.0, 550.0, 670.0, 850.0, 1100.0, 1450.0, 1650.0, 2500.0)


def _materials(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    y, x = np.mgrid[0:rows, 0:cols]
    u, v = x / cols, y / rows
    ids = np.zeros((rows, cols), dtype=np.int32)  # soil
    for _ in range(28):  # fields
        cu, cv = rng.uniform(0, 1, 2)
        half_u, half_v = rng.uniform(0.04, 0.14, 2)
        kind = int(rng.integers(0, 3))
        ids[(np.abs(u - cu) < half_u) & (np.abs(v - cv) < half_v)] = kind
    ids[((u - 0.74) / 0.15) ** 2 + ((v - 0.28) / 0.11) ** 2 < 1] = 4  # pond
    road = np.abs(v - (0.62 + 0.06 * np.sin(u * 5.0))) < 0.012
    ids[road | (np.abs(u - 0.41) < 0.008)] = 3
    for i in range(14):  # buildings along the road
        cu = 0.05 + i * 0.065
        cv = 0.68 + 0.02 * (i % 3) + 0.06 * np.sin(cu * 5.0)
        ids[(np.abs(u - cu) < 0.018) & (np.abs(v - cv) < 0.022)] = 5
    for i in range(3):  # reference panels
        ids[(np.abs(u - (0.12 + 0.05 * i)) < 0.016) & (np.abs(v - 0.12) < 0.02)] = 6
    return ids


def build(rows: int, cols: int, bands: int, seed: int) -> Product:
    """The demonstration product: radiance, reflectance, digital numbers and a material mask."""
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    ids = _materials(rows, cols, rng)
    wavelength = np.linspace(400.0, 2500.0, bands)
    curves = np.array([np.interp(wavelength, _KNOTS_NM, c) for _, c in _MATERIALS])
    curves[6] = 0.6
    # Smooth texture plus per-pixel grain, the same in every band.
    y, x = np.mgrid[0:rows, 0:cols].astype(np.float32)
    texture = 1 + 0.08 * np.sin(x / 17) * np.sin(y / 23) + 0.05 * np.sin((x + 2 * y) / 7)
    texture += 0.04 * rng.standard_normal((rows, cols), dtype=np.float32)
    texture = np.where(ids == 6, 1.0, texture).astype(np.float32)

    # A blackbody-shaped "sun", two water-vapour absorption regions and path radiance.
    sun = 1.9 * (550.0 / wavelength) ** 4 / np.expm1(2489.0 / wavelength) * np.expm1(2489.0 / 550.0)
    transmittance = 0.9 - 0.55 * np.exp(-(((wavelength - 940) / 30) ** 2))
    for centre, width in ((1135.0, 35.0), (1380.0, 55.0), (1880.0, 70.0)):
        transmittance = transmittance * (1 - 0.99 * np.exp(-(((wavelength - centre) / width) ** 4)))
    path = 0.06 * (450.0 / wavelength) ** 4

    reflectance = np.empty((rows, cols, bands), dtype=np.float32)
    radiance = np.empty((rows, cols, bands), dtype=np.float32)
    dn = np.empty((rows, cols, bands), dtype=np.uint16)
    for b in range(bands):
        rho = np.clip(curves[:, b].astype(np.float32)[ids] * texture, 0, 1)
        rho += 0.002 * rng.standard_normal((rows, cols), dtype=np.float32)
        opaque = transmittance[b] > 0.05
        reflectance[:, :, b] = np.clip(rho, 0, 1) if opaque else np.nan  # no retrieval there
        value = path[b] + sun[b] * transmittance[b] * np.clip(rho, 0, 1) / np.pi
        radiance[:, :, b] = value
        dn[:, :, b] = np.clip(value * 6000 + 64, 0, 4095)

    table = BandTable(wavelength, np.full(bands, 2100.0 / max(bands - 1, 1)))
    provenance = Provenance(
        renderer_name="studio-sample-data",
        renderer_version="0",
        input_documents_hash="sha256:" + "0" * 64,
        seed=seed,
        extra={
            "note": "Synthetic demonstration data, not a simulation.",
            "class_names": {"material_id": {str(i): n for i, (n, _) in enumerate(_MATERIALS)}},
        },
    )
    return Product(
        (
            Layer("radiance", radiance, LayerKind.RADIANCE, "W m-2 sr-1 nm-1", table, copy=False),
            Layer("reflectance", reflectance, LayerKind.REFLECTANCE, "1", table, copy=False),
            Layer("dn", dn, LayerKind.DIGITAL_NUMBER, "DN", table, copy=False),
            Layer(
                "material_id",
                ids,
                LayerKind.MASK,
                "1",
                description="Which invented material each pixel is.",
                copy=False,
            ),
        ),
        provenance,
    )


def write(project: Path, name: str, rows: int, cols: int, bands: int, seed: int) -> Path:
    """Write the product to ``<project>/outputs/<name>/cube.zarr``."""
    directory = project / "outputs" / name
    directory.mkdir(parents=True, exist_ok=True)
    return write_zarr(build(rows, cols, bands, seed), directory, "cube.zarr", overwrite=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--name", default="demo")
    parser.add_argument("--rows", type=int, default=512)
    parser.add_argument("--cols", type=int, default=640)
    parser.add_argument("--bands", type=int, default=120)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if not (args.project / "project.yaml").is_file():
        parser.error(f"{args.project} is not an ORSS project (no project.yaml)")
    path = write(args.project, args.name, args.rows, args.cols, args.bands, args.seed)
    sys.stdout.write(f"{path}\n")


if __name__ == "__main__":
    main()
