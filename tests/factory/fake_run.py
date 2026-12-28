"""A stand-in for the renderer: a run product that agrees with a scene's documents, with
values made from the run's seed."""

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from orss import rust_core
from orss.core import SpectralGrid
from orss.factory.chip import BandFacts
from orss.factory.documents import SceneDocuments
from orss.instrument import (
    band_set_from_spec,
    detector_parameters_from_spec,
    ratio_noise_from_spec,
    signal_electrons,
)
from orss.instrument.spec.models import SensorSpec
from orss.io import BandTable, Layer, Product, Provenance, SpectrumSource, write_zarr
from orss.scene.recipes.assets import AssetLibrary, install_assets
from orss.scene.spec.models import SceneSpec
from orss.services.datasets import Rendered

FAKE_DN_REFLECTANCE_PER_RADIANCE = 2.0
MATERIALS = ["illustrative_asphalt", "grass_lush", "grass_dry"]


def _real_meshes(work: Path) -> None:
    """The made-up library's meshes are not meshes: put a small box in each one's place, so
    that a vehicle has a silhouette."""
    for path in (work / "assets").rglob("*.glb"):
        path.write_bytes(_box_glb())


def _box_glb() -> bytes:
    corners = np.array(
        [(x, y, z) for x in (-2.0, 2.0) for y in (0.0, 1.5) for z in (-0.9, 0.9)], "<f4"
    )
    faces = np.array(
        [0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 4, 5, 0, 5, 1,
         2, 3, 7, 2, 7, 6, 0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3],
        "<u2",
    )  # fmt: skip
    data = corners.tobytes() + faces.tobytes()
    document = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": len(data)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": corners.nbytes},
            {"buffer": 0, "byteOffset": corners.nbytes, "byteLength": faces.nbytes},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 8,
                "type": "VEC3",
                "min": corners.min(axis=0).tolist(),
                "max": corners.max(axis=0).tolist(),
            },
            {"bufferView": 1, "componentType": 5123, "count": faces.size, "type": "SCALAR"},
        ],
    }
    text = json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    data += bytes(-len(data) % 4)
    chunks = struct.pack("<II", len(text), 0x4E4F534A) + text
    chunks += struct.pack("<II", len(data), 0x004E4942) + data
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks


def fake_render(
    documents: SceneDocuments,
    work: Path,
    *,
    library: AssetLibrary | None,
    pack: object,
    check_cancelled: object = None,
    noise: float = 1e-4,
    leaves: object = None,
) -> Rendered:
    if documents.site is not None:  # a saved scene, already validated
        scene = documents.site.expanded
    else:
        if library is not None:
            install_assets(documents.scene, library, work)
            _real_meshes(work)
        scene = SceneSpec.model_validate(documents.scene)
    sensor = SensorSpec.model_validate(documents.sensor)
    optics = sensor.camera
    altitude = sensor.platform.altitude_m
    if optics.type == "gsd":  # a satellite, given by its ground pixel
        rows, columns, gsd = optics.rows(), optics.columns(), optics.gsd_m
    else:
        rows, columns = optics.rows, optics.columns
        gsd = altitude * optics.pixel_pitch_um * 1e-3 / optics.focal_length_mm
    table = sensor.band_table()
    centres = tuple(b.center_nm for b in table)
    rng = np.random.default_rng(documents.run["seed"])
    blocks = rng.uniform(0.01, 0.06, (8, 8, len(table)))
    radiance = np.kron(blocks, np.ones((rows // 8, columns // 8, 1))).astype(np.float32)

    # a band recorded in coarser pixels collects block**2 times the light, as the run has it
    blocks = np.array([max(1, round((b.native_gsd_m or gsd) / gsd)) for b in table])
    digital = "dn" in documents.run["outputs"]  # a sensor without noise gives none
    dn = np.zeros(radiance.shape, np.uint16)
    if digital and sensor.noise is not None:  # by ratio: the area is in the ratio
        ratio = ratio_noise_from_spec(sensor)
        per_radiance = np.full(len(table), FAKE_DN_REFLECTANCE_PER_RADIANCE)
        counts = ratio.dn_per_unit_reflectance * per_radiance * radiance + ratio.offset_dn
        dn = np.rint(counts).astype(np.uint16)
    elif digital:
        grid = SpectralGrid.regular(350.0, 1000.0, 1.0)
        params = detector_parameters_from_spec(sensor)
        flat = np.ones((1, grid.size))
        per_radiance = np.asarray(
            signal_electrons(flat, grid, band_set_from_spec(sensor, grid), params)
        )[0]
        assert params.gain_electrons_per_dn is not None
        assert params.bias_dn is not None
        electrons = radiance * per_radiance * blocks**2
        counts = electrons / params.gain_electrons_per_dn + params.bias_dn
        dn = np.rint(counts).astype(np.uint16)

    instance = np.zeros((rows, columns), np.int32)
    vehicles = [o.instance_id for o in scene.objects.values() if o.semantic_class == "vehicle"]
    if vehicles:
        instance[2:12, 2:12] = vehicles[0]
    ground = scene.ground.semantic_class
    abundance = np.zeros((rows, columns, 3), np.float32)
    abundance[: rows // 2, :, 0] = 1.0
    abundance[rows // 2 :, : columns // 2, 1] = 1.0
    abundance[rows // 2 :, columns // 2 :, 2] = 1.0
    bands = BandTable(centres, tuple(b.fwhm_nm for b in table), tuple(b.id for b in table))
    layers: list[tuple[str, np.ndarray[Any, Any], str, str, BandTable | None]] = [
        ("radiance", radiance, "radiance", "W m-2 sr-1 nm-1", bands),
        *(
            [
                ("dn", dn, "digital_number", "DN", bands),
                ("saturated", np.zeros(radiance.shape, bool), "mask", "1", bands),
            ]
            if digital
            else []
        ),
        ("toa_reflectance", radiance * 5, "reflectance", "1", bands),
        ("surface_reflectance", radiance * 4, "reflectance", "1", bands),
        ("abundance", abundance, "truth", "1", None),
        ("shadow_fraction", np.zeros((rows, columns), np.float32), "truth", "1", None),
        ("instance_mask", instance, "mask", "1", None),
        ("class_mask", (instance > 0).astype(np.int16), "mask", "1", None),
    ]
    layers += [
        (
            f"radiance_noise_{c:.0f}nm",
            np.full((rows, columns), noise, np.float32),
            "truth",
            "1",
            None,
        )
        for c in centres
    ]
    acquisition = documents.run["acquisition"]
    input_hash = "sha256:" + f"{documents.run['seed']:064x}"
    blurred = (
        {"blur": {"block_px": blocks.tolist(), "native_gsd_m": (blocks * gsd).tolist()}}
        if blocks.max() > 1
        else {}
    )
    extra = blurred | {
        "camera": {"rows": rows, "columns": columns, "nadir_gsd_m": gsd},
        "acquisition": {"sensor_altitude_m": altitude, **acquisition},
        "labels": {
            "class_mask": {"0": ground, "1": "vehicle"},
            "instance_mask": {
                "0": "ground",
                **{str(o.instance_id): k for k, o in scene.objects.items()},
            },
            "abundance": MATERIALS,
        },
        "versions": {"orss": "fake"},
        "core": rust_core.core_in_use(),
        "assets": [
            {
                "title": "A car",
                "author": "Someone",
                "licence": "CC0-1.0",
                "source_url": "https://example.org/car",
            }
        ],
        "attributions": [
            {"collections": ["used"], "notice": "A fake collection's notice."},
            {"collections": ["unused"], "notice": "A notice nobody owes."},
        ],
    }
    product = Product(
        tuple(Layer(n, d, k, u, t) for n, d, k, u, t in layers),
        Provenance(
            renderer_name="fake",
            renderer_version="1",
            input_documents_hash=input_hash,
            spectra=(
                SpectrumSource("used:1", "CC0-1.0", "A made-up spectrum."),
                SpectrumSource("used:2", "CC0-1.0", "A made-up spectrum."),
            ),
            seed=documents.run["seed"],
            extra=extra,
        ),
    )
    run = work / "run"
    run.mkdir()
    write_zarr(product, run, "product.zarr")
    (run / "ATTRIBUTION.md").write_text("# Attribution\n")
    folder = None if documents.site is None else documents.site.folder
    facts = None
    if documents.named_sensor:  # half the light arrives, all of it in the first band
        share = np.full(len(table), 0.5)
        share[0] = 1.0
        ratio = None if sensor.noise is None else ratio_noise_from_spec(sensor)
        per_radiance = np.full(len(table), FAKE_DN_REFLECTANCE_PER_RADIANCE)
        facts = BandFacts(
            share,
            np.full(len(table), 3.0),
            ratio,
            None if ratio is None else per_radiance,
        )
    return Rendered(run, scene, sensor, input_hash, assets_dir=folder, bands=facts)
