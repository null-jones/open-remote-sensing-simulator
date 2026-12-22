"""One chip: the files a training set needs, from the product of one run.

The image is what a calibrated camera would report: the run's digital numbers, which carry the
sensor's noise, turned back into apparent reflectance. The clean radiance lies beside it.
Optical blur (WP-1.7d) is not modelled; when it is, it belongs in the run, between the
radiance and the detector, and reaches the chip through the digital numbers.

The files of a chip (``docs/datasets.md``) open with tifffile, Pillow, NumPy and ``json``.
"""

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from orss.core import SpectralGrid
from orss.errors import OrssError
from orss.factory.labels import (
    CLASSES,
    NO_LABEL,
    SURFACES,
    VehicleLabel,
    class_map,
    surface_abundance,
    surface_map,
    vehicle_labels,
)
from orss.instrument import (
    analytic_snr,
    band_set_from_spec,
    calibration,
    detector_parameters_from_spec,
    radiance_from_dn,
)
from orss.instrument.spec.models import SensorSpec
from orss.io import read_zarr
from orss.render.camera import Camera
from orss.scene.spec.models import SceneSpec

__all__ = ["RGB_WHITE", "draw_overlay", "export_chip"]

RGB_WHITE = 0.45
"""The apparent reflectance shown as white in ``rgb.png``; the same for every chip."""
_GAMMA = 2.2
_RGB_NM = (670.0, 560.0, 475.0)
_SUNLIT, _SHADOWED = 0.05, 0.95  # shadow_fraction, as the run's own noise summary
_LAYERS = (
    "radiance",
    "dn",
    "saturated",
    "toa_reflectance",
    "surface_reflectance",
    "abundance",
    "shadow_fraction",
    "instance_mask",
    "class_mask",
)


def _load(run_dir: Path) -> tuple[dict[str, NDArray[Any]], dict[str, Any], list[float]]:
    with read_zarr(run_dir / "product.zarr") as product:
        if missing := [name for name in _LAYERS if name not in product.names]:
            raise OrssError(f"the run lacks the layers {', '.join(missing)}; add them to outputs")
        layers = {name: np.asarray(product[name][...]) for name in product.names}
        provenance = product.provenance
        assert provenance is not None  # noqa: S101 - a run product always has one
        extra = json.loads(provenance.to_json())["extra"]
        bands = product["radiance"].bands
        assert bands is not None  # noqa: S101 - a radiance layer always has bands
        centres = [float(c) for c in bands.centre_nm]
    return layers, extra, centres


def _camera(extra: Mapping[str, Any]) -> Camera:
    camera, place = extra["camera"], extra["acquisition"]
    east, north = place["scene_centre_offset_m"]
    return Camera(
        camera["rows"],
        camera["columns"],
        camera["nadir_gsd_m"],
        place["sensor_altitude_m"],
        place["view_zenith_deg"],
        place["view_azimuth_deg"],
        heading_deg=place.get("image_top_azimuth_deg", 0.0),
        target_m=(east, north, 0.0),
    )


def _median(values: NDArray[Any], chosen: NDArray[np.bool_]) -> float | None:
    picked = values[chosen]
    picked = picked[np.isfinite(picked)]
    return round(float(np.median(picked)), 5) if picked.size else None


def _noise(
    layers: Mapping[str, NDArray[Any]],
    signal_e: NDArray[np.float64],
    params: Any,
    centres: list[float],
) -> dict[str, Any]:
    """Median noise of a sunlit and of a shadowed pixel, as a fraction of its signal: the
    sensor's own (from the noise budget) and the renderer's (the run's upper estimate)."""
    sensor = 1.0 / np.asarray(analytic_snr(signal_e, params).snr)
    shadow = layers["shadow_fraction"]
    where = {"sunlit": shadow <= _SUNLIT, "shadowed": shadow >= _SHADOWED}
    out: dict[str, Any] = {}
    for name, chosen in where.items():
        record: dict[str, Any] = {"pixels": int(chosen.sum()), "bands": {}}
        for i, centre in enumerate(centres):
            layer = layers.get(f"radiance_noise_{centre:.0f}nm")
            record["bands"][f"{centre:.0f}"] = {
                "electrons": _median(signal_e[:, :, i], chosen),
                "sensor": _median(sensor[:, :, i], chosen),
                "render": None if layer is None else _median(layer, chosen),
            }
        out[name] = record
    return out


def _rgb(image: NDArray[np.float32], centres: list[float]) -> NDArray[np.uint8]:
    bands = [int(np.argmin([abs(c - wanted) for c in centres])) for wanted in _RGB_NM]
    scaled = np.clip(image[:, :, bands] / RGB_WHITE, 0.0, 1.0) ** (1.0 / _GAMMA)
    pixels: NDArray[np.uint8] = np.floor(255.0 * scaled + 0.5).astype(np.uint8)
    return pixels


def _tiff(path: Path, data: NDArray[Any]) -> None:
    tifffile.imwrite(
        path,
        data,
        photometric="minisblack",
        planarconfig="contig" if data.ndim == 3 else None,
        compression="zlib",
        metadata=None,
    )


def _json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")


def draw_overlay(
    rgb: NDArray[np.uint8],
    vehicles: list[Mapping[str, Any]],
    instance: NDArray[Any],
    scale: int = 3,
) -> Image.Image:
    """The picture with each vehicle's mask tinted and its box drawn (yellow; red where cut by
    the edge, grey where ``iscrowd``), ``scale`` times as large."""
    tinted = rgb.astype(np.float64)
    boxes = []
    for vehicle in vehicles:
        colour = (
            (160, 160, 160)
            if vehicle["iscrowd"]
            else (255, 60, 60)
            if vehicle["truncated"]
            else (255, 220, 0)
        )
        mask = instance == vehicle["instance_id"]
        tinted[mask] = 0.6 * tinted[mask] + 0.4 * np.array(colour)
        boxes.append((vehicle, colour))
    picture = Image.fromarray(tinted.astype(np.uint8))
    picture = picture.resize(
        (picture.width * scale, picture.height * scale), Image.Resampling.NEAREST
    )
    draw = ImageDraw.Draw(picture)
    for vehicle, colour in boxes:
        x, y, w, h = vehicle["bbox"]
        draw.rectangle(
            [x * scale, y * scale, (x + w) * scale - 1, (y + h) * scale - 1], outline=colour
        )
        draw.text((x * scale + 2, y * scale + 1), f"{vehicle['visible_fraction']:.2f}", fill=colour)
    return picture


def export_chip(
    run_dir: Path,
    scene: SceneSpec,
    sensor: SensorSpec,
    assets_dir: Path,
    out: Path,
    chip_id: str,
    facts: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the chip of the run in ``run_dir`` into the new folder ``out``.

    Args:
        run_dir: a run's output folder, with the dataset's outputs.
        scene, sensor: the run's scene and sensor documents.
        assets_dir: the scene document's folder, for mesh files.
        out: the chip's folder; must not exist.
        chip_id: written into ``chip.json``.
        facts: more for ``chip.json`` (the draw, the split).

    Returns:
        The content of ``chip.json``: among others the calibration (W m^-2 sr^-1 nm^-1 per DN
        and the factor from radiance to apparent reflectance, per band) and the noise of a
        median sunlit and shadowed pixel, sensor against renderer.

    Raises:
        OrssError: the run lacks a layer, or has a class or material the dataset does not know.
    """
    layers, extra, centres = _load(run_dir)
    camera = _camera(extra)
    lows = [b.center_nm - 3 * b.fwhm_nm for b in sensor.band_table() if b.fwhm_nm]
    highs = [b.center_nm + 3 * b.fwhm_nm for b in sensor.band_table() if b.fwhm_nm]
    grid = SpectralGrid.regular(math.floor(min(lows)), math.ceil(max(highs)), 1.0)
    params = detector_parameters_from_spec(sensor)
    found = calibration(grid, band_set_from_spec(sensor, grid), params)

    radiance = layers["radiance"].astype(np.float64)
    lit = radiance > 0
    factor = np.array(
        [
            np.median(
                layers["toa_reflectance"][:, :, i][lit[:, :, i]] / radiance[:, :, i][lit[:, :, i]]
            )
            for i in range(radiance.shape[2])
        ]
    )
    image = (radiance_from_dn(layers["dn"], found) * factor).astype(np.float32)
    assert params.gain_electrons_per_dn is not None  # noqa: S101 - resolved on creation
    signal = radiance * params.gain_electrons_per_dn / found.gain_w_m2_sr_nm

    labels = extra["labels"]
    classes = class_map(layers["class_mask"], labels["class_mask"])
    grouped = surface_abundance(layers["abundance"], labels["abundance"])
    instance = np.maximum(layers["instance_mask"], 0).astype(np.uint16)
    vehicles = [_annotation(v) for v in vehicle_labels(instance, scene, assets_dir, camera)]
    rgb = _rgb(image, centres)

    out.mkdir(parents=True)
    _tiff(out / "image.tif", image)
    _tiff(out / "radiance.tif", layers["radiance"].astype(np.float32))
    _tiff(out / "surface_reflectance.tif", layers["surface_reflectance"].astype(np.float32))
    _tiff(out / "shadow.tif", layers["shadow_fraction"].astype(np.float32))
    np.save(out / "abundance.npy", grouped)
    Image.fromarray(rgb).save(out / "rgb.png")
    Image.fromarray(classes).save(out / "mask_class.png")
    Image.fromarray(surface_map(grouped)).save(out / "mask_surface.png")
    Image.fromarray(instance).save(out / "mask_instance.png")
    _json(out / "annotations.json", vehicles)
    chip = {
        **(facts or {}),
        "id": chip_id,
        "rows": camera.rows,
        "columns": camera.cols,
        "gsd_m": camera.gsd_m,
        "bands_nm": centres,
        "classes": list(CLASSES),
        "surfaces": list(SURFACES),
        "no_label": NO_LABEL,
        "calibration": {
            "radiance_w_m2_sr_nm_per_dn": found.gain_w_m2_sr_nm.tolist(),
            "radiance_offset_w_m2_sr_nm": found.offset_w_m2_sr_nm.tolist(),
            "reflectance_per_radiance": factor.tolist(),
        },
        "saturated_share": float(layers["saturated"].any(axis=2).mean()),
        "noise": _noise(layers, signal, params, centres),
        "vehicles": len(vehicles),
    }
    _json(out / "chip.json", chip)
    return chip


def _annotation(label: VehicleLabel) -> dict[str, Any]:
    return {
        "instance_id": label.instance_id,
        "name": label.name,
        "bbox": list(label.bbox),
        "segmentation": dict(label.segmentation),
        "area": label.visible_px,
        "visible_px": label.visible_px,
        "visible_fraction": label.visible_fraction,
        "inside_fraction": label.inside_fraction,
        "truncated": label.truncated,
        "iscrowd": int(label.iscrowd),
    }
