"""One chip: the files a training set needs, from the product of one run.

The image is what a calibrated camera would report: the run's digital numbers, which carry the
sensor's noise, turned back into apparent reflectance. The clean radiance lies beside it.
Optical blur (WP-1.7d) is not modelled; when it is, it belongs in the run, between the
radiance and the detector, and reaches the chip through the digital numbers.

The files of a chip (``docs/guides/datasets.md``) open with tifffile, Pillow, NumPy and ``json``.
They have no georeference.
"""

import csv
import hashlib
import importlib
import io
import json
import math
import shutil
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from orss import _os
from orss.core import SpectralGrid
from orss.errors import OrssError
from orss.factory.labels import (
    CLASSES,
    INSTANCE_CLASSES,
    NO_LABEL,
    SURFACES,
    VehicleLabel,
    class_map,
    ground_classes,
    surface_abundance,
    surface_map,
    vehicle_labels,
)
from orss.factory.noise import MEDIAN_OF_TRUE, REGIONS
from orss.instrument import (
    RatioNoise,
    analytic_snr,
    band_set_from_spec,
    calibration,
    detector_parameters_from_spec,
    pattern_record,
    radiance_from_dn,
)
from orss.instrument.spec.models import FramingCamera, SensorSpec
from orss.io import read_zarr
from orss.render.camera import Camera
from orss.scene.spec.models import SceneSpec
from orss.truth.instances import Instances, instance_statistics
from orss.truth.names import instance_name

__all__ = [
    "CHIP_FORMAT_VERSION",
    "INSTANCES_NAME",
    "OPAQUE_GROUND_SHARE",
    "RGB_WHITE",
    "BandFacts",
    "draw_overlay",
    "export_chip",
    "value_digest",
]

# the package's ``car_park`` is the function; the module has the vehicle models
_CAR_PARK = importlib.import_module("orss.scene.recipes.car_park")
_MAX_INSTANCE = np.iinfo(np.uint16).max
_ANNOTATION_IDS = _MAX_INSTANCE + 1  # per image
CHIP_FORMAT_VERSION = 2
"""``chip.json``'s ``format_version``. 2: ``mask_instance.png`` numbers the instances the chip
shows from 1 and ``instances.csv`` says what each number is. Chips without the field (1) hold
the scene's instance ids in the mask."""
INSTANCES_NAME = "instances.csv"
_CATEGORIES = [{"id": i, "name": n} for i, n in enumerate(INSTANCE_CLASSES, 1)]
_VEHICLES = ("vehicle", "truck")
_ATTRIBUTION = "ATTRIBUTION.md"
_CITED_SOURCES = ("Sun spectrum", "Gas absorption table")

RGB_WHITE = 0.45
"""The apparent reflectance shown as white in ``rgb.png``; the same for every chip."""
OPAQUE_GROUND_SHARE = 0.05
"""A band in which a white ground adds less than this apparent reflectance at the sensor shows
air, not ground (chosen)."""
_GAMMA = 2.2
_RGB_NM = (670.0, 560.0, 475.0)
_SUNLIT, _SHADOWED = 0.05, 0.95  # shadow_fraction, as the run's own noise summary
_DN_LAYERS = ("dn", "saturated")
_LAYERS = (
    "radiance",
    "toa_reflectance",
    "surface_reflectance",
    "abundance",
    "shadow_fraction",
    "instance_mask",
    "class_mask",
)


@dataclass(frozen=True)
class BandFacts:
    """What a set with a named sensor records about its bands, from the run's atmosphere."""

    ground_share: NDArray[np.float64]
    """Per band, the apparent reflectance that a white ground adds at the sensor: the share of
    the ground's light that arrives, direct and diffuse, both ways."""
    reflectance_per_radiance: NDArray[np.float64]
    """``pi / (E_toa cos(sun zenith))`` per band, (W m^-2 sr^-1 nm^-1)^-1."""
    ratio: RatioNoise | None = None
    """The noise by ratio at the drawn pixel size, as the run used it."""
    dn_reflectance_per_radiance: NDArray[np.float64] | None = None
    """The same, as the product's digital numbers take reflectance (with noise by ratio)."""


def _load(
    run_dir: Path, digital: bool = True
) -> tuple[dict[str, NDArray[Any]], dict[str, Any], list[float], dict[str, Any]]:
    with read_zarr(run_dir / "product.zarr") as product:
        wanted = (*_LAYERS, *(_DN_LAYERS if digital else ()))
        if missing := [name for name in wanted if name not in product.names]:
            raise OrssError(f"the run lacks the layers {', '.join(missing)}; add them to outputs")
        layers = {name: np.asarray(product[name][...]) for name in product.names}
        provenance = product.provenance
        assert provenance is not None  # noqa: S101 - a run product always has one
        made = json.loads(provenance.to_json())
        extra = made.pop("extra")
        bands = product["radiance"].bands
        assert bands is not None  # noqa: S101 - a radiance layer always has bands
        centres = [float(c) for c in bands.centre_nm]
    return layers, extra, centres, made


def _beyond(
    camera: Camera, extent: Sequence[tuple[float, float, float, float]]
) -> NDArray[np.bool_]:
    """Pixels whose centre sees ground outside every rectangle ``(west, south, east, north)``."""
    columns, rows = np.meshgrid(np.arange(camera.cols) + 0.5, np.arange(camera.rows) + 0.5)
    origin, direction = camera.rays(columns, rows)
    ground = origin - direction * (origin[..., 2] / direction[..., 2])[..., None]
    x, y = ground[..., 0], ground[..., 1]
    inside = np.zeros(x.shape, bool)
    for west, south, east, north in extent:
        inside |= (x >= west) & (x <= east) & (y >= south) & (y <= north)
    return ~inside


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


def _refuse_other_documents(
    scene: SceneSpec,
    sensor: SensorSpec,
    extra: Mapping[str, Any],
    centres: list[float],
    made: Mapping[str, Any],
    input_hash: str | None,
    partial: bool,
) -> None:
    """Refuse a run that was not made from these documents. With ``partial`` the run need not
    name every object."""
    wrong = []
    if input_hash is not None and made["input_documents_hash"] != input_hash:
        wrong.append("the input hash")
    labels = extra["labels"]
    names = {int(k): v for k, v in labels["instance_mask"].items() if int(k)}
    # the parts of one group share an id, and a run names it after one of them or the group
    named: dict[int, set[str]] = {}
    for key, obj in scene.objects.items():
        named.setdefault(obj.instance_id, set()).update({key, obj.group or key})
    # a saved scene's product names its scattered copies by ranges, and only those of a
    # table that the image shows
    if not scene.scatter and (
        any(n not in named.get(i, ()) for i, n in names.items())
        or any(instance_name(labels, i) not in (None, *n) for i, n in named.items())
        or (not partial and names.keys() != named.keys())
    ):
        wrong.append("the object names")
    bands = [b.center_nm for b in sensor.band_table()]
    if len(bands) != len(centres) or not np.allclose(bands, centres, rtol=0, atol=1e-6):
        wrong.append("the bands")
    optics, found = sensor.camera, extra["camera"]
    if isinstance(optics, FramingCamera):
        altitude = extra["acquisition"]["sensor_altitude_m"]
        gsd = altitude * optics.pixel_pitch_um * 1e-3 / optics.focal_length_mm
        if (optics.rows, optics.columns) != (found["rows"], found["columns"]) or not math.isclose(
            gsd, found["nadir_gsd_m"], rel_tol=1e-9
        ):
            wrong.append("the image size or ground pixel")
    if wrong:
        raise OrssError(
            f"the run does not belong to these scene and sensor documents: {', '.join(wrong)} "
            "differ; pass the documents the run was made from"
        )


def _median(values: NDArray[Any], chosen: NDArray[np.bool_]) -> float | None:
    picked = values[chosen]
    picked = picked[np.isfinite(picked)]
    return round(float(np.median(picked)), 5) if picked.size else None


def _rms(values: NDArray[Any], chosen: NDArray[np.bool_]) -> float | None:
    """Root mean square: of standard errors, the root of their mean variance."""
    picked = values[chosen]
    picked = picked[np.isfinite(picked)].astype(np.float64)
    return round(float(np.sqrt(np.mean(picked**2))), 5) if picked.size else None


def _noise_layer(
    layers: Mapping[str, NDArray[Any]], centre: float, fwhm: float | None
) -> NDArray[Any] | None:
    """The run's noise layer of a band: at its wavelength, or with ``fwhm`` within half of it."""
    found = layers.get(f"radiance_noise_{centre:.0f}nm")
    if found is not None or fwhm is None:
        return found
    near = {
        float(name.removeprefix("radiance_noise_").removesuffix("nm")): name
        for name in layers
        if name.startswith("radiance_noise_")
    }
    close = [w for w in near if abs(w - centre) <= fwhm / 2]
    return layers[near[min(close, key=lambda w: abs(w - centre))]] if close else None


def _noise(
    layers: Mapping[str, NDArray[Any]],
    signal_e: NDArray[np.float64] | None,
    params: Any,
    centres: list[float],
    vehicle_ids: list[int],
    classes: NDArray[np.uint8],
    *,
    own: NDArray[np.float64] | None = None,
    fwhms: Sequence[float | None] | None = None,
) -> dict[str, Any]:
    """Median noise of a pixel of each region (:mod:`orss.factory.noise`), as a fraction of
    its signal: the sensor's own (from the noise budget) and the renderer's (the run's
    measurement, corrected for the median). ``signal_e``: electrons, None without a detector,
    and ``params`` the detector's; ``own``: else the sensor's noise over the signal, if it
    states one; ``fwhms``: of a named sensor, whose noise layers are near its bands."""
    if own is None and params is not None and signal_e is not None:
        own = 1.0 / np.asarray(analytic_snr(signal_e, params).snr)
    shadow = layers["shadow_fraction"]
    instance = layers["instance_mask"]
    ground, vehicle = instance == 0, np.isin(instance, vehicle_ids)
    container = (classes == CLASSES.index("container")) & ~ground & ~vehicle
    # a region of their own: far noisier than roofs and kerbs, which would hide them
    plants = np.isin(classes, [CLASSES.index("tree"), CLASSES.index("shrub")]) & ~ground
    where = {
        "sunlit_ground": ground & (shadow <= _SUNLIT),
        "shadowed_ground": ground & (shadow >= _SHADOWED),
        "vehicles": vehicle,
        "containers": container,
        "trees_and_shrubs": plants & ~vehicle,
        "other_objects": (instance > 0) & ~vehicle & ~plants & ~container,
    }
    out: dict[str, Any] = {}
    for name in REGIONS:
        chosen = where[name]
        record: dict[str, Any] = {"pixels": int(chosen.sum()), "bands": {}}
        for i, centre in enumerate(centres):
            layer = _noise_layer(layers, centre, None if fwhms is None else fwhms[i])
            render = None if layer is None else _median(layer, chosen)
            record["bands"][f"{centre:g}"] = {
                "electrons": None if signal_e is None else _median(signal_e[:, :, i], chosen),
                "sensor": None if own is None else _median(own[:, :, i], chosen),
                "render": None if render is None else round(render / MEDIAN_OF_TRUE, 5),
                "render_rms": None if layer is None else _rms(layer, chosen),
            }
        out[name] = record
    return out


def _block_px(extra: Mapping[str, Any], bands: int) -> NDArray[np.float64]:
    """Side of each band's own pixel in image pixels, as the run records it; 1 without blur."""
    return np.asarray(extra.get("blur", {}).get("block_px", [1] * bands), np.float64)


def _band_gsd_m(extra: Mapping[str, Any], bands: int) -> list[float]:
    """Ground pixel each band is recorded at, m: a coarse band's values repeat over blocks."""
    native = extra.get("blur", {}).get("native_gsd_m")
    nadir = extra["camera"]["nadir_gsd_m"]
    return [round(float(v), 3) for v in (native or [nadir] * bands)]


def _calibration_grid(table: Sequence[Any], *, named: bool) -> SpectralGrid:
    """A grid that resolves every band; for a set of ``bands`` as it has always been."""
    if named:
        supports = [b.support_nm() for b in table]
        step = min(1.0, min(b.fwhm_nm for b in table) / 3)
        low = math.floor(min(s[0] for s in supports))
        count = math.ceil((max(s[1] for s in supports) - low) / step)
        return SpectralGrid.regular(low, low + count * step, step)
    lows = [b.center_nm - 3 * b.fwhm_nm for b in table if b.fwhm_nm]
    highs = [b.center_nm + 3 * b.fwhm_nm for b in table if b.fwhm_nm]
    return SpectralGrid.regular(math.floor(min(lows)), math.ceil(max(highs)), 1.0)


def _rgb(image: NDArray[np.float32], centres: list[float]) -> NDArray[np.uint8]:
    bands = [int(np.argmin([abs(c - wanted) for c in centres])) for wanted in _RGB_NM]
    scaled = np.clip(image[:, :, bands] / RGB_WHITE, 0.0, 1.0) ** (1.0 / _GAMMA)
    pixels: NDArray[np.uint8] = np.floor(255.0 * scaled + 0.5).astype(np.uint8)
    return pixels


def _tiff(
    path: Path,
    data: NDArray[Any],
    quantity: str,
    unit: str,
    bands: list[str],
    centres_nm: list[float],
    fwhm_nm: list[float] | None = None,
    missing: float | str = "NaN",
) -> None:
    """A float32 TIFF whose ImageDescription says, as JSON, what it holds: the quantity, its
    unit, the names and centres of the bands (in the order of the last axis), ``scale`` (values
    are stored as they are) and the value for missing data."""
    description: dict[str, Any] = {
        "quantity": quantity,
        "unit": unit,
        "bands": bands,
        "scale": 1,
        "nodata": missing,
    }
    if bands:
        description["wavelength_nm"] = centres_nm
        if fwhm_nm is not None:
            description["fwhm_nm"] = fwhm_nm
    tifffile.imwrite(
        path,
        data,
        photometric="minisblack",
        planarconfig="contig" if data.ndim == 3 else None,
        compression="zlib",
        metadata=None,
        description=json.dumps(description, separators=(",", ":")),
    )


def _npz(path: Path, arrays: Mapping[str, NDArray[Any]]) -> None:
    """A compressed NumPy archive with no time of writing in it, so that the same values give
    the same bytes."""
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in arrays.items():
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, np.asarray(data), allow_pickle=False)
            entry = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o644 << 16
            archive.writestr(entry, buffer.getvalue())


def _json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )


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
    of_colour: dict[tuple[int, int, int], list[int]] = {}
    for vehicle in vehicles:
        colour = (
            (160, 160, 160)
            if vehicle["iscrowd"]
            else (255, 60, 60)
            if vehicle["truncated"]
            else (255, 220, 0)
        )
        of_colour.setdefault(colour, []).append(vehicle["instance_id"])
        boxes.append((vehicle, colour))
    for colour, numbers in of_colour.items():  # one pass of the image for each colour
        mask = np.isin(instance, numbers)
        tinted[mask] = 0.6 * tinted[mask] + 0.4 * np.array(colour)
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


def value_digest(data: NDArray[Any]) -> str:
    """SHA-256 of an array's type, shape and values: the same on every machine that decodes
    the same pixels, whatever the compressor wrote."""
    out = hashlib.sha256(f"{data.dtype.str}{data.shape}".encode())
    out.update(np.ascontiguousarray(data).tobytes())
    return out.hexdigest()


def _vehicle(name: str, scene: SceneSpec) -> tuple[str | None, str | None]:
    """The asset id and kind of a vehicle object; ``None`` for a plain shape."""
    path = getattr(scene.objects[name].geometry, "path", None)
    if path is None:
        return None, None
    asset = path.split("/")[-2].rsplit(".", 1)[0]
    kind = next((k for k, ids in _CAR_PARK.VEHICLE_KINDS.items() if asset in ids), None)
    return asset, kind


def export_chip(
    run_dir: Path,
    scene: SceneSpec,
    sensor: SensorSpec,
    assets_dir: Path,
    out: Path,
    chip_id: str,
    facts: Mapping[str, Any] | None = None,
    *,
    image_id: int = 0,
    input_hash: str | None = None,
    sources: Mapping[str, str] | None = None,
    extent: Sequence[tuple[float, float, float, float]] | None = None,
    other_surfaces: bool = False,
    bands: BandFacts | None = None,
) -> dict[str, Any]:
    """Write the chip of the run in ``run_dir`` into the new folder ``out``.

    The chip is written beside ``out`` and renamed into place, so ``out`` is whole or absent.

    Args:
        run_dir: a run's output folder, with the dataset's outputs.
        scene, sensor: the run's scene and sensor documents.
        assets_dir: the scene document's folder, for mesh files.
        out: the chip's folder; must not exist.
        chip_id: written into ``chip.json``.
        facts: more for ``chip.json`` (the draw, the split).
        image_id: the COCO image id, unique in the dataset; annotation ids are
            ``image_id * 65536 + number``, ``number`` being the object's in this chip's
            ``mask_instance.png``: they depend on the chip alone, so they never collide
            between chips and do not change when a set grows.
        input_hash: the hash of the run's input documents, if known; a run with another one
            is refused. Without it the documents are compared by object names, bands, image
            size and ground pixel only, so a run that differs in view or sun passes, and
            ``chip.json`` says ``view_and_sun_verified: false``.

        sources: what cites the sun and the gas table, added to ``ATTRIBUTION.md``.
        extent: the ground the scene describes, as rectangles (west, south, east, north),
            metres; ground seen outside them has no class and no surface
            (:data:`~orss.factory.labels.NO_LABEL`, zero abundance).
        other_surfaces: a material without a surface group is ``other``, not refused.
        bands: for a set with a named sensor: the chip then also holds ``image.npz``, the
            product's digital numbers (``dn.tif``), band widths and the bands the air closes.

    Returns:
        The content of ``chip.json``: among others the calibration (W m^-2 sr^-1 nm^-1 per DN
        and the factor from radiance to apparent reflectance, per band), the noise of a
        median sunlit and shadowed pixel (sensor against renderer), the run's provenance and
        a hash of the values in each image file.

    Raises:
        OrssError: ``out`` exists, the run does not belong to the documents, lacks a layer, or
            has a class or material the dataset cannot hold, or shows more than 65535 instances.
    """
    exists = OrssError(f"{out} already exists; a chip is written into a new folder")
    if out.exists():
        raise exists
    digital = sensor.has_digital_numbers
    layers, extra, centres, made = _load(run_dir, digital)
    _refuse_other_documents(scene, sensor, extra, centres, made, input_hash, other_surfaces)
    if scene.scatter:
        from orss.services.specs.crosscheck import expand_scene

        scene = expand_scene(scene, assets_dir)
    seen = instance_statistics(layers["instance_mask"])
    if len(seen.ids) > _MAX_INSTANCE:
        raise OrssError(
            f"the chip shows {len(seen.ids)} instances; mask_instance.png (16 bits) numbers at "
            f"most {_MAX_INSTANCE}"
        )
    camera = _camera(extra)
    table = sensor.band_table()
    radiance = layers["radiance"].astype(np.float64)
    lit = radiance > 0
    if bands is None:
        factor = np.array(
            [
                np.median(
                    layers["toa_reflectance"][:, :, i][lit[:, :, i]]
                    / radiance[:, :, i][lit[:, :, i]]
                )
                for i in range(radiance.shape[2])
            ]
        )
    else:  # a band the air closes may have no lit pixel
        factor = bands.reflectance_per_radiance

    params: Any = None
    signal = own = per_dn = offset = None
    if not digital:  # no noise is stated: the camera's radiance, as it is
        image = (radiance * factor).astype(np.float32)
    elif sensor.noise is not None:
        if bands is None or bands.ratio is None or bands.dn_reflectance_per_radiance is None:
            raise OrssError("a sensor with noise by ratio needs the run's band facts")
        ratio = bands.ratio
        per_dn = 1.0 / (ratio.dn_per_unit_reflectance * bands.dn_reflectance_per_radiance)
        offset = -ratio.offset_dn * per_dn
        image = ((layers["dn"] * per_dn + offset) * factor).astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            own = ratio.noise_std_w_m2_sr_nm(radiance) / radiance
    else:
        grid = _calibration_grid(table, named=bands is not None)
        params = detector_parameters_from_spec(sensor)
        found = calibration(grid, band_set_from_spec(sensor, grid), params)
        # a band recorded in pixels ``block`` image pixels wide collects ``block**2`` times the
        # light of an image pixel (services.run.spatial)
        light = _block_px(extra, len(centres)) ** 2
        found = replace(
            found,
            gain_w_m2_sr_nm=found.gain_w_m2_sr_nm / light,
            offset_w_m2_sr_nm=found.offset_w_m2_sr_nm / light,
        )
        per_dn, offset = found.gain_w_m2_sr_nm, found.offset_w_m2_sr_nm
        image = (radiance_from_dn(layers["dn"], found) * factor).astype(np.float32)
        assert params.gain_electrons_per_dn is not None  # noqa: S101 - resolved on creation
        signal = radiance * params.gain_electrons_per_dn / per_dn

    labels = extra["labels"]
    ground = layers["instance_mask"] == 0
    grouped = surface_abundance(
        layers["abundance"], labels["abundance"], ground, others=other_surfaces
    )
    surfaces = surface_map(grouped)
    classes = ground_classes(
        class_map(layers["class_mask"], labels["class_mask"]), surfaces, ground
    )
    # the chip's own numbers, 1 to the count seen, in the order of the scene's ids
    instance = np.where(
        layers["instance_mask"] > 0,
        np.searchsorted(seen.ids, layers["instance_mask"]) + 1,
        0,
    ).astype(np.uint16)
    if extent is not None:
        beyond = ground & _beyond(camera, extent)
        classes[beyond] = NO_LABEL
        surfaces[beyond] = NO_LABEL
        grouped[beyond] = 0.0
    annotated = [
        _annotation(
            v,
            image_id,
            int(np.searchsorted(seen.ids, v.instance_id)) + 1,
            *_vehicle(v.name, scene),
        )
        for v in vehicle_labels(layers["instance_mask"], scene, assets_dir, camera, seen)
    ]
    vehicles = [a for a in annotated if INSTANCE_CLASSES[a["category_id"] - 1] in _VEHICLES]
    rgb = _rgb(image, centres)

    names = [b.name or b.id for b in table]
    spectral = {
        "image": (image, "apparent reflectance", "1"),
        "radiance": (layers["radiance"].astype(np.float32), "radiance", "W m-2 sr-1 nm-1"),
        "surface_reflectance": (
            layers["surface_reflectance"].astype(np.float32),
            "surface reflectance",
            "1",
        ),
    }
    fwhm = None if bands is None else [float(b.fwhm_nm) for b in table]
    dn = layers["dn"] if digital and bands is not None else None
    shadow = layers["shadow_fraction"].astype(np.float32)
    masks: dict[str, NDArray[Any]] = {
        "mask_class": classes,
        "mask_surface": surfaces,
        "mask_instance": instance,
    }
    hashes = {name: value_digest(data) for name, (data, _, _) in spectral.items()}
    hashes |= {name: value_digest(data) for name, data in masks.items()}
    hashes |= {
        "shadow": value_digest(shadow),
        "abundance": value_digest(grouped),
        "rgb": value_digest(rgb),
    }
    if dn is not None:
        hashes["dn"] = value_digest(dn)
    extras = ("versions", "material_pack_sha256", "samples_per_pixel", "assets")
    chip = {
        **(facts or {}),
        "id": chip_id,
        "image_id": image_id,
        "rows": camera.rows,
        "columns": camera.cols,
        "gsd_m": camera.gsd_m,
        "bands_nm": centres,
        "band_names": names,
        "classes": list(CLASSES),
        "surfaces": list(SURFACES),
        "no_label": NO_LABEL,
        "calibration": {
            "radiance_w_m2_sr_nm_per_dn": None if per_dn is None else per_dn.tolist(),
            "radiance_offset_w_m2_sr_nm": None if offset is None else offset.tolist(),
            "reflectance_per_radiance": factor.tolist(),
        },
        "saturated_share": float(layers["saturated"].any(axis=2).mean()) if digital else 0.0,
        "noise": _noise(
            layers,
            signal,
            params,
            centres,
            [v["scene_instance_id"] for v in vehicles],
            classes,
            own=own,
            fwhms=fwhm,
        ),
        # radiance.tif and image.tif have it; surface_reflectance.tif and the labels do not
        "blur": _blur(sensor),
        # only for a detector with a fixed pattern, so that other chips are as before. The
        # pattern is the camera's: every chip of a set has the same one
        **({} if params is None else _fixed_pattern(params)),
        **(
            {}
            if bands is None
            else _band_record(sensor, bands, fwhm or [])
            | {"band_gsd_m": _band_gsd_m(extra, len(centres))}
        ),
        "format_version": CHIP_FORMAT_VERSION,
        "vehicles": len(vehicles),
        "instances": len(annotated),
        "seen_instances": len(seen.ids),
        # pixels of a vehicle in mask_instance where mask_class says something else
        "vehicle_pixels_of_another_class": _of_another_class(instance, classes, vehicles),
        "material_share": {
            name: round(float(np.mean(layers["abundance"][:, :, i])), 6)
            for i, name in enumerate(labels["abundance"])
        },
        "view_and_sun_verified": input_hash is not None,
        "run": {
            "input_documents_hash": made["input_documents_hash"],
            "renderer": f"{made['renderer_name']} {made['renderer_version']}",
            "seed": str(made["seed"]),
            **{key: extra.get(key) for key in extras},
            # spectra completed by estimate, as the run records them
            "gap_fills": extra.get("gap_fills") or [],
            "core": extra.get("core"),
            # which tracer's loop made the picture: the core may leave a scene to Python's
            "loop": extra.get("renderer", {}).get("tracer", {}).get("loop"),
        },
        "sha256_of_values": hashes,
    }
    attributions = {
        "assets": extra.get("assets", []),
        "spectra": made.get("spectra", []),
        "collections": extra.get("attributions", []),
    }
    coco = {
        "images": [
            {"id": image_id, "file_name": "rgb.png", "width": camera.cols, "height": camera.rows}
        ],
        "annotations": annotated,
        "categories": _CATEGORIES,
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        for name, (data, quantity, unit) in spectral.items():
            _tiff(staging / f"{name}.tif", data, quantity, unit, names, centres, fwhm)
        if dn is not None:
            _tiff(staging / "dn.tif", dn, "digital numbers", "DN", names, centres, fwhm, 0)
        if fwhm is not None:
            _npz(
                staging / "image.npz",
                {
                    "image": image,
                    "wavelength_nm": np.array(centres),
                    "fwhm_nm": np.array(fwhm),
                    "gsd_m": np.array(_band_gsd_m(extra, len(centres))),
                    "band_names": np.array(names),
                },
            )
        _tiff(staging / "shadow.tif", shadow, "shadow fraction", "1", [], [])
        np.save(staging / "abundance.npy", grouped)
        Image.fromarray(rgb).save(staging / "rgb.png")
        for name, data in masks.items():
            Image.fromarray(data).save(staging / f"{name}.png")
        _json(staging / "annotations.json", coco)
        _instances_table(staging / INSTANCES_NAME, seen, scene)
        _json(staging / "attributions.json", attributions)
        _json(staging / "chip.json", chip)
        if (run_dir / _ATTRIBUTION).is_file():
            shutil.copyfile(run_dir / _ATTRIBUTION, staging / _ATTRIBUTION)
        else:  # nothing to credit: a scene of constant reflectances under a synthetic sun
            (staging / _ATTRIBUTION).write_text("# Attribution\n", encoding="utf-8", newline="\n")
        with (staging / _ATTRIBUTION).open("a", encoding="utf-8", newline="\n") as attribution:
            attribution.write(_sources_section(sources or {}))
        staging.chmod(0o755)
        try:
            _os.rename(staging, out)
        except OSError:
            if out.exists():
                raise exists from None
            raise
    finally:
        _os.remove_tree(staging, ignore_errors=True)
    return chip


def _band_record(sensor: SensorSpec, bands: BandFacts, fwhm: list[float]) -> dict[str, Any]:
    """What ``chip.json`` adds for a named sensor."""
    kind = (
        "none"
        if not sensor.has_digital_numbers
        else "signal_to_noise"
        if sensor.noise is not None
        else "detector"
    )
    share = bands.ground_share
    return {
        "sensor_name": sensor.metadata.name or "unnamed sensor",
        "sensor_noise": kind,
        "fwhm_nm": fwhm,
        "band_ground_share": [round(float(v), 4) for v in share],
        # these bands show air: image.tif holds what the sensor records there, not ground
        "bands_without_ground": [int(i) for i in np.flatnonzero(share < OPAQUE_GROUND_SHARE)],
    }


def _of_another_class(
    instance: NDArray[Any], classes: NDArray[np.uint8], vehicles: Sequence[Mapping[str, Any]]
) -> int:
    """Pixels of a vehicle in the instance mask where the class mask says something else."""
    wanted = np.full(_ANNOTATION_IDS, -1, np.int16)  # by the chip's number
    for vehicle in vehicles:
        name = INSTANCE_CLASSES[vehicle["category_id"] - 1]
        wanted[vehicle["instance_id"]] = CLASSES.index(name)
    expected = wanted[instance]
    return int(((expected >= 0) & (classes != expected)).sum())


def _instances_table(path: Path, seen: Instances, scene: SceneSpec) -> None:
    """``instances.csv``: what each number of ``mask_instance.png`` is. The objects of a group
    share an instance, and the last of them in the scene names it, as in the run's product."""
    names = {o.instance_id: k for k, o in scene.objects.items()}
    with path.open("w", encoding="utf-8", newline="") as out:
        table = csv.writer(out, lineterminator="\n")
        table.writerow(["number", "instance_id", "name", "class", "pixels"])
        for number, (instance_id, pixels) in enumerate(
            zip(seen.ids.tolist(), seen.counts.tolist(), strict=True), 1
        ):
            name = names.get(instance_id)
            if name is None:
                raise OrssError(f"the scene has no object with instance id {instance_id}")
            kind = scene.objects[name].semantic_class
            table.writerow([number, instance_id, name, kind, pixels])


def _fixed_pattern(params: Any) -> dict[str, Any]:
    """Which of a chip's files and figures hold the camera's fixed pattern."""
    record = pattern_record(params)
    if not record:
        return {}
    # image.tif and rgb.png are calibrated digital numbers, with no flat-field correction
    return {
        "fixed_pattern": {
            **record,
            "in_image": True,
            "in_radiance": False,
            "in_surface_reflectance": False,
            "in_noise_sensor": False,
        }
    }


def _blur(sensor: SensorSpec) -> dict[str, Any] | None:
    blur = None if sensor.optics is None else sensor.optics.blur
    return None if blur is None else blur.model_dump(mode="json", exclude_defaults=True)


def _sources_section(sources: Mapping[str, str]) -> str:
    """The sun and gas citations, for a chip's ``ATTRIBUTION.md``."""
    lines = [f"* {name}: {sources[name]}." for name in _CITED_SOURCES if name in sources]
    return "\n## Sun and gas\n\n" + "\n".join(lines) + "\n" if lines else ""


def _annotation(
    label: VehicleLabel, image_id: int, number: int, asset_id: str | None, kind: str | None
) -> dict[str, Any]:
    """``number`` is the object's in this chip's mask. It is below :data:`_ANNOTATION_IDS`, so
    ``id`` is unique over all images and depends on this image only."""
    return {
        "id": image_id * _ANNOTATION_IDS + number,
        "image_id": image_id,
        "category_id": INSTANCE_CLASSES.index(label.category) + 1,
        "asset_id": asset_id,
        "kind": kind,
        "instance_id": number,
        "scene_instance_id": label.instance_id,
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
