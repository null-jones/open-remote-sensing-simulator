"""Can a run's product be written and read back, and is there room for it: from the documents
alone, before anything is rendered.

The limits are the readers' (:class:`orss.io.ReadLimits`), applied by
:func:`orss.io.store_problems`, which :func:`orss.io.write_zarr` also refuses with; and the most
pixels assembly can average (:data:`orss.render.assembly.MAX_IMAGE_PIXELS`).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from orss.errors import SpecValidationError
from orss.io import ReadLimits, store_problems
from orss.render.assembly import MAX_IMAGE_PIXELS
from orss.scene.spec.models import TerrainGround
from orss.services.run.accuracy import noise_layer_name, noise_wavelengths
from orss.services.run.estimate import VIEW_LAYERS, PreviewSettings, RunEstimate, run_camera
from orss.services.run.materials import used_materials
from orss.services.specs.crosscheck import RunBundle
from orss.specs.codes import IssueCode, Severity
from orss.specs.issues import Issue

__all__ = [
    "PREVIEW_POSSIBLE",
    "disk_issue",
    "free_disk_bytes",
    "product_issues",
    "product_layers",
    "require_product",
]

LayerSize = tuple[str, tuple[int, ...], int]
"""``(name, shape, bytes per stored value)`` of one layer of a product."""


def product_layers(
    bundle: RunBundle,
    *,
    preview: bool = False,
    settings: PreviewSettings | None = None,
    materials: int | None = None,
) -> tuple[LayerSize, ...]:
    """The layers the run will write. ``materials`` is the number of abundance channels, if the
    scene has been compiled; else the materials the documents use."""
    settings = settings or PreviewSettings()
    run = bundle.run
    camera = run_camera(bundle, preview, settings)
    image = (camera.rows, camera.columns)
    bands = len(bundle.sensor.band_table())
    cube = (*image, bands)
    outputs: set[str] = {"instance_mask" if o == "instance_id" else o for o in run.outputs}
    if materials is None:
        materials = len(used_materials(bundle.expanded_scene))
    bit_depth = bundle.sensor.detector.bit_depth
    declared: dict[str, tuple[tuple[int, ...], int]] = {
        "radiance": (cube, 4),
        "dn": (cube, 1 if bit_depth <= 8 else 2 if bit_depth <= 16 else 4),
        "toa_reflectance": (cube, 4),
        "surface_reflectance": (cube, 4),
        "instance_mask": (image, 4),
        "class_mask": (image, 2),
        "material_id": (image, 2),
        "abundance": ((*image, materials), 4),
        "shadow_fraction": (image, 4),
        "height": (image, 4),
        "water_depth": (image, 4),
        "water_depth_below": (image, 4),
        **dict.fromkeys(VIEW_LAYERS, (image, 4)),
    }
    # on terrain the height layer is above the ground, so the ground's own goes with it
    if "height" in outputs and isinstance(bundle.expanded_scene.ground, TerrainGround):
        declared["ground_elevation"] = (image, 4)
        outputs.add("ground_elevation")
    layers: list[LayerSize] = [(name, *size) for name, size in declared.items() if name in outputs]
    if "dn" in outputs:
        layers.append(("saturated", cube, 1))
    if run.noise_estimate:
        samples = run.samples_per_pixel
        if preview:
            samples = min(samples, settings.samples_per_pixel)
        grid = bundle.spectral_grid.wavelengths_nm()
        layers += [(noise_layer_name(w), image, 4) for w in noise_wavelengths(grid, samples)]
    return tuple(layers)


def _size(value: int, field: str) -> str:
    if field.endswith("bytes"):
        return f"{value / 1e9:.1f} GB"
    return f"{value:,}"


PREVIEW_POSSIBLE = " A preview of this run is possible."
"""Ends a full run's refusal when its preview would not be refused."""

#: What each limit of the readers is a limit of.
_LIMIT_OF = {
    "max_rows": "rows in one layer",
    "max_cols": "columns in one layer",
    "max_bands": "bands in one layer",
    "max_layer_bytes": "for one layer",
    "max_layers": "layers in one product",
    "max_chunk_bytes": "for one chunk of a layer",
    "max_files": "files in one product",
}


def _refusals(
    bundle: RunBundle,
    preview: bool,
    settings: PreviewSettings | None,
    materials: int | None,
    limits: ReadLimits | None,
) -> list[str]:
    camera = run_camera(bundle, preview, settings or PreviewSettings())
    pixels = camera.rows * camera.columns
    frame = f"{camera.columns} x {camera.rows} pixels"
    found: list[str] = []
    if pixels > MAX_IMAGE_PIXELS:
        found.append(
            f"the frame of {frame} is {pixels:,} pixels, and a run can have at most "
            f"{MAX_IMAGE_PIXELS:,}. Use a smaller frame or larger pixels."
        )
    layers = product_layers(bundle, preview=preview, settings=settings, materials=materials)
    shapes = {name: shape for name, shape, _ in layers}
    for problem in store_problems(layers, limits=limits):
        name = problem.layer
        what = "the product" if name is None else f"layer {name!r}"
        if name is not None:
            bands = shapes[name][2] if len(shapes[name]) == 3 else 1
            what += f" ({frame} x {bands} {'material' if name == 'abundance' else 'band'}s)"
        advice = "Use fewer bands, a smaller frame or larger pixels"
        written_with = {"saturated": "dn", "ground_elevation": "height"}
        output = None if name is None else written_with.get(name, name)
        if output is not None and output.startswith("radiance_noise_"):
            advice += ", or set noise_estimate: false"
        elif output is not None and len(set(bundle.run.outputs)) > 1:
            listed = "instance_id" if output == "instance_mask" else output
            advice += f", or leave {listed!r} out of outputs"
        found.append(
            f"{what} needs {_size(problem.size, problem.field)}; the limit is "
            f"{_size(problem.limit, problem.field)} {_LIMIT_OF[problem.field]}. {advice}."
        )
    return found


def product_issues(
    bundle: RunBundle,
    *,
    preview: bool = False,
    settings: PreviewSettings | None = None,
    materials: int | None = None,
    limits: ReadLimits | None = None,
) -> tuple[Issue, ...]:
    """Why the run's product could not be written or read back; empty if it can. A full run
    that is refused says so if its preview would not be."""
    found = _refusals(bundle, preview, settings, materials, limits)
    if found and not preview and not _refusals(bundle, True, settings, materials, limits):
        found = [message + PREVIEW_POSSIBLE for message in found]
    return tuple(Issue("run", "/outputs", IssueCode.TOO_MANY, message) for message in found)


def require_product(bundle: RunBundle, *, preview: bool = False) -> None:
    """Refuse a run whose product could not be written or read back.

    Raises:
        SpecValidationError: naming the layer, its size, the limit and what to do.
    """
    found = product_issues(bundle, preview=preview)
    if found:
        raise SpecValidationError(found)


def free_disk_bytes(folder: str | os.PathLike[str]) -> int:
    """Free space where ``folder`` is or would be made."""
    path = Path(folder).resolve()
    return shutil.disk_usage(next(p for p in (path, *path.parents) if p.exists())).free


def disk_issue(estimate: RunEstimate, folder: str | os.PathLike[str]) -> Issue | None:
    """A warning if the run needs more disk than is free for ``folder``, its output (scratch
    files are made there too)."""
    free = free_disk_bytes(folder)
    if estimate.disk_bytes <= free:
        return None
    return Issue(
        "run",
        "",
        IssueCode.LOW_DISK_SPACE,
        f"the run needs about {estimate.disk_bytes / 1e9:.1f} GB of disk while it works "
        f"({estimate.scratch_bytes / 1e9:.1f} GB of it scratch) and {free / 1e9:.1f} GB is free "
        "where its output goes; it would be refused at the start",
        severity=Severity.WARNING,
    )
