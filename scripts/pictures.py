"""Renders every picture of the README and the guides again (``docs/images``).

    mise exec -- uv run python scripts/pictures.py                 # all of them
    mise exec -- uv run python scripts/pictures.py terminal-hero   # by name
    mise exec -- uv run python scripts/pictures.py --check NAME    # render, compare the bytes

Each picture is what ``orss run`` computes, shown by ORSS's own display rule (apparent
reflectance, white at its 99th percentile but at least 0.4, gamma 2.2), saved as WebP. Nothing
is retouched or sharpened. A picture coarser than its file is enlarged by repeating pixels.

``docs/images/pictures.json`` records how each was made, the models it shows and the credits, and
``docs/images/CREDITS.md`` is written from it. ``tests/test_pictures.py`` holds both to the list.

It needs what the runs need: the spectra (``ORSS_OPENSPECLIB_DIR``), the renderer, and the
published 3D models (``orss data get models``). It fetches nothing. The OpenStreetMap and terrain
pictures also need an extract (``ORSS_PICTURES_OSM``) and an elevation file
(``ORSS_PICTURES_DEM``); see ``OSM`` and ``DEM`` below. Unset ``ORSS_ASSET_LIBRARY``: only
published models belong in these pictures.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "images"
RECORD = IMAGES / "pictures.json"
CREDITS = IMAGES / "CREDITS.md"
#: WebP settings; the same library and input give the same bytes.
WEBP_METHOD = 6

#: Charts, drawn from a run's numbers and not photographs of a scene.
CHARTS = ("car-park-spectra.svg", "terminal-spectra.svg")
#: Screenshots of the Web Studio, taken by ``studio/e2e/pictures.spec.ts``.
SCREENSHOTS = ("studio-look.webp",)


# ------------------------------------------------------------------------------- the list


@dataclass(frozen=True)
class Frame:
    """A frame camera made for a picture."""

    columns: int
    rows: int
    focal_mm: float
    pitch_um: float
    altitude_m: float


@dataclass(frozen=True)
class Preset:
    """A sensor preset, with the patch of ground it images narrowed to the picture."""

    name: str
    swath_m: float
    along_track_m: float


@dataclass(frozen=True)
class Run:
    scene: str
    sensor: Frame | Preset
    sun: tuple[float, float]  # zenith, azimuth
    view: tuple[float, float] = (0.0, 0.0)  # zenith, azimuth of the direction to the sensor
    centre_m: tuple[float, float] = (0.0, 0.0)
    samples: int = 48
    seed: int = 3


@dataclass(frozen=True)
class Picture:
    name: str
    run: str
    shows: str
    style: str = "true_colour"  # or "nir", "classes"
    width: int = 0  # enlarge to this width by repeating pixels; 0 keeps the pixels
    quality: int = 88

    @property
    def file(self) -> str:
        return f"{self.name}.webp"


HERO_VIEW: dict[str, Any] = {
    "sun": (68.0, 235.0),
    "view": (50.0, 140.0),
    "centre_m": (-40.0, -95.0),
}
NADIR: dict[str, Any] = {"sun": (60.0, 235.0), "centre_m": (-40.0, -90.0)}

RUNS: dict[str, Run] = {
    "terminal": Run("terminal", Frame(1280, 720, 6.0, 3.75, 190.0), samples=48, **HERO_VIEW),
    "terminal-aerial": Run(
        "terminal", Frame(960, 720, 24.0, 3.75, 1600.0), samples=32, **NADIR
    ),
    "terminal-legion": Run(
        "terminal", Preset("worldview_legion", 240.0, 180.0), samples=32, **NADIR
    ),
    "terminal-sentinel2": Run(
        "terminal", Preset("sentinel2a_msi", 240.0, 180.0), samples=64, **NADIR
    ),
}

PICTURES: tuple[Picture, ...] = (
    Picture("terminal-hero", "terminal", "a container terminal at a slant in low sun"),
    Picture("terminal-nir", "terminal", "the same in near infrared false colour", "nir", 0, 85),
    Picture("terminal-classes", "terminal", "the class label of each pixel", "classes"),
    Picture("terminal-aerial", "terminal-aerial", "from above, 25 cm pixels"),
    Picture("terminal-legion", "terminal-legion", "as WorldView Legion", width=960),
    Picture("terminal-sentinel2", "terminal-sentinel2", "as Sentinel-2A", width=960),
)


# ------------------------------------------------------------------------------- the scenes


def _orss(*args: str, cwd: Path) -> None:
    subprocess.run([sys.executable, "-m", "orss", *args], cwd=cwd, check=True)


#: scene name -> the ``orss scene new`` command that writes it
COMMANDS: dict[str, str] = {
    "terminal": "orss scene new container-terminal --seed 1 --set pixel_m=0.15 "
    "--set surroundings_m=250 --set sea_m=300 --out scene.yaml",
}


def build_scene(name: str, folder: Path) -> str:
    """Write the scene ``name`` as ``folder / "scene.yaml"``; returns how it was made."""
    folder.mkdir(parents=True, exist_ok=True)
    command = COMMANDS[name]
    if not (folder / "scene.yaml").is_file():
        _orss(*command.split()[1:], cwd=folder)
    return command


# ------------------------------------------------------------------------------- the run


def _sensor_document(sensor: Frame | Preset) -> str:
    if isinstance(sensor, Preset):
        from orss.services.catalog import get_preset  # noqa: PLC0415

        document = yaml.safe_load(get_preset("sensor", sensor.name).text)
        document["camera"] |= {
            "swath_m": sensor.swath_m,
            "along_track_m": sensor.along_track_m,
        }
        return yaml.safe_dump(document, sort_keys=False)
    bands = [
        ("blue", 475, 30),
        ("green", 560, 30),
        ("red", 660, 30),
        ("nir", 840, 40),
    ]
    return yaml.safe_dump(
        {
            "kind": "sensor",
            "schema_version": 0,
            "bands": {
                "type": "list",
                "items": [{"id": i, "center_nm": c, "fwhm_nm": w} for i, c, w in bands],
            },
            "camera": {
                "type": "framing",
                "focal_length_mm": sensor.focal_mm,
                "pixel_pitch_um": sensor.pitch_um,
                "columns": sensor.columns,
                "rows": sensor.rows,
            },
            "platform": {"altitude_m": sensor.altitude_m},
            "optics": {
                "aperture_diameter_mm": sensor.focal_mm / 2.2,
                "blur": {"type": "parts", "diffraction": True, "gaussian_px": 0.45},
            },
        },
        sort_keys=False,
    )


def _run_document(run: Run) -> str:
    zenith, azimuth = run.view
    acquisition: dict[str, Any] = {
        "solar_zenith_deg": run.sun[0],
        "solar_azimuth_deg": run.sun[1],
        "scene_centre_offset_m": list(run.centre_m),
    }
    if zenith:
        acquisition |= {
            "view_zenith_deg": zenith,
            "view_azimuth_deg": azimuth,
            "image_top_azimuth_deg": (azimuth + 180.0) % 360.0,
        }
    return yaml.safe_dump(
        {
            "kind": "run",
            "schema_version": 0,
            "scene": {"path": "scene.yaml"},
            "sensor": {"path": "sensor.yaml"},
            "atmosphere": {"preset": "midlatitude_summer_clear"},
            "acquisition": acquisition,
            "seed": run.seed,
            "samples_per_pixel": run.samples,
            "outputs": ["radiance", "toa_reflectance", "instance_id", "class_mask"],
        },
        sort_keys=False,
    )


def render(name: str, work: Path) -> tuple[Path, str]:
    """Simulate the run ``name`` once; returns its product folder and the scene's command."""
    run = RUNS[name]
    folder = work / run.scene
    how = build_scene(run.scene, folder)
    (folder / "sensor.yaml").write_text(_sensor_document(run.sensor), "utf-8")
    (folder / "run.yaml").write_text(_run_document(run), "utf-8")
    out = work / "out" / name
    if not (out / "summary.json").is_file():
        _orss("run", "run.yaml", "-o", str(out), "--overwrite", cwd=folder)
    return out, how


# ------------------------------------------------------------------------------- the picture


def _pixels(out: Path, style: str) -> Any:
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    from orss.io import read_zarr  # noqa: PLC0415
    from orss.services.products import _colors  # noqa: PLC0415
    from orss.services.run.colour import to_pixels, white_level  # noqa: PLC0415

    if style == "true_colour":
        with Image.open(out / "quicklook.png") as picture:
            return np.asarray(picture.convert("RGB"))
    cube = read_zarr(out / "product.zarr")
    if style == "classes":
        return _colors(np.asarray(cube["class_mask"][:], dtype=np.int64))
    layer = cube["toa_reflectance"]
    centres = np.asarray(layer.bands.centre_nm)
    chosen = [int(np.argmin(np.abs(centres - nm))) for nm in (840.0, 660.0, 560.0)]
    reflectance = np.asarray(layer[:], dtype=np.float64)[:, :, chosen]
    return to_pixels(reflectance, white_level(reflectance))


def save(pixels: Any, picture: Picture, target: Path) -> None:
    from PIL import Image  # noqa: PLC0415

    image = Image.fromarray(pixels)
    if picture.width and picture.width != image.width:
        height = round(image.height * picture.width / image.width)
        image = image.resize((picture.width, height), Image.Resampling.NEAREST)
    if picture.style == "classes":
        image.save(target, "WEBP", lossless=True, method=WEBP_METHOD)
    else:
        image.save(target, "WEBP", quality=picture.quality, method=WEBP_METHOD)


def shown_models(out: Path, scene: Path) -> list[str]:
    """Ids of the models with a pixel in the picture, from the instance labels."""
    import numpy as np  # noqa: PLC0415

    from orss.io import read_zarr  # noqa: PLC0415

    summary = json.loads((out / "summary.json").read_text("utf-8"))
    names = summary["labels"]["instance_mask"]
    seen = np.unique(np.asarray(read_zarr(out / "product.zarr")["instance_mask"][:]))
    objects = yaml.safe_load(scene.read_text("utf-8"))["objects"]
    found = set()
    for value in seen:
        geometry = objects.get(names.get(str(int(value)), ""), {}).get("geometry", {})
        if geometry.get("type") == "mesh":
            parts = Path(geometry["path"]).parts
            if parts[0] == "assets":
                found.add(parts[2].split(".")[0])
    return sorted(found)


def credits_of(models: list[str]) -> list[str]:
    from orss.services.models import shipped_index  # noqa: PLC0415

    index = {m.id: m for m in shipped_index().models}
    return [
        f"{index[i].name}: {index[i].author}, {index[i].licence}, {index[i].source_url}"
        for i in models
    ]


# ------------------------------------------------------------------------------- the record


def write_record(record: dict[str, Any]) -> None:
    order = [p.file for p in PICTURES]
    ordered = dict(sorted(record.items(), key=lambda kv: (kv[0] not in order, kv[0])))
    RECORD.write_text(json.dumps(ordered, indent=2, ensure_ascii=False) + "\n", "utf-8")
    CREDITS.write_text(credits_page(ordered), "utf-8")


def credits_page(record: dict[str, Any]) -> str:
    lines = [
        "# Credits of the pictures",
        "",
        "Every picture here is simulated by ORSS: none is a photograph or a measurement. "
        "Written by `scripts/pictures.py`.",
        "",
        "## Data",
        "",
    ]
    data = sorted({line for entry in record.values() for line in entry.get("data", [])})
    lines += [f"- {line}" for line in data]
    lines += ["", "## 3D models", ""]
    models = sorted({line for entry in record.values() for line in entry.get("credits", [])})
    lines += [f"- {line}" for line in models]
    lines += ["", "## Which picture shows which", ""]
    for file, entry in record.items():
        if entry.get("models"):
            lines.append(f"- `{file}`: {', '.join(entry['models'])}")
    return "\n".join(lines) + "\n"


#: scene name -> the credit lines of the data it is made from
DATA_CREDITS: dict[str, list[str]] = {}


def make(picture: Picture, work: Path, target: Path) -> dict[str, Any]:
    out, how = render(picture.run, work)
    run = RUNS[picture.run]
    save(_pixels(out, picture.style), picture, target)
    models = shown_models(out, work / run.scene / "scene.yaml")
    from PIL import Image  # noqa: PLC0415

    with Image.open(target) as image:
        size = list(image.size)
    return {
        "shows": picture.shows,
        "size": size,
        "scene": how,
        "sensor": yaml.safe_load(_sensor_document(run.sensor)).get("camera")
        | ({"preset": run.sensor.name} if isinstance(run.sensor, Preset) else {}),
        "sun_zenith_azimuth_deg": list(run.sun),
        "view_zenith_azimuth_deg": list(run.view),
        "centre_m": list(run.centre_m),
        "samples": run.samples,
        "seed": run.seed,
        "display": picture.style,
        "models": models,
        "credits": credits_of(models),
        "data": DATA_CREDITS.get(run.scene, []),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("names", nargs="*", help="pictures to make; all if none")
    parser.add_argument("--work", type=Path, help="keep scenes and products here and reuse them")
    parser.add_argument("--check", action="store_true", help="compare with the files, write none")
    args = parser.parse_args()
    if os.environ.get("ORSS_ASSET_LIBRARY"):
        parser.error("unset ORSS_ASSET_LIBRARY: these pictures show published models only")
    known = {p.name: p for p in PICTURES}
    if unknown := [n for n in args.names if n not in known]:
        parser.error(f"unknown pictures {unknown}; known: {sorted(known)}")
    work = args.work.resolve() if args.work else Path(tempfile.mkdtemp(prefix="orss-pictures-"))
    record = json.loads(RECORD.read_text("utf-8")) if RECORD.is_file() else {}
    differing = []
    for name in args.names or list(known):
        picture = known[name]
        target = (work if args.check else IMAGES) / picture.file
        entry = make(picture, work, target)
        print(f"{picture.file}: {target.stat().st_size} bytes", flush=True)
        if args.check:
            if target.read_bytes() != (IMAGES / picture.file).read_bytes():
                differing.append(picture.file)
        else:
            record[picture.file] = entry
            write_record(record)
    if not args.work:
        shutil.rmtree(work, ignore_errors=True)
    if differing:
        print(f"differ from docs/images: {differing}")
    return 1 if differing else 0


if __name__ == "__main__":
    sys.exit(main())
