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
published 3D models (``orss data get models``). It fetches nothing. The terrain picture also needs
the USGS 3DEP elevation tile n40w106 (``ORSS_PICTURES_DEM``). Unset ``ORSS_ASSET_LIBRARY``: only
published models belong in these pictures.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import picture_scenes
import yaml
from picture_scenes import VILLAGE_BBOX

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "images"
RECORD = IMAGES / "pictures.json"
CREDITS = IMAGES / "CREDITS.md"
#: WebP settings; the same library and input give the same bytes.
WEBP_METHOD = 6

#: Charts, drawn from a run's numbers and not photographs of a scene.
CHARTS = ("car-park-spectra.svg", "terminal-spectra.svg")
#: Screenshots of the Web Studio, taken by ``scripts/studio_picture.mjs``.
SCREENSHOTS = ("first-run-car-park.webp", "studio-look.webp")


# ------------------------------------------------------------------------------- the list

#: the colour of a class in the label pictures, by name: chosen to stay apart for readers with a
#: colour vision deficiency (after Okabe and Ito, and Tol's "muted" set)
CLASS_COLOURS: dict[str, tuple[int, int, int]] = {
    "water": (86, 180, 233),
    "ship": (0, 50, 120),
    "container": (230, 159, 0),
    "crane": (204, 121, 167),
    "vehicle": (240, 228, 66),
    "truck": (240, 228, 66),
    "ground": (190, 190, 190),
    "concrete": (190, 190, 190),
    "road": (115, 115, 115),
    "asphalt": (115, 115, 115),
    "grass": (0, 158, 115),
    "vegetation": (0, 158, 115),
    "tree": (0, 158, 115),
    "shrub": (0, 158, 115),
    "soil": (222, 205, 160),
    "building": (110, 75, 45),
    "kerb": (235, 235, 235),
    "marking": (255, 255, 255),
    "island": (222, 205, 160),
    "pole": (0, 0, 0),
    "lamp": (0, 0, 0),
}
#: every other class (lamp posts and the like)
OTHER_CLASS = (0, 0, 0)
#: the legend's words, where they are not the class name
CLASS_WORDS = {
    "truck": "vehicle",
    "tree": "tree or shrub",
    "shrub": "tree or shrub",
    "island": "planting island",
    "pole": "lamp post",
    "lamp": "lamp post",
}

#: the car park in the example's 1280 x 960 frame, so that it fills most of the picture
CAR_PARK_CROP = (170, 194, 1150, 870)

#: the time the car park example is written with
EXAMPLE_TIME = "2024-06-21T10:30:00Z"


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
class Example:
    """A run of the Studio's car park example."""

    time_utc: str = EXAMPLE_TIME
    samples: int = 32
    scene: str = "car_park"
    #: 46 narrow bands on the same camera, small and quick
    spectrometer: bool = False


@dataclass(frozen=True)
class Dataset:
    """A small dataset; its picture is the contact sheet that ``orss dataset build`` writes."""

    document: str = """\
kind: dataset
schema_version: 0
seed: 2027
count: 10
car_park: {occupancy: {min: 0.45, max: 0.9}}
lawn: {share: 0}
samples_per_pixel: {car_park: 16}
"""


@dataclass(frozen=True)
class Picture:
    name: str
    run: str
    shows: str
    style: str = "true_colour"  # or "nir", "classes"
    width: int = 0  # enlarge to this width by repeating pixels; 0 keeps the pixels
    quality: int = 88
    crop: tuple[int, int, int, int] | None = None  # left, top, right, bottom in pixels

    @property
    def file(self) -> str:
        return f"{self.name}.webp"


HERO_VIEW: dict[str, Any] = {
    "sun": (68.0, 235.0),
    "view": (50.0, 140.0),
    "centre_m": (-40.0, -95.0),
}
NADIR: dict[str, Any] = {"sun": (60.0, 235.0), "centre_m": (-55.0, -95.0)}
#: the same, off nadir: an aircraft and an agile satellite looking sideways
SLANT: dict[str, Any] = {**NADIR, "view": (28.0, 180.0)}

RUNS: dict[str, Run | Example | Dataset] = {
    "dataset": Dataset(),
    "village": Run(
        "village",
        Frame(1024, 768, 9.5, 3.75, 420.0),
        sun=(55.0, 240.0),
        centre_m=(-12.0, 14.0),
        samples=16,
    ),
    "foothills": Run(
        "foothills",
        Frame(960, 600, 8.0, 4.0, 520.0),
        sun=(68.0, 150.0),
        view=(54.0, 108.0),
        centre_m=(-28.0, -20.0),
        samples=16,
    ),
    "marina": Run(
        "marina",
        Frame(1024, 768, 6.0, 3.75, 74.0),
        sun=(45.0, 215.0),
        centre_m=(0.0, 12.0),
        samples=16,
    ),
    "roadside": Run(
        "roadside",
        Frame(1024, 768, 12.0, 3.75, 150.0),
        sun=(65.0, 250.0),
        view=(45.0, 135.0),
        centre_m=(6.0, 6.0),
        samples=48,
    ),
    "car-park-day": Example(samples=8),
    "car-park-spectrometer": Example(samples=16, spectrometer=True),
    "terminal": Run("terminal", Frame(1920, 1080, 6.0, 2.5, 190.0), samples=32, **HERO_VIEW),
    "terminal-aerial": Run("terminal", Frame(960, 720, 24.0, 3.75, 1600.0), samples=32, **SLANT),
    "terminal-legion": Run(
        "terminal", Preset("worldview_legion", 240.0, 180.0), samples=32, **SLANT
    ),
    "terminal-sentinel2": Run(
        "terminal", Preset("sentinel2a_msi", 240.0, 180.0), samples=64, **NADIR
    ),
}

PICTURES: tuple[Picture, ...] = (
    Picture(
        "car-park-classes",
        "car-park-day",
        "the class label of each pixel",
        "classes",
        crop=CAR_PARK_CROP,
    ),
    Picture(
        "village",
        "village",
        "a made-up village from a file in OpenStreetMap's format",
    ),
    Picture("foothills", "foothills", "houses and pine woods below the hills"),
    Picture("marina", "marina", "boats at a jetty over a sandy bed"),
    Picture(
        "car-park-street",
        "roadside",
        "a street with parking and houses",
    ),
    Picture(
        "dataset-chips",
        "dataset",
        "ten chips of a dataset with their boxes",
        "chips",
        quality=85,
    ),
    Picture("terminal-hero", "terminal", "a container terminal at a slant in low sun"),
    Picture("terminal-nir", "terminal", "the same in near infrared false colour", "nir", 0, 85),
    Picture("terminal-classes", "terminal", "the class label of each pixel", "classes"),
    Picture("terminal-aerial", "terminal-aerial", "from above, 25 cm pixels"),
    Picture("terminal-legion", "terminal-legion", "as WorldView Legion", width=960),
    Picture("terminal-sentinel2", "terminal-sentinel2", "as Sentinel-2A", width=960),
)


# ------------------------------------------------------------------------------- the scenes


def _orss(*args: str, cwd: Path) -> None:
    subprocess.run([sys.executable, "-m", "orss", *args], cwd=cwd, check=True)  # noqa: S603


#: scene name -> the ``orss scene new`` command that writes it
COMMANDS: dict[str, str] = {
    "roadside": "orss scene new car-park --bays 30 --seed 5 --condition 0.25 "
    "--set layout=roadside --set pixel_m=0.1 --out scene.yaml",
    "village": f"orss scene new osm area.osm --bbox {VILLAGE_BBOX} --seed 7 -o scene.yaml",
    "terminal": "orss scene new container-terminal --seed 1 --set pixel_m=0.15 "
    "--set surroundings_m=250 --set sea_m=300 --out scene.yaml",
}


def build_scene(name: str, folder: Path) -> str:
    """Write the scene ``name`` as ``folder / "scene.yaml"``; returns how it was made."""
    folder.mkdir(parents=True, exist_ok=True)
    built = (folder / "scene.yaml").is_file()
    if name == "marina":
        if not built:
            picture_scenes.marina(folder)
        return "scripts/picture_scenes.py: marina()"
    if name == "foothills":
        elevation = os.environ.get("ORSS_PICTURES_DEM")
        if not elevation:
            sys.exit("set ORSS_PICTURES_DEM to the USGS 3DEP tile n40w106 (see DEM)")
        if not built:
            picture_scenes.foothills(folder, Path(elevation))
        return "scripts/picture_scenes.py: foothills()"
    if name == "village":
        (folder / "area.osm").write_text(picture_scenes.village_extract(), "utf-8")
    command = COMMANDS[name]
    if not built:
        _orss(*command.split()[1:], cwd=folder)
        if name == "roadside":
            picture_scenes.library_houses_only(folder)
    if name == "roadside":
        return f"{command}, its plain houses replaced by library models"
    return command


# ------------------------------------------------------------------------------- the run


def _sensor_document(sensor: Frame | Preset) -> str:
    if isinstance(sensor, Preset):
        from orss.services.catalog import get_preset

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


def _car_park(folder: Path) -> None:
    """The example's documents, laid out as the guide copies them."""
    from orss.services.car_park_example import save_car_park_example
    from orss.services.projects import create_project

    if (folder / "car_park.run.yaml").is_file():
        return
    folder.mkdir(parents=True, exist_ok=True)
    create_project(folder / "project", "example")
    save_car_park_example(folder / "project", author="pictures")
    documents = folder / "project" / "documents"
    for part in ("scenes", "sensors"):
        shutil.copytree(documents / part, folder / part)
    shutil.copy(documents / "runs" / "car_park.yaml", folder / "car_park.run.yaml")


def _made_from(out: Path, *documents: str) -> bool:
    """Whether ``out`` already holds what these documents give; notes them when it does not."""
    stamp = out.with_name(out.name + ".inputs")
    text = "\n".join(documents)
    made = (out / "product.zarr").is_dir() and (out / "summary.json").is_file()
    if made and stamp.is_file() and stamp.read_text("utf-8") == text:
        return True
    out.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(text, "utf-8")
    return False


def _render_example(name: str, run: Example, work: Path) -> tuple[Path, str]:
    folder = work / run.scene
    _car_park(folder)
    document = (folder / "car_park.run.yaml").read_text("utf-8")
    document = document.replace(EXAMPLE_TIME, run.time_utc)
    if run.spectrometer:
        sensor = yaml.safe_load((folder / "sensors" / "uav_multispectral.yaml").read_text("utf-8"))
        sensor["bands"] = {"type": "regular", "start_nm": 450, "stop_nm": 900, "step_nm": 10,
                           "fwhm_nm": 10}  # fmt: skip
        (folder / "sensors" / "spectrometer.yaml").write_text(yaml.safe_dump(sensor), "utf-8")
        document = document.replace("uav_multispectral.yaml", "spectrometer.yaml")
    document += f"samples_per_pixel: {run.samples}\n"
    (folder / f"{name}.run.yaml").write_text(document, "utf-8")
    out = work / "out" / name
    sensors = [f.read_text("utf-8") for f in sorted((folder / "sensors").glob("*.yaml"))]
    if not _made_from(out, document, *sensors):
        preview = ["--preview"] if run.spectrometer else []
        _orss("run", f"{name}.run.yaml", *preview, "-o", str(out), "--overwrite", cwd=folder)
    return out, "the Studio's car park example (orss.services.car_park_example)"


def scene_file(run: Run | Example, work: Path) -> Path:
    if isinstance(run, Example):
        return work / run.scene / "scenes" / "car_park.yaml"
    return work / run.scene / "scene.yaml"


def render(name: str, work: Path) -> tuple[Path, str]:
    """Simulate the run ``name`` once; returns its product folder and the scene's command."""
    run = RUNS[name]
    if isinstance(run, Example):
        return _render_example(name, run, work)
    folder = work / run.scene
    how = build_scene(run.scene, folder)
    (folder / "sensor.yaml").write_text(_sensor_document(run.sensor), "utf-8")
    (folder / "run.yaml").write_text(_run_document(run), "utf-8")
    out = work / "out" / name
    scene = (folder / "scene.yaml").read_text("utf-8")
    if not _made_from(out, _sensor_document(run.sensor), _run_document(run), scene):
        _orss("run", "run.yaml", "-o", str(out), "--overwrite", cwd=folder)
    return out, how


# ------------------------------------------------------------------------------- the picture


def class_picture(ids: Any, names: dict[int, str]) -> Any:
    """The classes of ``ids`` in the fixed colours, with a legend in a strip below."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    values, counts = np.unique(ids, return_counts=True)
    colours = np.zeros((*ids.shape, 3), dtype=np.uint8)
    entries: dict[str, tuple[tuple[int, int, int], int]] = {}
    for value, count in zip(values.tolist(), counts.tolist(), strict=True):
        name = names.get(value, "")
        colour = CLASS_COLOURS.get(name, OTHER_CLASS)
        colours[ids == value] = colour
        word = CLASS_WORDS.get(name, name) if name in CLASS_COLOURS else "other"
        entries[word] = (colour, entries.get(word, (colour, 0))[1] + count)
    # a class of a few pixels cannot be seen, so it is not listed
    shown = sorted(
        (w for w, (_, n) in entries.items() if n >= ids.size // 2000),
        key=lambda w: (w == "other", -entries[w][1]),
    )
    width = ids.shape[1]
    size = max(16, width // 60)
    font = ImageFont.load_default(size=size)
    gap, line = size, size * 2
    places, x, row = [], gap, 0
    for word in shown:
        step = int(font.getlength(word)) + size + size // 2 + gap
        if x + step > width:
            x, row = gap, row + 1
        places.append((word, x, row))
        x += step
    strip = Image.new("RGB", (width, line * (row + 1)), (255, 255, 255))
    draw = ImageDraw.Draw(strip)
    for word, x, row in places:
        top = row * line + size // 2
        draw.rectangle((x, top, x + size, top + size), fill=entries[word][0], outline=(0, 0, 0))
        draw.text((x + size + size // 2, top + size // 2), word, font=font, fill=(0, 0, 0),
                  anchor="lm")  # fmt: skip
    return np.concatenate([colours, np.asarray(strip)])


def _pixels(out: Path, style: str, crop: tuple[int, int, int, int] | None = None) -> Any:
    import numpy as np
    from PIL import Image

    from orss.io import read_zarr
    from orss.services.run.colour import to_pixels, white_level

    if style == "true_colour":
        with Image.open(out / "quicklook.png") as picture:
            return np.asarray(picture.convert("RGB"))
    cube = read_zarr(out / "product.zarr")
    if style == "classes":
        ids = np.asarray(cube["class_mask"][:], dtype=np.int64)
        if crop:
            ids = ids[crop[1] : crop[3], crop[0] : crop[2]]
        labels = json.loads((out / "summary.json").read_text("utf-8"))["labels"]["class_mask"]
        return class_picture(ids, {int(k): v for k, v in labels.items()})
    layer = cube["toa_reflectance"]
    centres = np.asarray(layer.bands.centre_nm)
    chosen = [int(np.argmin(np.abs(centres - nm))) for nm in (840.0, 660.0, 560.0)]
    reflectance = np.asarray(layer[:], dtype=np.float64)[:, :, chosen]
    return to_pixels(reflectance, white_level(reflectance))


def save(pixels: Any, picture: Picture, target: Path) -> None:
    from PIL import Image

    image = Image.fromarray(pixels)
    if picture.crop:
        image = image.crop(picture.crop)
    if picture.width and picture.width != image.width:
        height = round(image.height * picture.width / image.width)
        image = image.resize((picture.width, height), Image.Resampling.NEAREST)
    if picture.style == "classes":
        image.save(target, "WEBP", lossless=True, method=WEBP_METHOD)
    else:
        image.save(target, "WEBP", quality=picture.quality, method=WEBP_METHOD)


def _seen(out: Path, crop: tuple[int, int, int, int] | None) -> Any:
    """The instance ids with a pixel in the picture."""
    import numpy as np

    from orss.io import read_zarr

    mask = np.asarray(read_zarr(out / "product.zarr")["instance_mask"][:])
    if crop:
        mask = mask[crop[1] : crop[3], crop[0] : crop[2]]
    return np.unique(mask)


def shown_models(
    out: Path, scene: Path, crop: tuple[int, int, int, int] | None = None
) -> list[str]:
    """Ids of the models with a pixel in the picture, from the instance labels."""
    summary = json.loads((out / "summary.json").read_text("utf-8"))
    names = summary["labels"]["instance_mask"]
    seen = _seen(out, crop)
    objects = yaml.safe_load(scene.read_text("utf-8"))["objects"]
    found = set()
    for value in seen:
        geometry = objects.get(names.get(str(int(value)), ""), {}).get("geometry", {})
        if geometry.get("type") == "mesh":
            parts = Path(geometry["path"]).parts
            if parts[0] == "assets":
                found.add(parts[2].split(".")[0])
    return sorted(found)


#: what these pictures show as models, never as boxes or balls
MODELLED = ("vehicle", "truck", "tree", "shrub", "container", "ship", "crane", "tank")


def stand_ins(out: Path, scene: Path, crop: tuple[int, int, int, int] | None = None) -> int:
    """How many objects in the picture have such a class and a plain shape."""
    summary = json.loads((out / "summary.json").read_text("utf-8"))
    names = summary["labels"]["instance_mask"]
    seen = _seen(out, crop)
    objects = yaml.safe_load(scene.read_text("utf-8"))["objects"]
    found = 0
    for value in seen:
        item = objects.get(names.get(str(int(value)), ""), {})
        plain = item.get("geometry", {}).get("type") in ("box", "sphere", "cylinder")
        found += plain and item.get("semantic_class") in MODELLED
    return found


def credits_of(models: list[str]) -> list[str]:
    from orss.services.models import shipped_index

    index = {m.id: m for m in shipped_index().models}
    return [
        f"{index[i].name}: {index[i].author}, {index[i].licence}, {index[i].source_url}"
        for i in models
    ]


# ------------------------------------------------------------------------------- the charts


def _svg(title: str, wavelength_nm: list[float], series: list[tuple[str, str, list[float]]]) -> str:
    """A line chart of spectra, drawn without any library so that the bytes are stable."""
    x0, x1 = wavelength_nm[0], wavelength_nm[-1]
    top = 0.1 * (int(max(max(v) for _, _, v in series) / 0.1) + 1)

    def x(nm: float) -> float:
        return 52 + 468 * (nm - x0) / (x1 - x0)

    def y(value: float) -> float:
        return 296 - 280 * value / top

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 340" width="640" height="340" '
        'font-family="sans-serif" font-size="12" fill="#222">',
        f'<title>{title}</title><rect width="640" height="340" fill="#fff"/>',
    ]
    for step in range(round(top * 10) + 1):
        lines.append(
            f'<path d="M52 {y(step / 10):.1f}H520" stroke="#ddd"/>'
            f'<text x="46" y="{y(step / 10) + 4:.1f}" text-anchor="end">{step / 10:.1f}</text>'
        )
    for nm in range(int(-(-x0 // 100) * 100), int(x1) + 1, 100):
        lines.append(f'<text x="{x(nm):.1f}" y="312" text-anchor="middle">{nm}</text>')
    lines.append('<text x="286" y="332" text-anchor="middle">Wavelength (nm)</text>')
    lines.append(
        '<text transform="translate(14 156) rotate(-90)" text-anchor="middle">'
        "Apparent reflectance at the sensor</text>"
    )
    for _, colour, values in series:
        points = " ".join(
            f"{x(nm):.1f},{y(v):.1f}" for nm, v in zip(wavelength_nm, values, strict=True)
        )
        lines.append(
            f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="2"/>'
        )
    # names at the right end of their line, pushed apart where they would overlap
    ends = sorted((y(values[-1]), name, colour) for name, colour, values in series)
    last = -100.0
    for at, name, colour in ends:
        last = max(at, last + 14)
        lines.append(
            f'<text x="528" y="{last + 4:.1f}" fill="{colour}" font-weight="bold">{name}</text>'
        )
    return "\n".join([*lines, "</svg>", ""])


def _car_park_chart(work: Path) -> str:
    """Mean spectra of the car park's trees, concrete kerbs and asphalt, and of its bluest car."""
    import numpy as np

    from orss.io import read_zarr

    out, _ = render("car-park-spectrometer", work)
    cube = read_zarr(out / "product.zarr")
    labels = json.loads((out / "summary.json").read_text("utf-8"))["labels"]
    layer = cube["toa_reflectance"]
    centres = [float(v) for v in layer.bands.centre_nm]
    values = np.asarray(layer[:], dtype=np.float64)
    classes = np.asarray(cube["class_mask"][:])
    instances = np.asarray(cube["instance_mask"][:])

    def mean(mask: Any) -> list[float]:
        return [float(v) for v in values[mask].mean(axis=0)]

    def of(name: str) -> Any:
        return classes == next(int(k) for k, v in labels["class_mask"].items() if v == name)

    red, blue = centres.index(660.0), centres.index(470.0)
    vehicle = of("vehicle")
    cars = [vehicle & (instances == i) for i in np.unique(instances[vehicle])]
    bluest = max(
        (c for c in cars if c.sum() > 100),
        key=lambda c: values[c][:, blue].mean() / values[c][:, red].mean(),
    )
    series = [
        ("tree crowns", "#1b7f3b", mean(of("tree"))),
        ("concrete kerb", "#b8620a", mean(of("kerb"))),
        ("asphalt", "#444444", mean(of("ground"))),
        ("blue car", "#2456c9", mean(bluest)),
    ]
    return _svg("Spectra of a simulated car park", centres, series)


def _terminal_chart(work: Path) -> str:
    """Mean spectra of the painted containers, the quay and the water, seen as WorldView Legion."""
    import numpy as np

    from orss.io import read_zarr

    out, _ = render("terminal-legion", work)
    cube = read_zarr(out / "product.zarr")
    names = json.loads((out / "summary.json").read_text("utf-8"))["labels"]["class_mask"]
    classes = np.asarray(cube["class_mask"][:])
    layer = cube["toa_reflectance"]
    centres = np.asarray(layer.bands.centre_nm)
    wavelength_nm, order = [], []
    for index in np.argsort(centres):
        if (layer.bands.names or ())[index] != "pan":
            order.append(int(index))
            wavelength_nm.append(float(centres[index]))
    values = np.asarray(layer[:], dtype=np.float64)[:, :, order]

    def of(name: str) -> Any:
        return classes == next(int(k) for k, v in names.items() if v == name)

    def band(nm: float) -> Any:
        return values[:, :, int(np.argmin(np.abs(np.asarray(wavelength_nm) - nm)))]

    containers = of("container")
    red, green, blue = band(660), band(560), band(480)
    groups = [
        ("red containers", "#c0392b", containers & (red > 2.0 * green)),
        ("blue containers", "#2456c9", containers & (blue > 1.6 * red)),
        ("green containers", "#1b7f3b", containers & (green > 1.3 * red) & (green > 1.1 * blue)),
        ("quay", "#8a6d3b", of("ground")),
        ("water", "#444444", of("water")),
    ]
    series = [
        (name, colour, [float(v) for v in values[mask].mean(axis=0)])
        for name, colour, mask in groups
        if mask.any()
    ]
    return _svg("Mean spectra in a simulated container terminal", wavelength_nm, series)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def studio_pictures(work: Path, folder: Path) -> dict[str, dict[str, Any]]:
    """The Studio after the car park example was simulated (``scripts/studio_picture.mjs``).

    Needs the built Studio (``mise run studio-build``), Node and Google Chrome."""
    from PIL import Image

    node = shutil.which("node")
    if not node:
        sys.exit("node is not on the PATH")
    port = _free_port()
    work.mkdir(parents=True, exist_ok=True)
    workspace = work / "studio-workspace"
    shutil.rmtree(workspace, ignore_errors=True)
    # the app finds its data itself, as it does for a reader; a set variable would stop it
    found = {k: v for k, v in os.environ.items() if k != "ORSS_OPENSPECLIB_DIR"}
    server = subprocess.Popen(  # noqa: S603
        [sys.executable, "-m", "orss", "serve", "--workspace", str(workspace), "--port", str(port)],
        cwd=work,
        env=found,
    )
    shots = [work / f"{Path(name).stem}.png" for name in SCREENSHOTS]
    try:
        for _ in range(600):
            with contextlib.suppress(OSError), socket.create_connection(("127.0.0.1", port), 1):
                break
            time.sleep(0.5)
        script = str(ROOT / "scripts" / "studio_picture.mjs")
        command = [node, script, f"http://127.0.0.1:{port}/", *map(str, shots)]
        subprocess.run(command, cwd=ROOT, check=True)  # noqa: S603
    finally:
        server.terminate()
        server.wait(60)
    for name, shot in zip(SCREENSHOTS, shots, strict=True):
        with Image.open(shot) as image:
            small = image.convert("RGB").resize((1200, 750), Image.Resampling.LANCZOS)
            small.save(folder / name, "WEBP", quality=88, method=WEBP_METHOD)
    scene = next(workspace.glob("*/documents/scenes/car_park.yaml"))
    objects = yaml.safe_load(scene.read_text("utf-8"))["objects"].values()
    models = sorted(
        {
            Path(o["geometry"]["path"]).parts[2].split(".")[0]
            for o in objects
            if o.get("geometry", {}).get("type") == "mesh"
        }
    )
    shows = (
        "the Web Studio after the steps of the first guide",
        "the Web Studio in its dark theme with three pixels read",
    )
    return {
        name: {
            "shows": what,
            "size": [1200, 750],
            "scene": "the Studio's car park example, Quick, in the running app",
            "display": "screenshot, 1440 x 900 reduced to 1200 x 750",
            "stand_ins": 0,
            "models": models,
            "credits": credits_of(models),
            "data": [],
        }
        for name, what in zip(SCREENSHOTS, shows, strict=True)
    }


CHART_MAKERS = {"car-park-spectra.svg": _car_park_chart, "terminal-spectra.svg": _terminal_chart}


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
        "Every picture here, except where the last section says otherwise, is simulated by "
        "ORSS: none of those is a photograph or a measurement. "
        "Each is only stretched for display (white at the 99th percentile of apparent reflectance, "
        "at least 0.4; gamma 2.2), not retouched. Written by `scripts/pictures.py`.",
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
    lines += ["", "## The comparison with Sentinel-2 (`utrecht/`)", "", *UTRECHT_CREDITS]
    return "\n".join(lines) + "\n"


#: the figures of docs/science/validation/sentinel2.md, which this script does not make
UTRECHT_CREDITS = [
    "Made by `validation/l5/utrecht.py`. They hold real satellite pictures beside simulated ones.",
    "",
    "- `true-colour.png`, `near-infrared.png` (real and simulated side by side), "
    "`differences.png`, `spectra.svg`, `detail.svg`: contains modified Copernicus Sentinel "
    "data 2025.",
    "- The same five, for what is simulated or compared with the simulation: "
    "© OpenStreetMap contributors (ODbL 1.0).",
]

#: scene name -> the credit lines of the data it is made from
DATA_CREDITS: dict[str, list[str]] = {
    "foothills": [
        "Elevation: US Geological Survey, 3D Elevation Program, tile n40w106 (public domain)."
    ],
}


def _chips(picture: Picture, run: Dataset, work: Path, target: Path) -> dict[str, Any]:
    from PIL import Image

    out = work / "dataset"
    if not (out / "contact_sheet.png").is_file():
        work.mkdir(parents=True, exist_ok=True)
        (work / "dataset.yaml").write_text(run.document, "utf-8")
        _orss("dataset", "build", "dataset.yaml", "--out", str(out), cwd=work)
    with Image.open(out / "contact_sheet.png") as sheet:
        image = sheet.convert("RGB")
        image.save(target, "WEBP", quality=picture.quality, method=WEBP_METHOD)
        size = list(image.size)
    used: set[str] = set()
    for found in out.glob("**/attributions.json"):
        assets = json.loads(found.read_text("utf-8"))["assets"]
        used |= {Path(a["path"]).name.split(".")[0] for a in assets}
    models = sorted(used)
    entry: dict[str, Any] = {
        "shows": picture.shows,
        "size": size,
        "scene": "orss dataset build dataset.yaml --out dataset (contact_sheet.png)",
        "document": run.document,
        "display": "the chips' own rgb.png: white at reflectance 0.45, gamma 2.2",
        "models": models,
        "credits": credits_of(models),
        "data": [],
    }
    return entry


def make(picture: Picture, work: Path, target: Path) -> dict[str, Any]:
    run = RUNS[picture.run]
    if isinstance(run, Dataset):
        return _chips(picture, run, work, target)
    out, how = render(picture.run, work)
    # the label pictures are cropped before the legend goes under them
    cut = replace(picture, crop=None) if picture.style == "classes" else picture
    save(_pixels(out, picture.style, picture.crop), cut, target)
    models = shown_models(out, scene_file(run, work), picture.crop)
    from PIL import Image

    with Image.open(target) as image:
        size = list(image.size)
    entry: dict[str, Any] = {"shows": picture.shows, "size": size, "scene": how}
    if isinstance(run, Example):
        entry |= {"time_utc": run.time_utc, "samples": run.samples}
    else:
        entry |= {
            "sensor": {"preset": run.sensor.name, "swath_m": run.sensor.swath_m}
            if isinstance(run.sensor, Preset)
            else asdict(run.sensor),
            "sun_zenith_azimuth_deg": list(run.sun),
            "view_zenith_azimuth_deg": list(run.view),
            "centre_m": list(run.centre_m),
            "samples": run.samples,
            "seed": run.seed,
        }
    return entry | {
        "display": picture.style,
        "stand_ins": stand_ins(out, scene_file(run, work), picture.crop),
        "crop": list(picture.crop) if picture.crop else None,
        "models": models,
        "credits": credits_of(models),
        "data": DATA_CREDITS.get(run.scene, []),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("names", nargs="*", help="pictures to make; all if none")
    parser.add_argument("--work", type=Path, help="keep the scenes here and reuse them")
    parser.add_argument("--check", action="store_true", help="compare with the files, write none")
    args = parser.parse_args()
    if os.environ.get("ORSS_ASSET_LIBRARY"):
        parser.error("unset ORSS_ASSET_LIBRARY: these pictures show published models only")
    known = {p.name: p for p in PICTURES}
    charts = {name.removesuffix(".svg"): name for name in CHARTS}
    shots = {name.removesuffix(".webp"): name for name in SCREENSHOTS}
    if unknown := [n for n in args.names if n not in {*known, *charts, *shots}]:
        parser.error(f"unknown pictures {unknown}; known: {sorted([*known, *charts, *shots])}")
    work = args.work.resolve() if args.work else Path(tempfile.mkdtemp(prefix="orss-pictures-"))
    record = json.loads(RECORD.read_text("utf-8")) if RECORD.is_file() else {}
    differing = []
    for name in args.names or [*known, *charts, next(iter(shots))]:
        if name in shots:
            record |= studio_pictures(work, IMAGES)
            write_record(record)
            continue
        if name in charts:
            file = charts[name]
            target = (work if args.check else IMAGES) / file
            target.write_text(CHART_MAKERS[file](work), "utf-8")
            if args.check and target.read_bytes() != (IMAGES / file).read_bytes():
                differing.append(file)
            elif not args.check:
                record[file] = {"shows": "spectra", "scene": "a chart of the runs above",
                                "models": [], "credits": [], "data": []}  # fmt: skip
                write_record(record)
            continue
        picture = known[name]
        target = (work if args.check else IMAGES) / picture.file
        entry = make(picture, work, target)
        print(f"{picture.file}: {target.stat().st_size} bytes", flush=True)  # noqa: T201
        if args.check:
            if target.read_bytes() != (IMAGES / picture.file).read_bytes():
                differing.append(picture.file)
        else:
            record[picture.file] = entry
            write_record(record)
    if not args.work:
        shutil.rmtree(work, ignore_errors=True)
    else:  # the scenes are kept; the cubes are large and their pictures are made
        for cube in work.glob("out/*/product.zarr"):
            shutil.rmtree(cube, ignore_errors=True)
    if differing:
        print(f"differ from docs/images: {differing}")  # noqa: T201
    return 1 if differing else 0


if __name__ == "__main__":
    sys.exit(main())
