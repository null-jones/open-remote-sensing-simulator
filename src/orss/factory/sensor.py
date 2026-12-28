"""A data set's named sensor: a shipped preset or a sensor document instead of ``bands``.

The sensor brings its bands, detector or published noise, optics, blur, altitude and ground
pixel. A data set draws the image size (``chip_px``) and, for a camera given by its optics, may
draw the ground pixel; a camera given by its ground pixel keeps it.
"""

import importlib
import importlib.resources

from orss.instrument.spec.models import GsdCamera, SensorSpec
from orss.scene.recipes import CarParkParams
from orss.scene.recipes.parking.large import MOST_SIDE_M
from orss.specs.base import name_listing

__all__ = [
    "MIN_ACROSS_PX",
    "band_problems",
    "gsd_of",
    "preset_assumptions",
    "preset_licence",
    "preset_names",
    "preset_sensor",
    "scene_sizes_m",
    "small_scene_problem",
    "small_scene_warnings",
]

MIN_ACROSS_PX = 8
"""A scene narrower than this many pixels makes a chip that shows nothing of it (chosen)."""
_HALF = 0.5

# the package's ``car_park`` is the function; the module has the layout
_CAR_PARK = importlib.import_module("orss.scene.recipes.car_park")
_TERMINAL = importlib.import_module("orss.scene.recipes.terminal")


# What ORSS assumed in each preset, by the start of its name: the card says it in so many words
_ASSUMED = {
    "generic_": "every value: it is not a real instrument.",
    "sentinel2": "the shape of the band responses and the blur of B10.",
    "landsat8": "the shape of the band responses; the blur is derived by ORSS.",
    "safran_": "the edges of the seven multispectral bands, the response shapes, the detector, "
    "the integration time and the multispectral blur.",
    "worldview_": "the shape of the band responses and the multispectral blur.",
    "wyvern_": "the aperture, the integration time, the detector values and the blur.",
}


def preset_assumptions(name: str) -> str | None:
    """What of preset ``name`` is ORSS's assumption and not the maker's figure."""
    return next((said for start, said in _ASSUMED.items() if name.startswith(start)), None)


def preset_licence(name: str) -> str | None:
    """The licence text that goes with preset ``name``'s data, or None."""
    if not name.startswith("wyvern_"):
        return None
    folder = importlib.resources.files("orss.instrument.spec.presets")
    return folder.joinpath("WYVERN-LICENSE.txt").read_text(encoding="utf-8")


def preset_names() -> tuple[str, ...]:
    from orss.services.specs.preset_catalog import list_presets

    return list_presets("sensor")


def preset_sensor(name: str) -> SensorSpec:
    """The shipped sensor preset ``name``.

    Raises:
        ValueError: there is none; the message lists them.
    """
    if name not in preset_names():
        raise ValueError(
            f"there is no sensor preset {name[:80]!r}; sensor presets are "
            f"{name_listing(preset_names())}"
        )
    from orss.services.specs.presets import load_preset

    found = load_preset("sensor", name)
    assert isinstance(found, SensorSpec)  # noqa: S101 - a sensor preset
    return found


def band_problems(sensor: SensorSpec, low_m: float, high_m: float) -> list[str]:
    """Bands a set cannot make, with pixels of ``low_m`` to ``high_m`` on the ground: thermal
    ones, and coarser ones whose ``native_gsd_m`` is not a whole number of those pixels."""
    table = sensor.band_table()
    found = []
    if thermal := [b.id for b in table if b.center_nm > 2500]:
        found.append(
            f"bands {name_listing(thermal)} lie above 2500 nm: a data set holds reflected "
            "sunlight only; take them out"
        )
    for band in table:
        native = band.native_gsd_m
        if native is None:
            continue
        ratio = native / high_m
        if low_m != high_m or round(ratio) < 1 or abs(ratio - round(ratio)) > 1e-6 * ratio:
            found.append(
                f"band {band.id} has native_gsd_m {native:g}, which must be a whole multiple of "
                f"one ground pixel (set view.gsd_m to a single value; now {low_m:g} to "
                f"{high_m:g} m)"
            )
    return found


def gsd_of(sensor: SensorSpec) -> float:
    """The sensor's own ground pixel at nadir, m."""
    camera = sensor.camera
    if isinstance(camera, GsdCamera):
        return camera.gsd_m
    ratio = camera.pixel_pitch_um * 1e-3 / camera.focal_length_mm
    return round(sensor.platform.altitude_m * ratio, 6)


def scene_sizes_m(
    bays_max: int,
    fill_image: bool,
    image_m: float,
    lawn_m: float,
    surroundings_m: float,
    lawn_share: float,
    terminal_share: float,
    test_assets: int,
) -> dict[str, float]:
    """The widest side each recipe's scene can have, m, for the recipes the set draws."""
    sizes: dict[str, float] = {}
    if lawn_share + terminal_share < 1 or test_assets:
        if fill_image:
            sizes["car_park"] = min(1.35 * image_m, MOST_SIDE_M)
        else:
            plans = (
                _CAR_PARK.layout(
                    CarParkParams.model_validate({"bays": bays_max, "standard": standard})
                )
                for standard in ("uk", "us")
            )
            sizes["car_park"] = max(max(p.width_m, p.depth_m) for p in plans)
    if lawn_share > 0:
        sizes["lawn"] = lawn_m
    if terminal_share > 0:
        sizes["terminal"] = _TERMINAL.WIDTH_M + 2 * surroundings_m
    return sizes


_NAMES = {"car_park": "car parks", "lawn": "lawns", "terminal": "container terminals"}


def small_scene_problem(sizes: dict[str, float], gsd_m: float) -> str | None:
    """Why a chip of this ground pixel shows nothing of some recipe's scene, with ways out."""
    small = {r: s for r, s in sizes.items() if s / gsd_m < MIN_ACROSS_PX}
    if not small:
        return None
    what = "; ".join(
        f"{_NAMES[r]} are at most {s:.0f} m, {s / gsd_m:.1f} pixels of {gsd_m:g} m"
        for r, s in small.items()
    )
    return (
        f"the chips would show almost nothing: {what} (at least {MIN_ACROSS_PX} are needed). "
        "Use a sensor with a finer ground pixel, set car_park.fill_image: true (lots up to "
        f"{MOST_SIDE_M:.0f} m) with a larger chip_px, or make container terminals "
        "(terminal.share: 1, lawn.share: 0, splits.test_assets: 0)"
    )


def small_scene_warnings(sizes: dict[str, float], gsd_m: float, chip_px: int) -> list[str]:
    """What a chip holds where a scene is under half of its side."""
    image = gsd_m * chip_px
    return [
        f"{_NAMES[r]} cover at most {s / image:.0%} of a chip's side ({s:.0f} m of "
        f"{image:.0f} m); the rest of each chip is bare ground of one material, not a "
        "neighbourhood. A smaller chip_px gives less of it."
        for r, s in sizes.items()
        if s / image < _HALF
    ]
