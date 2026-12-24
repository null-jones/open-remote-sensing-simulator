"""WP-2.9c c-1: from an elevation file the user has to a scene on it."""

import math
import os
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from tests.geo.terrain_dems import GRADE, LATITUDE, LONGITUDE, MIDDLE_M, ramp, write_ramp
from typer.testing import CliRunner, Result

from orss.cli.main import _terrain_flag, app
from orss.errors import GeoError, InvalidArgumentError
from orss.geo import read_elevation
from orss.services.geometry.run import check_run_file
from orss.services.terrain_import import field_names, request_from, write_terrain_scene

REPO = Path(__file__).resolve().parents[2]
PLACE = ["--centre", f"{LATITUDE},{LONGITUDE}", "--size-m", "400x300"]
UNITS = ["--unit", "m", "--vertical-datum", "EGM2008"]


def command(*arguments: str) -> Result:
    return CliRunner().invoke(app, ["scene", "new", "terrain", *arguments])


def checked(folder: Path, scene: str = "scene.yaml", **camera: float) -> Any:
    """``orss check`` of a run of the scene from 500 m with the RGBN camera of the examples."""
    shutil.copy(REPO / "examples/sensors/aerial_rgbn.yaml", folder / "sensor.yaml")
    run = folder / "run.yaml"
    run.write_text(
        yaml.safe_dump(
            {
                "kind": "run",
                "schema_version": 0,
                "scene": {"path": scene},
                "sensor": {"path": "sensor.yaml"},
                "atmosphere": {"preset": "midlatitude_summer_clear"},
                "seed": 1,
                **({"acquisition": camera} if camera else {}),
            }
        )
    )
    return check_run_file(run)


def test_c1_one_command_writes_the_terrain_file_and_a_scene_and_says_the_ground(
    tmp_path: Path,
) -> None:
    source = write_ramp(tmp_path)
    out = tmp_path / "work" / "scene.yaml"
    result = command(str(source), *PLACE, *UNITS, "-o", str(out), "--credit", "usgs-3dep")
    assert result.exit_code == 0, result.output
    (cut,) = out.parent.glob("*.tif")
    assert cut.name.startswith("scene-elevation-")
    text = " ".join(result.stdout.split())  # the console wraps long lines
    # the ramp rises GRADE to the east and the box is 400 m east to west; the lowest and
    # highest posts inside it are within one 7.88 m post of its sides
    found = re.search(r"lowest ([\d.]+) m, highest ([\d.]+) m", text)
    assert found is not None
    lowest, highest = map(float, found.groups())
    assert lowest == pytest.approx(MIDDLE_M - GRADE * 200, abs=GRADE * 7.9)
    assert highest == pytest.approx(MIDDLE_M + GRADE * 200, abs=GRADE * 7.9)
    assert f"steepest slope {math.degrees(math.atan(GRADE)):.0f} degrees" in text
    assert "extent: east -200 to 200 m, north -150 to 150 m" in text
    # 0.0001 degrees at 45 degrees north (WGS 84): 7.88 m east, 11.1 m north
    assert "posts 7.88 m apart east to west and 11.1 m north to south" in text
    assert "U.S. Geological Survey" in text
    assert "above EGM2008" in text

    scene = yaml.safe_load(out.read_text())
    elevation = scene["ground"]["elevation"]
    assert scene["origin"] == {"latitude_deg": LATITUDE, "longitude_deg": LONGITUDE}
    assert elevation["path"] == cut.name
    assert (elevation["unit"], elevation["vertical_datum"]) == ("m", "EGM2008")
    assert elevation["extent_m"] == [-200.0, -150.0, 200.0, 150.0]
    # the cut file holds the source's own values, where the source has them
    grid = read_elevation(cut, expected_sha256=elevation["sha256"])
    row, col = (np.rint([(45.01 - grid.y_first) / 1e-4, (grid.x_first + 30.01) / 1e-4])).astype(int)
    rows, cols = grid.elevation_m.shape
    np.testing.assert_array_equal(grid.elevation_m, ramp()[row : row + rows, col : col + cols])
    assert cut.stat().st_size < source.stat().st_size

    check = checked(out.parent)
    assert float(check.terrain.height(100.0, 0.0)) == pytest.approx(10.0, abs=0.05)


def test_c1_a_box_says_where_and_how_large(tmp_path: Path) -> None:
    source = write_ramp(tmp_path)
    out = tmp_path / "scene.json"
    result = command(str(source), "--box", "44.998,-30.003,45.002,-29.997", *UNITS, "-o", str(out))
    assert result.exit_code == 0, result.output
    x0, y0, x1, y1 = yaml.safe_load(out.read_text())["ground"]["elevation"]["extent_m"]
    # 0.006 degrees of longitude and 0.004 of latitude at 45 north
    assert (x1 - x0, y1 - y0) == pytest.approx((473.1, 444.5), abs=0.5)
    assert "credit: none given" in result.stdout


def test_c1_utm_metres_stay_metres(tmp_path: Path) -> None:
    # UTM zone 26 north: the meridian is 27 degrees west
    values = np.full((200, 200), 50.0, np.float32)
    source = write_ramp(
        tmp_path,
        values=values,
        model=1,
        crs=32626,
        scale=(5.0, 5.0),
        origin=(263_000.0, 4_987_500.0),
    )
    out = tmp_path / "scene.yaml"
    from orss.geo import from_utm

    latitude, longitude = from_utm(263_500.0, 4_987_000.0, zone=26, south=False)
    place = ["--centre", f"{float(latitude)},{float(longitude)}", "--size-m", "200"]
    result = command(str(source), *place, *UNITS, "-o", str(out), "--margin-m", "50")
    assert result.exit_code == 0, result.output
    assert "posts 5 m apart east to west and 5 m north to south" in " ".join(result.stdout.split())
    assert "lowest 50.0 m, highest 50.0 m" in result.stdout


def test_c1_terrain_is_added_to_a_scene_and_the_rest_of_it_stays(tmp_path: Path) -> None:
    source = write_ramp(tmp_path)
    out = tmp_path / "scene.yaml"
    out.write_text(
        "# my yard\n"
        "kind: scene\n"
        "schema_version: 0\n"
        "sun: {type: angles, solar_zenith_deg: 30, solar_azimuth_deg: 100}\n"
        "ground: {material: paint, semantic_class: yard}\n"
        "materials:\n"
        "  paint: {reflectance: 0.4}  # pale\n"
        "objects:\n"
        "  hut:\n"
        "    geometry: {type: box, size_m: [4, 4, 3]}\n"
        "    transform: {translation_m: [10, 0, 1.5]}\n"
        "    material: paint\n"
        "    semantic_class: building\n"
        "    instance_id: 1\n"
    )
    result = command(str(source), *PLACE, *UNITS, "--into", str(out))
    assert result.exit_code == 0, result.output
    assert "added terrain to" in result.stdout
    text = out.read_text()
    assert "# my yard" in text
    assert "# pale" in text
    scene = yaml.safe_load(text)
    assert scene["ground"]["material"] == "paint"
    assert scene["ground"]["semantic_class"] == "yard"
    assert scene["ground"]["type"] == "terrain"
    assert scene["sun"]["solar_zenith_deg"] == 30
    assert "hut" in scene["objects"]
    # the scene has an origin now: the place may be left out, and the cut is made again
    again = command(str(source), "--size-m", "300", *UNITS, "--into", str(out))
    assert again.exit_code == 0, again.output
    assert yaml.safe_load(out.read_text())["ground"]["elevation"]["extent_m"][0] == -150.0


def test_c1_water_and_terrain_together_is_refused_with_the_field(tmp_path: Path) -> None:
    source = write_ramp(tmp_path)
    scene = REPO / "examples/scenes/pool.yaml"
    out = tmp_path / "pool.yaml"
    shutil.copy(scene, out)
    before = out.read_bytes()
    result = command(str(source), *PLACE, *UNITS, "--into", str(out))
    assert result.exit_code == 1, result.output
    assert "/water" in result.output
    assert "water on terrain is not there yet" in result.output
    assert out.read_bytes() == before
    assert not list(tmp_path.glob("*elevation*.tif"))


def test_c1_an_existing_scene_file_is_not_overwritten(tmp_path: Path) -> None:
    source = write_ramp(tmp_path)
    out = tmp_path / "scene.yaml"
    out.write_text("mine")
    result = command(str(source), *PLACE, *UNITS, "-o", str(out))
    assert result.exit_code == 1
    assert "--overwrite" in result.output
    assert out.read_text() == "mine"
    assert command(str(source), *PLACE, *UNITS, "-o", str(out), "--overwrite").exit_code == 0


def refusal(tmp_path: Path, source: Path, *arguments: str) -> str:
    out = tmp_path / "out" / "scene.yaml"
    result = command(str(source), *arguments, "-o", str(out))
    assert result.exit_code == 1, result.output
    assert not out.parent.exists()
    return " ".join(result.output.split())


@pytest.mark.parametrize(
    ("changes", "place", "units", "says"),
    [
        pytest.param(
            {},
            ["--centre", "46,-30", "--size-m", "400"],
            UNITS,
            ["place ", "which reaches longitude -30.01000 to -29.99000", "Choose a place inside"],
            id="outside",
        ),
        pytest.param(
            {"crs": 27700, "model": 1},
            PLACE,
            UNITS,
            ["ELEVATION projection (ProjectedCSTypeGeoKey)", "gdalwarp -t_srs EPSG:4326"],
            id="wrong-projection",
        ),
        pytest.param(
            {"tags": {34735: None}},
            PLACE,
            UNITS,
            ["ELEVATION is missing: this is not a GeoTIFF", "gdal_translate -of GTiff"],
            id="no-projection",
        ),
        pytest.param(
            {},
            PLACE,
            ["--vertical-datum", "EGM2008"],
            ["--unit is needed", "give --unit m"],
            id="unit-unclear",
        ),
        pytest.param(
            {"keys": {4099: 9002}},
            PLACE,
            UNITS,
            ["vertical unit (VerticalUnitsGeoKey)", "heights must be metres"],
            id="feet",
        ),
        pytest.param(
            {},
            PLACE,
            ["--unit", "m"],
            ["--vertical-datum is needed"],
            id="datum-unclear",
        ),
        pytest.param(
            {},
            ["--centre", "45,-30", "--size-m", "90000"],
            UNITS,
            ["--size-m: Input should be less than or equal to 50000"],
            id="too-large",
        ),
        pytest.param(
            {},
            ["--centre", "45,-30"],
            UNITS,
            ["--size-m: is needed (or give --box)"],
            id="no-size",
        ),
        pytest.param(
            {},
            ["--size-m", "400"],
            UNITS,
            ["--centre: is needed, or give --box"],
            id="no-place",
        ),
    ],
)
def test_c1_refusals_name_the_field_and_the_cure(
    tmp_path: Path, changes: dict[str, Any], place: list[str], units: list[str], says: list[str]
) -> None:
    text = refusal(tmp_path, write_ramp(tmp_path, **changes), *place, *units)
    for words in says:
        assert words in text


@pytest.mark.parametrize("flags", [False, True])
def test_c1_a_refusal_names_each_thing_once_as_its_interface_does(
    tmp_path: Path, flags: bool
) -> None:
    source = write_ramp(tmp_path)
    say = _terrain_flag if flags else field_names
    request = request_from({"centre": [45.0, -30.0], "size_m": [400, 400]}, say)
    with pytest.raises((GeoError, InvalidArgumentError)) as refused:
        write_terrain_scene(source, request, out=tmp_path / "s.yaml", say=say)
    text = str(refused.value)
    given = "--unit m" if flags else "unit: m"
    assert text.startswith("--unit is needed" if flags else "unit is needed")
    assert text.count(given) == 1
    assert ("--" in text) == flags


def test_c1_gaps_are_refused_and_filled_when_asked(tmp_path: Path) -> None:
    values = ramp()
    values[99:102, 99:102] = -32000.0
    source = write_ramp(tmp_path, values=values, nodata="-32000")
    text = refusal(tmp_path, source, *PLACE, *UNITS)
    assert "--fill-holes-m is not set" in text
    assert "give it the widest hole" in text
    assert "fill_holes_m" not in text
    out = tmp_path / "scene.yaml"
    result = command(str(source), *PLACE, *UNITS, "-o", str(out), "--fill-holes-m", "60")
    assert result.exit_code == 0, result.output
    assert "9 missing posts were filled in" in result.stdout
    assert checked(tmp_path).terrain.filled_posts == 9


def test_c1_what_is_not_a_geotiff_or_not_a_plain_file_is_refused(tmp_path: Path) -> None:
    junk = tmp_path / "junk.tif"
    junk.write_bytes(b"not a picture at all" * 10)
    text = refusal(tmp_path, junk, *PLACE, *UNITS)
    assert "ELEVATION is not a TIFF file" in text
    assert "gdal_translate" in text

    junk.write_bytes(b"x\n")  # too short to hold even a header
    assert refusal(tmp_path, junk, *PLACE, *UNITS).startswith("error: ELEVATION ")

    real = write_ramp(tmp_path)
    link = tmp_path / "link.tif"
    link.symlink_to(real)
    assert "not a link, folder or device" in refusal(tmp_path, link, *PLACE, *UNITS)
    assert "ELEVATION:" in refusal(tmp_path, tmp_path, *PLACE, *UNITS)
    assert "ELEVATION:" in refusal(tmp_path, tmp_path / "none.tif", *PLACE, *UNITS)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_c1_a_pipe_is_refused_without_waiting_for_it(tmp_path: Path) -> None:
    pipe = tmp_path / "pipe.tif"
    os.mkfifo(pipe)
    assert "not a link, folder or device" in refusal(tmp_path, pipe, *PLACE, *UNITS)


def test_c1_a_file_that_claims_a_huge_image_keeps_the_readers_limits(tmp_path: Path) -> None:
    source = write_ramp(tmp_path, tags={256: (4, [2_000_000]), 257: (4, [2_000_000])})
    text = refusal(tmp_path, source, *PLACE, *UNITS)
    assert "error:" in text
    assert "Traceback" not in text
