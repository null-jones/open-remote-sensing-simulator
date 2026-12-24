"""WP-2.9c: what the adversarial review found, and the refusals it saw untested."""

import math
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from tests.geo.terrain_dems import GRADE, LATITUDE, LONGITUDE, MIDDLE_M, ramp, write_ramp
from tests.geo.tiff_writer import ASCII
from tests.services.test_terrain_import import PLACE, UNITS, command

from orss.errors import (
    ElevationFileError,
    ElevationHashError,
    ElevationLimitError,
    GeoError,
    InvalidArgumentError,
)
from orss.geo import ElevationLimits, LocalFrame, read_elevation
from orss.geo import elevation as reader
from orss.io import envi
from orss.services import terrain_import
from orss.services.terrain_import import request_from, write_terrain_scene

PLAIN = {"centre": [LATITUDE, LONGITUDE], "size_m": [400, 300], "unit": "m",
         "vertical_datum": "EGM2008"}  # fmt: skip
SCENE = """kind: scene
schema_version: 0
sun: {type: angles, solar_zenith_deg: 30, solar_azimuth_deg: 100}
ground: {material: paint, semantic_class: yard}
materials:
  paint: {reflectance: 0.4}
"""


def asked(**changes: Any) -> Any:
    return request_from(PLAIN | changes)


def cut_of(folder: Path, source: Path, **changes: Any) -> tuple[Any, dict[str, Any]]:
    report = write_terrain_scene(source, asked(**changes), out=folder / "s.yaml", overwrite=True)
    return report, yaml.safe_load((folder / "s.yaml").read_text())


def said(tmp_path: Path, source: Path, *arguments: str) -> str:
    result = command(str(source), *arguments, "-o", str(tmp_path / "out" / "scene.yaml"))
    assert result.exit_code == 1, result.output
    assert not list(tmp_path.rglob("*elevation*.tif"))
    return " ".join(result.output.split())


# H1


def fastest(work: Callable[[], object]) -> float:
    times = []
    for _ in range(5):
        start = time.perf_counter()
        work()
        times.append(time.perf_counter() - start)
    return min(times)


def test_h1_the_metadata_tag_is_read_in_time_that_grows_as_its_length() -> None:
    parse = reader._gdal_items.__wrapped__
    small, large = "<Item" * 3000, "<Item" * 12000
    assert len(large) <= reader.MAX_METADATA_CHARS
    # four times the text: linear work takes four times as long, quadratic sixteen
    assert fastest(lambda: parse(large)) < 10 * fastest(lambda: parse(small)) + 2e-3


def test_h1_a_metadata_tag_beyond_the_limit_is_refused(tmp_path: Path) -> None:
    source = write_ramp(tmp_path, tags={42112: (ASCII, "<Item" * 20_000)})
    with pytest.raises(ElevationFileError, match="the limit is 65536"):
        read_elevation(source, vertical_datum="EGM2008", elevation_unit="m")


def test_h1_gdals_items_are_still_read(tmp_path: Path) -> None:
    items = '<GDALMetadata><Item name="x">1</Item><Item role="unittype" name="u">ft</Item>'
    source = write_ramp(tmp_path, tags={42112: (ASCII, items + "</GDALMetadata>")})
    assert "gives the unit 'ft'" in said(tmp_path, source, *PLACE, *UNITS)


# H4, M2, M3


def test_h4_a_scene_that_is_not_utf8_is_refused_by_its_flag(tmp_path: Path) -> None:
    source = write_ramp(tmp_path)
    scene = tmp_path / "scene.yaml"
    scene.write_bytes(b"\xff\xfe\x00bad")
    result = command(str(source), *PLACE, *UNITS, "--into", str(scene))
    assert result.exit_code == 1
    assert "--into: scene.yaml is not UTF-8" in " ".join(result.output.split())


@pytest.mark.parametrize(
    "citation", ["NAVD88 height (m)", "NAVD88/Geoid12B", "North American Vertical Datum of 1988"]
)
def test_m2_the_usual_datum_texts_are_navd88(tmp_path: Path, citation: str) -> None:
    source = write_ramp(tmp_path, keys={4097: citation})
    for given in ({}, {"vertical_datum": "NAVD88"}):
        values = {k: v for k, v in PLAIN.items() if k != "vertical_datum"} | given
        report = write_terrain_scene(
            source, request_from(values), out=tmp_path / "s.yaml", overwrite=True
        )
        assert report.vertical_datum == "NAVD88"


def test_m2_the_callers_datum_wins_over_free_text(tmp_path: Path) -> None:
    source = write_ramp(tmp_path, keys={4097: "heights from the survey of 2019, see notes!"})
    report, _ = cut_of(tmp_path, source)
    assert report.vertical_datum == "EGM2008"


@pytest.mark.parametrize("value", [-32768.0, -9999.0])
def test_m3_a_nodata_value_the_file_does_not_declare_is_named(tmp_path: Path, value: float) -> None:
    values = ramp()
    values[100, 100] = value
    source = write_ramp(tmp_path, values=values)
    text = said(tmp_path, source, *PLACE, *UNITS)
    assert f"--nodata {value:g}" in text
    assert "smaller area" not in text


def test_m3_heights_no_ground_has_ask_for_the_unit(tmp_path: Path) -> None:
    source = write_ramp(tmp_path, values=ramp() * 400)
    text = said(tmp_path, source, *PLACE, *UNITS)
    assert "Check the unit" in text
    assert "--size-m" not in text


def test_low_heights_in_feet_that_fit_are_hinted_at_by_the_slope(tmp_path: Path) -> None:
    source = write_ramp(tmp_path, values=(ramp() - MIDDLE_M) * 30 + 2000)
    report, _ = cut_of(tmp_path, source)
    assert any("steeper than 40 degrees: check" in line for line in report.lines())


# M1, M4


def test_m1_m4_extremes_are_the_posts_and_what_was_chosen_stays(tmp_path: Path) -> None:
    values = ramp()
    values[101, 101] = 190.0  # one post, which a thinned ground may not keep
    source = write_ramp(tmp_path, values=values)
    scene = tmp_path / "s.yaml"
    scene.write_text(SCENE)
    write_terrain_scene(source, asked(credit="usgs-3dep"), into=scene)
    document = yaml.safe_load(scene.read_text())
    document["ground"]["elevation"] |= {"max_triangles": 1000, "surface": "facets"}
    document["ground"]["graded"] = [{"outer_m": [[-20, -20], [20, -20], [20, 20]]}]
    scene.write_text(yaml.safe_dump(document))
    report = write_terrain_scene(source, asked(credit=None), into=scene)
    after = yaml.safe_load(scene.read_text())["ground"]
    assert after["elevation"]["max_triangles"] == 1000
    assert after["elevation"]["surface"] == "facets"
    assert after["elevation"]["credit"] == "usgs-3dep"
    assert after["graded"] == document["ground"]["graded"]
    assert report.highest_m == pytest.approx(190.0, abs=1e-3)
    assert report.thinned_step > 1
    text = " ".join(report.lines())
    assert "thinned to every" in text
    assert "U.S. Geological Survey" in text


# M5, M6


@pytest.mark.parametrize("name", ["con.yaml", "d.yaml", "link.yaml", "a" * 140 + ".yaml"])
def test_m5_a_scene_that_cannot_be_written_leaves_no_file(tmp_path: Path, name: str) -> None:
    source = write_ramp(tmp_path)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "d.yaml").mkdir()
    (tmp_path / "out" / "link.yaml").symlink_to(tmp_path / "nowhere.yaml")
    result = command(str(source), *PLACE, *UNITS, "-o", str(tmp_path / "out" / name))
    assert result.exit_code == 1, result.output
    assert "-o" in result.output
    assert not list(tmp_path.rglob("*elevation*.tif"))


def test_m5_a_failed_write_of_the_scene_removes_the_terrain_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = write_ramp(tmp_path)
    write = terrain_import.atomic_write

    def refuse(directory: Any, name: str, data: bytes, **options: Any) -> Any:
        if name.endswith(".yaml"):
            raise InvalidArgumentError("disk")
        return write(directory, name, data, **options)

    monkeypatch.setattr(terrain_import, "atomic_write", refuse)
    with pytest.raises(InvalidArgumentError, match="disk"):
        write_terrain_scene(source, asked(), out=tmp_path / "s.yaml")
    assert not list(tmp_path.rglob("*elevation*.tif"))


@pytest.mark.parametrize(
    ("scene", "tif"),
    [("my scene.yaml", "my-scene"), ("zürich.yaml", "zurich"), (".s.yaml", "s")],
)
def test_m6_the_terrain_file_has_a_safe_name(tmp_path: Path, scene: str, tif: str) -> None:
    source = write_ramp(tmp_path)
    write_terrain_scene(source, asked(), out=tmp_path / scene)
    (cut,) = [p for p in tmp_path.glob("*.tif") if p != source]
    assert cut.name.startswith(f"{tif}-elevation-")


# what a newcomer needs


def test_every_missing_value_is_said_at_once(tmp_path: Path) -> None:
    source = write_ramp(tmp_path)
    text = said(tmp_path, source, "--centre", f"{LATITUDE},{LONGITUDE}")
    for flag in ("--size-m", "--unit", "--vertical-datum"):
        assert flag in text
    text = said(tmp_path, source, *PLACE)
    assert "--unit" in text
    assert "--vertical-datum" in text


def test_the_suggested_altitude_sees_the_area(tmp_path: Path) -> None:
    source = write_ramp(tmp_path)
    report, _ = cut_of(tmp_path, source)
    # the camera sees 0.44 m across and 0.33 m along per metre above the ground under it
    height = report.suggested_altitude_m - (report.highest_m - report.lowest_m)
    assert height * 0.44 >= 400
    assert height * 0.33 >= 300
    assert height * 0.33 <= 1.2 * 300
    assert f"sensor_altitude_m: {report.suggested_altitude_m:.0f}" in " ".join(report.lines())


def test_low_names_are_the_command_lines(tmp_path: Path) -> None:
    source = write_ramp(tmp_path)
    text = said(tmp_path, source, "--box", "44.998,179.999,45.002,-179.999", *UNITS)
    assert "date line give --centre" in text
    text = said(tmp_path, source, "--centre", "87,-30", "--size-m", "400", *UNITS)
    assert "origin_latitude_deg" not in text
    text = said(tmp_path, tmp_path, *PLACE, *UNITS)
    assert "ELEVATION" in text
    assert "source:" not in text


# the refusals and choices the planted faults went through untested


@pytest.mark.parametrize(
    ("changes", "says"),
    [
        (
            {"centre": None, "size_m": None, "box": [44.99999, -30.00001, 45.00001, -29.99999]},
            "box: is 2 m",
        ),
        ({"centre": [45.6, -30.0]}, "more than 50 km"),
        ({"centre": [45.004, -30.0]}, "does not hold the scene's origin"),
    ],
)
def test_the_area_is_refused(tmp_path: Path, changes: dict[str, Any], says: str) -> None:
    source = write_ramp(tmp_path)
    scene = tmp_path / "s.yaml"
    scene.write_text(SCENE + f"origin: {{latitude_deg: {LATITUDE}, longitude_deg: {LONGITUDE}}}\n")
    values = {k: v for k, v in (PLAIN | changes).items() if v is not None}
    with pytest.raises(InvalidArgumentError, match=says):
        write_terrain_scene(source, request_from(values), into=scene)
    assert not list(tmp_path.glob("*elevation*.tif"))


def test_an_area_partly_outside_the_file_is_refused(tmp_path: Path) -> None:
    source = write_ramp(tmp_path)
    # the posts reach 788 m east of the middle
    centre = [LATITUDE, LONGITUDE + 0.0095]
    with pytest.raises(GeoError, match="inside the file"):
        write_terrain_scene(source, asked(centre=centre), out=tmp_path / "s.yaml")


def test_a_file_that_changes_between_the_reads_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = write_ramp(tmp_path)
    read = terrain_import.read_elevation

    reads: list[int] = []
    first = source.read_bytes()

    def then_change(path: Path, **options: Any) -> Any:
        # changed for the second read alone, so that only its own check can tell
        reads.append(1)
        if len(reads) == 2:
            write_ramp(tmp_path, values=ramp() + 1)
        elif len(reads) > 2:
            source.write_bytes(first)
        return read(path, **options)

    monkeypatch.setattr(terrain_import, "read_elevation", then_change)
    with pytest.raises(ElevationHashError, match="changed while it was read"):
        write_terrain_scene(source, asked(), out=tmp_path / "s.yaml")


def posts_of(path: Path, sha256: str) -> tuple[float, float, float, float]:
    """``[x_min, y_min, x_max, y_max]`` the posts of a cut file reach."""
    grid = read_elevation(path, expected_sha256=sha256)
    rows, cols = grid.elevation_m.shape
    x, y = LocalFrame(LATITUDE, LONGITUDE).to_local(
        np.array([grid.y_first - (rows - 1) * grid.y_step, grid.y_first]),
        np.array([grid.x_first, grid.x_first + (cols - 1) * grid.x_step]),
    )
    return float(x[0]), float(y[0]), float(x[1]), float(y[1])


def test_the_margin_and_the_objects_are_kept_in_the_terrain_file(tmp_path: Path) -> None:
    source = write_ramp(tmp_path)
    scene = tmp_path / "s.yaml"
    for margin, hut_east, least in ((0.0, 10.0, 200.0), (300.0, 10.0, 500.0), (0.0, 600.0, 600.0)):
        scene.write_text(
            SCENE + "objects:\n  hut:\n    geometry: {type: box, size_m: [4, 4, 3]}\n"
            f"    transform: {{translation_m: [{hut_east}, 0, 1.5]}}\n"
            "    material: paint\n    semantic_class: building\n    instance_id: 1\n"
        )
        report = write_terrain_scene(source, asked(margin_m=margin), into=scene)
        block = yaml.safe_load(scene.read_text())["ground"]["elevation"]
        x0, _, x1, _ = posts_of(tmp_path / block["path"], block["sha256"])
        assert x1 >= least
        if margin == 0 and hut_east == 10.0:
            assert x1 < 300.0
        assert x0 <= -200.0
        assert report.added_to


def test_the_slope_is_of_the_area_alone(tmp_path: Path) -> None:
    values = ramp()
    values[:, 115:] += 80.0  # a cliff 120 m east of the middle: read, but outside the area
    source = write_ramp(tmp_path, values=values)
    report, _ = cut_of(tmp_path, source, size_m=[200, 200])
    assert report.steepest_slope_deg == pytest.approx(math.degrees(math.atan(GRADE)), abs=0.3)
    assert report.highest_m == pytest.approx(MIDDLE_M + GRADE * 100, abs=1.0)


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs file modes")
def test_m7_a_file_that_cannot_be_read_is_the_callers_to_cure(tmp_path: Path) -> None:
    source = write_ramp(tmp_path)
    source.chmod(0)
    try:
        with pytest.raises(InvalidArgumentError, match="source: the file cannot be read"):
            write_terrain_scene(source, asked(), out=tmp_path / "s.yaml")
    finally:
        source.chmod(0o600)


def test_more_posts_than_an_import_holds_are_refused_before_they_are_decoded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 8 million posts of 4 bytes, and no more than a gigabyte decoded
    assert terrain_import._LIMITS.max_grid_bytes == 32_000_000
    assert terrain_import._LIMITS.max_decoded_bytes == 2**30
    monkeypatch.setattr(terrain_import, "_LIMITS", ElevationLimits(max_grid_bytes=4000))
    source = write_ramp(tmp_path)
    with pytest.raises(ElevationLimitError, match="size_m"):
        write_terrain_scene(source, asked(), out=tmp_path / "s.yaml")


def test_h1_the_number_pattern_of_envi_headers_is_linear_too() -> None:
    small, large = "1" * 5000 + "x", "1" * 20000 + "x"
    assert (
        fastest(lambda: envi._INT_TEXT.fullmatch(large))
        < 10 * fastest(lambda: envi._INT_TEXT.fullmatch(small)) + 2e-3
    )
    for good in ("0", "-12", "1.", "1.5", ".5", "+2.0e-3"):
        assert envi._INT_TEXT.fullmatch(good), good


def test_a_margin_that_holds_too_many_posts_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the area with its 30 m cover is about 4000 posts; the margin of 300 m about 12000
    monkeypatch.setattr(terrain_import, "_LIMITS", ElevationLimits(max_grid_bytes=4 * 8000))
    source = write_ramp(tmp_path)
    with pytest.raises(ElevationLimitError, match=r"^margin_m needs"):
        write_terrain_scene(source, asked(margin_m=300, size_m=[400, 300]), out=tmp_path / "s.yaml")
