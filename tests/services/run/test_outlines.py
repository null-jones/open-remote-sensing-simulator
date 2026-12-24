"""WP-2.11h: GeoJSON outlines of a georeferenced run, and the names a run's product records for
scattered copies.

The oracle for positions is arithmetic on the WGS 84 radii of curvature at the origin, which
shares nothing with ``orss.geo``'s projection: within tens of metres it is good to millimetres.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.services.run.conftest import RunWriter, plate_scene, sensor_document
from tests.services.run.test_map_grid import grid_for
from typer.testing import CliRunner

from orss.cli.main import app
from orss.errors import InvalidProductError, TargetExistsError
from orss.io import read_zarr
from orss.services.outlines import export_outlines, instance_outlines
from orss.services.picks import pick_pixels
from orss.services.products import label_legend
from orss.services.projects import create_project
from orss.services.run import estimate, run_file
from orss.truth.names import instance_id_of, instance_name

LATITUDE, LONGITUDE = 52.1, 5.1
GSD_M = 0.5
CENTRE_M, SIDE_M = (3.2, -2.1), 6.0
OUTPUTS = ["radiance", "instance_id", "class_mask"]


def metres_from_origin(longitude: float, latitude: float) -> tuple[float, float]:
    """East and north of the origin, from the meridian and prime vertical radii of WGS 84."""
    a, f = 6378137.0, 1 / 298.257223563
    e2 = f * (2 - f)
    phi = math.radians(LATITUDE)
    w = 1 - e2 * math.sin(phi) ** 2
    meridian, prime = a * (1 - e2) / w**1.5, a / w**0.5
    return (
        math.radians(longitude - LONGITUDE) * prime * math.cos(phi),
        math.radians(latitude - LATITUDE) * meridian,
    )


def _square_scene() -> dict[str, Any]:
    document = plate_scene(0.1)
    document["origin"] = {"latitude_deg": LATITUDE, "longitude_deg": LONGITUDE}
    document["materials"]["white"] = {"reflectance": 0.9}
    document["objects"] = {
        "square": {
            "geometry": {"type": "plane", "size_m": [SIDE_M, SIDE_M]},
            "transform": {"translation_m": [*CENTRE_M, 0.01]},
            "material": "white",
            "semantic_class": "vehicle",
            "instance_id": 4,
        }
    }
    return document


def _run(write_run: RunWriter, scene: dict[str, Any], **given: Any) -> Path:
    given.setdefault("outputs", OUTPUTS)
    sensor = given.pop("sensor", None) or sensor_document(pixels=64, gsd_m=GSD_M)
    run = write_run(scene, sensor, **given)
    out = run.parent / "out"
    run_file(run, out)
    return out


def check_square(found: dict[str, Any]) -> None:
    assert found["type"] == "FeatureCollection"
    assert "crs" not in found  # RFC 7946: WGS 84 longitude and latitude
    (feature,) = found["features"]
    assert feature["properties"] == {
        "instance_id": 4,
        "name": "square",
        "class": "vehicle",
        "pixels": feature["properties"]["pixels"],
    }
    assert feature["geometry"]["type"] == "Polygon"
    (ring,) = feature["geometry"]["coordinates"]
    assert ring[0] == ring[-1]
    points = np.array([metres_from_origin(*p) for p in ring[:-1]])
    x, y = points[:, 0], points[:, 1]
    assert np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0  # outer ring counterclockwise
    for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        corner = (CENTRE_M[0] + dx * SIDE_M / 2, CENTRE_M[1] + dy * SIDE_M / 2)
        off = np.abs(points - corner).max(axis=1).min()
        assert off <= GSD_M / 2 + 0.01, (corner, off)  # half a pixel, and the arithmetic


def test_wp211h_c5_a_known_square_is_where_it_stands(write_run: RunWriter) -> None:
    out = _run(write_run, _square_scene())
    check_square(instance_outlines(out))
    written = export_outlines(out)
    assert written.name == "out_outlines.geojson"
    check_square(json.loads(written.read_text()))
    with pytest.raises(TargetExistsError):
        export_outlines(out)
    export_outlines(out, overwrite=True)


def test_wp211h_c5_on_a_utm_grid_too(write_run: RunWriter) -> None:
    grid = grid_for(LATITUDE, LONGITUDE, "EPSG:32631", pixel_m=GSD_M, side=64)
    out = _run(
        write_run,
        _square_scene(),
        acquisition={"map_grid": grid},
        sensor=sensor_document(pixels=64, gsd_m=GSD_M),
    )
    check_square(instance_outlines(out))


def test_wp211h_c5_refusals_say_why(write_run: RunWriter) -> None:
    no_origin = _square_scene()
    del no_origin["origin"]
    cases = [
        ({"scene": no_origin, "name": "a"}, "no place on the map: give the scene an origin"),
        (
            {"scene": _square_scene(), "name": "b", "outputs": ["radiance"]},
            "add instance_mask to the run's outputs",
        ),
        (
            {
                "scene": _square_scene(),
                "name": "c",
                "sensor": sensor_document(pixels=64, gsd_m=GSD_M, view_zenith_deg=20.0),
            },
            "camera is tilted",
        ),
    ]
    for given, message in cases:
        out = _run(write_run, given.pop("scene"), **given)
        with pytest.raises(InvalidProductError, match=message):
            instance_outlines(out)
        done = CliRunner().invoke(app, ["outlines", str(out)])
        assert done.exit_code == 2
        assert not out.with_name("out_outlines.geojson").exists()


def _labels(out: Path) -> dict[str, Any]:
    with read_zarr(out / "product.zarr") as product:
        assert product.provenance is not None
        found: dict[str, Any] = json.loads(product.provenance.to_json())["extra"]["labels"]
        return found


def _crates(count: int) -> dict[str, Any]:
    scene = _square_scene()
    scene["scatter"] = {
        "crates": {
            "count": count,
            "region": {"type": "rectangle", "center_m": [-6, 6], "size_m": [18, 18]},
            "choices": [
                {
                    "geometry": {"type": "box", "size_m": [1.0, 1.0, 0.4]},
                    "material": "white",
                    "semantic_class": "other",
                }
            ],
        }
    }
    return scene


def test_wp211h_c4_a_run_s_product_names_copies_by_ranges(
    write_run: RunWriter, tmp_path: Path
) -> None:
    project = tmp_path / "project"
    create_project(project, "Outlines")
    run = write_run(_crates(30), sensor_document(pixels=64, gsd_m=GSD_M), outputs=OUTPUTS)
    out = project / "outputs" / "one"
    run_file(run, out)
    labels = _labels(out)
    assert labels["instance_mask"] == {"0": "ground", "4": "square"}
    assert labels["instance_ranges"] == [["crates", 5, 1, 30]]
    assert instance_name(labels, 34) == "crates-0030"
    assert instance_id_of(labels, "crates-0030") == 34
    assert json.loads((out / "summary.json").read_text())["labels"] == labels
    # the viewer's legend, the probe and the GeoJSON still name every copy
    legend = label_legend(project, "one~product.zarr", "instance_mask")
    named = {c.value: c.name for c in legend.classes}
    assert all(named[v] == instance_name(labels, v) for v in named if v)
    assert any(name.startswith("crates-") for name in named.values() if name)
    for pick in pick_pixels(project, "one~product.zarr").picks:
        assert pick.value is None or pick.name is not None or pick.value == 0
    features = instance_outlines(out)["features"]
    assert all(f["properties"]["name"] for f in features)


def _rows_of_crates() -> tuple[dict[str, Any], str]:
    """One crate in the image and one 500 m away, from a table."""
    rows = "id,choice,x_m,y_m,heading_deg\nnear,crate,-6,6,30\nfar,crate,500,500,0\n"
    scene = _square_scene()
    crate = _crates(1)["scatter"]["crates"]["choices"][0] | {"name": "crate"}
    scene["scatter"] = {
        "yard": {
            "layout": {
                "type": "table",
                "path": "yard.csv",
                "sha256": hashlib.sha256(rows.encode()).hexdigest(),
            },
            "choices": [crate],
        }
    }
    return scene, rows


@pytest.mark.parametrize("streamed", [False, True])
def test_wp211h_c4_table_copies_are_named_where_the_image_shows_them(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch, streamed: bool
) -> None:
    if streamed:
        monkeypatch.setattr(estimate, "STREAM_ABOVE_BYTES", 0)
    scene, rows = _rows_of_crates()
    run = write_run(scene, sensor_document(pixels=64, gsd_m=GSD_M), outputs=OUTPUTS)
    (run.parent / "yard.csv").write_bytes(rows.encode())
    run_file(run, run.parent / "out")
    labels = _labels(run.parent / "out")
    assert labels["instance_mask"] == {"0": "ground", "4": "square", "5": "yard-near"}


def test_wp211h_c7_a_scene_without_scatter_records_its_labels_as_before(
    write_run: RunWriter,
) -> None:
    labels = _labels(_run(write_run, _square_scene()))
    assert sorted(labels) == ["abundance", "class_mask", "instance_mask", "material_id"]
    assert labels["instance_mask"] == {"0": "ground", "4": "square"}
