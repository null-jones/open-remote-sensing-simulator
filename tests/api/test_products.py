"""Products for the image viewer, checked against numpy on the arrays that were written."""

import dataclasses
import io
import json
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
from apihelpers import PROVENANCE, Server, cube_layer, mask_layer, write_product
from PIL import Image

from orss.io import Product, write_zarr
from orss.render.camera import Camera

ROWS, COLS, BANDS = 40, 50, 6
CUBE = (
    np.random.default_rng(3).uniform(1.0, 2.0, (ROWS, COLS, BANDS)).astype(np.float32)
    + np.arange(COLS, dtype=np.float32)[None, :, None]
)
CUBE[0, 0, :] = np.nan
CUBE[5, 5, 2] = np.nan
LABELS = np.full((ROWS, COLS), 0, dtype=np.int32)
LABELS[10:20, :] = 1
LABELS[:, 40:] = 2
LABELS[0, 0] = -1


@pytest.fixture
def outputs(server: Server, project: str) -> Path:
    directory = server.workspace / "survey" / "outputs"
    write_product(directory / "job-1", "cube.zarr", cube_layer(CUBE), mask_layer(LABELS))
    write_product(directory / "job-2", "small.zarr", cube_layer(CUBE[:4, :4]))
    (directory / "job-2" / "ORSS-JOB-PARTIAL.json").write_text("{}")
    return directory


URL = "/projects/survey/products/job-1~cube.zarr"
LAYER = f"{URL}/layers/radiance"


def test_list_and_describe(client: httpx.Client, outputs: Path) -> None:
    first = client.get("/projects/survey/products", params={"limit": 1}).json()
    assert (first["total"], first["has_more"]) == (2, True)
    second = client.get("/projects/survey/products", params={"cursor": first["next_cursor"]}).json()
    listed = first["products"] + second["products"]
    # newest first: the second store was written after the first
    assert [p["product_id"] for p in listed] == ["job-2~small.zarr", "job-1~cube.zarr"]
    assert [p["partial"] for p in listed] == [True, False]
    assert listed[1]["layers"] == ["radiance", "class_mask"]

    details = client.get(URL).json()
    cube, mask = details["layers"]
    assert (details["rows"], details["cols"], cube["bands"]) == (ROWS, COLS, BANDS)
    assert cube["unit"] == "W m-2 sr-1 nm-1"
    assert cube["wavelength_nm"] == pytest.approx(np.linspace(400, 1000, BANDS), rel=1e-12, abs=0)
    assert (cube["is_label"], mask["is_label"], mask["nodata"]) == (False, True, -1)
    assert details["provenance"]["seed"] == "7"
    assert details["georeference"] is None


def test_pixel_and_region_spectra(client: httpx.Client, outputs: Path) -> None:
    pixel = client.get(f"{LAYER}/pixel", params={"row": 5, "col": 5}).json()
    assert pixel["values"][2] is None
    assert pixel["values"][3] == float(CUBE[5, 5, 3])

    params = {"row": 0, "col": 0, "rows": 30, "cols": 12}
    region = client.get(f"{LAYER}/region", params=params).json()
    block = CUBE[:30, :12].astype(np.float64)
    # Both are float64 sums of the same 360 float32 values: rounding only.
    assert region["mean"] == pytest.approx(np.nanmean(block, axis=(0, 1)), rel=1e-12, abs=0)
    assert region["std"] == pytest.approx(np.nanstd(block, axis=(0, 1)), rel=1e-10, abs=0)
    assert region["count"] == list(np.isfinite(block).sum(axis=(0, 1)))
    empty = client.get(f"{LAYER}/region", params={"row": 0, "col": 0, "rows": 1, "cols": 1})
    assert empty.json()["mean"] == [None] * BANDS


def test_images_and_labels(client: httpx.Client, outputs: Path) -> None:
    colour = client.get(f"{LAYER}/image.png")
    assert colour.headers["content-type"] == "image/png"
    image = np.asarray(Image.open(io.BytesIO(colour.content)))
    assert image.shape == (ROWS, COLS, 4)
    assert image[0, 0, 3] == 0  # no data is transparent
    assert len(json.loads(colour.headers["x-orss-bands"])) == 3
    grey = client.get(f"{LAYER}/image.png", params={"band": 1, "p_low": 0, "p_high": 100})
    lo, hi = json.loads(grey.headers["x-orss-stretch"])[0]
    assert (lo, hi) == (float(np.nanmin(CUBE[:, :, 1])), float(np.nanmax(CUBE[:, :, 1])))
    small = client.get(f"{LAYER}/image.png", params={"wavelength_nm": 700, "max_dim": 25})
    assert small.headers["x-orss-downsample"] == "2"

    labels = client.get(f"{URL}/layers/class_mask/labels.png")
    painted = np.asarray(Image.open(io.BytesIO(labels.content)))
    legend = client.get(f"{URL}/layers/class_mask/legend").json()
    assert [c["value"] for c in legend["classes"]] == [0, 1, 2]
    assert [c["pixel_count"] for c in legend["classes"]] == [
        int((v == LABELS).sum()) for v in (0, 1, 2)
    ]
    for entry in legend["classes"]:
        row, col = np.argwhere(entry["value"] == LABELS)[0]
        assert bytes(painted[row, col, :3]).hex() == entry["color"][1:]
    assert painted[0, 0, 3] == 0


@pytest.mark.parametrize(
    ("url", "status", "code"),
    [
        ("/projects/survey/products/nope.zarr", 404, "product_not_found"),
        ("/projects/survey/products/job-1", 404, "product_not_found"),
        ("/projects/survey/products/..~..~project.yaml", 422, "unsafe_path"),
        (f"{URL}/layers/nope/pixel?row=0&col=0", 404, "product_not_found"),
        (f"{LAYER}/pixel?row=40&col=0", 422, "invalid_product"),
        (f"{LAYER}/pixel?row=-1&col=0", 422, "invalid_product"),
        (f"{URL}/layers/class_mask/region?row=0&col=0&rows=1&cols=1", 422, "invalid_product"),
        (f"{LAYER}/region?row=0&col=0&rows=0&cols=1", 422, "invalid_product"),
        (f"{LAYER}/region?row=39&col=0&rows=2&cols=1", 422, "invalid_product"),
        (f"{LAYER}/image.png?band=99", 422, "invalid_product"),
        (f"{LAYER}/image.png?max_dim=1000000", 422, "invalid_product"),
        (f"{LAYER}/labels.png", 422, "invalid_product"),
        (f"{URL}/layers/class_mask/legend?band=0", 422, "invalid_product"),
        (f"{URL}/layers/class_mask/labels.png?max_dim=0", 422, "invalid_product"),
    ],
)
def test_refusals(
    client: httpx.Client, server: Server, outputs: Path, url: str, status: int, code: str
) -> None:
    response = client.get(url)
    assert (response.status_code, response.json()["code"]) == (status, code), response.text
    assert str(server.workspace) not in response.text


def test_banded_mask_limits_and_damaged_products(
    client: httpx.Client, server: Server, outputs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saturation = np.zeros((4, 4, 2), dtype=np.uint8)
    saturation[1, 1, 1] = 1
    write_product(outputs, "sat.zarr", mask_layer(saturation, nodata=None))
    url = "/projects/survey/products/sat.zarr/layers/class_mask"
    assert client.get(f"{url}/legend").status_code == 422
    assert [c["value"] for c in client.get(f"{url}/legend?band=1").json()["classes"]] == [0, 1]
    assert client.get(f"{url}/labels.png?band=1").status_code == 200

    monkeypatch.setattr("orss.services.products.MAX_LABEL_CLASSES", 1)
    monkeypatch.setattr("orss.services.products.MAX_REGION_SAMPLES", 1)
    assert client.get(f"{url}/legend?band=1").json()["code"] == "limit_exceeded"
    region = client.get(f"{LAYER}/region?row=0&col=0&rows=1&cols=1")
    assert region.json()["code"] == "limit_exceeded"

    (outputs / "job-2" / "small.zarr" / "zarr.json").write_text("not json")
    listed = client.get("/projects/survey/products").json()["products"]
    damaged = next(p for p in listed if p["product_id"] == "job-2~small.zarr")
    assert damaged["problem"]
    assert str(server.workspace) not in json.dumps(listed)
    response = client.get("/projects/survey/products/job-2~small.zarr")
    assert (response.status_code, response.json()["code"]) == (422, "corrupt_product")
    assert str(server.workspace) not in response.text


def test_links_are_not_followed(client: httpx.Client, outputs: Path, tmp_path: Path) -> None:
    write_product(tmp_path / "elsewhere", "secret.zarr", cube_layer(CUBE[:2, :2]))
    (outputs / "linked").symlink_to(tmp_path / "elsewhere")
    ids = [p["product_id"] for p in client.get("/projects/survey/products").json()["products"]]
    assert "linked~secret.zarr" not in ids
    response = client.get("/projects/survey/products/linked~secret.zarr")
    assert (response.status_code, response.json()["code"]) == (422, "unsafe_path")


@pytest.mark.slow
def test_large_cube_timings(client: httpx.Client, server: Server, project: str) -> None:
    """A 1000 x 1000 x 200 float32 cube (800 MB): a click is answered from one chunk."""
    rng = np.random.default_rng(11)
    ramp = np.linspace(0.0, 100.0, 1000, dtype=np.float32)
    cube = ramp[:, None, None] + ramp[None, :, None] + np.arange(200, dtype=np.float32)
    cube += rng.standard_normal((1000, 1000, 1), dtype=np.float32)
    outputs = server.workspace / "survey" / "outputs"
    write_product(outputs / "job-big", "cube.zarr", cube_layer(cube))
    base = "/projects/survey/products/job-big~cube.zarr"
    requests = {
        "list": "/projects/survey/products",
        "metadata": base,
        "pixel": f"{base}/layers/radiance/pixel?row=731&col=402",
        "region 100x100": f"{base}/layers/radiance/region?row=450&col=450&rows=100&cols=100",
        "region full": f"{base}/layers/radiance/region?row=0&col=0&rows=1000&cols=1000",
        "composite 1000px": f"{base}/layers/radiance/image.png",
    }
    timings = {}
    for label, url in requests.items():
        start = time.perf_counter()
        response = client.get(url)
        timings[label] = time.perf_counter() - start
        assert response.status_code == 200, response.text
    print("\n" + "\n".join(f"{k}: {v:.3f} s" for k, v in timings.items()))  # noqa: T201
    assert client.get(requests["pixel"]).json()["values"][7] == float(cube[731, 402, 7])
    # "Well under a second" for a click; the measured value is about a tenth of this bound.
    assert timings["pixel"] < 0.8


def test_the_pixels_to_look_at_first(client: httpx.Client, outputs: Path) -> None:
    found = client.get(f"{URL}/picks").json()
    assert found["label_layer"] == "class_mask"
    picks = found["picks"]
    # one on each of the three surfaces of the mask, and the same every time
    assert sorted(p["value"] for p in picks) == [0, 1, 2]
    assert all(LABELS[p["row"], p["col"]] == p["value"] for p in picks)
    assert client.get(f"{URL}/picks").json() == found
    assert client.get("/projects/survey/products/job-9~none.zarr/picks").status_code == 404


def _write_recorded(directory: Path, extra: dict[str, object], **kwargs: object) -> None:
    provenance = dataclasses.replace(PROVENANCE, extra=extra)
    directory.mkdir(parents=True, exist_ok=True)
    write_zarr(Product((cube_layer(CUBE),), provenance, **kwargs), directory, "cube.zarr")  # type: ignore[arg-type]


def _made(**acquisition: object) -> dict[str, object]:
    return {
        "settings": {"scene": "Car park", "sensor": "Drone camera", "air": "Summer, clear"},
        "preview": True,
        "acquisition": {
            "time_utc": "2024-06-21T10:30:00Z",
            "solar_zenith_deg": 30.0,
            "view_zenith_deg": 0.0,
            "scene_centre_offset_m": [3.0, -2.0],
            "image_top_azimuth_deg": 30.0,
        }
        | acquisition,
        "camera": {"rows": ROWS, "columns": COLS, "nadir_gsd_m": 0.25},
    }


def test_a_listed_product_says_what_it_was_made_with(
    client: httpx.Client, server: Server, project: str
) -> None:
    outputs = server.workspace / "survey" / "outputs"
    _write_recorded(outputs / "job-1", _made(sensor_altitude_m=90, view_azimuth_deg=180.0))
    (found,) = client.get("/projects/survey/products").json()["products"]
    assert (found["scene"], found["sensor"], found["air"]) == (
        "Car park",
        "Drone camera",
        "Summer, clear",
    )
    assert found["time_utc"] == "2024-06-21T10:30:00Z"
    assert found["sun_elevation_deg"] == pytest.approx(60.0, abs=1e-12)
    assert found["quick"] is True
    view = (found["altitude_m"], found["view_zenith_deg"], found["view_azimuth_deg"])
    assert view == (90.0, 0.0, 180.0)


def test_the_ground_of_a_pixel_is_where_the_camera_sees_it(
    client: httpx.Client, server: Server, project: str
) -> None:
    """Against the renderer's own camera: the rays through the corners of the image, met with
    the ground, for a turned frame off the middle of the scene."""
    outputs = server.workspace / "survey" / "outputs"
    _write_recorded(outputs / "job-1", _made())
    ground = client.get(URL).json()["ground"]
    assert ground["crs"] == "scene"
    x0, a, b, y0, d, e = ground["transform"]
    camera = Camera(ROWS, COLS, 0.25, altitude_m=100.0, heading_deg=30.0, target_m=(3, -2, 0))
    for u, v in [(0, 0), (COLS, 0), (0, ROWS), (COLS, ROWS), (7.5, 11.5)]:
        origin, direction = camera.rays(np.array(u), np.array(v))
        met = origin - direction * (origin[2] / direction[2])
        # exact on flat ground looked at straight down; 1e-9 m is rounding
        assert [x0 + a * u + b * v, y0 + d * u + e * v] == pytest.approx(met[:2], abs=1e-9)


def test_the_ground_is_not_known_for_a_tilted_camera_or_a_bad_record(
    client: httpx.Client, server: Server, project: str
) -> None:
    outputs = server.workspace / "survey" / "outputs"
    _write_recorded(outputs / "job-1", _made(view_zenith_deg=10.0))
    assert client.get(URL).json()["ground"] is None
    _write_recorded(outputs / "job-2", _made(scene_centre_offset_m=[1.0]))
    assert client.get("/projects/survey/products/job-2~cube.zarr").json()["ground"] is None
    crs = {"type": "utm", "epsg": 32633}
    mapped = {"map": {"crs": crs, "transform": [500.0, 2.0, 0.0, 900.0, 0.0, -2.0]}}
    _write_recorded(outputs / "job-3", _made(), georeference=mapped)
    ground = client.get("/projects/survey/products/job-3~cube.zarr").json()["ground"]
    assert ground["transform"] == [500.0, 2.0, 0.0, 900.0, 0.0, -2.0]
    assert json.loads(ground["crs"]) == crs
    _write_recorded(
        outputs / "job-4", _made(), georeference={"map": {"crs": crs, "transform": None}}
    )
    assert client.get("/projects/survey/products/job-4~cube.zarr").json()["ground"] is None
