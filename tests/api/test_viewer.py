"""What the image viewer relies on: orientation, windows, stretches, caching, labels, readouts
and a server that stays responsive."""

import dataclasses
import io
import json
import os
import socket
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import numpy as np
import pytest
from apihelpers import PROVENANCE, Server, cube_layer, mask_layer, write_product
from PIL import Image

from orss.api import routes_products
from orss.io import Layer, LayerKind, Product, write_zarr

ROWS, COLS = 6, 10
# Every pixel differs and rows differ from columns, so a flip or a transpose cannot pass. With
# the stretch 0..255 an image level equals the data value.
PICTURE = (32 * np.arange(ROWS)[:, None] + 3 * np.arange(COLS)[None, :]).astype(np.float32)
# 25 classes, so that the palette of 20 is exceeded.
CLASSES = np.arange(35, dtype=np.int32).reshape(5, 7) % 25


@pytest.fixture
def outputs(server: Server, project: str) -> Path:
    directory = server.workspace / "survey" / "outputs"
    cube = np.repeat(PICTURE[:, :, None], 3, axis=2)
    height = Layer("height", PICTURE, LayerKind.TRUTH, "m")
    write_product(directory, "picture.zarr", cube_layer(cube), height)
    provenance = PROVENANCE.__class__(
        renderer_name="analytic",
        renderer_version="0.1",
        input_documents_hash="sha256:" + "cd" * 32,
        seed=1,
        extra={"class_names": {"class_mask": {"3": "asphalt", "4": 5}}},
    )
    write_zarr(Product((mask_layer(CLASSES),), provenance), directory, "classes.zarr")
    return directory


PICTURE_URL = "/projects/survey/products/picture.zarr/layers/radiance"
CLASS_URL = "/projects/survey/products/classes.zarr/layers/class_mask"
AS_IS = {"band": 0, "lo": 0, "hi": 255}


def picture(response: httpx.Response) -> np.ndarray[Any, Any]:
    assert response.status_code == 200, response.text
    return np.asarray(Image.open(io.BytesIO(response.content)))


def test_orientation_full_size_and_downsampled(client: httpx.Client, outputs: Path) -> None:
    full = picture(client.get(f"{PICTURE_URL}/image.png", params=AS_IS))
    np.testing.assert_array_equal(full[..., 0], PICTURE)
    small = picture(client.get(f"{PICTURE_URL}/image.png", params=AS_IS | {"max_dim": 5}))
    blocks = PICTURE.reshape(3, 2, 5, 2).mean(axis=(1, 3))
    np.testing.assert_array_equal(small[..., 0], np.floor(blocks + 0.5))


def test_window_and_fixed_stretch(client: httpx.Client, outputs: Path) -> None:
    window = {"row": 1, "col": 3, "rows": 4, "cols": 5}
    part = picture(client.get(f"{PICTURE_URL}/image.png", params=AS_IS | window))
    np.testing.assert_array_equal(part[..., 0], PICTURE[1:5, 3:8])
    info = client.get(f"{PICTURE_URL}/image.json", params=AS_IS | window | {"max_dim": 2}).json()
    assert info["stretch"] == [[0.0, 255.0]]
    assert (info["rows"], info["cols"], info["downsample_factor"]) == (4, 5, 3)
    assert (info["width"], info["height"]) == (2, 2)
    colour = {"band": [0, 1, 2], "lo": [0, 1, 2], "hi": [100, 101, 102], "row": 4}
    info = client.get(f"{PICTURE_URL}/image.json", params=colour).json()
    assert info["stretch"] == [[0, 100], [1, 101], [2, 102]]
    assert (info["rows"], info["cols"]) == (2, COLS)
    flat = client.get("/projects/survey/products/picture.zarr/layers/height/image.json")
    assert flat.json()["band_indices"] == []
    for bad in (
        {"lo": 1},
        {"lo": 2, "hi": 1},
        {"lo": [1, 2], "hi": [3, 4], "band": 0},
        {"row": 6},
        {"cols": 0},
        {"row": 2, "rows": 5},
    ):
        response = client.get(f"{PICTURE_URL}/image.png", params=bad)
        assert response.status_code == 422, (bad, response.text)


def test_two_dimensional_readout(client: httpx.Client, outputs: Path) -> None:
    url = "/projects/survey/products/picture.zarr/layers/height/pixel"
    pixel = client.get(url, params={"row": 4, "col": 7}).json()
    assert (pixel["values"], pixel["wavelength_nm"], pixel["unit"]) == ([149.0], None, "m")
    label = client.get(f"{CLASS_URL}/pixel", params={"row": 2, "col": 3}).json()
    assert label["values"] == [17.0]


def test_labels_align_after_downsampling_and_stay_distinct(
    client: httpx.Client, outputs: Path
) -> None:
    legend = client.get(f"{CLASS_URL}/legend").json()["classes"]
    colors = {c["value"]: c["color"] for c in legend}
    assert len(set(colors.values())) == len(colors) == 25
    names = {c["value"]: c["name"] for c in legend if c["name"] is not None}
    assert names == {3: "asphalt"}  # a name that is not text is ignored
    for max_dim, factor in ((7, 1), (3, 3)):
        response = client.get(f"{CLASS_URL}/labels.png", params={"max_dim": max_dim})
        image = picture(response)
        assert response.headers["x-orss-downsample"] == str(factor)
        rows = [s + min(factor, 5 - s) // 2 for s in range(0, 5, factor)]
        cols = [s + min(factor, 7 - s) // 2 for s in range(0, 7, factor)]
        painted = [["#" + bytes(pixel[:3]).hex() for pixel in line] for line in image]
        assert painted == [[colors[int(CLASSES[r, c])] for c in cols] for r in rows]


def test_etags(client: httpx.Client, server: Server, outputs: Path) -> None:
    for url in (f"{PICTURE_URL}/image.png", f"{PICTURE_URL}/image.json", f"{CLASS_URL}/labels.png"):
        first = client.get(url)
        assert first.headers["cache-control"] == "private, no-cache"
        tag = first.headers["etag"]
        again = client.get(url, headers={"If-None-Match": f'"other", {tag}'})
        assert (again.status_code, again.content) == (304, b""), url
        assert client.get(url, params={"max_dim": 4}).headers["etag"] != tag
    before = client.get(f"{PICTURE_URL}/image.png").headers["etag"]
    write_zarr(
        Product((cube_layer(np.ones((2, 2, 3), np.float32)),), PROVENANCE),
        outputs,
        "picture.zarr",
        overwrite=True,
    )
    replaced = client.get(f"{PICTURE_URL}/image.png", headers={"If-None-Match": before})
    assert replaced.status_code == 200
    assert replaced.headers["etag"] != before

    job = client.post(
        "/projects/survey/jobs",
        json={"operation": "test.sleep_count", "parameters": {"steps": 1, "step_interval_s": 0}},
    ).json()["job_id"]
    assert server.app.state.context.runner.wait(job, 30).status.state == "succeeded"
    write_product(outputs / job, "cube.zarr", cube_layer(np.ones((2, 2, 3), np.float32)))
    done = client.get(f"/projects/survey/products/{job}~cube.zarr/layers/radiance/image.png")
    assert "immutable" in done.headers["cache-control"]


def test_job_log(client: httpx.Client, server: Server, project: str) -> None:
    job = client.post(
        "/projects/survey/jobs",
        json={"operation": "test.sleep_count", "parameters": {"steps": 30, "step_interval_s": 0}},
    ).json()["job_id"]
    server.app.state.context.runner.wait(job, 30)
    whole = client.get(f"/jobs/{job}/log").json()
    assert whole["complete"]
    assert len(whole["lines"]) == 30
    half = client.get(f"/jobs/{job}/log", params={"offset": whole["next_offset"] // 2}).json()
    assert half["lines"][-1] == whole["lines"][-1]
    beyond = client.get(f"/jobs/{job}/log", params={"offset": 10**9}).json()
    assert (beyond["lines"], beyond["next_offset"]) == ([], whole["next_offset"])
    assert client.get(f"/jobs/{job}/log", params={"offset": -1}).status_code == 422
    assert client.get("/jobs/job-000000000000/log").status_code == 404


def _send_and_hold(server: Server, path: str) -> socket.socket:
    address = urlsplit(server.url)
    assert address.hostname
    assert address.port
    connection = socket.create_connection((address.hostname, address.port))
    connection.sendall(f"GET {path} HTTP/1.1\r\nHost: {address.netloc}\r\n\r\n".encode())
    return connection


def _until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 20
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.02)


def test_abandoned_image_requests_do_not_stall_the_server(
    client: httpx.Client, server: Server, outputs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    started: list[int] = []
    real = routes_products.render_layer

    def slow(*args: Any, **kwargs: Any) -> Any:
        started.append(1)
        assert release.wait(30)
        return real(*args, **kwargs)

    monkeypatch.setattr(routes_products, "render_layer", slow)
    gate = server.app.state.context.heavy
    path = f"/api/v1{PICTURE_URL}/image.png?max_dim="
    held = [_send_and_hold(server, f"{path}{100 + i}") for i in range(2 + gate.max_waiting)]
    try:
        _until(lambda: len(started) == 2 and gate.waiting == gate.max_waiting)
        full = client.get(f"{PICTURE_URL}/image.png")
        assert (full.status_code, full.json()["code"]) == (503, "busy")
        for connection in held:
            connection.close()
        _until(lambda: gate.waiting == 0)  # the waiting ones are dropped while two still render
        begun = time.perf_counter()
        assert client.get("/info").status_code == 200
        assert client.get(f"{PICTURE_URL}/pixel", params={"row": 0, "col": 0}).status_code == 200
        assert time.perf_counter() - begun < 5.0
        release.set()
        after = client.get(f"{PICTURE_URL}/image.png")
        assert after.status_code == 200
        assert len(started) == 3  # the two already running, then this one: no abandoned render ran
    finally:  # a failure here must not leave open sockets for a later test to report
        release.set()
        for connection in held:
            connection.close()


def test_errors_table_covers_every_code() -> None:
    from orss.api.errors import INTERNAL_CODES, STATUS_BY_CODE
    from orss.errors import OrssError

    found: set[str] = set()
    classes: list[type[OrssError]] = [OrssError]
    while classes:
        cls = classes.pop()
        classes += cls.__subclasses__()
        if cls.__module__ == "orss.errors":
            found.add(cls.code)
    assert not INTERNAL_CODES & set(STATUS_BY_CODE)
    assert found == INTERNAL_CODES | set(STATUS_BY_CODE), json.dumps(
        sorted(found ^ (INTERNAL_CODES | set(STATUS_BY_CODE)))
    )


def _noise_layer(value: Any, nm: int = 400, shape: tuple[int, int] = (64, 64)) -> Layer:
    data = np.broadcast_to(np.asarray(value, np.float32), shape).copy()
    return Layer(f"radiance_noise_{nm}nm", data, LayerKind.TRUTH, "1")


def _outputs(server: Server, project: str) -> Path:
    return server.workspace / project / "outputs"


def _image(client: httpx.Client, project: str, name: str, layer: str = "radiance") -> str:
    return f"/projects/{project}/products/{name}.zarr/layers/{layer}/image"


def _info(client: httpx.Client, url: str, **params: Any) -> dict[str, Any]:
    response = client.get(f"{url}.json", params=params)
    assert response.status_code == 200, response.text
    return dict(response.json())


def _grey(client: httpx.Client, url: str, **params: Any) -> np.ndarray[Any, Any]:
    response = client.get(f"{url}.png", params=params)
    assert response.status_code == 200, response.text
    return np.asarray(Image.open(io.BytesIO(response.content)).convert("RGB"), dtype=float)


def test_sampling_noise_stays_faint_and_real_contrast_stays(
    client: httpx.Client, server: Server, project: str
) -> None:
    """WP-2.3c: the range spans at least 20 standard errors, so noise as recorded has a grey
    level standard deviation of at most 255/20, about 13."""
    rng = np.random.default_rng(5)
    noise = 0.02
    flat = (100.0 * (1.0 + noise * rng.standard_normal((64, 64, 1)))).astype(np.float32)
    ramp = np.linspace(10.0, 100.0, 4096, dtype=np.float32).reshape(64, 64, 1)
    directory = _outputs(server, project)
    write_product(directory, "flat.zarr", cube_layer(flat), _noise_layer(noise))
    write_product(directory, "ramp.zarr", cube_layer(ramp), _noise_layer(noise))
    url = _image(client, project, "flat")
    low, high = _info(client, url, band=0)["stretch"][0]
    assert high - low == pytest.approx(20.0 * noise * (low + high) / 2.0, rel=0.02, abs=0)
    assert _grey(client, url, band=0).std() <= 13.0
    response = client.get(f"{url}.png", params={"band": 0})
    assert response.headers["x-orss-widened"] == "true"
    ramp_url = _image(client, project, "ramp")
    assert _info(client, ramp_url, band=0)["widened"] is False
    assert _grey(client, ramp_url, band=0).std() > 60.0  # a ramp keeps its contrast
    assert client.get(f"{ramp_url}.png").headers["x-orss-widened"] == "false"


def test_the_noise_of_the_nearest_wavelength_is_used_and_its_median(
    client: httpx.Client, server: Server, project: str
) -> None:
    flat = np.full((64, 64, 1), 100.0, np.float32)
    flat[0, 0] = 100.1
    near = np.full((64, 64), 0.01, np.float32)
    near[:8] = 5.0  # a few wild pixels: the maximum would be 500 times the median
    write_product(
        _outputs(server, project),
        "two.zarr",
        cube_layer(flat),
        _noise_layer(0.3, 900),
        _noise_layer(near, 420),
    )
    low, high = _info(client, _image(client, project, "two"), band=0)["stretch"][0]
    assert high - low == pytest.approx(20.0, rel=0.02, abs=0)  # 20 x 1 % of 100


def test_widening_stays_within_the_quicklook_range(
    client: httpx.Client, server: Server, project: str
) -> None:
    flat = np.full((64, 64, 1), 90.0, np.float32)
    flat[0, 0] = 90.1
    extra = {"quicklook_stretch": {"bands": [0], "radiance_white_w_m2_sr_nm": [100.0]}}
    write_zarr(
        Product(
            [cube_layer(flat), _noise_layer(0.03)],
            dataclasses.replace(PROVENANCE, extra=extra),
        ),
        _outputs(server, project),
        "white.zarr",
    )
    low, high = _info(client, _image(client, project, "white"), band=0)["stretch"][0]
    assert (low, high) == pytest.approx((100.0 - 54.0, 100.0), rel=0.02, abs=0)
    write_zarr(
        Product(
            [cube_layer(flat), _noise_layer(0.5)], dataclasses.replace(PROVENANCE, extra=extra)
        ),
        _outputs(server, project),
        "loud.zarr",
    )
    low, high = _info(client, _image(client, project, "loud"), band=0)["stretch"][0]
    assert (low, high) == pytest.approx((0.0, 100.0), abs=0.2)


def test_only_radiance_and_reflectance_are_widened(
    client: httpx.Client, server: Server, project: str
) -> None:
    height = np.full((64, 64), 250.0, np.float32)
    height[:, 32:] = 250.5  # half a metre of relief on 250 m
    write_product(
        _outputs(server, project),
        "dem.zarr",
        cube_layer(np.full((64, 64, 1), 1.0, np.float32)),
        Layer("height_m", height, LayerKind.TRUTH, "m"),
    )
    info = _info(client, _image(client, project, "dem", "height_m"))
    assert info["widened"] is False
    assert info["stretch"] == [[250.0, 250.5]]


def test_percentiles_a_person_set_are_never_widened(
    client: httpx.Client, server: Server, project: str
) -> None:
    flat = np.full((64, 64, 1), 100.0, np.float32)
    flat[:, 32:] = 100.2
    write_product(_outputs(server, project), "own.zarr", cube_layer(flat))
    url = _image(client, project, "own")
    assert _info(client, url, band=0)["widened"] is True
    for given in ({"p_low": 2}, {"p_high": 98}, {"lo": 100.0, "hi": 100.2}):
        assert _info(client, url, band=0, **given)["widened"] is False, given


def test_an_empty_or_constant_channel_does_not_stop_the_others(
    client: httpx.Client, server: Server, project: str
) -> None:
    data = np.full((64, 64, 3), 100.0, np.float32)
    data[:, 32:, :] = 100.2
    data[..., 0] = np.nan
    data[..., 2] = 0.0
    write_product(_outputs(server, project), "holes.zarr", cube_layer(data))
    info = _info(client, _image(client, project, "holes"), band=[0, 1, 2])
    assert info["widened"] is True
    assert info["stretch"][0] == [None, None]
    low, high = info["stretch"][1]
    assert high - low == pytest.approx(0.05 * 100.1, rel=0.02, abs=0)
    assert info["stretch"][2][0] < info["stretch"][2][1]


def test_images_come_newest_first(client: httpx.Client, server: Server, project: str) -> None:
    directory = _outputs(server, project)
    data = np.ones((2, 2, 1), np.float32)
    for age_s, name in enumerate(["b", "c", "a"]):
        write_product(directory, f"{name}.zarr", cube_layer(data))
        os.utime(directory / f"{name}.zarr" / "zarr.json", (2e9 - age_s, 2e9 - age_s))
    first = client.get(f"/projects/{project}/products", params={"limit": 2}).json()
    assert [p["product_id"] for p in first["products"]] == ["b.zarr", "c.zarr"]
    rest = client.get(
        f"/projects/{project}/products", params={"cursor": first["next_cursor"]}
    ).json()
    ids = [p["product_id"] for p in rest["products"]]
    assert ids[0] == "a.zarr"
    assert not {"b.zarr", "c.zarr"} & set(ids)


def test_true_colour_bands_are_given_by_the_service(
    client: httpx.Client, server: Server, project: str
) -> None:
    n = 31  # 400 to 1000 nm in steps of 20
    write_product(_outputs(server, project), "c.zarr", cube_layer(np.ones((2, 2, n), np.float32)))
    layers = client.get(f"/projects/{project}/products/c.zarr").json()["layers"]
    assert layers[0]["true_colour_bands"] == [12, 7, 3]  # 640, 540 and 460 nm
