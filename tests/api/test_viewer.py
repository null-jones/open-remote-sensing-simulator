"""What the image viewer relies on: orientation, windows, stretches, caching, labels, readouts
and a server that stays responsive."""

import io
import json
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


def test_a_stretch_never_turns_noise_into_contrast(
    client: httpx.Client, server: Server, project: str
) -> None:
    """WP-2.3c item 4: the percentile range is at least a few per cent of the value and at
    least four standard errors of the recorded sampling noise."""
    rng = np.random.default_rng(5)
    flat = (100.0 * (1.0 + 0.002 * rng.standard_normal((32, 32, 1)))).astype(np.float32)
    noisy = flat.copy()
    ramp = np.linspace(10.0, 100.0, 1024, dtype=np.float32).reshape(32, 32, 1)
    directory = server.workspace / project / "outputs"
    write_product(directory, "flat.zarr", cube_layer(flat))
    noise = Layer("radiance_noise_400nm", np.full((32, 32), 0.05, np.float32), LayerKind.TRUTH, "1")
    write_product(directory, "noisy.zarr", cube_layer(noisy), noise)
    write_product(directory, "ramp.zarr", cube_layer(ramp))

    def info(name: str, **params: float) -> dict[str, Any]:
        url = f"/projects/{project}/products/{name}.zarr/layers/radiance/image.json"
        response = client.get(url, params={"band": 0, **params})
        assert response.status_code == 200, response.text
        return dict(response.json())

    # flat: 2nd to 98th percentile spans 0.8 %; widened to 5 % of the value
    low, high = info("flat")["stretch"][0]
    assert info("flat")["widened"] is True
    assert high - low == pytest.approx(5.0, rel=0.01)
    # the same picture with 5 % recorded noise: widened to four standard errors
    low, high = info("noisy")["stretch"][0]
    assert high - low == pytest.approx(20.0, rel=0.01)
    # real contrast, and limits given by the person, are left alone
    assert info("ramp")["widened"] is False
    given = info("flat", lo=99.9, hi=100.1)
    assert given["widened"] is False
    assert given["stretch"] == [[99.9, 100.1]]
