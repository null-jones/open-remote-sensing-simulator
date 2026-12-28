"""WP-2.18b: sensors by name, the crop that fits a small scene, a sun too low and objects
smaller than a pixel, over the HTTP API, the job queue and the command line."""

from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import pytest
import yaml
from apihelpers import EXAMPLES, Server
from typer.testing import CliRunner

from orss.atmosphere.analytic import MAX_ZENITH_DEG
from orss.atmosphere.sun import solar_position
from orss.cli.main import app as cli
from orss.services.catalog import list_sensors
from orss.services.operations import register_user_operations
from orss.services.specs.preset_catalog import list_presets

DOCUMENTS = "/projects/survey/documents"
RUN = "/projects/survey/runs/s2"


@pytest.fixture
def server(start_server: Callable[..., Server]) -> Server:
    register_user_operations()  # what `orss studio` offers, render.run among them
    return start_server()


def example(name: str) -> str:
    return (EXAMPLES / name).read_text("utf-8")


def put(client: httpx.Client, kind: str, name: str, content: str, base: object = None) -> None:
    response = client.put(
        f"{DOCUMENTS}/{kind}/{name}", json={"content": content, "base_revision": base}
    )
    assert response.status_code in (200, 201), response.text


def the_run(**acquisition: object) -> str:
    data = yaml.safe_load(example("flat_site_sentinel2.run.yaml"))
    if acquisition:
        data["acquisition"] = acquisition
    return yaml.safe_dump(data)


@pytest.fixture
def scene(client: httpx.Client, project: str) -> None:
    put(client, "scene", "flat_site", example("scenes/flat_site.yaml"))


def test_wp218b_every_shipped_sensor_is_listed_by_name(client: httpx.Client) -> None:
    listed = client.get("/sensors").json()
    assert {e["id"] for e in listed if e["kind"] == "preset"} == set(list_presets("sensor"))
    assert {e["id"] for e in listed if e["kind"] == "example"} == {
        p.stem for p in (EXAMPLES / "sensors").glob("*.yaml")
    }
    by_id = {e["id"]: e for e in listed}
    # A proper name, without the document's remark in brackets, and facts to choose by.
    dragonette = by_id["wyvern_dragonette_003"]
    assert dragonette["name"] == "Wyvern Dragonette-003"
    assert (dragonette["platform"], dragonette["bands"], dragonette["gsd_m"]) == (
        "satellite",
        31,
        5.3,
    )
    assert by_id["sentinel2a_msi"]["name"] == "Sentinel-2A MSI"
    assert by_id["uav_multispectral"]["platform"] == "drone"
    assert by_id["airborne_spectrometer"]["platform"] == "aircraft"
    platforms = [e["platform"] for e in listed]
    assert platforms == sorted(platforms, key=["drone", "aircraft", "satellite"].index)
    assert list_sensors() is list_sensors()


def test_wp218b_the_service_says_which_sensors_give_digital_numbers(
    client: httpx.Client, project: str
) -> None:
    by_id = {e["id"]: e for e in client.get("/sensors").json()}
    for ratio in ("sentinel2a_msi", "sentinel2b_msi", "sentinel2c_msi", "landsat8_oli"):
        assert by_id[ratio]["numbers"] is True, ratio  # noise by signal-to-noise ratio
    assert by_id["uav_multispectral"]["numbers"] is True  # an aperture
    assert by_id["worldview_legion"]["numbers"] is False
    # The same is said of a sensor stored in a project.
    put(client, "sensor", "uav_multispectral", example("sensors/uav_multispectral.yaml"))
    stored = client.get(f"{DOCUMENTS}/sensor/uav_multispectral").json()
    assert stored["digital_numbers"] is True
    data = yaml.safe_load(example("sensors/uav_multispectral.yaml"))
    del data["optics"]["aperture_diameter_mm"]
    data["optics"].setdefault("blur", {})["diffraction"] = False
    put(client, "sensor", "bare", yaml.safe_dump(data))
    assert client.get(f"{DOCUMENTS}/sensor/bare").json()["digital_numbers"] is False
    put(client, "scene", "flat_site", example("scenes/flat_site.yaml"))
    assert client.get(f"{DOCUMENTS}/scene/flat_site").json()["digital_numbers"] is None


def test_wp218b_a_small_scene_is_said_with_the_crop_that_fits_it(
    client: httpx.Client, scene: None
) -> None:
    put(client, "run", "s2", the_run())
    report = client.get(f"{RUN}/check").json()
    # Panels span x -50..50 m and y -10..10 m; Sentinel-2's pixel is 10 m, its image 256.
    assert report["framing"] == {
        "scene_px": [10, 2],
        "image_px": [256, 256],
        "cropped": False,
        "crop_image_size_px": [32, 32],
    }
    put(client, "run", "s2", the_run(image_size_px=[32, 32]), base=1)
    cut = client.get(f"{RUN}/check").json()
    assert cut["summary"]["image"]["columns"] == cut["summary"]["image"]["rows"] == 32
    # the pixel is the sensor's: the image is cut, not resampled
    assert cut["summary"]["pixel"]["nadir_gsd_m"] == report["summary"]["pixel"]["nadir_gsd_m"]
    assert cut["framing"]["cropped"] is True
    assert cut["framing"]["crop_image_size_px"] is None
    assert client.get(f"{RUN}/estimate").json()["full"]["columns"] == 32


def test_wp218b_a_scene_that_fills_the_image_is_not_remarked_on(
    client: httpx.Client, project: str
) -> None:
    put(client, "scene", "flat_site", example("scenes/flat_site.yaml"))
    put(client, "sensor", "uav_multispectral", example("sensors/uav_multispectral.yaml"))
    put(client, "run", "flat_site", example("flat_site.run.yaml"))
    report = client.get("/projects/survey/runs/flat_site/check").json()
    assert report["framing"] is None
    assert report["sun_limit"] is None


def test_wp218b_more_pixels_than_the_sensor_has_are_refused(
    client: httpx.Client, scene: None
) -> None:
    response = client.put(f"{DOCUMENTS}/run/s2", json={"content": the_run(image_size_px=[300, 32])})
    assert response.status_code == 422, response.text
    assert "/acquisition/image_size_px" in response.text


PLACE = {"latitude_deg": 51.5, "longitude_deg": -0.1}
EVENING = "2024-06-21T19:00:00Z"


def zenith(time_utc: str) -> float:
    at = datetime.fromisoformat(time_utc.replace("Z", "+00:00"))
    return float(solar_position(at, 51.5, -0.1).solar_zenith_deg)


def test_wp218b_a_low_sun_is_said_with_the_nearest_time_that_works(
    client: httpx.Client, scene: None
) -> None:
    put(client, "run", "s2", the_run(time_utc=EVENING, place=PLACE))
    report = client.get(f"{RUN}/check").json()
    limit = report["sun_limit"]
    assert limit["max_zenith_deg"] == MAX_ZENITH_DEG
    assert limit["solar_zenith_deg"] == pytest.approx(zenith(EVENING), abs=0.01)
    offered = limit["nearest_time_utc"]
    # High enough then, and not a minute later, towards the time asked for.
    later = datetime.fromisoformat(offered.replace("Z", "+00:00")) + timedelta(minutes=1)
    assert zenith(offered) <= MAX_ZENITH_DEG < zenith(later.isoformat())
    assert offered < EVENING
    for quality in ("preview", "full"):
        assert report["qualities"][quality]["can_run"] is False
        assert "at least 20 degrees" in report["qualities"][quality]["reason"]
    put(client, "run", "s2", the_run(time_utc=offered, place=PLACE), base=1)
    assert client.get(f"{RUN}/check").json()["sun_limit"] is None


def test_wp218b_a_low_sun_by_angles_has_no_time_to_offer(client: httpx.Client, scene: None) -> None:
    put(client, "run", "s2", the_run(solar_zenith_deg=75, solar_azimuth_deg=100))
    limit = client.get(f"{RUN}/check").json()["sun_limit"]
    assert (limit["solar_zenith_deg"], limit["nearest_time_utc"]) == (75, None)


def test_wp218b_a_run_the_atmosphere_cannot_compute_is_refused_at_submit(
    client: httpx.Client, scene: None
) -> None:
    put(client, "run", "s2", the_run(time_utc=EVENING, place=PLACE))
    response = client.post(
        "/projects/survey/jobs", json={"operation": "render.run", "run_name": "s2"}
    )
    assert response.status_code == 422, response.text
    issue = response.json()["issues"][0]
    assert (issue["document"], issue["path"]) == ("run", "/acquisition/time_utc")
    assert "at least 20 degrees" in issue["message"]
    assert client.get("/projects/survey/jobs").json()["jobs"] == []


def test_wp218b_the_command_line_refuses_a_low_sun(tmp_path: Path) -> None:
    (tmp_path / "scenes").mkdir()
    (tmp_path / "scenes" / "flat_site.yaml").write_text(example("scenes/flat_site.yaml"))
    run = tmp_path / "low.run.yaml"
    run.write_text(the_run(time_utc=EVENING, place=PLACE))
    result = CliRunner().invoke(
        cli, ["run", str(run), "--preview", "--output", str(tmp_path / "out")]
    )
    assert result.exit_code != 0
    assert "/acquisition/time_utc" in result.output
    assert "at least 20 degrees" in result.output
    assert not (tmp_path / "out" / "product.zarr").exists()


def test_wp218b_smaller_than_a_pixel_is_counted_and_not_a_fault(
    client: httpx.Client, project: str
) -> None:
    put(client, "scene", "flat_site", example("scenes/flat_site.yaml"))
    data = yaml.safe_load(example("flat_site_sentinel2.run.yaml"))
    data["sensor"] = {"preset": "landsat8_oli"}  # 30 m pixels, 20 m panels
    put(client, "run", "s2", yaml.safe_dump(data))
    view = client.get("/projects/survey/view3d", params={"run": "s2"}).json()
    assert view["too_small"] == 3
    assert [o["problems"] for o in view["objects"]] == [[], [], []]
    assert not [c for c in view["checks"] if "smaller than" in c["text"]]


def test_wp218b_the_command_line_says_a_scene_is_small(tmp_path: Path) -> None:
    (tmp_path / "scenes").mkdir()
    (tmp_path / "scenes" / "flat_site.yaml").write_text(example("scenes/flat_site.yaml"))
    run = tmp_path / "small.run.yaml"
    run.write_text(the_run())
    result = CliRunner().invoke(cli, ["check", str(run)])
    assert result.exit_code == 0, result.output
    said = [line for line in result.output.splitlines() if "Scene is small" in line]
    assert len(said) == 1
    assert "about 10 x 2 of 256 x 256 pixels" in said[0]


def test_wp218b_the_sun_limit_is_at_seventy_degrees_exactly(
    client: httpx.Client, scene: None
) -> None:
    put(client, "run", "s2", the_run(solar_zenith_deg=70, solar_azimuth_deg=100))
    assert client.get(f"{RUN}/check").json()["sun_limit"] is None
    put(client, "run", "s2", the_run(solar_zenith_deg=70.1, solar_azimuth_deg=100), base=1)
    limit = client.get(f"{RUN}/check").json()["sun_limit"]
    assert limit["solar_zenith_deg"] == pytest.approx(70.1, abs=1e-9)


def test_wp218b_the_crop_of_a_scene_off_the_centre_still_holds_all_of_it(
    client: httpx.Client, scene: None
) -> None:
    put(client, "run", "s2", the_run(scene_centre_offset_m=[200, 0]))
    framing = client.get(f"{RUN}/check").json()["framing"]
    # The panels end at x = -50 m, 250 m from the image's centre: 25 pixels of 10 m, and the
    # scene in the middle half of the image makes its side 4 x 25.
    assert framing["crop_image_size_px"] == [100, 100]
