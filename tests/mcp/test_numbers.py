"""CR-5: the numbers of a rendered image over MCP, in short answers.

The values are compared with the HTTP route's on a product written here, and with the scene's
own reflectances on a picture rendered without an atmosphere. A real model was not asked
(criterion 6): the session test below plays it through the protocol client.
"""

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import anyio
import numpy as np
import pytest
from tests.api.apihelpers import Server
from tests.materials.viewkit import Spec, make_pack
from tests.services.run.conftest import plate_scene, sensor_document

from mcp import Client
from orss.api import ServerSettings
from orss.core import SpectralGrid
from orss.io import BandTable, Layer, LayerKind, Product, Provenance, read_zarr, write_zarr
from orss.mcp.server import build_server
from orss.services.jobs import JobRunner, OperationRegistry
from orss.services.projects import Workspace, save_document
from orss.services.run.job import register_run_operation

LIMIT = 6000
ROWS, COLS, BANDS = 30, 20, 211
WAVELENGTHS = np.linspace(400.0, 2500.0, BANDS)


@pytest.fixture
def runner(workspace: Workspace) -> JobRunner:
    registry = OperationRegistry.with_builtins()
    register_run_operation(registry)
    return JobRunner.for_workspace(workspace, registry=registry)


def _talk(
    workspace: Workspace, runner: JobRunner, calls: list[tuple[str, dict[str, Any]]]
) -> list[tuple[bool, dict[str, Any], int]]:
    """(is_error, data, characters) of each call, through the protocol client."""
    server = build_server(workspace, runner)

    async def go() -> list[tuple[bool, dict[str, Any], int]]:
        out = []
        async with Client(server) as client:
            for tool, arguments in calls:
                reply = await client.call_tool(tool, arguments)
                texts = [b.text for b in reply.content if b.type == "text"]
                out.append((bool(reply.is_error), json.loads(texts[0]), sum(map(len, texts))))
        return out

    return anyio.run(go)


@pytest.fixture
def cube() -> np.ndarray[Any, Any]:
    values = np.random.default_rng(5).uniform(0.0, 1.0, (ROWS, COLS, BANDS)).astype(np.float32)
    values[2, 3, 7] = np.nan
    return values


@pytest.fixture
def product(workspace: Workspace, cube: np.ndarray[Any, Any]) -> str:
    """A written product: 211 bands, two classes, and the renderer's noise at 560 nm."""
    workspace.create("survey", "Survey")
    mask = np.zeros((ROWS, COLS), dtype=np.int32)
    mask[10:, :] = 1
    mask[12, 4] = 0
    noise = np.full((ROWS, COLS), 0.01, dtype=np.float32)
    noise[:10] = 0.03
    bands = BandTable(tuple(WAVELENGTHS), (10.0,) * BANDS)
    made = Product(
        (
            Layer("radiance", cube, LayerKind.RADIANCE, "W m-2 sr-1 nm-1", bands, copy=False),
            Layer("class_mask", mask, LayerKind.MASK, "1", nodata=-1),
            Layer("radiance_noise_560nm", noise, LayerKind.TRUTH, "1"),
        ),
        Provenance(
            renderer_name="analytic",
            renderer_version="0.1",
            input_documents_hash="sha256:" + "ab" * 32,
            seed=7,
            extra={"class_names": {"class_mask": {"0": "ground", "1": "vegetation.grass"}}},
        ),
    )
    directory = workspace.path("survey") / "outputs" / "job-1"
    directory.mkdir(parents=True)
    write_zarr(made, directory, "cube.zarr")
    return "survey"


@pytest.fixture
def http(workspace: Workspace) -> Iterator[Server]:
    server = Server(ServerSettings(workspace=workspace.root))
    yield server
    server.stop()


def test_values_are_those_of_the_http_route(
    workspace: Workspace, runner: JobRunner, product: str, http: Server
) -> None:
    layer = "/projects/survey/products/job-1~cube.zarr/layers/radiance"
    with http.client(base_url=http.url + "/api/v1") as client:
        pixel = client.get(f"{layer}/pixel", params={"row": 2, "col": 3}).json()
        place = {"row": 5, "col": 1, "rows": 9, "cols": 7}
        region = client.get(f"{layer}/region", params=place).json()
    (at_pixel, over, chosen) = _talk(
        workspace,
        runner,
        [
            ("get_spectrum", {"project": product, "row": 2, "col": 3, "all_bands": True}),
            ("get_spectrum", {"project": product, **place, "all_bands": True}),
            ("get_spectrum", {"project": product, **place, "wavelengths_nm": [661, 840]}),
        ],
    )
    assert at_pixel[1]["values"] == pixel["values"]
    assert at_pixel[1]["values"][7] is None
    assert at_pixel[1]["wavelength_nm"] == pixel["wavelength_nm"]
    assert at_pixel[1]["unit"] == pixel["unit"] == "W m-2 sr-1 nm-1"
    for name in ("mean", "std"):
        assert over[1][name] == region[name]
    assert over[1]["count"] == 63
    near = [int(np.argmin(np.abs(WAVELENGTHS - w))) for w in (661, 840)]
    assert chosen[1]["mean"] == [region["mean"][i] for i in near]
    assert chosen[1]["wavelength_nm"] == [region["wavelength_nm"][i] for i in near]


def test_at_most_40_bands_and_6000_characters_unless_all_are_asked_for(
    workspace: Workspace, runner: JobRunner, product: str
) -> None:
    region = {"row": 0, "col": 0, "rows": ROWS, "cols": COLS}
    overview, pixel, over, of_class, everything = _talk(
        workspace,
        runner,
        [
            ("get_spectrum", {"project": product}),
            ("get_spectrum", {"project": product, "row": 1, "col": 1}),
            ("get_spectrum", {"project": product, **region}),
            ("get_spectrum", {"project": product, "class_name": "Vegetation.Grass"}),
            ("get_spectrum", {"project": product, **region, "all_bands": True}),
        ],
    )
    for is_error, _, characters in (overview, pixel, over, of_class):
        assert not is_error
        assert characters <= LIMIT
    for _, data, _ in (pixel, over, of_class):
        assert len(data["wavelength_nm"]) == 40
        assert data["bands_total"] == BANDS
        assert "all_bands" in data["bands_note"]
        assert data["wavelength_nm"][0] == 400.0
        assert data["wavelength_nm"][-1] == 2500.0
    assert len(everything[1]["wavelength_nm"]) == BANDS
    assert overview[1]["classes"] == {"ground": 201, "vegetation.grass": 399}
    assert "materials" not in overview[1]
    assert (overview[1]["image_rows"], overview[1]["image_cols"]) == (ROWS, COLS)


def test_a_class_has_the_statistics_and_noise_of_its_pixels(
    workspace: Workspace, runner: JobRunner, product: str, cube: np.ndarray[Any, Any]
) -> None:
    mask = np.zeros((ROWS, COLS), dtype=bool)
    mask[10:, :] = True
    mask[12, 4] = False
    ((_, grass, _), (_, ground, _)) = _talk(
        workspace,
        runner,
        [
            (
                "get_spectrum",
                {"project": product, "class_name": name, "all_bands": True},
            )
            for name in ("vegetation.grass", "ground")
        ],
    )
    wanted = cube[mask].astype(np.float64)
    # float64 sums of float32 values in another order: agreement to rounding
    assert grass["mean"] == pytest.approx(wanted.mean(axis=0), rel=1e-12, abs=0)
    assert grass["std"] == pytest.approx(wanted.std(axis=0), rel=1e-9, abs=0)
    assert grass["pixels"] == grass["count"] == 399
    assert grass["renderer_noise"] == [
        {"wavelength_nm": 560.0, "relative_standard_error": pytest.approx(0.01, rel=1e-6, abs=0)}
    ]
    # 200 ground pixels at 0.03 and one at 0.01
    # root mean square over the pixels, not their mean (which is 0.02990)
    assert ground["renderer_noise"][0]["relative_standard_error"] == pytest.approx(
        ((200 * 0.03**2 + 0.01**2) / 201) ** 0.5, rel=1e-6, abs=0
    )


def test_materials_are_asked_like_classes(
    workspace: Workspace, runner: JobRunner, product: str, cube: np.ndarray[Any, Any]
) -> None:
    """What has no class of its own (a car park's grass is "ground") is named by material."""
    found = workspace.path("survey") / "outputs" / "job-1" / "cube.zarr"
    ids = np.zeros((ROWS, COLS), dtype=np.int32)
    ids[20:, :] = 1
    ids[25:, :] = 2
    layers = list(read_zarr(found).load().layers)
    made = Product(
        (*layers, Layer("material_id", ids, LayerKind.MASK, "1", nodata=-1)),
        Provenance(
            renderer_name="analytic",
            renderer_version="0.1",
            input_documents_hash="sha256:" + "ab" * 32,
            seed=7,
            extra={"class_names": {"material_id": {"0": "soil", "1": "lush", "2": "dry"}}},
        ),
    )
    directory = workspace.path("survey") / "outputs" / "job-2"
    directory.mkdir()
    write_zarr(made, directory, "cube.zarr")
    (_, overview, _), (_, grass, _) = _talk(
        workspace,
        runner,
        [
            ("get_spectrum", {"project": product, "product": "job-2"}),
            (
                "get_spectrum",
                {"project": product, "product": "job-2", "materials": ["lush", "Dry"]},
            ),
        ],
    )
    assert overview["materials"] == {"soil": 400, "lush": 100, "dry": 100}
    assert grass["pixels"] == 200
    assert grass["mean"][0] == pytest.approx(
        cube[20:, :, 0].astype(np.float64).mean(), rel=1e-12, abs=0
    )


@pytest.mark.parametrize(
    ("arguments", "code", "said"),
    [
        (
            {"row": ROWS, "col": 0},
            "invalid_product",
            f"row must be an integer from 0 to {ROWS - 1}",
        ),
        ({"row": 0, "col": 0, "rows": 1, "cols": 99}, "invalid_product", "cols must be from 1"),
        ({"row": 0}, "invalid_product", "row and col go together"),
        ({"rows": 2, "cols": 2}, "invalid_product", "needs row and col"),
        ({"class_name": "ground", "row": 0, "col": 0}, "invalid_product", "not both"),
        ({"row": 0, "col": 0, "layer": "nope"}, "product_not_found", "layers are"),
        ({"class_name": "grass"}, "invalid_product", "vegetation.grass"),
        ({"row": 0, "col": 0, "product": "nope~x.zarr"}, "product_not_found", ""),
    ],
)
def test_wrong_rows_layers_and_classes_are_the_usual_errors(
    workspace: Workspace,
    runner: JobRunner,
    product: str,
    arguments: dict[str, Any],
    code: str,
    said: str,
) -> None:
    ((is_error, data, _),) = _talk(
        workspace, runner, [("get_spectrum", {"project": product, **arguments})]
    )
    assert is_error
    assert data["error"]["code"] == code
    assert said in data["error"]["message"]


def test_a_project_without_an_image_says_what_to_do(
    workspace: Workspace, runner: JobRunner
) -> None:
    workspace.create("bare", "Bare")
    ((is_error, data, _),) = _talk(workspace, runner, [("get_spectrum", {"project": "bare"})])
    assert is_error
    assert "start_run" in data["error"]["message"]


GRASS = {
    "type": "tabulated",
    "wavelength_nm": [400, 690, 750, 1000],
    "values": [0.05] * 2 + [0.5] * 2,
}


def test_a_session_answers_what_the_ndvi_of_the_grass_is_without_files(
    workspace: Workspace, runner: JobRunner
) -> None:
    """Criterion 6, played by the test: build, run, find the grass, read two bands. The scene's
    own reflectances are 0.05 in red and 0.5 in near infrared, so NDVI = 0.45 / 0.55."""
    scene = plate_scene()
    scene["ground"]["semantic_class"] = "grass"
    scene["materials"]["grey"] = {"reflectance": GRASS}
    documents = {
        "scene": scene,
        "sensor": sensor_document(pixels=16),
        "atmosphere": {"kind": "atmosphere", "schema_version": 0, "model": {"type": "none"}},
        "run": {
            "kind": "run",
            "schema_version": 0,
            "scene": {"path": "scenes/main.yaml"},
            "sensor": {"path": "sensors/main.yaml"},
            "atmosphere": {"path": "atmospheres/main.yaml"},
            "seed": 1,
            "samples_per_pixel": 16,
            "outputs": ["radiance", "surface_reflectance", "class_mask"],
        },
    }
    calls: list[tuple[str, dict[str, Any]]] = [
        ("create_project", {"project": "yard", "name": "Yard"}),
        *(
            ("write_document", {"project": "yard", "kind": kind, "name": "main", "content": body})
            for kind, body in documents.items()
        ),
        ("start_run", {"project": "yard", "run": "main"}),
    ]
    server = build_server(workspace, runner)

    async def session() -> tuple[dict[str, Any], int, dict[str, Any], dict[str, Any]]:
        async with Client(server) as client:

            async def ask(tool: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], int]:
                reply = await client.call_tool(tool, arguments)
                texts = [b.text for b in reply.content if b.type == "text"]
                assert not reply.is_error, texts
                assert json.loads(texts[0]).get("valid", True), texts
                return json.loads(texts[0]), sum(map(len, texts))

            for tool, arguments in calls:
                data, _ = await ask(tool, arguments)
            for _ in range(6):
                watched, size = await ask("watch_job", {"job_id": data["job_id"], "wait_s": 30})
                if watched["state"] == "succeeded":
                    break
            overview, _ = await ask("get_spectrum", {"project": "yard"})
            (grass,) = [name for name in overview["classes"] if "grass" in name]
            spectrum, _ = await ask(
                "get_spectrum",
                {"project": "yard", "class_name": grass, "wavelengths_nm": [660, 840]},
            )
            return watched, size, overview, spectrum

    watched, size, _, spectrum = anyio.run(session)
    assert watched["state"] == "succeeded"
    assert size <= LIMIT
    assert spectrum["layer"] == "surface_reflectance"
    red, nir = spectrum["mean"]
    # no atmosphere: the surface reflectance comes back, to the renderer's rounding
    assert (nir - red) / (nir + red) == pytest.approx(0.45 / 0.55, abs=1e-3)


def test_a_run_that_had_its_pack_does_not_say_ids_cannot_be_checked(
    workspace: Workspace, runner: JobRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A project's run is loaded without the pack; every material that names a spectrum then
    warned, although the run went on to take it from one (review of 2026-12-28, section 7)."""
    grid = SpectralGrid(np.arange(400.0, 1001.0, 5.0))
    pack = make_pack(grid, [Spec(np.full(grid.size, 0.2), class_name="soil.dry.loam")])
    monkeypatch.setenv("ORSS_MATERIAL_PACK", str(pack.save(tmp_path / "pack.parquet")))
    scene = plate_scene()
    scene["materials"] = {
        "grey": {"reflectance": {"type": "library", "spectrum_ids": [pack.ids[0]]}}
    }
    workspace.create("yard", "Yard")
    root = workspace.path("yard")
    for kind, document in {
        "scene": scene,
        "sensor": sensor_document(pixels=8),
        "atmosphere": {"kind": "atmosphere", "schema_version": 0, "model": {"type": "none"}},
        "run": {
            "kind": "run",
            "schema_version": 0,
            "scene": {"path": "scenes/main.yaml"},
            "sensor": {"path": "sensors/main.yaml"},
            "atmosphere": {"path": "atmospheres/main.yaml"},
            "seed": 1,
            "samples_per_pixel": 4,
        },
    }.items():
        save_document(root, kind, "main", document)
    server = build_server(workspace, runner)

    async def go() -> str:
        async with Client(server) as client:
            reply = await client.call_tool("start_run", {"project": "yard", "run": "main"})
            job = json.loads(reply.content[0].text)["job_id"]  # type: ignore[union-attr]
            for _ in range(6):
                reply = await client.call_tool("watch_job", {"job_id": job, "wait_s": 30})
                text: str = reply.content[0].text  # type: ignore[union-attr]
                if json.loads(text)["state"] == "succeeded":
                    break
            return text

    said = anyio.run(go)
    assert json.loads(said)["state"] == "succeeded", said
    assert "unverified_reference" not in said
    assert "cannot be checked" not in said
    assert len(said) <= LIMIT
    # each thing once: not again as the log, nor the key warnings again with their codes
    assert "log_tail" not in json.loads(said)
    assert "key_caveats" not in json.loads(said)["result"]


def _write(
    workspace: Workspace,
    job: str,
    layers: tuple[Layer, ...],
    extra: dict[str, Any] | None = None,
) -> Path:
    directory = workspace.path("survey") / "outputs" / job
    directory.mkdir(parents=True, exist_ok=True)
    write_zarr(
        Product(
            layers,
            Provenance(
                renderer_name="analytic",
                renderer_version="0.1",
                input_documents_hash="sha256:" + "ab" * 32,
                seed=7,
                extra=extra or {},
            ),
        ),
        directory,
        "product.zarr",
    )
    return directory


def _radiance(values: np.ndarray[Any, Any]) -> Layer:
    bands = BandTable(tuple(np.linspace(500.0, 800.0, values.shape[2])), None)
    return Layer("radiance", values, LayerKind.RADIANCE, "W m-2 sr-1 nm-1", bands)


def test_noise_is_the_root_mean_square_and_only_beside_what_it_applies_to(
    workspace: Workspace, runner: JobRunner
) -> None:
    workspace.create("survey", "Survey")
    values = np.ones((4, 6, 3), np.float32)
    noise = np.full((4, 6), 0.01, np.float32)
    noise[:, 3:] = 0.07
    noise[0, 0] = np.nan
    bands = BandTable((500.0, 650.0, 800.0), None)
    _write(
        workspace,
        "job-1",
        (
            _radiance(values),
            Layer("surface_reflectance", values, LayerKind.REFLECTANCE, "1", bands),
            Layer("radiance_noise_560nm", noise, LayerKind.TRUTH, "1"),
        ),
    )
    region = {"project": "survey", "row": 0, "col": 0, "rows": 4, "cols": 4, "layer": "radiance"}
    (_, part, _), (_, surface, _) = _talk(
        workspace,
        runner,
        [("get_spectrum", region), ("get_spectrum", {**region, "layer": "surface_reflectance"})],
    )
    # columns 0 to 3 of the region: 11 pixels at 0.01 (one is NaN) and 4 at 0.07
    wanted = ((11 * 0.01**2 + 4 * 0.07**2) / 15) ** 0.5
    assert part["renderer_noise"][0]["relative_standard_error"] == pytest.approx(
        wanted, rel=1e-6, abs=0
    )
    assert "Monte Carlo noise of one pixel" in part["notes"]
    assert "renderer_noise" not in surface
    assert "noise" not in surface["notes"].replace("not noise", "")


def test_a_class_is_placed_across_blocks_and_counts_its_missing_values_by_band(
    workspace: Workspace, runner: JobRunner
) -> None:
    workspace.create("survey", "Survey")
    values = np.random.default_rng(2).uniform(0.0, 1.0, (600, 5, 3)).astype(np.float32)
    mask = np.zeros((600, 5), np.int32)
    mask[131:597, 1:4] = 1  # starts inside one block of rows and ends inside another
    values[200, 2, 1] = np.nan
    _write(
        workspace,
        "job-1",
        (_radiance(values), Layer("class_mask", mask, LayerKind.MASK, "1", nodata=-1)),
        {"class_names": {"class_mask": {"1": "roof"}}},
    )
    ((_, data, _),) = _talk(
        workspace, runner, [("get_spectrum", {"project": "survey", "class_name": "roof"})]
    )
    pixels = values[mask == 1].astype(np.float64)
    assert data["pixels"] == len(pixels)
    assert data["count"] == [len(pixels), len(pixels) - 1, len(pixels)]
    assert data["mean"] == pytest.approx(np.nanmean(pixels, axis=0), rel=1e-12, abs=0)


def test_a_class_without_a_name_is_asked_for_by_its_number(
    workspace: Workspace, runner: JobRunner
) -> None:
    workspace.create("survey", "Survey")
    values = np.ones((4, 4, 2), np.float32)
    values[2:] = 3.0
    mask = np.zeros((4, 4), np.int32)
    mask[2:] = 7
    noise = np.full((4, 4), 0.01, np.float32)
    noise[2:] = 0.05
    _write(
        workspace,
        "job-1",
        (
            _radiance(values),
            Layer("class_mask", mask, LayerKind.MASK, "1", nodata=-1),
            Layer("radiance_noise_560nm", noise, LayerKind.TRUTH, "1"),
        ),
    )
    (_, overview, _), (failed, data, _) = _talk(
        workspace,
        runner,
        [
            ("get_spectrum", {"project": "survey"}),
            ("get_spectrum", {"project": "survey", "class_name": "7"}),
        ],
    )
    assert "7" in overview["classes"]
    assert not failed
    assert data["mean"] == [3.0, 3.0]
    assert data["renderer_noise"][0]["relative_standard_error"] == pytest.approx(
        0.05, rel=1e-6, abs=0
    )


def test_abundance_has_its_material_names(workspace: Workspace, runner: JobRunner) -> None:
    workspace.create("survey", "Survey")
    abundance = np.zeros((3, 3, 2), np.float32)
    abundance[..., 1] = 1.0
    _write(
        workspace,
        "job-1",
        (
            _radiance(np.ones((3, 3, 2), np.float32)),
            Layer("abundance", abundance, LayerKind.TRUTH, "1"),
        ),
        {"labels": {"abundance": ["soil", "grass"]}},
    )
    ((_, data, _),) = _talk(
        workspace,
        runner,
        [("get_spectrum", {"project": "survey", "row": 0, "col": 0, "layer": "abundance"})],
    )
    assert data["band_names"] == ["soil", "grass"]
    assert data["values"] == [0.0, 1.0]


@pytest.mark.parametrize(("length", "shown"), [(3, 60), (200, None)])
def test_the_overview_has_at_most_60_names_and_6000_characters(
    workspace: Workspace, runner: JobRunner, length: int, shown: int | None
) -> None:
    workspace.create("survey", "Survey")
    mask = np.arange(100, dtype=np.int32).reshape(10, 10)
    names = {str(i): f"c{i:02d}" + "x" * (length - 3) for i in range(100)}
    _write(
        workspace,
        "job-1",
        (
            _radiance(np.ones((10, 10, 2), np.float32)),
            Layer("class_mask", mask, LayerKind.MASK, "1", nodata=-1),
            Layer("material_id", mask, LayerKind.MASK, "1", nodata=-1),
        ),
        {"class_names": {"class_mask": names, "material_id": names}},
    )
    ((_, data, characters),) = _talk(workspace, runner, [("get_spectrum", {"project": "survey"})])
    assert characters <= LIMIT
    if shown is None:
        assert data["classes"]
        assert "left out" in data["notes"]
    else:
        assert len(data["classes"]) == len(data["materials"]) == shown


def test_the_newest_finished_image_is_taken_and_a_partial_one_is_said(
    workspace: Workspace, runner: JobRunner
) -> None:
    workspace.create("survey", "Survey")
    done = _write(workspace, "job-done", (_radiance(np.ones((3, 3, 2), np.float32)),))
    broken = _write(workspace, "job-broken", (_radiance(np.ones((3, 3, 2), np.float32)),))
    (broken / "ORSS-JOB-PARTIAL.json").write_text("{}")
    os.utime(done / "product.zarr" / "zarr.json", (1000, 1000))
    (_, newest, _), (_, asked, _) = _talk(
        workspace,
        runner,
        [
            ("get_spectrum", {"project": "survey"}),
            ("get_spectrum", {"project": "survey", "product": "job-broken", "row": 0, "col": 0}),
        ],
    )
    assert newest["product_id"] == "job-done~product.zarr"
    assert "partial" not in newest
    assert asked["partial"] is True


def test_a_job_older_than_the_newest_hundred_is_found(
    workspace: Workspace, runner: JobRunner
) -> None:
    workspace.create("survey", "Survey")
    first = _write(workspace, "job-old", (_radiance(np.ones((2, 2, 2), np.float32)),))
    os.utime(first / "product.zarr" / "zarr.json", (1000, 1000))
    outputs = first.parent
    for i in range(101):  # stores that are only listed, never opened
        store = outputs / f"job-{i:03d}" / "product.zarr"
        store.mkdir(parents=True)
        (store / "zarr.json").write_text("{}")
    ((failed, data, _),) = _talk(
        workspace, runner, [("get_spectrum", {"project": "survey", "product": "job-old"})]
    )
    assert not failed, data
    assert data["product_id"] == "job-old~product.zarr"
