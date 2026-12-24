"""Bands and grids beyond 2600 nm are refused: thermal emission is not simulated (WP-6.0b)."""

import itertools
from pathlib import Path
from typing import Any

import pytest
from tests.example_models import needs_models

from orss.atmosphere.analytic import MAX_WAVELENGTH_NM
from orss.atmosphere.spec import AtmosphereSpec
from orss.errors import SpecValidationError
from orss.instrument.spec import SensorSpec
from orss.scene.spec import SceneSpec
from orss.services.specs.crosscheck import effective_grid, load_run_bundle, validate_run_documents
from orss.services.specs.documents import load_text
from orss.services.specs.optical_range import MAX_SIMULATED_WAVELENGTH_NM
from orss.services.specs.presets import list_presets, load_preset
from orss.services.specs.run import RunSpec
from orss.specs.codes import IssueCode, Severity
from orss.specs.issues import MAX_ISSUES, Issue

ROOT = Path(__file__).parents[3]
THERMAL = IssueCode.THERMAL_NOT_SIMULATED
SCENE = SceneSpec.model_validate(
    {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 0},
        "ground": {"material": "soil"},
        "materials": {"soil": {"reflectance": 0.2}},
    }
)
FLAT = {"type": "super_gaussian", "order": 8}


def sensor(*bands: tuple[float, float], shape: dict[str, Any] | None = None) -> SensorSpec:
    items = [
        {"id": f"b{i}", "center_nm": c, "fwhm_nm": w, **({"shape": shape} if shape else {})}
        for i, (c, w) in enumerate(bands)
    ]
    return with_bands({"type": "list", "items": items})


def with_bands(bands: dict[str, Any]) -> SensorSpec:
    return SensorSpec.model_validate(
        {
            "kind": "sensor",
            "schema_version": 0,
            "bands": bands,
            "camera": {"type": "gsd", "gsd_m": 1, "swath_m": 10},
            "platform": {"altitude_m": 100_000},
        }
    )


def run(grid: tuple[float, float, float] | None = None) -> RunSpec:
    document: dict[str, Any] = {
        "kind": "run",
        "schema_version": 0,
        "scene": {"path": "scene.yaml"},
        "sensor": {"path": "sensor.yaml"},
        "atmosphere": {"path": "atmosphere.yaml"},
        "seed": 1,
    }
    if grid is not None:
        document["spectral_grid"] = dict(zip(("start_nm", "stop_nm", "step_nm"), grid, strict=True))
    return RunSpec.model_validate(document)


def issues(run_: RunSpec, sensor_: SensorSpec, atmosphere: str = "none") -> list[Issue]:
    spec = load_preset("atmosphere", atmosphere)
    assert isinstance(spec, AtmosphereSpec)
    return validate_run_documents(run_, SCENE, sensor_, spec)


@pytest.mark.parametrize("atmosphere", list_presets("atmosphere"))
def test_a_thermal_band_is_refused_with_every_atmosphere(atmosphere: str) -> None:
    """WP-6.0b: one error at the band, naming it, the limit, the reason and what to do."""
    (issue,) = issues(run(), sensor((800, 40), (10_900, 590)), atmosphere)
    assert (issue.document, issue.path, issue.code) == ("sensor", "/bands/items/1", THERMAL)
    assert issue.severity is Severity.ERROR
    for said in ("'b1'", "2600 nm", "thermal emission) is not simulated yet", "remove the band"):
        assert said in issue.message


@pytest.mark.parametrize(
    ("center", "fwhm", "shape", "refused"),
    [
        # Gaussian full support: 1.5 FWHM either side, so these end 1 nm before or after 2600 nm
        (2500, 66, None, False),
        (2500, 68, None, True),
        (2590, 6, None, False),
        (2590, 7.4, None, True),
        (2300, 199, None, False),
        (2300, 201, None, True),
        # the same centre and width with a flat top has short tails (0.66 FWHM)
        (2500, 68, FLAT, False),
        (2500, 160, FLAT, True),
    ],
)
def test_the_response_decides_and_not_the_centre(
    center: float, fwhm: float, shape: dict[str, Any] | None, refused: bool
) -> None:
    """WP-6.0b: both sides of the limit, at least 1 nm from it, all centred below 2600 nm."""
    found = issues(run(), sensor((center, fwhm), shape=shape))
    assert [i.code for i in found] == ([THERMAL] if refused else [])


def test_a_derived_grid_does_not_round_past_the_limit() -> None:
    """WP-6.0b: every accepted sensor gets a grid that covers its bands and ends by 2600 nm."""
    for gap, fwhm in itertools.product((0.0, 0.05, 0.3, 0.9), (1.0, 2.0, 7.0, 40.0)):
        spec = sensor((2600.0 - gap - 1.5 * fwhm, fwhm))
        low, high = spec.band_table()[0].support_nm()
        grid = effective_grid(run(), spec)
        assert grid.stop_nm <= MAX_SIMULATED_WAVELENGTH_NM
        assert grid.start_nm <= low + 1e-6
        assert grid.stop_nm >= high - 1e-6
        assert issues(run(), spec) == [], (gap, fwhm)


def test_the_runs_own_grid_is_refused_beyond_the_limit() -> None:
    """WP-6.0b: a grid to 2601 nm is refused even if no band needs it; to 2600 nm it is fine."""
    visible = sensor((800, 40))
    assert issues(run((400, 2600, 1)), visible) == []
    (issue,) = issues(run((400, 2601, 1)), visible)
    assert (issue.document, issue.path) == ("run", "/spectral_grid/stop_nm")
    assert issue.code is THERMAL
    assert "2601 nm" in issue.message
    assert "2600 nm" in issue.message


def test_a_thermal_band_outside_the_grid_is_not_told_to_widen_it() -> None:
    """WP-6.0b: the only advice is the one that helps."""
    assert [i.code for i in issues(run((400, 1000, 1)), sensor((800, 40), (4000, 50)))] == [THERMAL]
    table = {"type": "tabulated", "wavelength_nm": [400, 2500], "values": [0.1, 0.4]}
    document = SCENE.model_dump(mode="json")
    document["materials"]["soil"]["reflectance"] = table
    scene = SceneSpec.model_validate(document)
    none = load_preset("atmosphere", "none")
    assert isinstance(none, AtmosphereSpec)
    found = validate_run_documents(run(), scene, sensor((800, 40), (4000, 50)), none)
    assert [i.code for i in found] == [THERMAL]  # nor to extend the soil's table


def test_generated_bands_and_huge_sensors_give_one_clear_answer() -> None:
    """WP-6.0b: generated bands share one issue; a span too wide for any grid is still thermal;
    thousands of thermal bands stop at the cap."""
    generated = {"type": "regular", "start_nm": 8000, "stop_nm": 12_000, "step_nm": 20}
    (issue,) = issues(run(), with_bands({**generated, "fwhm_nm": 20}))
    assert (issue.path.startswith("/bands"), issue.code) == (True, THERMAL)
    assert "stop_nm" in issue.message
    assert {i.code for i in issues(run(), sensor((110, 0.01), (99_990, 0.01)))} == {THERMAL}
    many = issues(run((400, 1000, 1)), sensor(*((5000.0 + i, 1.0) for i in range(4096))))
    assert sum(i.code is THERMAL for i in many) == MAX_ISSUES + 1


def test_every_built_in_and_example_sensor_is_accepted() -> None:
    """WP-6.0b: no preset or example reaches the limit, among them the ones that end at 2500 nm."""
    specs = {name: load_preset("sensor", name) for name in list_presets("sensor")}
    files = [
        *(ROOT / "examples" / "sensors").glob("*.yaml"),
        *(ROOT / "src" / "orss" / "mcp" / "examples").glob("sensor*.yaml"),
    ]
    assert len(files) >= 5
    specs |= {str(f): load_text(f.read_bytes(), kind="sensor", source=str(f)) for f in files}
    for name, spec in specs.items():
        assert isinstance(spec, SensorSpec)
        assert not [i for i in issues(run(), spec) if i.code is THERMAL], name
    for example in sorted((ROOT / "examples").glob("*.run.yaml")):
        if not needs_models(example.name):
            load_run_bundle(example)


def test_loading_a_run_file_refuses_it(tmp_path: Path) -> None:
    """WP-6.0b: what ``orss check`` and ``orss run`` load."""
    from orss.services.specs.documents import dump_text

    for name, spec in (
        ("run", run()),
        ("scene", SCENE),
        ("sensor", sensor((10_900, 590))),
        ("atmosphere", load_preset("atmosphere", "none")),
    ):
        (tmp_path / f"{name}.yaml").write_text(dump_text(spec), "utf-8")
    with pytest.raises(SpecValidationError, match="thermal emission") as caught:
        load_run_bundle(tmp_path / "run.yaml")
    assert [i.code for i in caught.value.issues] == [THERMAL]


def test_the_limit_is_the_atmospheres() -> None:
    assert MAX_SIMULATED_WAVELENGTH_NM == MAX_WAVELENGTH_NM
