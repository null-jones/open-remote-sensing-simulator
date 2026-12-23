"""WP-1.4k: a configured gas table is part of a run's identity."""

from pathlib import Path

import numpy as np
import pytest
from tests.services.run.conftest import RunWriter, plate_scene

from orss.atmosphere.gas import GasTable, save_gas_table
from orss.services.run import plan as plan_module
from orss.services.run import run_file
from orss.services.run.estimate import gas_views_seconds, with_gas_atmosphere
from orss.services.run.plan import plan_run
from orss.services.run.views import frame_views
from orss.services.specs.crosscheck import load_run_bundle


def transparent_table(cross_section_cm2: float) -> GasTable:
    """One point in every 10 nm cell from 300 to 2600 nm, oxygen with a constant cross-section."""
    edges = np.arange(300.0, 2601.0, 10.0)
    cells = edges.size - 1
    return GasTable(
        cell_edges_nm=edges,
        point_cell=np.arange(cells),
        wavelength_nm=edges[:-1] + 5.0,
        weight=np.ones(cells),
        pressure_hpa=np.array([1e-6, 1.0, 100.0, 1100.0]),
        temperature_k=np.array([150.0, 200.0, 300.0, 400.0]),
        water_mole_fraction=np.array([0.0]),
        cross_section_cm2={"O2": np.full((4, 4, cells), cross_section_cm2)},
        wavelength_medium="vacuum",
        provenance="constant cross-sections (test)",
        source_terms="none; invented",
    )


def test_the_input_hash_and_identity_include_the_gas_table(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ORSS_GAS_TABLE", raising=False)
    run = write_run(plate_scene(), atmosphere="midlatitude_summer_clear")
    bundle = load_run_bundle(run)
    hashes = [plan_run(bundle, run.parent).input_hash]
    for i, sigma in enumerate((1e-27, 2e-27)):
        path = tmp_path / f"gas{i}.npz"
        save_gas_table(transparent_table(sigma), path)
        monkeypatch.setenv("ORSS_GAS_TABLE", str(path))
        hashes.append(plan_run(bundle, run.parent).input_hash)
        assert plan_run(bundle, run.parent).input_hash == hashes[-1]
    assert len(set(hashes)) == 3
    with_table = plan_run(bundle, run.parent).estimate
    monkeypatch.delenv("ORSS_GAS_TABLE")
    without = plan_run(bundle, run.parent).estimate
    assert with_table.time_s > without.time_s + 1.0
    assert with_table.time_max_s > without.time_max_s


def test_the_estimate_counts_the_views_of_a_wide_frame(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.14d: as measured, 240 views at 400 to 2500 nm take 48 s and 0.59 GB more than one."""
    path = tmp_path / "gas.npz"
    save_gas_table(transparent_table(1e-27), path)
    monkeypatch.setenv("ORSS_GAS_TABLE", str(path))
    run = write_run(plate_scene(), atmosphere="midlatitude_summer_clear")
    bundle = load_run_bundle(run)
    wide = plan_run(bundle, run.parent)
    views, _ = frame_views(wide)
    assert views is not None
    monkeypatch.setattr(plan_module, "frame_views", lambda _: (None, None))
    one = plan_run(bundle, run.parent).estimate
    span_nm = float(wide.grid.wavelength_nm[-1] - wide.grid.wavelength_nm[0])
    assert wide.estimate.time_s - one.time_s == pytest.approx(
        gas_views_seconds(span_nm, len(views.nodes)), rel=1e-9, abs=0
    )
    assert wide.estimate.memory_bytes > one.memory_bytes

    most = with_gas_atmosphere(one, 2100.0, 240)
    least = with_gas_atmosphere(one, 2100.0)
    assert most.time_s - least.time_s == pytest.approx(48.0, rel=0.05, abs=0)
    assert most.memory_bytes - least.memory_bytes == pytest.approx(0.59e9, rel=0.05, abs=0)


def test_the_long_wait_is_announced_only_when_it_happens(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "gas.npz"
    save_gas_table(transparent_table(1e-27), path)
    monkeypatch.setenv("ORSS_GAS_TABLE", str(path))
    monkeypatch.setenv("ORSS_TABLE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("ORSS_ATMOSPHERE_WORKERS", "1")
    run = write_run(plate_scene(), atmosphere="midlatitude_summer_clear", samples_per_pixel=2)
    said: list[list[str]] = []
    for name in ("first", "second"):
        stages: list[str] = []
        run_file(run, tmp_path / name, progress=lambda _, stage, s=stages: s.append(stage))
        said.append([text for text in stages if "atmosphere" in text])
    # the default frame is wide enough for a view in each pixel
    assert "views (about" in said[0][0]
    assert said[1] == ["reading the atmosphere from the cache"]
