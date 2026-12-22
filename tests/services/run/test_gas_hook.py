"""WP-1.4k: a configured gas table is part of a run's identity."""

from pathlib import Path

import numpy as np
import pytest
from tests.services.run.conftest import RunWriter, plate_scene

from orss.atmosphere.gas import GasTable, save_gas_table
from orss.services.run.plan import plan_run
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
