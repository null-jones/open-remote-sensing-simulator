"""WP-1.9c: the sun is in a run's products, its input hash and the atmosphere cache key."""

from pathlib import Path

import pytest
from tests.services.run.conftest import RunWriter, plate_scene
from tests.services.test_solar import spectrum

from orss.services.run import run_file
from orss.services.run.plan import plan_run
from orss.services.specs.crosscheck import load_run_bundle


def test_the_sun_is_part_of_the_run_and_of_the_cache_key(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_TABLE_CACHE", str(tmp_path / "cache"))
    run = write_run(plate_scene(), atmosphere="midlatitude_summer_clear", samples_per_pixel=2)
    bundle = load_run_bundle(run)
    seen = []
    for i, level in enumerate((1.0, 2.0)):
        monkeypatch.setenv("ORSS_SOLAR_SPECTRUM", str(spectrum(tmp_path / f"{i}.nc", level)))
        plan = plan_run(bundle, run.parent)
        tables = plan.atmosphere.compute_tables()
        assert plan.solar_1au.label == tables.solar_label
        assert "sha256" in tables.solar_label
        assert not tables.solar_is_synthetic
        seen.append((plan.input_hash, tables.solar_irradiance_toa_w_m2_nm))
        report = run_file(run, tmp_path / f"out{i}")
        assert not any("synthetic" in line for line in report.lines())
    assert seen[0][0] != seen[1][0]
    assert seen[1][1] == pytest.approx(2 * seen[0][1], rel=1e-12)
    assert len(list((tmp_path / "cache").rglob("*.npz"))) >= 2
