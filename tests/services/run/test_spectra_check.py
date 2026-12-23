"""WP-2.3g: the check refuses what the run would refuse for its spectra, by the same calls."""

from pathlib import Path

import numpy as np
import pytest
from tests.materials.viewkit import Spec, make_pack
from tests.services.run.conftest import RunWriter, band_list, plate_scene, sensor_document

from orss.core import SpectralGrid
from orss.errors import SpecValidationError
from orss.services.geometry import check_run, check_run_file
from orss.services.geometry.run import run_qualities
from orss.services.run import run_file
from orss.services.specs.crosscheck import load_run_bundle

GRID = SpectralGrid(np.arange(400.0, 1001.0, 5.0))


@pytest.fixture
def saved_pack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """One class, not measured above 700 nm."""
    values = np.where(GRID.wavelength_nm <= 700.0, 0.2, np.nan)
    path = make_pack(GRID, [Spec(values, class_name="soil.dry.loam")]).save(tmp_path / "p.parquet")
    monkeypatch.setenv("ORSS_MATERIAL_PACK", str(path))
    return path


def _run(write_run: RunWriter, bands: list[tuple[float, float]]) -> Path:
    scene = plate_scene()
    scene["materials"] = {"grey": {"reflectance": {"type": "class", "class": "soil.dry.loam"}}}
    sensor = {**sensor_document(pixels=16), "bands": band_list(bands)}
    return write_run(scene, sensor, outputs=["radiance"])


def test_check_refuses_with_the_class_and_the_missing_range(
    write_run: RunWriter, saved_pack: Path, tmp_path: Path
) -> None:
    run = _run(write_run, [(560.0, 20.0), (860.0, 20.0)])
    with pytest.raises(SpecValidationError) as checked:
        check_run_file(run)
    said = str(checked.value)
    assert "'soil.dry.loam'" in said
    assert "unmeasured from 702.5 to" in said  # what is missing, not only that something is
    with pytest.raises(SpecValidationError) as ran:
        run_file(run, tmp_path / "out")
    assert str(ran.value) == said  # the same words, from the same calls

    bundle = load_run_bundle(run)
    check = check_run(bundle, run.parent, "")
    qualities = run_qualities(check, tmp_path / "out")
    for quality in (qualities.preview, qualities.full):
        assert not quality.can_run
        assert quality.reason is not None
        assert "'soil.dry.loam'" in quality.reason


def test_a_run_whose_spectra_cover_it_passes(write_run: RunWriter, saved_pack: Path) -> None:
    check_run_file(_run(write_run, [(560.0, 20.0)]))
