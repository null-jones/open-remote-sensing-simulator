"""Every recipe, in every spectra mode, passes the run check with every shipped preset."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from orss.errors import SpecValidationError
from orss.instrument.spec.models import SensorSpec
from orss.scene.recipes._common import MEASURED
from orss.scene.recipes.car_park import car_park
from orss.scene.recipes.lawn import lawn
from orss.scene.spec.models import ClassSpectrum, LibrarySpectrum
from orss.services.catalog import get_preset
from orss.services.geometry.run import check_run_file
from orss.services.pack_cache import cached_starter_pack
from orss.services.run.materials import RunSpectra
from orss.services.specs.crosscheck import CORE_SUPPORT_LOG2
from orss.services.specs.documents import check_text
from orss.services.specs.preset_catalog import list_presets
from orss.services.specs.serialization import dump_yaml

RECIPES = {"car_park": car_park, "lawn": lawn}
MODES = ("natural", "illustrative", "measured")
SENSORS = sorted(list_presets("sensor"))


@pytest.fixture(scope="module")
def documents() -> dict[tuple[str, str], str]:
    return {
        (name, mode): dump_yaml(recipe(spectra=mode, condition=1.0))
        for name, recipe in RECIPES.items()
        for mode in MODES
    }


@pytest.mark.parametrize("sensor", SENSORS)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("recipe", sorted(RECIPES))
def test_recipe_scenes_pass_the_run_check_with_every_preset(
    tmp_path: Path,
    documents: dict[tuple[str, str], str],
    recipe: str,
    mode: str,
    sensor: str,
) -> None:
    (tmp_path / "scene.yaml").write_text(documents[recipe, mode])
    run = {
        "kind": "run",
        "schema_version": 0,
        "scene": {"path": "scene.yaml"},
        "sensor": {"preset": sensor},
        "atmosphere": {"preset": "midlatitude_summer_clear"},
        "seed": 1,
    }
    (tmp_path / "run.yaml").write_text(yaml.safe_dump(run))
    checked = check_run_file(tmp_path / "run.yaml")
    assert not [w for w in checked.warnings if w.code == "spectrum_outside_grid"]


# Field spectra of vegetation end early (leaves 2400 nm, lawn and pasture 2420 to 2445 nm, dry
# grassland 2440 nm) and dry grassland also lacks 925 to 950 nm, where Sentinel-2 band 9 reads.
# A run completes such short stretches by estimate (docs/science/physics/gap-filling.md); with
# strict_spectra it takes a class from the pack only if it covers the sensor's bands.
SHORT = {
    "generic_vnir_swir_10nm": {"grass_lush", "grass_thin", "grass_dry", "leaves"},
    "sentinel2a_msi": {"grass_dry"},
    "sentinel2b_msi": {"grass_dry"},
    "sentinel2c_msi": {"grass_dry"},
}


@pytest.mark.external
@pytest.mark.parametrize("strict", [False, True])
def test_which_measured_classes_cover_which_preset(strict: bool) -> None:
    """The recipes' measured classes and ids against the starter pack of the release."""
    pack = cached_starter_pack()
    for sensor in SENSORS:
        spec = check_text(get_preset("sensor", sensor).text, kind="sensor").spec
        assert isinstance(spec, SensorSpec)
        needed = [b.support_nm(CORE_SUPPORT_LOG2) for b in spec.band_table()]
        spectra = RunSpectra(
            np.arange(350.0, 2601.0, 5.0), pack, needed, lambda: None, strict=strict
        )
        short = set()
        for role, source in MEASURED.items():
            wanted = (
                LibrarySpectrum(type="library", spectrum_ids=(source,))
                if ":" in source
                else ClassSpectrum.model_validate({"type": "class", "class": source})
            )
            try:
                spectra.check(wanted, "scene", f"/materials/{role}")
            except SpecValidationError:
                short.add(role)
        assert short == (SHORT.get(sensor, set()) if strict else set()), sensor
