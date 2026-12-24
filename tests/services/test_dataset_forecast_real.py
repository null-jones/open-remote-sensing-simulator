"""WP-2.4g3, criterion 2, with the real renderer and library: the forecast of vehicles against
the labels. Needs ORSS_ASSET_LIBRARY, ORSS_OPENSPECLIB_DIR and Mitsuba."""

import json
import os
import sys
from pathlib import Path

import pytest

from orss.scene.recipes.assets import AssetLibrary
from orss.services.dataset_forecast import class_forecast
from orss.services.dataset_kinds import dataset_document
from orss.services.datasets import build_dataset
from orss.services.run import open_materials

# read before the fixture that hides the variables from every test
REAL_LIBRARY = os.environ.get("ORSS_ASSET_LIBRARY")
REAL_SPECTRA = os.environ.get("ORSS_OPENSPECLIB_DIR")
SEEDS = (1, 2, 3)
"""Seeds of the dataset documents."""


@pytest.mark.external
@pytest.mark.slow
@pytest.mark.parametrize("seed", SEEDS)
def test_wp24g3_2_the_forecast_is_the_labelled_vehicles_half_inside(
    seed: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("mitsuba")
    if not (REAL_LIBRARY and REAL_SPECTRA):
        pytest.skip("ORSS_ASSET_LIBRARY and ORSS_OPENSPECLIB_DIR are not set")
    spec = dataset_document("car-parks", seed, 12)
    # labels come from the geometry: few samples make the renders quick and change no label
    spec = spec.model_copy(
        update={
            "samples_per_pixel": spec.samples_per_pixel.model_copy(
                update={"car_park": 4, "lawn": 4}
            )
        }
    )
    monkeypatch.setenv("ORSS_OPENSPECLIB_DIR", REAL_SPECTRA)
    library = AssetLibrary.open([REAL_LIBRARY])
    _, classes = class_forecast(spec, library)
    boxed = [c.objects for c in classes if c.id in ("vehicle", "truck") and c.objects is not None]
    assert len(boxed) == 2
    said = sum(n for objects in boxed for n in objects.values())
    report = build_dataset(
        spec,
        tmp_path / "set",
        library=library,
        pack=open_materials(None),
        cache=tmp_path / "cache",
    )
    assert report.chips == 12
    labelled = 0
    for path in sorted((tmp_path / "set" / "chips").glob("*/annotations.json")):
        found = json.loads(path.read_text("utf-8"))
        labelled += sum(a["inside_fraction"] >= 0.5 for a in found["annotations"])
    assert labelled > 20  # images of the size the set is first given hold many
    sys.stdout.write(f"seed {seed}: forecast {said}, labelled at least half inside {labelled}\n")
    assert abs(said - labelled) <= max(2, 0.1 * labelled), (said, labelled)
