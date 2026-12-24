"""WP-8.5a: what a user can check about a water, in the run, the check and the 3D view."""

from pathlib import Path
from typing import Any

import numpy as np
from tests.services.run.conftest import RunWriter
from tests.services.run.test_water_run import LAYERS, pool, sensor

from orss.io import read_zarr
from orss.render.water_document import document_optics
from orss.scene.spec.models import SceneSpec
from orss.services.geometry.run import check_run_file
from orss.services.run import run_file
from orss.services.run.water import document_clarity
from orss.services.scene3d.view import view_of


def muddy() -> dict[str, Any]:
    scene = pool(east_m=3.0)
    scene["water"] |= {"preset": "green_lake", "content": {"minerals_mg_l": 8.0}}
    return scene


def test_the_run_and_the_check_say_secchi_depth_and_kd(
    write_run: RunWriter, tmp_path: Path
) -> None:
    path = write_run(muddy(), sensor(), outputs=LAYERS)
    done = run_file(path, tmp_path / "out")
    product = read_zarr(tmp_path / "out" / "product.zarr")
    record = product.provenance.to_dict()["extra"]["water_body"]
    assert record["preset"] == "green_lake"
    assert record["content"]["minerals_mg_l"] == 8.0  # stated
    assert record["content"]["chlorophyll_mg_m3"] == 25.0  # the preset's
    assert 0.3 < record["secchi_m"] < 4
    assert 0.5 < record["kd_490_per_m"] < 3
    assert "Ed(0)/Ed(z)" in record["clarity_method"]
    assert "Lee et al." in record["clarity_method"]
    brief = " ".join(done.brief)
    assert "Secchi depth" in brief
    assert "Kd(490)" in brief
    assert "no fluorescence is simulated" in (tmp_path / "out" / "summary.json").read_text("utf-8")
    assert "Clementson" in (tmp_path / "out" / "ATTRIBUTION.md").read_text("utf-8")

    notes = " ".join(check_run_file(path).geometry.notes)
    assert "Secchi depth" in notes
    assert "Kd(490)" in notes


def test_the_3d_view_shows_the_waters_clarity_and_colour() -> None:
    def view(scene: dict[str, Any]) -> Any:
        spec = SceneSpec.model_validate(scene)
        return view_of(spec, name="s", run=None, revision="r", mesh_bounds={}).info

    clear, cloudy = view(pool()), view(muddy())
    assert cloudy.water.preset == "green_lake"
    assert cloudy.water.secchi_m < clear.water.secchi_m / 5
    assert cloudy.water.kd_490_per_m > 5 * clear.water.kd_490_per_m
    # the bottom 1 m down looks another colour through the lake
    one = [zone.colour for zone in clear.water.zones], [z.colour for z in cloudy.water.zones]
    assert one[0][1] != one[1][1]
    spec = SceneSpec.model_validate(muddy())
    assert spec.water is not None
    assert cloudy.water.secchi_m == document_clarity(spec.water, None).secchi_m
    assert np.isfinite(document_optics(spec.water).absorption_per_m).all()
