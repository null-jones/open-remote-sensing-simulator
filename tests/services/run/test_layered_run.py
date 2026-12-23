"""WP-1.13c part 2: ``orss run`` with a layered scene, end to end."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.services.run.conftest import RunWriter, sensor_document
from typer.testing import CliRunner

from orss.cli.main import app
from orss.io import read_zarr
from orss.scene.spec.models import SceneSpec
from orss.services.run import run_file
from orss.services.run.job import RenderRunFileParameters, estimate_render_run
from orss.services.run.materials import needs_pack, used_materials

REFLECTANCE = {"asphalt": 0.1, "paint": 0.6, "grit": 0.3}


def yard(**materials: Any) -> dict[str, Any]:
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 40.0, "solar_azimuth_deg": 150.0},
        "ground": {"material": "yard"},
        "materials": {
            **{name: {"reflectance": value} for name, value in REFLECTANCE.items()},
            "yard": {
                "type": "layered",
                "base": {"material": "asphalt", "brightness": {"cv": 0.1}},
                "layers": [
                    {"type": "noise", "material": "grit", "coverage": 0.3, "scales_m": [2, 0.5]},
                    {
                        "type": "markings",
                        "material": "paint",
                        "strokes": [
                            {
                                "type": "segment",
                                "start_m": [-10, 0],
                                "end_m": [10, 0],
                                "width_m": 1,
                            }
                        ],
                    },
                ],
            },
            **materials,
        },
    }


def test_layered_run_writes_abundances_labels_and_mixture_reflectance(
    write_run: RunWriter, tmp_path: Path
) -> None:
    path = write_run(
        yard(),
        sensor_document(pixels=16),
        outputs=["radiance", "surface_reflectance", "abundance", "material_id"],
    )
    report = run_file(path, tmp_path / "out")
    product = read_zarr(tmp_path / "out" / report.product)
    names = list(product.provenance.to_dict()["extra"]["labels"]["abundance"])
    assert names == ["asphalt", "grit", "paint"]
    abundance = np.asarray(product["abundance"].read_block(slice(None), slice(None)))
    assert abundance.shape == (16, 16, 3)
    assert np.abs(abundance.sum(-1) - 1).max() < 1e-6
    assert abundance[..., 2].max() > 0.9  # the painted line
    dominant = np.asarray(product["material_id"].read_block(slice(None), slice(None)))
    assert np.array_equal(dominant, abundance.argmax(-1))
    # Truth reflectance is the mixture; brightness keeps asphalt's mean, and its variation
    # (cv 0.1) stays within 0.02 of it here.
    truth = np.asarray(product["surface_reflectance"].read_block(slice(None), slice(None)))
    mixture = abundance @ np.array([REFLECTANCE[n] for n in names])
    assert np.abs(truth[..., 0] - mixture).max() < 0.05
    assert truth[..., 0].mean() == pytest.approx(mixture.mean(), abs=0.005)
    assert (tmp_path / "out" / "quicklook.png").is_file()


def test_a_view_away_from_the_origin_draws_the_surface_that_is_there(
    write_run: RunWriter, tmp_path: Path
) -> None:
    scene = yard()
    stroke = scene["materials"]["yard"]["layers"][1]["strokes"][0]
    stroke.update(start_m=[20, 30], end_m=[40, 30])
    path = write_run(
        scene,
        sensor_document(pixels=16),
        outputs=["radiance", "surface_reflectance", "abundance"],
        acquisition={"scene_centre_offset_m": [30, 30]},
    )
    product = read_zarr(tmp_path / "out" / run_file(path, tmp_path / "out").product)
    names = list(product.provenance.to_dict()["extra"]["labels"]["abundance"])
    abundance = np.asarray(product["abundance"].read_block(slice(None), slice(None)))
    assert abundance[..., names.index("paint")].max() > 0.9  # the line at the view's centre
    truth = np.asarray(product["surface_reflectance"].read_block(slice(None), slice(None)))
    mixture = abundance @ np.array([REFLECTANCE[n] for n in names])
    assert np.abs(truth[..., 0] - mixture).max() < 0.05


def test_preview_from_the_command_line_and_cost_estimate(
    write_run: RunWriter, tmp_path: Path
) -> None:
    path = write_run(yard(), sensor_document(pixels=16))
    result = CliRunner().invoke(
        app, ["run", str(path), "--preview", "--output", str(tmp_path / "p")]
    )
    assert result.exit_code == 0, result.output
    layered = estimate_render_run(RenderRunFileParameters(run_path=str(path)))
    assert "layered surfaces" in (layered.basis or "")
    plain = yard()
    plain["ground"]["material"] = "asphalt"
    other = write_run(plain, sensor_document(pixels=16), name="plain")
    flat = estimate_render_run(RenderRunFileParameters(run_path=str(other)))
    assert "layered" not in (flat.basis or "")
    assert layered.time_s is not None
    assert flat.time_s is not None
    assert layered.time_s > flat.time_s


def test_materials_inside_surfaces_and_dirt_count_as_used() -> None:
    scene = SceneSpec.model_validate(yard())
    assert used_materials(scene) == ("asphalt", "grit", "paint")
    assert not needs_pack(scene)
    inline = yard()
    inline["materials"]["yard"]["layers"].append(
        {"type": "noise", "class": "soil.dry.sand", "coverage": 0.1}
    )
    assert needs_pack(SceneSpec.model_validate(inline))


def test_missing_pack_for_an_inline_class_is_reported(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for variable in ("ORSS_MATERIAL_PACK", "ORSS_OPENSPECLIB_DIR"):
        monkeypatch.setenv(variable, "")  # none, whatever lies beside this checkout
    scene = yard()
    scene["materials"]["yard"]["layers"].append(
        {"type": "noise", "class": "soil.dry.sand", "coverage": 0.1}
    )
    path = write_run(scene, sensor_document(pixels=16))
    result = CliRunner().invoke(app, ["run", str(path), "--output", str(tmp_path / "x")])
    assert result.exit_code == 1
    assert "material pack" in result.output
