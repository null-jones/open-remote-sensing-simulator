"""A run credits what it was made from, in the product and beside the picture."""

from pathlib import Path
from typing import Any

import yaml
from tests.services.run.conftest import RunWriter

from orss.io import SpectrumSource, read_zarr
from orss.scene.spec.models import SceneSpec
from orss.services.run import run_file
from orss.services.run.credits import asset_credits, attribution_text

_OBJ = "v -1 -1 0\nv 1 -1 0\nv 0 1 0\nf 1 2 3\n"


def _scene() -> dict[str, Any]:
    mesh = {"type": "mesh", "path": "assets/vehicles/car/l0.obj"}
    own = {"type": "mesh", "path": "mine/l0.obj"}
    return {
        "kind": "scene",
        "schema_version": 0,
        "seed": 1,
        "sun": {"type": "angles", "solar_zenith_deg": 30.0, "solar_azimuth_deg": 180.0},
        "ground": {"material": "grey"},
        "materials": {"grey": {"reflectance": {"type": "constant", "value": 0.3}}},
        "objects": {
            "car": {"geometry": mesh, "material": "grey", "instance_id": 1,
                    "semantic_class": "vehicle"},
            "own": {"geometry": own, "material": "grey", "instance_id": 2,
                    "semantic_class": "vehicle",
                    "transform": {"translation_m": [3.0, 0.0, 0.0]}},
        },
    }  # fmt: skip


def _files(directory: Path) -> None:
    car = directory / "assets" / "vehicles" / "car"
    car.mkdir(parents=True)
    (car / "l0.obj").write_text(_OBJ)
    (directory / "mine").mkdir()
    (directory / "mine" / "l0.obj").write_text(_OBJ)
    manifest = {
        "name": "A car",
        "provenance": {
            "title": "Little\ncar",
            "author": "A. Maker",
            "licence": "CC-BY-4.0",
            "licence_url": "https://x.test/by",
            "source_url": "https://x.test/car",
        },
    }
    (car / "asset.yaml").write_text(yaml.safe_dump(manifest))
    (car / "ATTRIBUTION.md").write_text("# Attribution: A car\n\n- scaled\n")


def test_a_run_credits_its_models_in_provenance_and_beside_the_picture(
    write_run: RunWriter, tmp_path: Path
) -> None:
    run = write_run(_scene())
    _files(run.parent)
    out = tmp_path / "out"
    run_file(run, out)
    text = (out / "ATTRIBUTION.md").read_text()
    for part in ('"Little car" by A. Maker', "CC-BY-4.0 (https://x.test/by)",
                 "https://x.test/car", "> - scaled"):  # fmt: skip
        assert part in text
    product = read_zarr(out / "product.zarr")
    assert product.provenance is not None
    [asset] = product.provenance.to_dict()["extra"]["assets"]
    assert asset == {
        "path": "assets/vehicles/car",
        "title": "Little car",
        "author": "A. Maker",
        "licence": "CC-BY-4.0",
        "licence_url": "https://x.test/by",
        "source_url": "https://x.test/car",
    }
    run_file(run, out, overwrite=True)  # the credit file counts as the run's own
    (tmp_path / "job").mkdir()
    run_file(run, tmp_path / "job", into_existing=True)
    assert (tmp_path / "job" / "ATTRIBUTION.md").read_text() == text


def test_damaged_and_missing_files(tmp_path: Path) -> None:
    scene = SceneSpec.model_validate(_scene())
    assert asset_credits(scene, tmp_path) == ()
    _files(tmp_path)
    manifest = tmp_path / "assets" / "vehicles" / "car" / "asset.yaml"
    for damaged in ("name: [", "- a list", "provenance: 3"):
        manifest.write_text(damaged)
        [credit] = asset_credits(scene, tmp_path)
        assert (credit.title, credit.author) == ("car", "")
        assert "Licence: not stated." in attribution_text([credit], [], [])
    manifest.unlink()
    manifest.symlink_to(tmp_path / "mine" / "l0.obj")  # never followed
    (manifest.parent / "ATTRIBUTION.md").unlink()
    assert asset_credits(scene, tmp_path) == ()


def test_spectra_are_cited_once_each_and_notices_kept() -> None:
    spectra = [SpectrumSource(f"s{i}", "CC0-1.0", "Someone, 2020.") for i in range(3)]
    notices = [{"notice": "Keep this.", "citations": ["Other, 2009."]}, 3]
    text = attribution_text([], spectra, notices)
    assert text.count("Someone, 2020.") == 1
    assert "Spectra: s0, s1, s2." in text
    assert "Keep this." in text
    assert "- Other, 2009." in text
    assert attribution_text([], [], []) == ""
