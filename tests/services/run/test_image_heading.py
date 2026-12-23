"""WP-2.7 P1: ``acquisition.image_top_azimuth_deg`` turns the image and nothing else."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.services.run.conftest import RunWriter

from orss.io import read_zarr
from orss.services.run import run_file
from orss.services.run.plan import load_run, plan_run

PIXELS, GSD_M = 32, 0.5
# No mirror or rotation maps these three places onto each other (east, north), metres.
PLACES = {"kite": (4.0, 3.0), "tower": (2.0, -3.0), "shed": (-4.5, 1.0)}
TOWER_M = 3.0
SUN_ZENITH_DEG, SUN_AZIMUTH_DEG = 45.0, 90.0
OUTPUTS = ["radiance", "instance_mask", "shadow_fraction"]
# input_documents_hash without and with an acquisition block, computed by the code of commit
# c0e0a8c, before the field existed.
HASH_BEFORE = {
    0: "sha256:1afe22d9c2f8bb0500fb17857a717bba94bca52a384144328365f6710aac1dc3",
    1: "sha256:ee5fe28305d953359091e646a4cd9b2349c4114fe2edc201fbf195eede742304",
}


def _scene() -> dict[str, Any]:
    objects = {}
    for number, (name, (east, north)) in enumerate(PLACES.items(), start=1):
        height = TOWER_M if name == "tower" else 0.2
        objects[name] = {
            "geometry": {"type": "box", "size_m": [2.0, 2.0, height]},
            "transform": {"translation_m": [east, north, height / 2]},
            "material": "paint",
            "semantic_class": name,
            "instance_id": number,
        }
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {
            "type": "angles",
            "solar_zenith_deg": SUN_ZENITH_DEG,
            "solar_azimuth_deg": SUN_AZIMUTH_DEG,
        },
        "ground": {"material": "soil"},
        "objects": objects,
        "materials": {"soil": {"reflectance": 0.2}, "paint": {"reflectance": 0.6}},
    }


def _run(write_run: RunWriter, name: str = "case", **acquisition: float) -> Path:
    extra: dict[str, Any] = {"acquisition": acquisition} if acquisition else {}
    return write_run(_scene(), name=name, outputs=OUTPUTS, **extra)


def _expected_pixel(east: float, north: float, top_deg: float) -> tuple[float, float]:
    """(row, column) of a ground point at nadir: up is (sin A, cos A), right (cos A, -sin A)."""
    a = math.radians(top_deg)
    up = east * math.sin(a) + north * math.cos(a)
    right = east * math.cos(a) - north * math.sin(a)
    return PIXELS / 2 - up / GSD_M, PIXELS / 2 + right / GSD_M


def _centroid(mask: np.ndarray) -> np.ndarray:
    """Mean (row, column) of the pixel centres of a mask."""
    return np.asarray(np.nonzero(mask)).mean(axis=1) + 0.5


@pytest.mark.parametrize("top_deg", [0.0, 30.0, 90.0, 225.0])
def test_wp27_p1_objects_and_shadow_turn_with_the_image(
    write_run: RunWriter, tmp_path: Path, top_deg: float
) -> None:
    report = run_file(
        _run(write_run, image_top_azimuth_deg=top_deg), tmp_path / "out", preview=False
    )
    with read_zarr(report.output_dir / report.product) as product:
        ids = np.asarray(product["instance_mask"][...])
        shadow = np.asarray(product["shadow_fraction"][...])

    for number, (east, north) in enumerate(PLACES.values(), start=1):
        # 0.35 pixel: a 4 pixel square rasterised by majority vote; the parallax of a 3 m box
        # seen from 500 m is below 0.1 pixel here.
        assert _centroid(ids == number) == pytest.approx(
            _expected_pixel(east, north, top_deg), abs=0.35
        )
    # The sun is in the east, so the 3 m tower's shadow runs 3 m west from its west face.
    east, north = PLACES["tower"]
    expected = np.array(_expected_pixel(east - 1.0 - TOWER_M / 2, north, top_deg))
    # shadow_fraction is the shadowed share of each pixel, so its weighted centre is the
    # centre of the shadow's area; 8 pixels take in all of it and no other shadow.
    centres = np.indices(shadow.shape) + 0.5
    weight = shadow * (np.linalg.norm(centres - expected[:, None, None], axis=0) < 8.0)
    found = (centres * weight).sum(axis=(1, 2)) / weight.sum()
    assert found == pytest.approx(expected, abs=0.25)


def test_wp27_p1_zero_is_the_default_picture(write_run: RunWriter, tmp_path: Path) -> None:
    pictures, records = [], []
    for name, acquisition in (("unset", {}), ("zero", {"image_top_azimuth_deg": 0.0})):
        report = run_file(_run(write_run, name, **acquisition), tmp_path / f"out_{name}")
        with read_zarr(report.output_dir / report.product) as product:
            pictures.append(np.asarray(product["radiance"][...]))
            assert product.provenance is not None
            records.append(product.provenance.extra["acquisition"])
    np.testing.assert_array_equal(pictures[0], pictures[1])
    assert "image_top_azimuth_deg" not in records[0]
    assert "image_top_azimuth_deg" not in records[0]["sources"]
    assert records[1]["image_top_azimuth_deg"] == 0.0


def test_wp27_p1_a_run_without_a_heading_hashes_as_before(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the hash includes a measured sun and a gas table where there are any
    monkeypatch.setenv("ORSS_SOLAR_SPECTRUM", "synthetic")
    monkeypatch.delenv("ORSS_GAS_TABLE", raising=False)
    for acquisition in ({}, {"view_zenith_deg": 0.0}):
        path = _run(write_run, f"hash{len(acquisition)}", **acquisition)
        bundle, pack = load_run(path)
        # WP-1.10h: without the shadow split a run is what it was before the setting, and hashes
        # so; the default (4) is another image and hashes as another run
        plain = bundle.run.model_copy(update={"shadow_splits": 1})
        plan = plan_run(replace(bundle, run=plain), path.parent, pack=pack)
        assert plan.input_hash == HASH_BEFORE[len(acquisition)]
        assert plan_run(bundle, path.parent, pack=pack).input_hash != HASH_BEFORE[len(acquisition)]
