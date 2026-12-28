"""WP-1.16b: a run records which core made it; its inputs hash the same either way."""

import importlib.util
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.services.run.conftest import RunWriter, sensor_document
from tests.services.run.test_layered_run import yard

from orss import __version__, rust_core
from orss.io import read_zarr
from orss.services.run import run_file


@pytest.mark.skipif(
    importlib.util.find_spec("orss_core") is None and os.environ.get("ORSS_REQUIRE_RUST") != "1",
    reason="orss-core is not installed (mise run setup with a Rust toolchain)",
)
def test_a_run_records_its_core_and_keeps_its_input_hash(
    monkeypatch: pytest.MonkeyPatch, write_run: RunWriter, tmp_path: Path
) -> None:
    """WP-1.16b AC5/AC6: a layered run uses the noise; provenance names the core, the input
    hash is the same, and so is the image."""
    path = write_run(yard(), sensor_document(pixels=8), samples_per_pixel=4)

    def run(core: str) -> tuple[dict[str, Any], np.ndarray]:
        monkeypatch.setenv(rust_core.CHOICE_VARIABLE, core)
        report = run_file(path, tmp_path / core)
        product = read_zarr(tmp_path / core / report.product)
        radiance = np.asarray(product["radiance"].read_block(slice(None), slice(None)))
        return product.provenance.to_dict(), radiance

    python, python_image = run("python")
    rust, rust_image = run("rust")
    assert python["extra"]["core"] == {"name": "python", "version": __version__}
    assert rust["extra"]["core"] == {"name": "rust", "version": __version__}
    assert python["input_documents_hash"] == rust["input_documents_hash"]
    # float32 radiance; the fields agree to 1e-12, far below its own rounding step.
    np.testing.assert_allclose(rust_image, python_image, rtol=1e-6, atol=0)


@pytest.mark.skipif(
    importlib.util.find_spec("orss_core") is None and os.environ.get("ORSS_REQUIRE_RUST") != "1",
    reason="orss-core is not installed (mise run setup with a Rust toolchain)",
)
def test_a_run_that_leaves_the_rust_loop_prints_one_line(
    monkeypatch: pytest.MonkeyPatch, write_run: RunWriter, tmp_path: Path
) -> None:
    """CR-4 (4): under ``ORSS_CORE=rust`` a run traced in Python says so in one line with the
    reason; under ``auto``, where Python is expected, and on a run the loop traces, nothing."""
    plate = {
        "geometry": {"type": "box", "size_m": [1, 1, 0.1]},
        "transform": {"translation_m": [0, 0, 0.5]},
        "material": "plate",
        "semantic_class": "car",
        "instance_id": 1,
    }
    scene = yard(plate={"type": "metal", "metal": "aluminium"})
    scene["objects"] = {"plate": plate}
    metal = write_run(scene, sensor_document(pixels=8), samples_per_pixel=4, name="metal")
    plain = write_run(yard(), sensor_document(pixels=8), samples_per_pixel=4, name="plain")

    def said(path: Path, core: str) -> list[str]:
        monkeypatch.setenv(rust_core.CHOICE_VARIABLE, core)
        report = run_file(path, tmp_path / f"{core}-{path.parent.name}")
        return [line for line in report.lines() if "Rust loop" in line]

    assert said(metal, "rust") == [
        "  ! Traced in Python: the Rust loop does not do glass or bare metal."
    ]
    assert said(metal, "auto") == []
    assert said(plain, "rust") == []
