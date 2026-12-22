"""WP-2.10b: a scene's provenance is credited and changes neither picture nor input hash."""

from pathlib import Path

import numpy as np
from tests.services.run.conftest import RunWriter, plate_scene

from orss.io import read_zarr
from orss.services.run import run_file
from orss.services.run.plan import plan_run
from orss.services.specs.crosscheck import load_run_bundle

PROVENANCE = {
    "source": "OpenStreetMap",
    "attribution": "© OpenStreetMap contributors",
    "licence": "ODbL 1.0",
    "licence_url": "https://opendatacommons.org/licenses/odbl/1-0/",
    "extract_time": "2026-01-01T00:00:00+00:00",
    "objects": {"plate": {"elements": ["w1"], "assumed": ["height"]}},
}


def test_provenance_changes_neither_the_picture_nor_the_input_hash_and_is_credited(
    write_run: RunWriter, tmp_path: Path
) -> None:
    hashes, pictures, reports = [], [], []
    for name, extra in (("plain", {}), ("credited", {"provenance": PROVENANCE})):
        path = write_run({**plate_scene(), **extra}, name=name)
        hashes.append(plan_run(load_run_bundle(path), path.parent).input_hash)
        report = run_file(path, tmp_path / f"out_{name}")
        reports.append(report)
        with read_zarr(report.output_dir / report.product) as product:
            pictures.append(np.asarray(product["radiance"][...]))
            assert product.provenance is not None
            data = product.provenance.extra.get("scene_data")
    assert hashes[0] == hashes[1]
    np.testing.assert_array_equal(pictures[0], pictures[1])
    assert data is not None
    assert data["licence"] == "ODbL 1.0"
    assert "objects" not in data
    text = (reports[1].output_dir / "ATTRIBUTION.md").read_text(encoding="utf-8")
    assert "© OpenStreetMap contributors" in text
    assert "ODbL 1.0 (https://opendatacommons.org/licenses/odbl/1-0/)" in text
