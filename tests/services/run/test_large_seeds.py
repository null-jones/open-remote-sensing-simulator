"""WP-2.17i point 9 (tests named wp217i): every seed a document accepts is written into the
product. A seed above 2**53 - 1 used to fail the run after it had rendered."""

from pathlib import Path

import pytest
from tests.services.run.conftest import RunWriter, plate_scene, sensor_document

from orss.io import read_zarr
from orss.services.run import run_file

SEEDS = [2**53 - 1, 2**53, 2**63 - 1]
LARGEST = 2**63 - 1


@pytest.mark.parametrize("seed", SEEDS)
def test_wp217i_a_large_seed_is_written_to_the_product_and_read_back(
    seed: int, write_run: RunWriter, tmp_path: Path
) -> None:
    # the other seeds that reach a product: the scene's build and the detector's pattern
    build = {
        "map_file": "maps/a.osm",
        "map_sha256": "0" * 64,
        "bbox_deg": [0.0, 0.0, 0.01, 0.01],
        "seed": seed,
        "builder": "a test",
        "models": "none",
    }
    provenance = {"source": "a test", "attribution": "a test", "licence": "none", "build": build}
    detector = {"integration_time_s": 0.001, "prnu_relative_std": 0.01, "pattern_seed": LARGEST}
    path = write_run(
        {**plate_scene(), "provenance": provenance},
        sensor_document(detector=detector),
        seed=seed,
    )
    report = run_file(path, tmp_path / "out")
    with read_zarr(report.output_dir / report.product) as product:
        assert product.provenance is not None
        assert product.provenance.seed == seed
        extra = product.provenance.extra
        written = [extra["renderer"]["settings"]["seed"], extra["scene_data"]["build"]["seed"]]
    assert [int(w) for w in written] == [seed, seed]
    # a number where a number is exact, as products of before have it
    assert [type(w) for w in written] == [int if seed < 2**53 else str] * 2
