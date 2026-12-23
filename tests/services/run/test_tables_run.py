"""WP-2.11d: the same objects as a table and as a list give the same picture and labels."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from tests.services.run.conftest import RunWriter, files_of, plate_scene, sensor_document

from orss.services.run import run_file

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

ROWS = "id,choice,x_m,y_m,heading_deg\na,crate,-2.5,1,30\nb,crate,2,-1.5,-45\n"
CRATE = {"type": "box", "size_m": [2.0, 1.0, 1.0]}


def test_the_table_and_the_list_render_the_same_bytes(write_run: RunWriter, tmp_path: Path) -> None:
    listed: dict[str, Any] = plate_scene()
    listed["objects"] = {
        f"yard-{ident}": {
            "geometry": copy.deepcopy(
                CRATE
            ),  # written twice by the same object, YAML would alias it
            "transform": {"translation_m": [x, y, 0.5], "rotation_deg": [0, 0, heading]},
            "material": "grey",
            "semantic_class": "crate",
            "instance_id": number,
        }
        for number, (ident, x, y, heading) in enumerate(
            (("a", -2.5, 1, 30), ("b", 2, -1.5, -45)), start=1
        )
    }
    tabled: dict[str, Any] = plate_scene()
    tabled["scatter"] = {
        "yard": {
            "layout": {
                "type": "table",
                "path": "yard.csv",
                "sha256": hashlib.sha256(ROWS.encode()).hexdigest(),
            },
            "choices": [
                {
                    "name": "crate",
                    "geometry": copy.deepcopy(CRATE),
                    "material": "grey",
                    "semantic_class": "crate",
                }
            ],
        }
    }
    outputs, hashes = {}, {}
    for name, scene in (("listed", listed), ("tabled", tabled)):
        path = write_run(
            scene,
            sensor_document(pixels=16),
            name=name,
            outputs=["radiance", "instance_mask", "class_mask"],
        )
        (path.parent / "yard.csv").write_bytes(ROWS.encode())
        out = tmp_path / f"{name}-out"
        run_file(path, out)
        hashes[name] = json.loads((out / "summary.json").read_text())["input_documents_hash"]
        outputs[name] = files_of(out)
    # Only the hash of the input documents differs, in the two records that hold it.
    second = {
        n: d.replace(hashes["tabled"].encode(), hashes["listed"].encode())
        for n, d in outputs["tabled"].items()
    }
    assert outputs["listed"] == second
    assert hashes["listed"] != hashes["tabled"]
    for layer in ("radiance", "instance_mask", "class_mask"):
        assert any(n.startswith(f"product.zarr/{layer}/c/") for n in second), layer
    ids = zarr.open_group(tmp_path / "tabled-out" / "product.zarr", mode="r")["instance_mask"]
    assert set(np.unique(np.asarray(ids))) == {0, 1, 2}  # the ground and both crates are seen
