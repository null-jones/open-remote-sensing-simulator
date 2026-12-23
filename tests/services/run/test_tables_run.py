"""WP-2.11d: the same objects as a table and as a list give the same picture and labels."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import pytest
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
    outputs = {}
    for name, scene in (("listed", listed), ("tabled", tabled)):
        path = write_run(scene, sensor_document(pixels=16), name=name)
        (path.parent / "yard.csv").write_bytes(ROWS.encode())
        run_file(path, tmp_path / f"{name}-out")
        outputs[name] = files_of(tmp_path / f"{name}-out")
    first, second = outputs["listed"], outputs["tabled"]
    assert list(first) == list(second)
    # Everything but the records of which documents made it: the image, the masks, the names.
    records = {n for n in first if first[n] != second[n]}
    assert all(n.endswith((".json", ".yaml", ".hdr")) for n in records), records
    data = [n for n in first if n not in records]
    assert any("radiance" in n for n in data), data
    assert any("instance" in n for n in data), data
