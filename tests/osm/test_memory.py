"""WP-2.10a-1 criterion 4: memory per element.

A generated file of nodes and ways is read under ``tracemalloc``. The peak (the Python heap,
which holds everything the readers build) is bounded per element; the JSON reader also holds
the file's bytes once, which are subtracted.
"""

import json
import tracemalloc
from pathlib import Path

import pytest

from orss.osm import read_osm

PEAK_BYTES_PER_ELEMENT = 800
"""A node is an object, an id, two floats and a dictionary slot (about 250 bytes); a way adds
its reference tuple. 800 leaves room for dictionary growth, which briefly holds two tables."""


def _write(path: Path, elements: int, fmt: str) -> None:
    """Nine nodes to one way of ten references, all made up."""
    nodes = elements * 9 // 10
    ways = elements - nodes
    with path.open("w", encoding="utf-8") as out:
        out.write('<osm version="0.6">\n' if fmt == "xml" else '{"elements": [\n')
        for i in range(1, nodes + 1):
            lat, lon = 10 + i * 1e-7, 20 - i * 1e-7
            if fmt == "xml":
                out.write(f'<node id="{i}" version="2" lat="{lat:.7f}" lon="{lon:.7f}"/>\n')
            else:
                out.write(
                    f'{{"type":"node","id":{i},"version":2,"lat":{lat:.7f},"lon":{lon:.7f}}},\n'
                )
        for w in range(ways):
            refs = [1 + (w * 9 + k) % nodes for k in range(10)]
            if fmt == "xml":
                body = "".join(f'<nd ref="{r}"/>' for r in refs)
                out.write(
                    f'<way id="{w + 1}" version="2">{body}<tag k="building" v="yes"/></way>\n'
                )
            else:
                way = {
                    "type": "way",
                    "version": 2,
                    "id": w + 1,
                    "nodes": refs,
                    "tags": {"building": "yes"},
                }
                out.write(json.dumps(way) + (",\n" if w < ways - 1 else "\n"))
        out.write("</osm>\n" if fmt == "xml" else "]}\n")


def _peak_per_element(path: Path, elements: int, fmt: str) -> float:
    tracemalloc.start()
    try:
        extract = read_osm(path)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(extract.nodes) + len(extract.ways) == elements
    assert extract.incomplete_way_ids == ()
    held = path.stat().st_size if fmt == "json" else 0
    return (peak - held) / elements


@pytest.mark.parametrize("fmt", ["xml", "json"])
@pytest.mark.parametrize("elements", [5_000, pytest.param(200_000, marks=pytest.mark.exhaustive)])
def test_criterion_4_peak_memory_per_element_is_bounded(
    tmp_path: Path, elements: int, fmt: str
) -> None:
    path = tmp_path / f"big.{fmt}"
    _write(path, elements, fmt)
    assert _peak_per_element(path, elements, fmt) < PEAK_BYTES_PER_ELEMENT
