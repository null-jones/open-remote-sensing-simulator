"""WP-1.3i item 1(a) end to end: the reader exposes ``measurement_light_source`` and the pack
builder applies the sunlit water-band rule from it (and from the geometry where it is absent)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
from synthetic import make_footer, make_row, write_collection
from test_preparation_fixes import curve

from orss.core import SpectralGrid
from orss.materials import ProcessingOptions, build_pack, open_collection

AXIS = [350.0 + i for i in range(2151)]  # 350 to 2500 nm, 1 nm
BANDS = [(1340.0, 1450.0), (1790.0, 1970.0)]


def rows(geometries: list[str]) -> list[dict]:
    values = [float(v) for v in curve(AXIS)]
    return [
        make_row(i, id=f"sb:s{i}", collection="sb", geometry=g, wavelengths=AXIS, values=values)
        for i, g in enumerate(geometries)
    ]


def write(tmp_path: Path, geometries: list[str], sources: list[str | None] | None) -> Path:
    extra = {}
    footer = make_footer(id="sb")
    if sources is not None:
        extra["measurement_light_source"] = pa.array(sources, pa.string())
        footer["extensions"] = ["measurement"]
    return write_collection(
        tmp_path / "sb.parquet", rows(geometries), footer=footer, extra_columns=extra
    )


def band_marks(record) -> list[tuple[float, float]]:  # type: ignore[no-untyped-def]
    return [(lo, hi) for lo, hi, why in record.missing_ranges_nm if why == "opaque_atmosphere"]


def test_the_reader_exposes_the_light_source(tmp_path: Path) -> None:
    """Item 1a: ``SourceRow.measurement_light_source`` is the stored text; None when the column
    is absent or null."""
    path = write(tmp_path, ["biconical"] * 3, ["sun", "lamp", None])
    got = [r.measurement_light_source for r in open_collection(path).rows()]
    assert got == ["sun", "lamp", None]
    (tmp_path / "none").mkdir()
    path = write(tmp_path / "none", ["biconical"], None)
    assert [r.measurement_light_source for r in open_collection(path).rows()] == [None]


def test_a_built_pack_marks_the_bands_of_sunlit_spectra_only(tmp_path: Path) -> None:
    """Item 1a: sun -> bands marked; lamp -> none; the stored source wins over the geometry (a
    ``hemispherical_conical`` row measured with a lamp is untouched, a ``biconical`` one in the
    sun is marked); not stated: the geometry decides (``hemispherical_conical`` yes,
    ``biconical`` no)."""
    geometries = [
        "hemispherical_conical",
        "hemispherical_conical",
        "biconical",
        "hemispherical_conical",
        "biconical",
    ]
    path = write(tmp_path, geometries, ["sun", "lamp", "sun", None, None])
    grid = SpectralGrid.regular(400.0, 2500.0, 5.0)
    pack = build_pack([path], grid)
    marks = {r.original_id: band_marks(r) for r in pack.records}
    assert marks == {
        "orig0": BANDS,
        "orig1": [],
        "orig2": BANDS,
        "orig3": BANDS,
        "orig4": [],
    }
    sunlit = pack.get("sb:s0")
    values = sunlit.values
    assert all(bool(np.isnan(values[int((g - 400.0) / 5.0)])) for g in (1400.0, 1900.0))


def test_the_rule_can_be_turned_off_in_the_build(tmp_path: Path) -> None:
    """Item 1a: ``ProcessingOptions(sunlit_water_bands_nm=())`` leaves the sunlit spectrum whole,
    and the option is recorded in the pack."""
    path = write(tmp_path, ["hemispherical_conical"], ["sun"])
    options = ProcessingOptions(sunlit_water_bands_nm=())
    pack = build_pack([path], SpectralGrid.regular(400.0, 2500.0, 5.0), processing=options)
    assert band_marks(pack.records[0]) == []
    assert pack.metadata["processing"]["sunlit_water_bands_nm"] == []
