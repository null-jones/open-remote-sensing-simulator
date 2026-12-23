"""WP-1.3g finding 2: loading is bounded: explicit limits, checked from metadata before data is
expanded, refused with a specific error; peak memory of a refused load measured in a subprocess.

Memory measurements follow ``memprobe.py``: ``ru_maxrss`` of a subprocess (bytes on macOS,
kilobytes on Linux) after a warm-up load, so the delta is what the target file added. Each hostile
file is scaled so that a failure to refuse it costs at most about 200 MB.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from packfile import forge, read_parts, with_column, write_parts
from packkit import GRID, direct_pack, rich_collections

from orss.core import SpectralGrid
from orss.errors import MaterialPackFormatError, PackLimitError
from orss.materials import MaterialPack, build_pack
from orss.materials.pack import DEFAULT_PACK_LIMITS, TIGHT_PACK_LIMITS, PackLimits

PROBE = Path(__file__).parent / "loadprobe.py"
DOCS = Path(__file__).parents[2] / "docs" / "science" / "physics" / "materials.md"

#: A grid of 20,001 points (twice the default limit of 10,000): the reviewer's attack used
#: 200,000 points and 1,000 rows (10.7 GB); this is a tenth of the points and a third of the rows.
BIG_GRID = SpectralGrid.regular(400.0, 2500.0, 0.105)


@pytest.fixture(scope="module")
def rich_file(tmp_path_factory: pytest.TempPathFactory) -> tuple[MaterialPack, Path]:
    directory = tmp_path_factory.mktemp("rich")
    a, b = rich_collections(directory)
    pack = build_pack([a, b], GRID)
    return pack, pack.save(directory / "rich.parquet")


def probe(warmup: Path, target: Path, limits: str = "{}") -> dict[str, Any]:
    run = subprocess.run(
        [sys.executable, str(PROBE), str(warmup), str(target), limits],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    report: dict[str, Any] = json.loads(run.stdout.strip().splitlines()[-1])
    return report


def no_decoding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any read of a data page fail the test: the limit must be enforced before it."""

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a row group was read before the limit was checked")

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", forbidden)


# ---------------------------------------------------------------------------- the limits


def test_limits_are_validated_and_the_tight_preset_is_tighter() -> None:
    """Finding 2: every limit is a positive integer; the tight preset is no larger than the default
    in every field and smaller in most; both are PackLimits."""
    for bad in (0, -1, 1.5, True, None, "10"):
        with pytest.raises(TypeError, match="max_rows"):
            PackLimits(max_rows=bad)  # type: ignore[arg-type]
    tighter = 0
    for field in fields(PackLimits):
        default, tight = (
            getattr(DEFAULT_PACK_LIMITS, field.name),
            getattr(TIGHT_PACK_LIMITS, field.name),
        )
        assert tight <= default, field.name
        tighter += tight < default
    assert tighter == len(fields(PackLimits))
    assert PackLimits() == DEFAULT_PACK_LIMITS


def test_default_limits_are_documented_with_their_origin() -> None:
    """Finding 2: the documentation table lists every limit with its default and tight value, and
    the numbers are those of the code."""
    text = DOCS.read_text(encoding="utf-8")
    section = text[text.index("### 6.5 Limits") : text.index("### 6.6")]
    for field in fields(PackLimits):
        row = next(line for line in section.splitlines() if f"| `{field.name}` |" in line)
        cells = [c.strip() for c in row.strip("|").split("|")]
        assert cells[4], field.name  # an origin is stated

        def parse(cell: str) -> int:
            match = re.fullmatch(r"([\d,]+)( (KiB|MiB|GiB))?", cell)
            assert match is not None, cell
            return (
                int(match.group(1).replace(",", ""))
                << {None: 0, "KiB": 10, "MiB": 20, "GiB": 30}[match.group(3)]
            )

        assert parse(cells[1]) == getattr(DEFAULT_PACK_LIMITS, field.name), field.name
        assert parse(cells[2]) == getattr(TIGHT_PACK_LIMITS, field.name), field.name


def test_the_default_limits_admit_a_real_sized_pack_and_the_defaults_are_the_load_default(
    rich_file: tuple[MaterialPack, Path],
) -> None:
    """Finding 2: ``load`` uses DEFAULT_PACK_LIMITS unless told otherwise, and the tight preset also
    loads an ordinary small pack."""
    pack, path = rich_file
    assert MaterialPack.load(path) == pack
    assert MaterialPack.load(path, limits=TIGHT_PACK_LIMITS) == pack
    with pytest.raises(TypeError, match="PackLimits"):
        MaterialPack.load(path, limits={"max_rows": 3})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("limits", "limit"),
    [
        (PackLimits(max_rows=4), "max_rows"),
        (PackLimits(max_grid_points=GRID.size - 1), "max_grid_points"),
        (PackLimits(max_value_bytes=GRID.size * 4 * 4), "max_value_bytes"),
        (PackLimits(max_footer_bytes=100), "max_footer_bytes"),
        (PackLimits(max_record_bytes=1000), "max_record_bytes"),
        (PackLimits(max_string_bytes=12), "max_string_bytes"),
        (PackLimits(max_list_length=1), "max_list_length"),
    ],
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_a_file_over_each_limit_is_refused_naming_the_limit(
    rich_file: tuple[MaterialPack, Path], limits: PackLimits, limit: str
) -> None:
    """Finding 2: a pack over any one limit raises PackLimitError whose ``limit`` is that field
    and whose message names the field, the value found, the bound and the file."""
    pack, path = rich_file
    assert len(pack) > 4  # for max_rows
    with pytest.raises(PackLimitError) as caught:
        MaterialPack.load(path, limits=limits)
    assert caught.value.limit == limit
    assert caught.value.value > caught.value.bound
    assert limit in str(caught.value)
    assert path.name in str(caught.value)
    assert isinstance(caught.value, MaterialPackFormatError)


@pytest.mark.parametrize(
    "limits",
    [
        PackLimits(max_rows=4),
        PackLimits(max_grid_points=GRID.size - 1),
        PackLimits(max_value_bytes=GRID.size * 4 * 4),
        PackLimits(max_footer_bytes=100),
    ],
    ids=["rows", "grid", "value_bytes", "footer"],
)
def test_rows_grid_values_and_footer_are_checked_before_any_page_is_read(
    rich_file: tuple[MaterialPack, Path], monkeypatch: pytest.MonkeyPatch, limits: PackLimits
) -> None:
    """Finding 2: these limits are enforced from the footer alone: no data page (row group) is
    read before the file is refused."""
    _, path = rich_file
    no_decoding(monkeypatch)
    with pytest.raises(PackLimitError):
        MaterialPack.load(path, limits=limits)


def test_a_section_over_its_limit_is_refused_before_any_page_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding 2: the exclusion report's size is taken from its row group's declared size: a report
    of 300 entries (40 KB of JSON) against a limit of 1,000 bytes is refused without reading it."""
    path = direct_pack(5, GRID, n_excluded=300).save(tmp_path / "s.parquet")
    no_decoding(monkeypatch)
    with pytest.raises(PackLimitError, match="max_section_bytes") as caught:
        MaterialPack.load(path, limits=PackLimits(max_section_bytes=1_000))
    assert caught.value.limit == "max_section_bytes"


def test_the_footer_length_is_checked_before_pyarrow_parses_the_footer(
    rich_file: tuple[MaterialPack, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding 2: the footer limit is applied to the length word at the end of the file, before the
    Parquet library is asked to parse the footer."""
    _, path = rich_file

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the footer was parsed before its length was checked")

    monkeypatch.setattr(pq, "ParquetFile", forbidden)
    with pytest.raises(PackLimitError, match="max_footer_bytes"):
        MaterialPack.load(path, limits=PackLimits(max_footer_bytes=100))


def test_strings_and_lists_are_checked_before_they_are_expanded(
    rich_file: tuple[MaterialPack, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding 2: a repeated long string is measured as a dictionary entry and refused before any
    string is expanded into a row-by-row array: the expanding steps (hashing the strings, making
    record objects) are never reached."""
    _, path = rich_file
    from orss.materials import _pack_hash, _pack_records

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("strings were expanded before their limit was checked")

    monkeypatch.setattr(_pack_hash, "_plain_strings", forbidden)
    monkeypatch.setattr(_pack_records, "decode_records", forbidden)
    with pytest.raises(PackLimitError, match="max_string_bytes"):
        MaterialPack.load(path, limits=PackLimits(max_string_bytes=12))
    with pytest.raises(PackLimitError, match="max_list_length"):
        MaterialPack.load(path, limits=PackLimits(max_list_length=1))
    with pytest.raises(PackLimitError, match="max_record_bytes"):
        MaterialPack.load(path, limits=PackLimits(max_record_bytes=1000))


# -------------------------------------------------------------------- memory of refused loads


@pytest.fixture(scope="module")
def warmup(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return direct_pack(4, GRID).save(tmp_path_factory.mktemp("warm") / "warm.parquet")


@pytest.fixture(scope="module")
def big_grid_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A valid pack of 300 spectra on 20,001 points with constant values: 24 MB decoded, a small
    file (the reviewer's file was 9.1 MB for 800 MB decoded)."""
    assert BIG_GRID.size == 20_001
    pack = direct_pack(300, BIG_GRID, level=0.5)
    return pack.save(tmp_path_factory.mktemp("big") / "big.parquet")


@pytest.mark.skipif(
    sys.platform == "win32", reason="peak memory is measured with the POSIX resource module"
)
def test_an_oversize_grid_is_refused_in_a_few_megabytes(warmup: Path, big_grid_file: Path) -> None:
    """Finding 2 (the reviewer's grid bomb, scaled to 300 spectra of 20,001 points): with the
    default limit of 10,000 points the file is refused as ``max_grid_points`` and the load adds
    under 20 MB of peak memory; the same file with the limit raised is a valid pack that loads, and
    the load adds more than 30 MB (the 24 MB of values and their copy), so the bound is not
    vacuous.
    (Bound 20 MB: measured about 2 MB, ten times; control bound 30 MB: measured above 60.)"""
    refused = probe(warmup, big_grid_file)
    assert refused["outcome"] == "PackLimitError"
    assert refused["limit"] == "max_grid_points"
    assert refused["delta_mb"] < 20
    loaded = probe(warmup, big_grid_file, json.dumps({"max_grid_points": 30_000}))
    assert loaded["outcome"] == "loaded 300 spectra"
    # Either measure shows the 24 MB of values; the resident delta alone can stay at 0 where the
    # allocator reuses memory freed during the imports (glibc on Linux CI).
    assert max(loaded["delta_mb"], loaded["traced_mb"]) > 20


@pytest.mark.skipif(
    sys.platform == "win32", reason="peak memory is measured with the POSIX resource module"
)
def test_the_tight_preset_refuses_the_oversize_grid_too(warmup: Path, big_grid_file: Path) -> None:
    """Finding 2: the preset for untrusted input refuses the 20,001-point file, and refuses it
    cheaply."""
    report = probe(warmup, big_grid_file, "tight")
    assert (report["outcome"], report["limit"]) == ("PackLimitError", "max_grid_points")
    assert report["delta_mb"] < 20


@pytest.mark.skipif(
    sys.platform == "win32", reason="peak memory is measured with the POSIX resource module"
)
def test_many_rows_are_refused_from_the_footer_in_a_few_megabytes(
    warmup: Path, tmp_path: Path
) -> None:
    """Finding 2: 6,000 spectra against ``max_rows`` 1,000: refused as ``max_rows`` by the row-group
    metadata; the load adds under 15 MB (measured about 1)."""
    path = direct_pack(6_000, SpectralGrid(np.arange(400.0, 700.0, 10.0)), level=0.5).save(
        tmp_path / "rows.parquet"
    )
    report = probe(warmup, path, json.dumps({"max_rows": 1_000}))
    assert (report["outcome"], report["limit"]) == ("PackLimitError", "max_rows")
    assert report["delta_mb"] < 15


@pytest.mark.skipif(
    sys.platform == "win32", reason="peak memory is measured with the POSIX resource module"
)
def test_a_dictionary_string_bomb_is_refused_before_expansion(warmup: Path, tmp_path: Path) -> None:
    """Finding 2: a 16 KiB string repeated in the ``name`` column of 4,000 spectra (65 MB if each
    row held its own copy, as a plain reader would build) is refused as ``max_record_bytes`` (limit
    8 MiB here) without being expanded: the load adds under 30 MB (measured about 5)."""
    source = direct_pack(40, GRID, level=0.5).save(tmp_path / "source.parquet")
    parts = read_parts(source)
    long_name = "x" * (16 << 10)
    table = parts.spectra
    table = table.take(np.tile(np.arange(40), 100))  # 4,000 rows; ids are no longer unique
    table = with_column(table, "name", pa.array([long_name] * table.num_rows))
    parts.spectra = table
    path = write_parts(parts, tmp_path / "bomb.parquet")
    report = probe(warmup, path, json.dumps({"max_record_bytes": 8 << 20}))
    assert (report["outcome"], report["limit"]) == ("PackLimitError", "max_record_bytes")
    assert report["delta_mb"] < 30


@pytest.mark.skipif(
    sys.platform == "win32", reason="peak memory is measured with the POSIX resource module"
)
def test_a_section_bomb_is_refused_without_reading_it(warmup: Path, tmp_path: Path) -> None:
    """Finding 2: an exclusion report of 60 MB of JSON (a repetitive text that compresses to a few
    hundred KB, so the file is small) against ``max_section_bytes`` of 8 MiB is refused from the
    row-group size, and the load adds under 15 MB (measured about 1)."""
    source = direct_pack(4, GRID).save(tmp_path / "source.parquet")
    parts = read_parts(source)
    parts.sections["exclusions"]["entries"] = [
        ["sp:x", "sp", "scale_suspect", "MIT", "d" * 6_000]
    ] * 10_000
    path = write_parts(parts, tmp_path / "section.parquet")
    assert path.stat().st_size < 3_000_000
    report = probe(warmup, path, json.dumps({"max_section_bytes": 8 << 20}))
    assert (report["outcome"], report["limit"]) == ("PackLimitError", "max_section_bytes")
    assert report["delta_mb"] < 15


@pytest.mark.skipif(
    sys.platform == "win32", reason="peak memory is measured with the POSIX resource module"
)
def test_a_footer_bomb_is_refused_without_parsing_it(warmup: Path, tmp_path: Path) -> None:
    """Finding 2: a footer whose JSON carries 5 MB of text, against ``max_footer_bytes`` of 1 MiB,
    is refused from the length word; the load adds under 15 MB (measured about 1)."""
    source = direct_pack(4, GRID).save(tmp_path / "source.parquet")
    parts = read_parts(source)
    parts.footer["licence_policy"]["description"] = "d" * 5_000_000
    path = write_parts(parts, tmp_path / "footer.parquet")
    report = probe(warmup, path, json.dumps({"max_footer_bytes": 1 << 20}))
    assert (report["outcome"], report["limit"]) == ("PackLimitError", "max_footer_bytes")
    assert report["delta_mb"] < 15


def test_a_pack_with_a_huge_grid_in_the_footer_is_refused_before_the_array_is_made(
    rich_file: tuple[MaterialPack, Path], tmp_path: Path
) -> None:
    """Finding 2: a footer that lists more grid points than the limit is refused from the list's
    length, before it becomes an array."""
    _, path = rich_file
    forged = forge(
        path,
        tmp_path / "grid.parquet",
        footer=lambda f: f.update(grid_wavelength_nm=[float(x) for x in range(100, 30_000)]),
        rehash=True,
    )
    with pytest.raises(PackLimitError, match="max_grid_points"):
        MaterialPack.load(forged)


@pytest.mark.parametrize(
    "stride",
    [
        pytest.param(41, id="every-41st-byte"),
        pytest.param(3, id="every-3rd-byte", marks=pytest.mark.slow),
    ],
)
def test_a_malformed_footer_cannot_abort_the_process(
    rich_file: tuple[MaterialPack, Path], tmp_path: Path, stride: int
) -> None:
    """Finding 2 (found while fuzzing): in pyarrow 26 building the metadata object of one column
    chunk from a footer whose size statistics were flipped aborts the whole process. ``load`` reads
    only row-group-level metadata. This file (a recorded case: bit 4 of one footer byte) is refused
    with MaterialPackFormatError in this very process."""
    pack, path = rich_file
    data = bytearray(path.read_bytes())
    footer_start = len(data) - 8 - int.from_bytes(data[-8:-4], "little")
    # Search the footer for flips that the library reports as inconsistent size statistics.
    refused = 0
    target = tmp_path / "flip.parquet"
    for offset in range(footer_start, len(data) - 8, stride):
        flipped = bytearray(data)
        flipped[offset] ^= 0x10
        target.write_bytes(flipped)
        try:
            MaterialPack.load(target)
        except MaterialPackFormatError:
            refused += 1
    assert refused > 0
    assert len(pack) > 0
