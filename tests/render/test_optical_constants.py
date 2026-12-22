"""The refractiveindex.info reader and the built-in glass (WP-1.15a), on files written here."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from orss.errors import LimitExceededError, RenderError, UnsafePathError
from orss.render.optical_constants import (
    MAX_FILE_BYTES,
    SODA_LIME_GLASS,
    load_optical_constants,
    parse_optical_constants,
)

TABLE = """
REFERENCES: |
    A test table,
    made up.
COMMENTS: "not data"
CONDITIONS:
    temperature: 293
DATA:
  - type: tabulated nk
    data: |
        0.4 1.0 5.0
        0.8 3.0 9.0
        2.5 2.0 20.0
"""

SPLIT = """
DATA:
  - type: formula 5
    wavelength_range: 0.31 4.6
    coefficients: 1.5 -0.003 2 0.004 -2
  - type: tabulated k
    data: |
        0.31 1e-7
        4.6 3e-7
"""


def test_table_is_read_and_interpolated() -> None:
    c = parse_optical_constants(TABLE, name="t", licence="CC0-1.0")
    n, k = c.evaluate([300.0, 400.0, 600.0, 2500.0, 2600.0])
    assert n[1:4] == pytest.approx([1.0, 2.0, 2.0], abs=1e-12)
    assert k[1:4] == pytest.approx([5.0, 7.0, 20.0], abs=1e-12)
    assert np.isnan(n[[0, 4]]).all()
    assert np.isnan(k[[0, 4]]).all()
    assert c.source == "A test table, made up."
    assert c.licence == "CC0-1.0"
    assert c.name == "t"


def test_formula_with_tabulated_k() -> None:
    c = parse_optical_constants(SPLIT, name="s")
    n, k = c.evaluate([300.0, 1000.0])
    assert n[1] == pytest.approx(1.5 - 0.003 + 0.004, abs=1e-12)
    assert np.isnan(n[0])
    assert k[1] == pytest.approx(1e-7 + 2e-7 * (1.0 - 0.31) / 4.29, rel=1e-12, abs=0)


def test_separate_n_and_k_blocks_and_old_range_key() -> None:
    text = (
        "DATA:\n- type: tabulated n\n  data: |\n    0.5 2.0\n    1.0 2.0\n"
        "- type: tabulated k\n  data: |\n    0.5 0\n    1.0 0\n"
    )
    assert parse_optical_constants(text, name="x").evaluate(700.0)[0] == pytest.approx(2.0)
    old = "DATA:\n- type: formula 5\n  range: 0.3 2.0\n  coefficients: 1.4\n"
    n, k = parse_optical_constants(old, name="x", transparent=True).evaluate(1000.0)
    assert (float(n), float(k)) == (1.4, 0.0)
    with pytest.raises(RenderError, match="has no k"):
        parse_optical_constants(old, name="x")


def test_built_in_glass_is_rubin_without_absorption() -> None:
    n, k = SODA_LIME_GLASS.evaluate([300.0, 500.0, 2000.0])
    assert np.isnan(n[0])
    assert n[1] == pytest.approx(1.5130 - 0.003169 * 0.25 + 0.003962 * 4, abs=1e-12)
    assert n[2] == pytest.approx(1.5130 - 0.003169 * 4 + 0.003962 / 4, abs=1e-12)
    assert k[1:].tolist() == [0.0, 0.0]
    assert "Rubin" in SODA_LIME_GLASS.source


def _block(body: str) -> str:
    return f"DATA:\n- type: tabulated nk\n  data: |\n    {body}\n"


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("DATA: []", "DATA"),
        ("- 1", "DATA"),
        ("DATA: [1]", "type"),
        ("DATA:\n- type: formula 2\n", "is not read"),
        ("DATA:\n- type: tabulated nk\n", "needs 'data'"),
        (_block("0.4 1"), "needs 3 numbers"),
        (_block("0.4 one 1"), "not a number"),
        (_block("0.4 nan 1"), "finite"),
        (_block("0.4 __import__('os') 1"), "not a number"),
        (_block("0.4 0 1"), "positive"),
        (_block("0.4 1 -1"), "negative"),
        (_block("0.4 1 1\n    0.4 1 1"), "strictly increasing"),
        ("DATA:\n- type: tabulated k\n  data: |\n    1 0\n", "no n"),
        ("DATA:\n- type: formula 5\n  coefficients: 1\n", "wavelength_range"),
        ("DATA:\n- type: formula 5\n  range: 2 1\n  coefficients: 1\n", "increasing"),
        ("DATA:\n- type: formula 5\n  range: 1 2\n  coefficients: 1 2\n", "odd number"),
        (
            _block("0.4 1 1") + "- type: tabulated n\n  data: |\n    1 1\n",
            "given twice",
        ),
        ("a: &x 1\nb: *x\n", "anchors"),
        ("DATA: !!python/name:os.system\n", "tags"),
        ("[" * 20 + "]" * 20, "nested"),
        ("DATA: [" + "1," * 20_000 + "]", "too many"),
        ("DATA: [unclosed", "not valid YAML"),
        ("x" * (MAX_FILE_BYTES + 1), "larger than"),
    ],
)
def test_bad_files_are_refused_with_a_reason(text: str, why: str) -> None:
    with pytest.raises(RenderError, match=why):
        parse_optical_constants(text, name="bad")


def test_files(tmp_path: Path) -> None:
    path = tmp_path / "metal.yml"
    path.write_text(TABLE)
    assert load_optical_constants(path).name == "metal"
    path.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(RenderError, match="UTF-8"):
        load_optical_constants(path)
    path.write_bytes(b" " * (MAX_FILE_BYTES + 1))
    with pytest.raises(LimitExceededError):
        load_optical_constants(path)
    link = tmp_path / "link.yml"
    link.symlink_to(path)
    with pytest.raises(UnsafePathError):
        load_optical_constants(link)
