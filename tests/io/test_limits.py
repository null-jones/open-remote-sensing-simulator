"""Read limits (WP-1.7 AC4)."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from orss.errors import CorruptProductError, InvalidProductError, LimitExceededError
from orss.io import DEFAULT_READ_LIMITS, ReadLimits
from orss.io.limits import check_layer_size

FIELDS = [f.name for f in dataclasses.fields(ReadLimits)]


def test_defaults_are_the_documented_values() -> None:
    """WP-1.7 AC4: default limits are the documented ones."""
    d = DEFAULT_READ_LIMITS
    assert (d.max_rows, d.max_cols, d.max_bands, d.max_layers) == (65_536, 65_536, 4_096, 256)
    assert d.max_layer_bytes == 32 * 2**30
    assert d.max_header_bytes == 2**20
    assert d.max_metadata_bytes == 16 * 2**20
    assert d.max_total_metadata_bytes == 32 * 2**20
    assert d.max_chunk_bytes == 256 * 2**20
    assert d.max_files == 200_000
    assert ReadLimits() == DEFAULT_READ_LIMITS


@pytest.mark.parametrize("name", FIELDS)
def test_override_by_keyword_only(name: str) -> None:
    """WP-1.7 AC4: limits are overridden only by constructing ReadLimits with keywords."""
    assert getattr(ReadLimits(**{name: 7}), name) == 7
    with pytest.raises(TypeError):
        ReadLimits(5)  # type: ignore[misc]


def test_limits_are_frozen() -> None:
    """WP-1.7 AC4: a ReadLimits (including the shared default) cannot be mutated."""
    with pytest.raises(dataclasses.FrozenInstanceError):
        DEFAULT_READ_LIMITS.max_rows = 1  # type: ignore[misc]


@pytest.mark.parametrize("name", FIELDS)
@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "5", None, 2.0])
def test_invalid_limit_values_rejected(name: str, bad: Any) -> None:
    """WP-1.7 AC4: zero, negative, non-int (including bool) limits are rejected."""
    with pytest.raises(InvalidProductError, match=name):
        ReadLimits(**{name: bad})


def test_limit_of_one_is_accepted() -> None:
    """WP-1.7 AC4: 1 is the smallest valid limit."""
    assert ReadLimits(max_rows=1).max_rows == 1


@pytest.mark.parametrize(
    ("axis", "limit_name"), [(0, "max_rows"), (1, "max_cols"), (2, "max_bands")]
)
def test_dimension_limit_exact_boundary(axis: int, limit_name: str) -> None:
    """WP-1.7 AC4: a dimension equal to its limit is accepted; one more is rejected."""
    limits = ReadLimits(**{limit_name: 10})
    ok = [1, 1, 1]
    ok[axis] = 10
    assert check_layer_size(tuple(ok), 1, limits, "x") == 10
    bad = [1, 1, 1]
    bad[axis] = 11
    with pytest.raises(LimitExceededError, match=limit_name.removeprefix("max_")):
        check_layer_size(tuple(bad), 1, limits, "x")


def test_two_dimensional_shape_ignores_band_limit() -> None:
    """WP-1.7 AC4: a 2-D layer has no band axis to check."""
    assert check_layer_size((3, 4), 2, ReadLimits(max_bands=1), "x") == 24


def test_byte_limit_exact_boundary() -> None:
    """WP-1.7 AC4: a layer of exactly max_layer_bytes is accepted; one byte more is rejected."""
    limits = ReadLimits(max_layer_bytes=240)
    assert check_layer_size((2, 3, 5), 8, limits, "x") == 240
    with pytest.raises(LimitExceededError, match="per-layer limit"):
        check_layer_size((2, 3, 5), 9, limits, "x")
    with pytest.raises(LimitExceededError):
        check_layer_size((2, 3, 6), 8, limits, "x")


def test_astronomical_sizes_cannot_overflow() -> None:
    """WP-1.7 AC4: sizes whose product exceeds 2**64 are compared as Python ints and rejected,
    not wrapped."""
    huge = ReadLimits(max_rows=10**30, max_cols=10**30, max_bands=10**30, max_layer_bytes=10**30)
    with pytest.raises(LimitExceededError):
        check_layer_size((2**40, 2**40, 2**40), 8, huge, "x")
    with pytest.raises(LimitExceededError):
        check_layer_size((2**63, 2**63), 8, ReadLimits(), "x")


@pytest.mark.parametrize("shape", [(-1, 4, 1), (4, -1), (4, 4, -3), (-5, -5, 1)])
def test_negative_declared_size_rejected(shape: tuple[int, ...]) -> None:
    """WP-1.7 AC4: a negative declared dimension is rejected (never produces a small or
    negative byte count that passes)."""
    with pytest.raises(CorruptProductError):
        check_layer_size(shape, 4, ReadLimits(), "x")


@pytest.mark.parametrize("itemsize", [0, -4])
def test_bad_item_size_rejected(itemsize: int) -> None:
    """WP-1.7 AC4: a zero or negative item size is rejected."""
    with pytest.raises(CorruptProductError):
        check_layer_size((2, 2, 2), itemsize, ReadLimits(), "x")


def test_zero_dimension_rejected() -> None:
    """WP-1.7 AC4: a zero dimension (declared 0 bytes) is not silently accepted."""
    with pytest.raises(CorruptProductError):
        check_layer_size((0, 4, 4), 4, ReadLimits(), "x")


def test_untrusted_preset_is_the_documented_values() -> None:
    """M7: the preset for untrusted input has exactly the documented values."""
    u = ReadLimits.untrusted()
    assert (u.max_rows, u.max_cols, u.max_bands, u.max_layers) == (16_384, 16_384, 512, 32)
    assert u.max_layer_bytes == 2 * 2**30
    assert u.max_header_bytes == 64 * 2**10
    assert u.max_metadata_bytes == 2**20
    assert u.max_total_metadata_bytes == 4 * 2**20
    assert u.max_chunk_bytes == 32 * 2**20
    assert u.max_files == 20_000


@pytest.mark.parametrize("name", FIELDS)
def test_untrusted_preset_is_tighter_than_the_defaults_in_every_field(name: str) -> None:
    """M7: no field of the untrusted preset is looser than the default (and none is equal,
    so every limit is actually tightened)."""
    assert getattr(ReadLimits.untrusted(), name) < getattr(DEFAULT_READ_LIMITS, name)
