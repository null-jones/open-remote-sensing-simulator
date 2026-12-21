"""WP-1.6b item 2: the output-size guard of ``simulate_dn``, the map builders and the block
functions. The guard runs before anything is allocated: the oversized inputs here are virtual
(zero-stride ``broadcast_to`` views of terabytes) and ``tracemalloc`` shows that nothing sizeable
is allocated while refusing.
"""

from __future__ import annotations

import tracemalloc
from typing import Any

import numpy as np
import pytest
from instrument_kit import make_params, sensor_spec

from orss.core import SpectralGrid
from orss.errors import (
    InstrumentError,
    InstrumentOutputTooLargeError,
    OutputTooLargeError,
)
from orss.instrument import (
    band_set_from_spec,
    dark_current_pattern,
    detect,
    detect_block,
    detector_parameters_from_spec,
    make_dark_current_map,
    make_offset_map,
    make_prnu_map,
    offset_pattern,
    prnu_pattern,
    simulate_dn,
    simulate_dn_block,
)
from orss.instrument.limits import DEFAULT_MAX_OUTPUT_BYTES

GRID = SpectralGrid.regular(400.0, 900.0, 2.0)
SPEC = sensor_spec(centres_nm=(500.0, 700.0), fwhm_nm=40.0, bit_depth=12)
PARAMS = detector_parameters_from_spec(SPEC)
BANDS = band_set_from_spec(SPEC, GRID)
DN_BYTES = 2 + 2  # uint16 DN + the validity and saturation masks, per output element


class Allocations:
    """Peak traced memory while a refused call runs."""

    def __enter__(self) -> Allocations:
        tracemalloc.start()
        self.peak = 0
        return self

    def __exit__(self, *exc: object) -> None:
        self.peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()


def test_the_error_is_both_an_instrument_error_and_an_output_too_large_error() -> None:
    assert issubclass(InstrumentOutputTooLargeError, InstrumentError)
    assert issubclass(InstrumentOutputTooLargeError, OutputTooLargeError)
    assert issubclass(InstrumentOutputTooLargeError, ValueError)


def test_default_limit_is_eight_gibibytes_like_bandset_apply() -> None:
    assert DEFAULT_MAX_OUTPUT_BYTES == 8 * 2**30


def test_simulate_dn_refuses_a_terabyte_cube_without_allocating() -> None:
    """Item 2: a 10^6 x 10^6 pixel scene (6 TB of DN and mask) is refused by the default limit;
    the message names the size, the limit and how to raise it; nothing is allocated."""
    spectrum = np.full(GRID.size, 0.03)
    huge = np.broadcast_to(spectrum, (10**6, 10**6, GRID.size))
    with Allocations() as mem, pytest.raises(InstrumentOutputTooLargeError) as info:
        simulate_dn(huge, GRID, BANDS, PARAMS, 1)
    message = str(info.value)
    assert f"{10**6 * 10**6 * 2 * DN_BYTES:,}" in message  # the size in bytes
    assert f"{DEFAULT_MAX_OUTPUT_BYTES:,}" in message  # the limit
    assert "max_output_bytes" in message  # how to raise it
    assert "simulate_dn_block" in message  # what to do instead
    assert mem.peak < 2**20


def test_simulate_dn_limit_is_exact_to_the_byte() -> None:
    """Item 2: an output of exactly ``max_output_bytes`` passes, one byte less is refused (a
    guard off by a factor, or by the mask's byte, would fail one of the two)."""
    cube = np.full((4, 5, GRID.size), 0.03)
    needed = 4 * 5 * 2 * DN_BYTES
    assert simulate_dn(cube, GRID, BANDS, PARAMS, 1, max_output_bytes=needed).dn.shape == (4, 5, 2)
    with pytest.raises(InstrumentOutputTooLargeError, match=f"{needed:,}"):
        simulate_dn(cube, GRID, BANDS, PARAMS, 1, max_output_bytes=needed - 1)
    wide = make_params(bit_depth=20)
    wide_spec = detector_parameters_from_spec(SPEC)
    assert wide.bit_depth == 20
    assert wide_spec.bit_depth == 12
    needed32 = 4 * 5 * 2 * (4 + 2)  # 20 bits: uint32 DN + two masks
    assert simulate_dn(cube, GRID, BANDS, wide, 1, max_output_bytes=needed32).dn.dtype == np.uint32
    with pytest.raises(InstrumentOutputTooLargeError):
        simulate_dn(cube, GRID, BANDS, wide, 1, max_output_bytes=needed32 - 1)


def test_simulate_dn_block_and_detect_block_refuse_oversized_blocks() -> None:
    huge = np.broadcast_to(np.zeros(GRID.size), (10**5, 10**5, GRID.size))
    with Allocations() as mem, pytest.raises(InstrumentOutputTooLargeError, match="block"):
        simulate_dn_block(huge, GRID, BANDS, PARAMS, 1)
    assert mem.peak < 2**20
    huge_electrons = np.broadcast_to(np.zeros(3), (10**6, 10**6, 3))
    with Allocations() as mem, pytest.raises(InstrumentOutputTooLargeError, match="max_output"):
        detect_block(huge_electrons, PARAMS, 1)
    assert mem.peak < 2**20
    with pytest.raises(InstrumentOutputTooLargeError):
        detect(huge_electrons, PARAMS, 1)
    # A float32 input is refused before the float64 conversion would copy it.
    huge32 = np.broadcast_to(np.zeros(3, dtype=np.float32), (10**6, 10**6, 3))
    with Allocations() as mem, pytest.raises(InstrumentOutputTooLargeError):
        detect_block(huge32, PARAMS, 1)
    assert mem.peak < 2**20


def test_block_limit_is_exact_to_the_byte() -> None:
    electrons = np.full((3, 4), 100.0)
    needed = 12 * DN_BYTES
    assert detect_block(electrons, PARAMS, 1, max_output_bytes=needed).dn.shape == (3, 4)
    with pytest.raises(InstrumentOutputTooLargeError):
        detect_block(electrons, PARAMS, 1, max_output_bytes=needed - 1)


@pytest.mark.parametrize(
    "factory",
    [
        lambda **kw: make_prnu_map((10**6, 10**6), relative_std=0.01, seed=1, **kw),
        lambda **kw: make_dark_current_map((10**6, 10**6), relative_std=0.1, seed=1, **kw),
        lambda **kw: make_offset_map((10**6, 10**6), std_electrons=1.0, seed=1, **kw),
        lambda **kw: make_prnu_map((10**4, 10**4, 10**4), relative_std=0.01, seed=1, **kw),
        lambda **kw: make_prnu_map((10**12,), relative_std=0.01, seed=1, **kw),
    ],
    ids=["prnu-1e12", "drnu-1e12", "offset-1e12", "prnu-3d", "prnu-1d"],
)
def test_map_builders_refuse_a_trillion_pixels_without_allocating(factory: Any) -> None:
    """Item 2: ``make_prnu_map((10**6, 10**6), ...)`` used to try to allocate 8 TB and kill the
    process. float32 storage: 4 TB here, refused by the default limit."""
    with Allocations() as mem, pytest.raises(InstrumentOutputTooLargeError) as info:
        factory()
    assert "4,000,000,000,000" in str(info.value) or "4,000,000,000,000" in str(info.value)
    assert "max_output_bytes" in str(info.value)
    assert mem.peak < 2**20


def test_map_limit_counts_the_dtype_and_is_exact() -> None:
    assert make_prnu_map((8, 8), relative_std=0.01, seed=1, max_output_bytes=8 * 8 * 4).shape == (
        8,
        8,
    )
    with pytest.raises(InstrumentOutputTooLargeError):
        make_prnu_map((8, 8), relative_std=0.01, seed=1, max_output_bytes=8 * 8 * 4 - 1)
    # float64 doubles the bytes: the same limit now refuses.
    with pytest.raises(InstrumentOutputTooLargeError):
        make_prnu_map(
            (8, 8), relative_std=0.01, seed=1, dtype=np.float64, max_output_bytes=8 * 8 * 4
        )
    assert (
        make_prnu_map(
            (8, 8), relative_std=0.01, seed=1, dtype=np.float64, max_output_bytes=8 * 8 * 8
        ).dtype
        == np.float64
    )


def test_fixed_pattern_block_refuses_an_oversized_block() -> None:
    for pattern in (
        prnu_pattern((10**4, 100), relative_std=0.01, seed=1),
        dark_current_pattern((10**4, 100), relative_std=0.01, seed=1),
        offset_pattern((10**4, 100), std_electrons=1.0, seed=1),
    ):
        with Allocations() as mem, pytest.raises(InstrumentOutputTooLargeError):
            pattern.block(0, 10**9)
        assert mem.peak < 2**20
        assert pattern.block(0, 2).shape == (2, 10**4, 100)
        with pytest.raises(InstrumentOutputTooLargeError):
            pattern.block(0, 2, max_output_bytes=2 * 10**4 * 100 * 4 - 1)


def test_lazy_map_in_simulate_dn_is_not_subject_to_a_whole_map_limit() -> None:
    """A lazily generated map never exists whole, so a scene whose whole map would exceed the
    limit still runs block by block (each block is checked)."""
    cube = np.full((6, 5, GRID.size), 0.03)
    pattern = prnu_pattern((5, 2), relative_std=0.01, seed=1)
    limit = 6 * 5 * 2 * DN_BYTES
    out = simulate_dn(cube, GRID, BANDS, PARAMS, 1, prnu_gain=pattern, max_output_bytes=limit)
    assert out.dn.shape == (6, 5, 2)
