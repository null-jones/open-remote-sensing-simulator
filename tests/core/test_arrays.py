"""Tests for the array machinery behind BandSet.apply, interpolate_array and rebin_array
(WP-1.1c items 3, 4, 5 and 9): byte order, immutability, output-size limit, chunking."""

import dataclasses
import math
import tracemalloc
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp

from orss.core import (
    BandSet,
    SpectralGrid,
    _arrays,
    interpolate_array,
    rebin_array,
)
from orss.core._arrays import DenseWeights, SparseWeights
from orss.errors import OutputTooLargeError, SpectralError

GRID = SpectralGrid.regular(400.0, 700.0, 5.0)  # 61 samples
TARGET = SpectralGrid.regular(400.0, 700.0, 25.0)


def _weights(m: int = 3, n: int = 40, seed: int = 1) -> np.ndarray:
    """Random non-negative weights with rows summing to 1."""
    w = np.random.default_rng(seed).uniform(0.0, 1.0, (m, n))
    w[:, ::3] = 0.0
    return w / w.sum(axis=1, keepdims=True)


def _positive_values(shape: tuple[int, ...], seed: int = 2) -> np.ndarray:
    """Positive values, so a float32 sum has no cancellation and its relative error stays
    near n * eps32."""
    return np.random.default_rng(seed).uniform(0.5, 1.5, shape)


# ------------------------------------------------------------------ item 3: byte order


@pytest.mark.parametrize("dtype", [">f4", "<f4", "=f4", np.float32])
def test_any_float32_input_gives_native_float32_output(dtype: Any) -> None:
    """Big- and little-endian float32 are both float32: the result is native float32 and
    equals the float64 computation on the same (float32-rounded) numbers within 1e-5
    relative (n = 40 positive terms: float32 summation error is below n * 6e-8 = 2.4e-6)."""
    weights = DenseWeights(_weights())
    values = _positive_values((7, 40)).astype(dtype)
    out = weights.apply(values)
    assert out.dtype == np.float32
    assert out.dtype.isnative
    reference = _weights() @ values.astype(np.float64).T
    np.testing.assert_allclose(out, reference.T, rtol=1e-5, atol=0)


@pytest.mark.parametrize("dtype", [">f8", "<f8"])
def test_float64_input_gives_native_float64_output(dtype: Any) -> None:
    """Big-endian float64 is read exactly and gives native float64 (agreement 1e-13 relative:
    only the summation order of the matrix product can differ)."""
    weights = DenseWeights(_weights())
    values = _positive_values((7, 40)).astype(dtype)
    out = weights.apply(values)
    assert out.dtype == np.float64
    assert out.dtype.isnative
    np.testing.assert_allclose(
        out, (_weights() @ values.astype(np.float64).T).T, rtol=1e-13, atol=0
    )


def test_bandset_apply_keeps_big_endian_float32_as_float32() -> None:
    """The documented 'float32 input stays float32' holds for big-endian cubes (FITS, ENVI)."""
    bands = BandSet.from_gaussians(GRID, centre_nm=[480.0, 550.0, 620.0], fwhm_nm=20.0)
    cube = _positive_values((2, 3, GRID.size))
    native = bands.apply(cube.astype(np.float32))
    swapped = bands.apply(cube.astype(">f4"))
    assert native.dtype == np.float32
    assert swapped.dtype == np.float32
    assert swapped.dtype.isnative
    np.testing.assert_array_equal(swapped, native)  # same numbers, same arithmetic
    # and it matches the float64 computation within the float32 accuracy (1e-5, see above)
    np.testing.assert_allclose(
        swapped, bands.apply(cube.astype(np.float32).astype(np.float64)), rtol=1e-5, atol=0
    )


@pytest.mark.parametrize("dtype", [">f4", "<f4", ">f8", ">i2"])
def test_array_resamplers_return_native_float64_for_any_byte_order(dtype: Any) -> None:
    """interpolate_array and rebin_array document float64 output for every input dtype; a
    byte-swapped input must give the same numbers (exactly the float64 computation on the
    same values, 1e-13) in native float64."""
    raw = _positive_values((4, GRID.size)) * 100
    values = raw.astype(dtype)
    exact = values.astype(np.float64)
    for function in (interpolate_array, rebin_array):
        out = function(values, GRID, TARGET)
        assert out.dtype == np.float64
        assert out.dtype.isnative
        np.testing.assert_allclose(out, function(exact, GRID, TARGET), rtol=1e-13, atol=0)


# ------------------------------------------------------------------ item 4: immutability


def _reachable_arrays(root: object) -> list[np.ndarray]:
    """Every ndarray reachable from ``root`` through attributes, slots, containers and the
    arrays inside SciPy sparse matrices."""
    found: dict[int, np.ndarray] = {}
    seen: set[int] = set()

    def visit(obj: object) -> None:
        if id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, np.ndarray):
            found[id(obj)] = obj
            base = obj.base
            if base is not None:
                visit(base)
            return
        if isinstance(obj, sp.spmatrix | sp.sparray):
            for name in ("data", "indices", "indptr"):
                visit(getattr(obj, name))
            return
        if isinstance(obj, dict):
            for key, value in obj.items():
                visit(key)
                visit(value)
            return
        if isinstance(obj, list | tuple | set | frozenset):
            for item in obj:
                visit(item)
            return
        if isinstance(obj, str | bytes | int | float | bool | type(None) | type | np.generic):
            return
        names = list(getattr(obj, "__dict__", {}))
        for klass in type(obj).__mro__:
            slots = klass.__dict__.get("__slots__", ())
            names.extend([slots] if isinstance(slots, str) else slots)
        if dataclasses.is_dataclass(obj):
            names.extend(f.name for f in dataclasses.fields(obj))
        for name in set(names):
            if name.startswith("__"):
                continue
            try:
                visit(getattr(obj, name))
            except AttributeError:
                continue

    visit(root)
    return list(found.values())


def _assert_nothing_can_be_made_writeable(root: object, expect_at_least: int) -> None:
    arrays = _reachable_arrays(root)
    assert len(arrays) >= expect_at_least  # the walker really found the arrays
    for array in arrays:
        assert not array.flags.writeable
        with pytest.raises(ValueError, match="WRITEABLE"):
            array.flags.writeable = True
        with pytest.raises(ValueError, match="read-only"):
            array[(0,) * array.ndim] = array[(0,) * array.ndim] if array.size else 0


def test_dense_weights_arrays_cannot_be_made_writeable() -> None:
    """Every array reachable from a DenseWeights after float64 and float32 use (the float64
    matrix, the private float32 copy, the NaN-pattern sparse arrays) is read-only and cannot
    be unlocked: a mutation would silently change later results."""
    weights = DenseWeights(_weights())
    weights.apply(_positive_values((2, 40)).astype(np.float32))
    weights.apply(_positive_values((2, 40)))
    # float64 matrix, float32 matrix, pattern data / indices / indptr
    _assert_nothing_can_be_made_writeable(weights, expect_at_least=5)


def test_bandset_arrays_cannot_be_made_writeable() -> None:
    """Every array reachable from a BandSet, including its operator's caches after float32
    and float64 applies, is read-only and cannot be unlocked."""
    bands = BandSet.from_gaussians(GRID, centre_nm=[480.0, 550.0, 620.0], fwhm_nm=20.0)
    bands.apply(_positive_values((2, GRID.size)).astype(np.float32))
    bands.apply(_positive_values((2, GRID.size)))
    _assert_nothing_can_be_made_writeable(bands, expect_at_least=8)


def test_sparse_weights_arrays_cannot_be_made_writeable() -> None:
    """The resampling weights (matrix arrays and the defined-rows mask) are read-only and
    cannot be unlocked."""
    weights = SparseWeights(
        rows=np.array([0, 0, 1], dtype=np.intp),
        cols=np.array([0, 1, 1], dtype=np.intp),
        weights=np.array([0.5, 0.5, 1.0]),
        shape=(3, 2),
        defined=np.array([True, True, False]),
    )
    _assert_nothing_can_be_made_writeable(weights, expect_at_least=4)
    out = weights.apply(np.array([2.0, 4.0]))
    np.testing.assert_array_equal(out[:2], [3.0, 4.0])
    assert np.isnan(out[2])


def test_the_walker_detects_a_writable_array() -> None:
    """Guard for the test above: it does flag an ordinary writable array reachable through
    a slot, so a leaky cache could not pass unnoticed."""

    class Holder:
        __slots__ = ("cache",)

        def __init__(self) -> None:
            self.cache = {np.dtype(np.float32): np.zeros(3, dtype=np.float32)}

    with pytest.raises(AssertionError):
        _assert_nothing_can_be_made_writeable(Holder(), expect_at_least=1)


# ------------------------------------------------------------------ item 5: size limit

HUGE = (100_000, 10_000, 601)  # 6e11 elements, 2.4 TB as float32 (virtual: zero strides)


def _virtual_cube() -> np.ndarray:
    cube = np.broadcast_to(np.float32(1.0), HUGE)
    assert cube.strides == (0, 0, 0)  # nothing is allocated for the input itself
    return cube


def _peak_bytes(call: Any) -> int:
    tracemalloc.start()
    try:
        with pytest.raises(OutputTooLargeError, match="tiles"):
            call()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_huge_virtual_input_is_refused_before_allocating() -> None:
    """BandSet.apply, DenseWeights.apply and both array resamplers refuse an input whose
    output would exceed the default 8 GiB limit (here 1e9 spectra x bands), with
    OutputTooLargeError telling the caller to process in tiles, and without allocating
    anything sizeable (peak traced memory < 1 MiB; the limit is checked before np.empty)."""
    cube = _virtual_cube()
    bands = BandSet.from_gaussians(
        SpectralGrid.regular(400.0, 1000.0, 1.0), centre_nm=[480.0, 550.0, 620.0], fwhm_nm=20.0
    )
    grid = SpectralGrid.regular(400.0, 1000.0, 1.0)
    coarse = SpectralGrid.regular(400.0, 1000.0, 10.0)
    for call in (
        lambda: bands.apply(cube),
        lambda: DenseWeights(_weights(3, 601)).apply(cube),
        lambda: interpolate_array(cube, grid, coarse),
        lambda: rebin_array(cube, grid, coarse),
    ):
        assert _peak_bytes(call) < 2**20
    assert issubclass(OutputTooLargeError, SpectralError)


def test_output_limit_is_overridable_and_reported() -> None:
    """A caller may set max_output_bytes: a small limit refuses a modest input (message quotes
    the sizes), a generous one lets the same call through."""
    weights = DenseWeights(_weights())
    values = np.ones((1000, 40), dtype=np.float32)  # output 1000 x 3 x 4 B = 12 kB
    with pytest.raises(OutputTooLargeError, match=r"1000 spectra.*3 float32"):
        weights.apply(values, max_output_bytes=1000)
    assert weights.apply(values, max_output_bytes=10**6).shape == (1000, 3)
    # float64 output is twice as large: a limit between the two sizes separates them
    assert weights.apply(values, max_output_bytes=13_000).dtype == np.float32
    with pytest.raises(OutputTooLargeError):
        weights.apply(values.astype(np.float64), max_output_bytes=13_000)
    sparse_values = np.ones((1000, GRID.size))
    with pytest.raises(OutputTooLargeError):
        interpolate_array(sparse_values, GRID, TARGET, max_output_bytes=1000)
    with pytest.raises(OutputTooLargeError):
        rebin_array(sparse_values, GRID, TARGET, max_output_bytes=1000)
    assert rebin_array(sparse_values, GRID, TARGET, max_output_bytes=10**7).shape == (
        1000,
        TARGET.size,
    )


# ------------------------------------------------------------------ item 9: chunking


def _cube_with_nan(dtype: Any, seed: int = 5) -> np.ndarray:
    cube = _positive_values((60, 40), seed).astype(dtype)
    rng = np.random.default_rng(seed)
    cube[rng.integers(0, 60, 8), rng.integers(0, 40, 8)] = np.nan
    return cube


@pytest.mark.parametrize(("dtype", "rtol"), [(np.float32, 5e-6), (np.float64, 1e-13)])
def test_chunked_apply_agrees_with_one_chunk_to_rounding(
    monkeypatch: pytest.MonkeyPatch, dtype: Any, rtol: float
) -> None:
    """One chunk against many small chunks: the same values within rounding and an identical
    NaN pattern. Not bit-identical by design: the BLAS product blocks and sums in an order
    that depends on the number of rows, so the last bits differ. Tolerances: float32 5e-6
    (about 80 eps32; 40 positive terms), float64 1e-13 (about 450 eps64)."""
    weights = DenseWeights(_weights())
    cube = _cube_with_nan(dtype)
    whole = weights.apply(cube)
    monkeypatch.setattr(_arrays, "CHUNK_BYTES", 3 * 40 * np.dtype(dtype).itemsize)
    chunks = weights.apply(cube)
    assert whole.dtype == chunks.dtype == np.dtype(dtype)
    nan_pattern = np.isnan(whole)
    assert nan_pattern.any()
    assert not nan_pattern.all()
    np.testing.assert_array_equal(np.isnan(chunks), nan_pattern)
    np.testing.assert_allclose(chunks[~nan_pattern], whole[~nan_pattern], rtol=rtol, atol=0)


def test_nan_pattern_is_the_same_in_float32_and_float64_when_a_weight_underflows() -> None:
    """A node whose weight (1e-50) is positive in float64 but 0 in float32 still poisons the
    output in both precisions: the NaN pattern comes from the float64 weights."""
    assert np.float32(1e-50) == 0.0  # the premise: it underflows in float32
    matrix = np.array([[1e-50, 0.5, 0.5 - 1e-50], [0.0, 0.5, 0.5]])
    weights = DenseWeights(matrix)
    values = np.array([np.nan, 2.0, 4.0])
    out64 = weights.apply(values)
    out32 = weights.apply(values.astype(np.float32))
    assert out64.dtype == np.float64
    assert out32.dtype == np.float32
    np.testing.assert_array_equal(np.isnan(out64), [True, False])
    np.testing.assert_array_equal(np.isnan(out32), np.isnan(out64))
    assert out32[1] == pytest.approx(3.0, rel=1e-6, abs=0)  # float32 rounding of 0.5*2+0.5*4
    assert math.isfinite(out32[1])
