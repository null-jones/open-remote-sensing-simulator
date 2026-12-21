"""The public surface of orss.core and its error types (WP-1.1 AC1-AC8)."""

import inspect

import numpy as np
import pytest

import orss.core
from orss import errors
from orss.core._arrays import DenseWeights, SparseWeights, as_float_array, frozen
from orss.errors import InvalidSpectrumError, OrssError, SpectralError


def test_public_api_is_flat_and_complete() -> None:
    """WP-1.1 AC1-AC8: every name in orss.core.__all__ exists and is documented."""
    expected = {
        "SpectralGrid",
        "Spectrum",
        "Quantity",
        "integrate",
        "interpolate",
        "rebin",
        "SpectralResponse",
        "GaussianResponse",
        "TabulatedResponse",
        "BandSet",
        "FWHM_PER_SIGMA",
        "DEFAULT_TRUNCATION_SIGMA",
        "planck_spectral_radiance",
        "radiance_to_photon_radiance",
        "photon_radiance_to_radiance",
        "um_to_nm",
        "nm_to_um",
        "wavenumber_cm1_to_nm",
        "nm_to_wavenumber_cm1",
        "density_per_um_to_per_nm",
        "density_per_cm1_to_per_nm",
        "spectrum_from_um",
        "spectrum_from_wavenumber_cm1",
        "SuperGaussianResponse",
        "interpolate_array",
        "rebin_array",
        "DEFAULT_MIN_COVERAGE",
        "Quadrature",
    }
    assert set(orss.core.__all__) == expected
    for name in expected:
        obj = getattr(orss.core, name)
        if inspect.isfunction(obj) or inspect.isclass(obj):
            assert obj.__doc__, name


SPECTRAL_ERRORS = {
    "InvalidGridError",
    "GridMismatchError",
    "SpectrumShapeError",
    "InvalidSpectrumError",
    "QuantityMismatchError",
    "InvalidResponseError",
    "ResponseOutsideGridError",
    "ResponseTruncatedError",
    "ResponseUndersampledError",
    "InvalidPhysicalInputError",
    "OutputTooLargeError",
}


def test_core_errors_are_specific_value_errors() -> None:
    """WP-1.1: each spectral-core error exists, is exported, and derives from SpectralError,
    OrssError and ValueError. (Asserted on this explicit set, so other packages can add
    their own errors to orss.errors.)"""
    assert set(errors.__all__) >= SPECTRAL_ERRORS | {"SpectralError", "OrssError"}
    for name in SPECTRAL_ERRORS:
        cls = getattr(errors, name)
        assert issubclass(cls, SpectralError)
        assert issubclass(cls, OrssError)
        assert issubclass(cls, ValueError)
        assert cls.__doc__


def test_frozen_arrays_cannot_be_unlocked() -> None:
    """WP-1.1 AC1: the helper returns a copy backed by immutable bytes: neither the array nor
    its base can be made writeable."""
    source = np.arange(6.0).reshape(2, 3)
    view = frozen(source)
    source[0, 0] = 9.0
    assert view[0, 0] == 0.0
    assert view.shape == (2, 3)
    with pytest.raises(ValueError, match="WRITEABLE"):
        view.flags.writeable = True
    base = view.base
    while isinstance(base, np.ndarray):
        with pytest.raises(ValueError, match="WRITEABLE"):
            base.flags.writeable = True
        base = base.base
    assert isinstance(base, bytes)


def test_as_float_array_rejects_ragged_input() -> None:
    """WP-1.1 AC2: ragged nested lists are refused with a specific error."""
    with pytest.raises(InvalidSpectrumError, match="real numbers"):
        as_float_array([[1.0], [1.0, 2.0]], name="values")


def test_dense_weights_nan_rule_and_dtype() -> None:
    """WP-1.1 AC6 (item 11): NaN poisons only outputs with positive weight on it; float32 in
    gives float32 out; other dtypes give float64."""
    weights = DenseWeights(np.array([[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]))
    out = weights.apply(np.array([1.0, np.nan, 3.0]))
    assert np.isnan(out[0])
    assert out[1] == 3.0
    assert weights.apply(np.ones(3, dtype=np.float32)).dtype == np.float32
    assert weights.apply(np.ones(3, dtype=np.int16)).dtype == np.float64
    assert weights.apply(np.ones(3, dtype=np.float16)).dtype == np.float64
    assert not weights.matrix.flags.writeable


def test_sparse_weights_drop_explicit_zeros_and_mark_undefined_rows() -> None:
    """WP-1.1 AC3/AC6: zero weights are not stored (so they cannot carry NaN) and undefined
    rows are NaN."""
    weights = SparseWeights(
        rows=np.array([0, 0, 1], dtype=np.intp),
        cols=np.array([0, 1, 1], dtype=np.intp),
        weights=np.array([1.0, 0.0, 1.0]),
        shape=(3, 2),
        defined=np.array([True, True, False]),
    )
    out = weights.apply(np.array([2.0, np.nan]))
    assert out[0] == 2.0
    assert np.isnan(out[1])
    assert np.isnan(out[2])
    np.testing.assert_array_equal(weights.dense(), [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
