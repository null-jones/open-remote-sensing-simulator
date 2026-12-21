"""The history table against a path-by-path evaluation (no renderer involved)."""

from __future__ import annotations

import numpy as np
import pytest

from histories import Histories, symbol_keys

pytestmark = pytest.mark.slow

N_PIXELS, N_SYMBOLS = 5, 4


def random_records(rng, n, length):
    pixel = rng.integers(0, N_PIXELS, n)
    symbols = rng.integers(0, N_SYMBOLS, (n, length)).astype(np.uint16)
    key = symbol_keys(N_SYMBOLS)[symbols].sum(axis=1, dtype=np.uint64)
    return pixel, key, symbols, rng.random((n, 2)).astype(np.float32)


@pytest.mark.parametrize("buffer_limit", [7, 10**6])
def test_expand_equals_the_sum_over_paths(buffer_limit):
    """Merging must change nothing: compare with sum(weight * product) path by path, including a
    spectrum with exact zeros. float32 sums of a few hundred terms: 1e-5 is > 10x the rounding."""
    rng = np.random.default_rng(1)
    spectra = rng.random((N_SYMBOLS, 6))
    spectra[2, :3] = 0.0
    histories = Histories(N_PIXELS, 2, buffer_limit=buffer_limit)
    expected = np.zeros((2, N_PIXELS, 6))
    for length in (3, 0, 1, 5, 3):
        pixel, key, symbols, weight = random_records(rng, 200, length)
        histories.add(pixel, key, symbols, 0, weight)
        product = np.prod(spectra[symbols], axis=1)
        for channel in range(2):
            np.add.at(expected[channel], pixel, weight[:, channel, None] * product)
    result = histories.expand(spectra, chunk=4)
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=0)
    # order independent: at most C(length + 3, 3) multisets of each length
    assert histories.n_histories <= 1 + 4 + 20 + 56
    assert histories.n_records == 1000


def test_missing_or_nan_spectra_are_rejected():
    histories = Histories(1, 1)
    histories.add(
        np.array([0]), np.array([9], np.uint64), np.array([[3]], np.uint16), 0, np.ones(1)
    )
    with pytest.raises(ValueError, match="higher symbol"):
        histories.expand(np.ones((3, 2)))
    with pytest.raises(ValueError, match="finite"):
        histories.expand(np.full((4, 2), np.nan))
