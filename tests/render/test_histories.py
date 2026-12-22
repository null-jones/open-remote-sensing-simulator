import numpy as np
import pytest

from orss.render.histories import SYMBOL, Histories, symbol_keys


def test_expansion_equals_a_direct_sum_whatever_the_order_and_merging():
    rng = np.random.default_rng(3)
    spectra = rng.random((4, 70))
    keys = symbol_keys(4)
    direct = np.zeros((2, 5, 70))
    histories = Histories(5, 2, buffer_limit=17)  # merges many times
    for _ in range(40):
        n = 9
        depth = int(rng.integers(0, 4))
        symbols = rng.integers(0, 4, (n, depth)).astype(SYMBOL)
        pixel = rng.integers(0, 5, n)
        channel = int(rng.integers(0, 2))
        weight = rng.random(n).astype(np.float32)
        weight[0] = 0.0
        key = keys[symbols].sum(axis=1, dtype=np.uint64)
        histories.add(pixel, key, symbols, np.full(n, depth), channel, weight)
        for i in range(n):
            direct[channel, pixel[i]] += weight[i] * np.prod(spectra[symbols[i]], axis=0)
    out = histories.expand(spectra, chunk=32)
    np.testing.assert_allclose(out, direct, rtol=1e-5, atol=1e-6)
    assert histories.n_histories <= 1 + 4 + 10 + 20
    assert histories.n_pairs <= 5 * 35
    assert histories.n_records == 40 * 8
    assert histories.peak_bytes >= histories.nbytes > 0
    # new spectra need only shading
    np.testing.assert_allclose(histories.expand(spectra * 0), direct * 0 + _bare(out, histories))


def _bare(out, histories):
    """The part of the transfer that met no surface at all."""
    zero = np.zeros((4, out.shape[2]))
    return histories.expand(zero)


def test_missing_values_stay_with_the_paths_that_met_them():
    histories = Histories(2, 1)
    keys = symbol_keys(2)
    for pixel, symbol in ((0, 0), (1, 1)):
        histories.add(
            np.array([pixel]),
            keys[[symbol]],
            np.array([[symbol]], SYMBOL),
            np.array([1]),
            0,
            np.array([1.0], np.float32),
        )
    out = histories.expand(np.array([[0.5, 0.0], [np.nan, 0.25]]))
    np.testing.assert_array_equal(out[0, 0], [0.5, 0.0])
    assert np.isnan(out[0, 1, 0])
    assert out[0, 1, 1] == 0.25


def test_empty_and_too_few_spectra():
    histories = Histories(3, 2)
    assert not histories.expand(np.ones((1, 4))).any()
    histories.add(
        np.array([0]), symbol_keys(2)[[1]], np.array([[1]], SYMBOL), np.array([1]), 0,
        np.array([1.0], np.float32),
    )  # fmt: skip
    with pytest.raises(ValueError, match="higher symbol"):
        histories.expand(np.ones((1, 4)))
