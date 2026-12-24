"""WP-1.17 step 3: the picture's white level and the noise summary, a few rows at a time."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pytest
from numpy.typing import NDArray

from orss.services.run import by_rows
from orss.services.run.accuracy import SHADOWED, SUNLIT, noise_summary
from orss.services.run.colour import LOWEST_WHITE, to_pixels, white_level


def _reader(values: NDArray[np.float64], size: int) -> by_rows.Values:
    def parts() -> Iterable[NDArray[np.float64]]:
        for start in range(0, values.size, size):
            yield values[start : start + size]

    return parts


def _cases() -> dict[str, NDArray[np.float64]]:
    rng = np.random.default_rng(3)
    spread = rng.lognormal(-1.0, 1.0, 20011)
    return {
        "spread": spread,
        "one value": np.full(5003, 0.73),
        "two values": rng.choice([0.2, 0.9], 7001),
        "ties and a far one": np.r_[rng.integers(0, 5, 9000) / 10.0, 1e9],
        "neighbours": rng.choice([1.0, np.nextafter(1.0, 2.0)], 4001),
        "tiny": np.array([0.5]),
        "pair": np.array([0.1, 0.8]),
    }


@pytest.mark.parametrize("name", list(_cases()))
def test_percentile_is_numpys_to_the_last_bit(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(by_rows, "_HELD", 100)  # so that the histogram is used
    monkeypatch.setattr(by_rows, "_BINS", 16)
    values = _cases()[name]
    for percent in (0.0, 50.0, 99.0, 100.0):
        assert by_rows.percentile(_reader(values, 997), percent) == np.percentile(values, percent)
    assert by_rows.white_level_of(_reader(values, 997), LOWEST_WHITE) == white_level(values)


def test_no_values_are_white_one() -> None:
    nothing = _reader(np.array([]), 10)
    assert by_rows.white_level_of(nothing, LOWEST_WHITE) == white_level(np.array([])) == 1.0
    assert by_rows.order_statistics(nothing, [0]) == (0, [])


@pytest.mark.parametrize("rows_at_once", [1, 7, 500])
def test_noise_summary_is_that_of_the_whole_image(
    rows_at_once: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(by_rows, "_HELD", 50)
    rng = np.random.default_rng(11)
    shadow = rng.choice([0.0, 0.0, 0.5, 1.0], (60, 41)).astype(np.float32)
    layers = [rng.random((60, 41)).astype(np.float32) for _ in range(2)]
    layers[0][3, :] = np.nan
    category = ((shadow <= SUNLIT) * 1 + (shadow >= SHADOWED) * 2).astype(np.uint8)
    found = by_rows.noise_summary_by_rows(
        [layer.__getitem__ for layer in layers], category, ["sunlit", "shadowed"], rows_at_once
    )
    expected = noise_summary(layers, shadow)
    for name in ("sunlit", "shadowed"):
        assert found[name]["pixels"] == expected[name]["pixels"]
        assert found[name]["median"] == expected[name]["median"]
        # summed in another order: the last bits may differ
        assert found[name]["rms"] == pytest.approx(expected[name]["rms"], rel=1e-12, abs=0)


def test_a_group_without_pixels_has_no_figures() -> None:
    category = np.zeros((4, 4), np.uint8)
    found = by_rows.noise_summary_by_rows([np.ones((4, 4)).__getitem__], category, ["shadowed"], 2)
    assert found["shadowed"] == {"pixels": 0, "median": [None], "rms": [None]}


@pytest.mark.parametrize("glints", [False, True])
def test_the_picture_is_that_of_the_whole_image(
    glints: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(by_rows, "_HELD", 50)
    rng = np.random.default_rng(5)
    image = rng.lognormal(-1.0, 0.7, (53, 31, 3))
    image[4, 5, 1] = np.nan
    left_out = rng.random((53, 31)) < 0.1 if glints else None
    if left_out is not None:
        image[left_out] *= 40.0
    white, pixels = by_rows.picture_by_rows(image.__getitem__, (53, 31), left_out, 6)
    expected = white_level(image if left_out is None else image[~left_out])
    assert white == expected
    np.testing.assert_array_equal(pixels, to_pixels(image, expected))
