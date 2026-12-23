"""Which bands stand for red, green and blue."""

import pytest

from orss.services.colour import colour_bands, true_colour_bands

#: Band centres, nm.
_SENTINEL_2 = [442.7, 492.4, 559.8, 664.6, 704.1, 864.7]
_LANDSAT_8 = [443.0, 482.0, 561.4, 654.6, 864.7]


@pytest.mark.parametrize("centres", [_SENTINEL_2, _LANDSAT_8])
def test_blue_is_not_the_coastal_band(centres: list[float]) -> None:
    bands = true_colour_bands(centres)
    assert bands is not None
    assert centres[bands[2]] in (492.4, 482.0)
    assert colour_bands(centres) == list(bands)


def test_the_coastal_band_stands_in_where_there_is_no_other_blue() -> None:
    assert true_colour_bands([443.0, 560.0, 665.0]) == (2, 1, 0)


def test_fine_bands_keep_the_blue_they_had() -> None:
    centres = [400.0 + 10 * i for i in range(31)]
    assert [centres[i] for i in colour_bands(centres)] == [640.0, 550.0, 460.0]


def test_neither_a_panchromatic_nor_a_coastal_band_is_a_colour() -> None:
    # A pan band centred nearer 640 nm than the red one, beside a coastal band and a blue one.
    centres = [443.0, 482.0, 561.0, 645.0, 655.0]
    fwhm = [16.0, 60.0, 57.0, 450.0, 37.0]
    assert colour_bands(centres, fwhm) == [4, 2, 1]
    assert true_colour_bands(centres, fwhm) == (4, 2, 1)
