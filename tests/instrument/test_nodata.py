"""WP-1.6b item 4: no-data pixels.

A NaN radiance (the project's missing-value convention) or a ``valid`` mask marks a pixel
invalid; its DN is ``NO_DATA_DN`` (0), the mask is returned beside the DN, and every other pixel
is simulated exactly as if the invalid ones were valid. Strict mode (``invalid="raise"``) raises
with the number of invalid elements.

Decision recorded here and in ``docs/science/physics/instrument.md``: **0 plus a returned mask**
rather
than the largest code, because the largest code is what a saturated pixel reads, so filling with
it would make missing data look like the brightest data; the mask is authoritative because a
valid pixel can also read 0.
"""

from __future__ import annotations

import numpy as np
import pytest
from instrument_kit import sensor_spec

from orss.core import SpectralGrid
from orss.errors import InstrumentShapeError, InvalidInstrumentParameterError, InvalidSignalError
from orss.instrument import (
    NO_DATA_DN,
    DnResult,
    band_set_from_spec,
    detect,
    detect_block,
    detector_parameters_from_spec,
    make_prnu_map,
    prnu_pattern,
    simulate_dn,
    simulate_dn_block,
)

GRID = SpectralGrid.regular(400.0, 900.0, 2.0)
SPEC = sensor_spec(centres_nm=(500.0, 700.0), fwhm_nm=40.0, bit_depth=12, bias_dn=5.0)
PARAMS = detector_parameters_from_spec(SPEC)
BANDS = band_set_from_spec(SPEC, GRID)
S_SCENE, S_FRAME, S_MAP = np.random.SeedSequence(160_701).spawn(3)  # spawned once
COLUMNS_800 = int(
    np.flatnonzero(GRID.wavelength_nm == 800.0)[0]
)  # only band 1 (600-800 nm) sees it
COLUMNS_500 = int(np.flatnonzero(GRID.wavelength_nm == 500.0)[0])  # only band 0 (400-600 nm)


def assert_unaffected(got: np.ndarray, expected: np.ndarray, valid: np.ndarray) -> None:
    """The valid values that no invalid element precedes in its row equal ``expected`` bit for bit.

    Row ``r`` draws its Poisson noise from one stream, and a Poisson draw consumes a number of
    uniforms that depends on its mean, so replacing an invalid pixel by a zero signal moves the
    stream for the elements *after* it in the same row (C order over columns and bands). Other
    rows are untouched; later elements of the row are statistically the same but not bitwise.
    """
    for row in range(got.shape[0]):
        flat_valid = valid[row].ravel()
        invalid_at = np.flatnonzero(~flat_valid)
        stop = flat_valid.size if invalid_at.size == 0 else int(invalid_at[0])
        assert np.array_equal(got[row].ravel()[:stop], expected[row].ravel()[:stop])
        if invalid_at.size == 0:
            assert stop == flat_valid.size


def scene() -> np.ndarray:
    return np.random.default_rng(S_SCENE).uniform(0.01, 0.06, (6, 5, GRID.size))


def test_no_data_value_is_zero() -> None:
    assert NO_DATA_DN == 0


def test_a_nan_pixel_no_longer_aborts_the_frame_and_the_rest_is_unchanged() -> None:
    """Item 4: one NaN pixel (all wavelengths) is masked; the other rows equal the result of the
    same scene with that pixel finite bit for bit (see ``assert_unaffected`` for the pixels after
    it in its own row)."""
    cube = scene()
    expected = simulate_dn(cube, GRID, BANDS, PARAMS, S_FRAME)
    holey = cube.copy()
    holey[2, 3, :] = np.nan
    got = simulate_dn(holey, GRID, BANDS, PARAMS, S_FRAME)
    assert isinstance(got, DnResult)
    assert not got.valid[2, 3].any()
    assert (got.dn[2, 3] == NO_DATA_DN).all()
    assert got.valid.sum() == 6 * 5 * 2 - 2
    assert_unaffected(got.dn, expected.dn, got.valid)
    other_rows = [0, 1, 3, 4, 5]
    assert np.array_equal(got.dn[other_rows], expected.dn[other_rows])
    assert got.dn[2, :3].tolist() == expected.dn[2, :3].tolist()  # columns before the NaN pixel
    assert expected.valid.all()
    assert expected.dn[2, 3].min() > 0  # the masked pixel would have had a signal


def test_nan_at_one_wavelength_invalidates_only_the_bands_that_use_it() -> None:
    """Item 4: NaN at 800 nm is outside band 0's support (400-600 nm) and inside band 1's
    (600-800 nm): band 0 stays valid, band 1 is masked."""
    cube = scene()
    expected = simulate_dn(cube, GRID, BANDS, PARAMS, S_FRAME)
    holey = cube.copy()
    holey[1, 1, COLUMNS_800] = np.nan
    got = simulate_dn(holey, GRID, BANDS, PARAMS, S_FRAME)
    assert got.valid[1, 1].tolist() == [True, False]
    assert got.dn[1, 1, 1] == NO_DATA_DN
    assert got.dn[1, 1, 0] == expected.dn[1, 1, 0]  # the first element of the pixel is before it
    assert_unaffected(got.dn, expected.dn, got.valid)
    only0 = cube.copy()
    only0[0, 0, COLUMNS_500] = np.nan
    assert simulate_dn(only0, GRID, BANDS, PARAMS, S_FRAME).valid[0, 0].tolist() == [False, True]


@pytest.mark.parametrize("mask_kind", ["pixel", "band"])
def test_a_supplied_mask_marks_pixels_invalid(mask_kind: str) -> None:
    """Item 4: ``valid`` (per pixel, or per pixel and band) masks finite data; the rest equals
    the unmasked result."""
    cube = scene()
    expected = simulate_dn(cube, GRID, BANDS, PARAMS, S_FRAME)
    if mask_kind == "pixel":
        valid = np.ones((6, 5), dtype=bool)
        valid[0, 0] = valid[5, 4] = False
        band_valid = np.repeat(valid[..., None], 2, axis=-1)
    else:
        band_valid = np.ones((6, 5, 2), dtype=bool)
        band_valid[0, 0, 1] = band_valid[5, 4, 0] = False
        valid = band_valid
    got = simulate_dn(cube, GRID, BANDS, PARAMS, S_FRAME, valid=valid)
    assert np.array_equal(got.valid, band_valid)
    assert (got.dn[~band_valid] == NO_DATA_DN).all()
    assert_unaffected(got.dn, expected.dn, got.valid)


def test_nan_and_mask_combine() -> None:
    cube = scene()
    cube[0, 0, :] = np.nan
    valid = np.ones((6, 5), dtype=bool)
    valid[3, 3] = False
    got = simulate_dn(cube, GRID, BANDS, PARAMS, S_FRAME, valid=valid)
    assert not got.valid[0, 0].any()
    assert not got.valid[3, 3].any()
    assert got.valid.sum() == 6 * 5 * 2 - 4


@pytest.mark.parametrize("rows_per_block", [1, 2, 6])
def test_masks_do_not_depend_on_the_block_size(rows_per_block: int) -> None:
    cube = scene()
    cube[1, 2, :] = np.nan
    cube[4, 0, COLUMNS_800] = np.nan
    whole = simulate_dn(cube, GRID, BANDS, PARAMS, S_FRAME, max_chunk_bytes=2**40)
    split = simulate_dn(
        cube, GRID, BANDS, PARAMS, S_FRAME, max_chunk_bytes=rows_per_block * 5 * GRID.size * 8
    )
    assert np.array_equal(whole.dn, split.dn)
    assert np.array_equal(whole.valid, split.valid)


def test_masking_works_with_lazy_maps_and_blocks_at_an_offset() -> None:
    cube = scene()
    cube[3, 1, :] = np.nan
    pattern = prnu_pattern((5, 2), relative_std=0.05, seed=S_MAP)
    whole = simulate_dn(cube, GRID, BANDS, PARAMS, S_FRAME, prnu_gain=pattern)
    tile = simulate_dn_block(
        cube[2:5], GRID, BANDS, PARAMS, S_FRAME, row_start=2, prnu_gain=pattern
    )
    assert np.array_equal(tile.dn, whole.dn[2:5])
    assert np.array_equal(tile.valid, whole.valid[2:5])
    assert not tile.valid[1, 1].any()


def test_strict_mode_raises_naming_the_number_of_invalid_elements() -> None:
    """Item 4: ``invalid="raise"`` refuses the frame and says how many elements were invalid."""
    cube = scene()
    cube[0, 0, :] = np.nan  # 2 bands
    cube[1, 1, COLUMNS_800] = np.nan  # 1 band
    with pytest.raises(InvalidSignalError, match=r"3 of 60 output elements are invalid"):
        simulate_dn(cube, GRID, BANDS, PARAMS, S_FRAME, invalid="raise")
    with pytest.raises(InvalidSignalError, match=r"1 of 60 output elements are invalid"):
        simulate_dn(scene(), GRID, BANDS, PARAMS, S_FRAME, invalid="raise", valid=_one_masked())
    clean = simulate_dn(scene(), GRID, BANDS, PARAMS, S_FRAME, invalid="raise")
    assert clean.valid.all()
    with pytest.raises(InvalidSignalError, match=r"3 of 12 elements are invalid"):
        simulate_dn_block(cube[0:3, 0:2], GRID, BANDS, PARAMS, S_FRAME, invalid="raise")


def _one_masked() -> np.ndarray:
    valid = np.ones((6, 5, 2), dtype=bool)
    valid[0, 0, 0] = False
    return valid


def test_detect_stays_strict_and_detect_block_masks() -> None:
    electrons = np.full((3, 4), 100.0)
    electrons[1, 2] = np.nan
    with pytest.raises(InvalidSignalError, match=r"1 of 12 elements are invalid"):
        detect(electrons, PARAMS, S_FRAME)
    got = detect_block(electrons, PARAMS, S_FRAME)
    assert got.valid.sum() == 11
    assert got.dn[1, 2] == NO_DATA_DN
    clean = detect(np.nan_to_num(electrons, nan=100.0), PARAMS, S_FRAME)
    assert_unaffected(got.dn, clean, got.valid)
    assert np.array_equal(got.dn[[0, 2]], clean[[0, 2]])


def test_an_all_invalid_frame_is_all_no_data() -> None:
    cube = np.full((2, 3, GRID.size), np.nan)
    got = simulate_dn(cube, GRID, BANDS, PARAMS, S_FRAME)
    assert not got.valid.any()
    assert (got.dn == NO_DATA_DN).all()
    assert got.dn.dtype == np.uint16


def test_a_valid_pixel_can_read_zero_so_the_mask_is_authoritative() -> None:
    """With no bias and ``reserve_zero=False`` a dark valid pixel reads 0 half the time: ``dn ==
    0`` is not a missing-data test; ``valid`` is. (With the default ``reserve_zero=True`` it is,
    see ``test_wp16c_final_fixes.py``.)"""
    dark = np.zeros((1, 2000, GRID.size))
    params = detector_parameters_from_spec(sensor_spec(bit_depth=12, bias_dn=0.0))
    bands = band_set_from_spec(sensor_spec(bit_depth=12, bias_dn=0.0), GRID)
    got = simulate_dn(dark, GRID, bands, params, S_FRAME, reserve_zero=False)
    assert got.valid.all()
    assert not got.zero_reserved
    assert (got.dn == 0).mean() > 0.3


def test_missing_radiance_does_not_move_the_noise_of_other_rows() -> None:
    """A masked pixel does not move the noise of the other rows (each row has its own stream)."""
    electrons = np.full((2, 6), 500.0)
    a = detect_block(electrons, PARAMS, S_FRAME)
    holey = electrons.copy()
    holey[0, 1] = np.nan
    b = detect_block(holey, PARAMS, S_FRAME)
    assert np.array_equal(a.dn[1], b.dn[1])
    assert a.dn[0, 0] == b.dn[0, 0]


def test_preallocated_outputs_are_written_and_returned() -> None:
    electrons = np.full((3, 4), 700.0)
    electrons[0, 0] = np.nan
    dn = np.empty((3, 4), dtype=np.uint16)
    ok = np.empty((3, 4), dtype=bool)
    got = detect_block(electrons, PARAMS, S_FRAME, out_dn=dn, out_valid=ok)
    assert got.dn is dn
    assert got.valid is ok
    assert np.array_equal(dn, detect_block(electrons, PARAMS, S_FRAME).dn)
    assert not ok[0, 0]
    assert ok.sum() == 11
    with pytest.raises(InstrumentShapeError, match="out_dn"):
        detect_block(electrons, PARAMS, S_FRAME, out_dn=np.empty((3, 4), dtype=np.uint8))
    with pytest.raises(InstrumentShapeError, match="out_valid"):
        detect_block(electrons, PARAMS, S_FRAME, out_valid=np.empty((3, 3), dtype=bool))
    with pytest.raises(InstrumentShapeError, match="out_dn"):
        detect_block(electrons, PARAMS, S_FRAME, out_dn=[[0] * 4] * 3)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("valid", "error", "match"),
    [
        (np.ones((6, 5), dtype=int), InvalidInstrumentParameterError, "valid.*boolean"),
        (np.ones((6, 4), dtype=bool), InstrumentShapeError, "valid"),
        (np.ones((5, 5), dtype=bool), InstrumentShapeError, "valid"),
        (np.ones((6, 5, 3), dtype=bool), InstrumentShapeError, "valid"),
        (np.ma.masked_array(np.ones((6, 5), dtype=bool)), InstrumentShapeError, "masked"),
        ("yes", InvalidInstrumentParameterError, "valid.*boolean"),
    ],
)
def test_bad_valid_masks_are_refused(valid: object, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        simulate_dn(scene(), GRID, BANDS, PARAMS, S_FRAME, valid=valid)  # type: ignore[arg-type]


def test_invalid_argument_must_be_mask_or_raise() -> None:
    for bad in ("ignore", None, True, "MASK"):
        with pytest.raises(InvalidInstrumentParameterError, match="invalid"):
            simulate_dn(scene(), GRID, BANDS, PARAMS, S_FRAME, invalid=bad)  # type: ignore[arg-type]
        with pytest.raises(InvalidInstrumentParameterError, match="invalid"):
            detect_block(np.ones((2, 2)), PARAMS, S_FRAME, invalid=bad)  # type: ignore[arg-type]


def test_infinite_and_negative_values_are_never_masked() -> None:
    """Only NaN means missing; infinity and negative radiance are errors, not no-data."""
    cube = scene()
    cube[0, 0, 0] = np.inf
    with pytest.raises(InvalidSignalError, match="finite"):
        simulate_dn(cube, GRID, BANDS, PARAMS, S_FRAME)
    cube[0, 0, 0] = -1.0
    with pytest.raises(InvalidSignalError, match="non-negative"):
        simulate_dn(cube, GRID, BANDS, PARAMS, S_FRAME)


def test_whole_array_maps_and_a_mask_in_one_call() -> None:
    cube = scene()
    cube[2, 2, :] = np.nan
    maps = {"prnu_gain": make_prnu_map((6, 5, 2), relative_std=0.05, seed=S_MAP)}
    got = simulate_dn(cube, GRID, BANDS, PARAMS, S_FRAME, **maps)
    clean = simulate_dn(scene(), GRID, BANDS, PARAMS, S_FRAME, **maps)
    assert_unaffected(got.dn, clean.dn, got.valid)
    assert np.array_equal(got.dn[[0, 1, 3, 4, 5]], clean.dn[[0, 1, 3, 4, 5]])
