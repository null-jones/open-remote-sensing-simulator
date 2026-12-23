"""WP-1.6c: the final fixes before the instrument model merges.

Items, in the brief's numbering: (1) domain-separated, tile-addressable stream keys; (2) the bias
default from the detector's noise; (3) DN 0 reserved for no-data; (4) result fields for products;
(5) masks, input checks and output-size guards; (6) tests the reviewers found missing; (7)
documentation (checked where it is testable).

Seeds: ``ROOT = SeedSequence(160_801)``; every render is seeded by an explicit key
``SeedSequence(ROOT.entropy, spawn_key=(test_id, case, render))`` (``explicit_seed``), so a failing
case reproduces under ``-k``. Tolerances: bit-exact comparisons for determinism and tiling; |z| < 5
for Monte Carlo; the zero fractions are compared to the EMVA 1288 bound of 0.5 % with the
measured values far below it (the numbers are printed in the assertion messages).
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import warnings
from typing import Any

import numpy as np
import pytest
from instrument_kit import explicit_seed, make_params, se_ratio_bounds, sensor_spec
from scipy.stats import chi2, norm

import orss.instrument.pipeline as pipeline
from orss.core import SpectralGrid
from orss.errors import (
    InstrumentOutputTooLargeError,
    InstrumentShapeError,
    InvalidInstrumentParameterError,
    InvalidSignalError,
)
from orss.instrument import (
    NO_DATA_DN,
    DetectorParameters,
    FixedPatternMap,
    add_offset_pattern,
    add_read_noise,
    analytic_snr,
    band_photon_radiance,
    band_radiance,
    band_set_from_spec,
    collect_charge,
    dark_current_pattern,
    default_bias_dn,
    detect,
    detect_block,
    detector_parameters_from_spec,
    electrons_to_dn,
    make_dark_current_map,
    make_offset_map,
    make_prnu_map,
    offset_pattern,
    prnu_pattern,
    signal_electrons,
    simulate_dn,
    simulate_dn_block,
    snr_for_radiance,
)
from orss.instrument.streams import (
    COLUMN_GROUP_WIDTH,
    COMPONENT_DARK,
    COMPONENT_READ,
    COMPONENT_SHOT,
    DOMAIN_INSTRUMENT,
    STREAM_FRAME,
    STREAM_PRNU,
    row_generator,
)

ROOT = np.random.SeedSequence(160_801)
GRID = SpectralGrid.regular(400.0, 900.0, 5.0)
SPEC = sensor_spec(centres_nm=(550.0, 700.0), fwhm_nm=40.0, bit_depth=12, bias_dn=5.0)
PARAMS = detector_parameters_from_spec(SPEC)
BANDS = band_set_from_spec(SPEC, GRID)
Z_MAX = 5.0


def seed(test_id: int, case: int = 0, i: int = 0) -> np.random.SeedSequence:
    return explicit_seed(ROOT, test_id, case, i)


def first_raw(ss: np.random.SeedSequence, n: int = 2) -> tuple[int, ...]:
    """The first ``n`` raw 64-bit outputs of the PCG64 stream seeded by ``ss``."""
    return tuple(int(v) for v in np.random.PCG64(ss).random_raw(n))


def _oracle_stream(root: np.random.SeedSequence, *key: int) -> np.random.Generator:
    """The documented derivation with the literal domain constant, independent of streams.py."""
    entropy = root.entropy
    words = [entropy] if isinstance(entropy, int) else [int(w) for w in entropy]
    child = np.random.SeedSequence(
        entropy=[*words, len(words)],
        spawn_key=(*root.spawn_key, 0x4F525353494E5354, *key),
        pool_size=root.pool_size,
    )
    return np.random.Generator(np.random.PCG64(child))


def cube(rows: int, cols: int, test_id: int = 90) -> np.ndarray:
    rng = np.random.default_rng(seed(test_id, rows, cols))
    return rng.uniform(0.005, 0.08, (rows, cols, GRID.size))


# =============================================================================================
# Item 1: domain-separated, tile-addressable stream keys
# =============================================================================================


def test_item1_the_domain_constant_is_the_documented_literal() -> None:
    """The first element of every key is ``0x4F525353494E5354`` ("ORSS" "INST" in ASCII); the
    tags and column-group width are the documented values."""
    assert DOMAIN_INSTRUMENT == 0x4F525353494E5354
    assert bytes.fromhex(f"{DOMAIN_INSTRUMENT:016x}") == b"ORSSINST"
    assert COLUMN_GROUP_WIDTH == 256
    assert (STREAM_FRAME, COMPONENT_SHOT, COMPONENT_DARK, COMPONENT_READ) == (4, 0, 1, 2)


def _spawn_chain_first_draws(root: np.random.SeedSequence) -> set[tuple[int, ...]]:
    """First draws of ``SeedSequence.spawn`` chains of depth 1, 2 and 3, width 1000 at each
    depth along the first/last counters (counters 0, 1 and 999 at the upper levels, all 1000 at
    the last), i.e. 1000 + 3 x 1000 + 9 x 1000 keys; the full 10^9 chains are out of reach, but
    a collision needs the whole key to match, and every key here has only counters below 1000."""
    found: set[tuple[int, ...]] = set()
    level1 = root.spawn(1000)
    found.update(first_raw(c) for c in level1)
    for a in (0, 1, 999):
        level2 = np.random.SeedSequence(root.entropy, spawn_key=(a,)).spawn(1000)
        found.update(first_raw(c) for c in level2)
        for b in (0, 1, 999):
            level3 = np.random.SeedSequence(root.entropy, spawn_key=(a, b)).spawn(1000)
            found.update(first_raw(c) for c in level3)
    return found


def _instrument_first_draws(root: np.random.SeedSequence) -> set[tuple[int, ...]]:
    found: set[tuple[int, ...]] = set()
    for frame in range(3):
        for row in range(10):
            for group in range(3):
                for comp in range(3):
                    gen = row_generator(root, STREAM_FRAME, frame, row, group, comp)
                    found.add(tuple(int(v) for v in gen.bit_generator.random_raw(2)))
    for tag in (1, 2, 3):
        for row in range(10):
            for group in range(3):
                gen = row_generator(root, tag, row, group)
                found.add(tuple(int(v) for v in gen.bit_generator.random_raw(2)))
    return found


@pytest.mark.parametrize("entropy", [42, [42], [42, 1], 0])
def test_item1_instrument_keys_never_collide_with_spawn_chains(entropy: Any) -> None:
    """No key of the instrument (frame noise of 3 frames x 10 rows x 3 groups x 3 components,
    three maps) gives the same first draws as a ``SeedSequence.spawn`` chain of depth up to 3
    with counters below 1000, whatever the seed of the chain; and no two instrument keys
    coincide."""
    root = np.random.SeedSequence(entropy)
    ours = _instrument_first_draws(root)
    assert len(ours) == 3 * 10 * 3 * 3 + 3 * 10 * 3  # all distinct
    chains = _spawn_chain_first_draws(root)
    assert len(chains) > 12_000  # the chain set is not trivially small
    assert not ours & chains


def _raw(gen: np.random.Generator, n: int = 4) -> tuple[int, ...]:
    return tuple(int(v) for v in gen.bit_generator.random_raw(n))


def test_item1_the_reviewers_case_no_longer_reproduces_prnu_row_2() -> None:
    """``SeedSequence(42).spawn(2)[1].spawn(3)[2]`` (spawn key (1, 2)) used to give exactly the
    standard normals of PRNU row 2 of seed 42 (key (1, 2)). Now it does not."""
    user = np.random.default_rng(np.random.SeedSequence(42).spawn(2)[1].spawn(3)[2])
    z_user = user.standard_normal((4, 2))
    prnu = make_prnu_map((3, 4, 2), relative_std=0.05, seed=42, dtype=np.float64)
    z_prnu = (prnu[2] - 1.0) / 0.05
    assert not np.allclose(z_user, z_prnu, rtol=1e-6, atol=0)
    chain = np.random.SeedSequence(42).spawn(2)[1].spawn(3)[2]
    assert first_raw(chain) != _raw(row_generator(np.random.SeedSequence(42), STREAM_PRNU, 2, 0), 2)


def test_item1_shot_dark_and_read_streams_of_a_row_and_group_are_pairwise_distinct() -> None:
    root = seed(1)
    draws = [
        _raw(row_generator(root, STREAM_FRAME, 3, 17, 2, comp))
        for comp in (COMPONENT_SHOT, COMPONENT_DARK, COMPONENT_READ)
    ]
    assert len(set(draws)) == 3
    # and the same component differs between frames, rows and groups
    keys = {
        _raw(row_generator(root, STREAM_FRAME, frame, row, group, COMPONENT_READ))
        for frame in (0, 1)
        for row in (0, 1)
        for group in (0, 1)
    }
    assert len(keys) == 8


def test_item1_the_noise_of_the_three_components_is_uncorrelated() -> None:
    """Statistical check on top of the key check: with the same seed, row and group, the shot,
    dark and read draws are mutually uncorrelated standard normals (|r| < 5 / sqrt(n))."""
    n = 100_000
    root = seed(2)
    z = [
        row_generator(root, STREAM_FRAME, 0, 5, 1, comp).standard_normal(n)
        for comp in (COMPONENT_SHOT, COMPONENT_DARK, COMPONENT_READ)
    ]
    bound = Z_MAX / math.sqrt(n)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        assert abs(np.corrcoef(z[a], z[b])[0, 1]) < bound


@pytest.mark.parametrize("with_maps", [False, True])
def test_item1_two_d_tiles_at_multiples_of_256_equal_the_whole_image(with_maps: bool) -> None:
    """Tiles of 2-D (rows x columns) whose first column is a multiple of 256, in any order, give
    bit-identical DN, validity and saturation to the whole image: 600 columns = groups 0, 1 and a
    partial group 2 (88 columns), 5 rows, 2 bands."""
    rows, cols = 5, 600
    data = cube(rows, cols)
    kwargs_whole: dict[str, Any] = {}
    maps_array: dict[str, np.ndarray] = {}
    if with_maps:
        shape = (rows, cols, 2)
        maps_array = {
            "prnu_gain": make_prnu_map(shape, relative_std=0.03, seed=seed(3, 1)),
            "dark_current_gain": make_dark_current_map(shape, relative_std=0.4, seed=seed(3, 2)),
            "offset_electrons": make_offset_map(shape, std_electrons=3.0, seed=seed(3, 3)),
        }
        kwargs_whole = maps_array
    whole = simulate_dn(data, GRID, BANDS, PARAMS, seed(3), **kwargs_whole)
    out_dn = np.zeros_like(whole.dn)
    out_sat = np.zeros_like(whole.saturated)
    edges = [0, 256, 512, 600]
    tiles = [
        (r0, r1, c0, c1) for (r0, r1) in ((0, 2), (2, 5)) for (c0, c1) in itertools.pairwise(edges)
    ]
    for r0, r1, c0, c1 in np.random.default_rng(seed(3, 9)).permutation(tiles):
        part = {name: m[r0:r1, c0:c1] for name, m in maps_array.items()}
        tile = simulate_dn_block(
            data[r0:r1, c0:c1],
            GRID,
            BANDS,
            PARAMS,
            seed(3),
            row_start=int(r0),
            column_start=int(c0),
            **part,
        )
        out_dn[r0:r1, c0:c1] = tile.dn
        out_sat[r0:r1, c0:c1] = tile.saturated
    assert np.array_equal(out_dn, whole.dn)
    assert np.array_equal(out_sat, whole.saturated)
    assert whole.dn.mean() > 20  # a real signal, not a trivial comparison


def test_item1_lazy_maps_generate_the_columns_of_a_tile() -> None:
    """A ``FixedPatternMap`` for the whole image gives a tile its own columns: the tile at
    column 256 equals columns 256.. of the whole map, bit for bit."""
    shape = (3, 600, 2)
    whole = make_prnu_map(shape, relative_std=0.02, seed=seed(4), dtype=np.float64)
    pattern = prnu_pattern(shape[1:], relative_std=0.02, seed=seed(4), dtype=np.float64)
    assert np.array_equal(pattern.block(0, 3, column_start=256, n_columns=300), whole[:, 256:556])
    assert np.array_equal(pattern.block(1, 2, column_start=512), whole[1:, 512:])
    with pytest.raises(InvalidInstrumentParameterError, match="multiple of 256"):
        pattern.block(0, 1, column_start=100)
    with pytest.raises(InvalidInstrumentParameterError, match="outside the map"):
        pattern.block(0, 1, column_start=512, n_columns=100)
    # and through detect_block, with the lazy map and the array map agreeing:
    electrons = np.full((3, 300, 2), 4000.0)
    lazy = detect_block(electrons, PARAMS, seed(4), column_start=256, prnu_gain=pattern)
    arr = detect_block(electrons, PARAMS, seed(4), column_start=256, prnu_gain=whole[:, 256:556])
    assert np.array_equal(lazy.dn, arr.dn)


def test_item1_a_tile_must_start_at_a_multiple_of_256() -> None:
    with pytest.raises(InvalidInstrumentParameterError, match="multiple of 256"):
        detect_block(np.ones((1, 10)), PARAMS, 1, column_start=1)
    with pytest.raises(InvalidInstrumentParameterError, match="multiple of 256"):
        collect_charge(np.ones((1, 10)), PARAMS, 1, column_start=255)
    with pytest.raises(InvalidInstrumentParameterError, match="column_start"):
        add_read_noise(np.ones((1, 10)), PARAMS, 1, column_start=-256)
    # a tile that spans whole rows needs no column_start
    assert detect_block(np.ones((1, 10)), PARAMS, 1).dn.shape == (1, 10)


def test_item1_groups_are_independent_not_copies() -> None:
    """Two groups of one row of a flat signal differ (each has its own stream)."""
    flat = np.full((1, 512), 20_000.0)
    charge = collect_charge(flat, PARAMS, seed(5))
    assert not np.array_equal(charge[0, :256], charge[0, 256:])
    r = np.corrcoef(charge[0, :256], charge[0, 256:])[0, 1]
    assert abs(r) < Z_MAX / math.sqrt(256)


def test_item1_sequence_seeds_are_distinct_and_zero_padding_does_not_alias() -> None:
    """``[5, 1]`` and ``[5, 2]`` give different noise; ``5``, ``[5, 0]`` and ``[5, 0, 0, 0]`` are
    three different seeds (NumPy pads entropy with zeros), while ``5``, ``[5]`` and
    ``SeedSequence(5)`` remain one seed."""
    x = np.full((2, 40), 3000.0)

    def noise(s: Any) -> np.ndarray:
        return collect_charge(x, PARAMS, s)

    assert not np.array_equal(noise([5, 1]), noise([5, 2]))
    five, five0, five000 = noise(5), noise([5, 0]), noise([5, 0, 0, 0])
    assert not np.array_equal(five, five0)
    assert not np.array_equal(five, five000)
    assert not np.array_equal(five0, five000)
    assert np.array_equal(five, noise([5]))
    assert np.array_equal(five, noise(np.random.SeedSequence(5)))
    assert np.array_equal(five0, noise(np.random.SeedSequence([5, 0])))
    # the maps too
    m = [make_prnu_map((20,), relative_std=0.05, seed=s) for s in (5, [5, 0], [5, 0, 0, 0])]
    assert not np.array_equal(m[0], m[1])
    assert not np.array_equal(m[1], m[2])


# =============================================================================================
# Item 2: the bias default from the detector's noise
# =============================================================================================


def hand_bias(
    gain: float, read: float, dark: float, s_off: float = 0.0, s_drnu: float = 0.0
) -> int:
    """The rule written out independently: ceil(0.5 + 3 sigma / gain), floor 2."""
    sigma = math.sqrt(read**2 + dark + s_off**2 + (s_drnu * dark) ** 2)
    return max(2, math.ceil(0.5 + 3.0 * sigma / gain))


@pytest.mark.parametrize(
    ("bits", "expected"),
    [(12, 2), (14, 6), (16, 22)],
)
def test_item2_default_bias_values_for_the_default_detector(bits: int, expected: int) -> None:
    """Hand values for 100 ke- well, read 10 e-, dark 10 e-: gain = 100000 / (2^bits - 1);
    12 bit: sigma = 10.488 e- = 0.4295 DN, 0.5 + 1.29 = 1.79 -> 2 (the floor); 14 bit: 1.718 DN,
    5.66 -> 6; 16 bit: 6.873 DN, 21.12 -> 22."""
    spec = sensor_spec(bit_depth=bits)
    assert spec.detector.effective_bias_dn == expected
    assert detector_parameters_from_spec(spec).bias_dn == expected
    gain = 100_000 / (2**bits - 1)
    assert hand_bias(gain, 10.0, 10.0) == expected


def test_item2_rule_terms_floor_and_cap() -> None:
    kw: dict[str, Any] = {"bit_depth": 16, "gain_electrons_per_dn": 2.0}
    # each noise term raises the bias: read 10, dark 100 (D), offset 30, drnu 0.5 * 100 = 50:
    # sigma = sqrt(100 + 100 + 900 + 2500) = 60 e- = 30 DN -> ceil(0.5 + 90) = 91
    base = default_bias_dn(read_noise_electrons=10.0, dark_electrons=0.0, **kw)
    assert base == hand_bias(2.0, 10.0, 0.0) == 16.0
    assert default_bias_dn(read_noise_electrons=10.0, dark_electrons=100.0, **kw) == hand_bias(
        2.0, 10.0, 100.0
    )
    both = default_bias_dn(
        read_noise_electrons=10.0,
        dark_electrons=100.0,
        offset_nonuniformity_electrons=30.0,
        drnu_relative_std=0.5,
        **kw,
    )
    assert both == hand_bias(2.0, 10.0, 100.0, 30.0, 0.5) == 91.0
    assert both > default_bias_dn(read_noise_electrons=10.0, dark_electrons=100.0, **kw)
    # floor of 2 for a noiseless detector; an integer
    assert default_bias_dn(read_noise_electrons=0.0, dark_electrons=0.0, **kw) == 2.0
    # capped below the largest code: 3 bits (largest DN 7), huge noise -> 6; 1 bit -> 0; 2 bit -> 2
    huge = {"read_noise_electrons": 1e6, "dark_electrons": 0.0, "gain_electrons_per_dn": 1.0}
    assert default_bias_dn(bit_depth=3, **huge) == 6.0
    assert default_bias_dn(bit_depth=2, **huge) == 2.0
    assert default_bias_dn(bit_depth=1, **huge) == 0.0
    assert (
        default_bias_dn(
            bit_depth=8,
            read_noise_electrons=0.0,
            dark_electrons=0.0,
            **{"gain_electrons_per_dn": 1.0},
        )
        == 2.0
    )


@pytest.mark.parametrize("bits", [8, 12, 14, 16, 20])
def test_item2_detector_parameters_and_the_sensor_document_apply_the_same_rule(bits: int) -> None:
    spec = sensor_spec(
        bit_depth=bits,
        read_noise_electrons=17.0,
        offset_nonuniformity_electrons=9.0,
        drnu_relative_std=0.7,
        dark_current_electrons_per_s=20_000.0,
    )
    params = detector_parameters_from_spec(spec)
    assert params.bias_dn == spec.detector.effective_bias_dn
    gain = 100_000 / (2**bits - 1)
    assert params.bias_dn == hand_bias(gain, 17.0, 40.0, 9.0, 0.7) or params.bias_dn == float(
        2**bits - 2
    )
    # an explicit bias is kept, None resolves, NaN is refused
    assert dataclasses.replace(params, bias_dn=3.0).bias_dn == 3.0
    assert make_params(bias_dn=None).bias_dn == hand_bias(100_000 / 65_535, 10.0, 10.0)
    with pytest.raises(InvalidInstrumentParameterError, match="bias_dn"):
        make_params(bias_dn=float("nan"))


@pytest.mark.parametrize("bits", [12, 14, 16])
def test_item2_and_3_default_bias_keeps_the_dark_zero_fraction_below_half_a_percent(
    bits: int,
) -> None:
    """A dark frame (N = 200000 pixels) with the default bias: fewer than 0.5 % of the pixels
    read DN 0 without the reserved zero (EMVA 1288 R4.0, 2.7), at 12, 14 and 16 bits, for the
    sensor document's default detector (read 10 e-, dark 10 e-/s, 1 ms, 100 ke- well); the old
    fixed bias of 2 DN clipped about 0.0 % / 18 % / 41 % of them (the failure fixed here); and
    with the zero reserved (item 3) the readings are max(DN, 1), so under 0.5 % of the dark
    pixels are affected."""
    case = {12: 0, 14: 1, 16: 2}[bits]
    spec = sensor_spec(bit_depth=bits, integration_time_s=1e-3, dark_current_electrons_per_s=10.0)
    params = detector_parameters_from_spec(spec)
    dark = np.zeros(200_000)
    raw = detect(dark, params, seed(6, case), reserve_zero=False)
    zero_fraction = float((raw == 0).mean())
    assert zero_fraction < 0.005, (bits, zero_fraction)
    old = detect(dark, dataclasses.replace(params, bias_dn=2.0), seed(6, case), reserve_zero=False)
    old_fraction = float((old == 0).mean())
    # the regression this fixes: 12 bit 0.0 %, 14 bit 18 %, 16 bit 41 % (bounds well inside)
    assert {12: old_fraction < 0.005, 14: old_fraction > 0.12, 16: old_fraction > 0.30}[bits]
    reserved = detect(dark, params, seed(6, case))
    assert np.array_equal(reserved, np.maximum(raw, 1))
    assert (reserved == 0).sum() == 0
    assert float((reserved != raw).mean()) < 0.005


def test_item2_explicit_bias_is_never_overridden() -> None:
    spec = sensor_spec(bit_depth=16, bias_dn=2.0)
    assert detector_parameters_from_spec(spec).bias_dn == 2.0
    assert spec.detector.effective_bias_dn == 2.0


# =============================================================================================
# Item 3: DN 0 reserved for no-data
# =============================================================================================


def test_item3_valid_readings_are_at_least_one_by_default_and_zero_is_no_data_only() -> None:
    """No bias (explicit) puts half the dark pixels at 0; with the default ``reserve_zero`` they
    read 1 and the only zeros are the no-data elements; the flag is recorded on the result."""
    params = make_params(bit_depth=12, bias_dn=0.0)
    electrons = np.zeros((2, 400, 1))
    electrons[0, 3, 0] = np.nan
    result = detect_block(electrons, params, seed(7))
    assert result.zero_reserved is True
    assert result.dn.min() == NO_DATA_DN == 0
    assert (result.dn[result.valid] >= 1).all()
    assert (result.dn[~result.valid] == 0).all()
    assert int((~result.valid).sum()) == 1
    assert (result.dn == 0).sum() == 1  # only the no-data element
    off = detect_block(electrons, params, seed(7), reserve_zero=False)
    assert off.zero_reserved is False
    assert (off.dn[off.valid] == 0).mean() > 0.3  # valid zeros exist when it is off


def test_item3_the_flag_is_recorded_by_the_pipeline_functions() -> None:
    data = cube(2, 3)
    assert simulate_dn(data, GRID, BANDS, PARAMS, 1).zero_reserved is True
    assert simulate_dn(data, GRID, BANDS, PARAMS, 1, reserve_zero=False).zero_reserved is False
    assert simulate_dn_block(data, GRID, BANDS, PARAMS, 1).zero_reserved is True
    assert (
        simulate_dn_block(data, GRID, BANDS, PARAMS, 1, reserve_zero=False).zero_reserved is False
    )


def test_item3_reserve_zero_argument_checks() -> None:
    one_bit = make_params(bit_depth=1, bias_dn=0.0)
    with pytest.raises(InvalidInstrumentParameterError, match="reserve_zero"):
        detect(np.zeros(3), one_bit, 1)
    assert detect(np.zeros(3), one_bit, 1, reserve_zero=False).dtype == np.uint8
    for bad in (1, "yes", None):
        with pytest.raises(InvalidInstrumentParameterError, match="reserve_zero"):
            detect(np.zeros(3), PARAMS, 1, reserve_zero=bad)  # type: ignore[arg-type]
        with pytest.raises(InvalidInstrumentParameterError, match="reserve_zero"):
            electrons_to_dn(np.zeros(3), PARAMS, reserve_zero=bad)  # type: ignore[arg-type]


def test_item3_electrons_to_dn_reserves_zero_at_the_exact_boundary() -> None:
    """gain 10, bias 0: -100 e- (-10 DN) and 0 e- clip to 1; 10 e- is DN 1; 20 e- is DN 2."""
    p = make_params(bit_depth=8, gain_electrons_per_dn=10.0, bias_dn=0.0)
    e = np.array([-100.0, 0.0, 10.0, 20.0])
    assert electrons_to_dn(e, p).tolist() == [1, 1, 1, 2]
    assert electrons_to_dn(e, p, reserve_zero=False).tolist() == [0, 0, 1, 2]


# =============================================================================================
# Item 4: result fields for products
# =============================================================================================


def test_item4_saturated_is_set_where_the_well_clip_acted_even_if_the_dn_is_below_the_maximum() -> (
    None
):
    """Full-well clip acted (signal 10x the well) with 300 e- read noise (12 DN): the DN of about
    half of the saturated pixels fall below the largest code, so a flag inferred from DN would
    miss them; the recorded flag is True for every pixel."""
    params = make_params(
        bit_depth=12,
        full_well_electrons=100_000.0,
        read_noise_electrons=300.0,
        dark_current_electrons_per_s=0.0,
        bias_dn=0.0,
    )
    result = detect_block(np.full((1, 2000), 1e6), params, seed(8))
    assert result.saturated.all()
    assert (result.dn < params.max_dn).mean() > 0.3  # inferring from DN would miss these
    assert (result.dn == params.max_dn).any()


def test_item4_saturated_is_set_where_the_converter_clip_acted_below_the_well() -> None:
    """8 bit, 100 e-/DN, well 100 ke- (gain below well / 255): 30000 e- is DN 300, clipped to
    255 by the converter with the well far from full."""
    params = make_params(
        bit_depth=8,
        gain_electrons_per_dn=100.0,
        read_noise_electrons=0.0,
        dark_current_electrons_per_s=0.0,
        bias_dn=0.0,
    )
    e = np.array([[1000.0, 20_000.0, 30_000.0, 60_000.0]])  # DN 10, 200, 300, 600
    result = detect_block(e, params, seed(8, 1))
    assert result.saturated.tolist() == [[False, False, True, True]]
    # shot noise is 0.3 DN at 1000 e- and 1.4 DN at 20000 e-: the unsaturated DN are close
    assert abs(int(result.dn[0, 0]) - 10) <= 2
    assert abs(int(result.dn[0, 1]) - 200) <= 8
    assert result.dn[0, 2:].tolist() == [255, 255]


def test_item4_the_converter_clip_flag_is_strict_at_the_largest_code() -> None:
    """8 bit, gain 10, bias 254, no signal, noise or dark: an offset map of +10 e- reads exactly
    code 255 (the largest, nothing clipped: not saturated); +20 e- would be code 256 and is
    clipped (saturated). Deterministic: the offset is added unsampled."""
    params = make_params(
        bit_depth=8,
        gain_electrons_per_dn=10.0,
        read_noise_electrons=0.0,
        dark_current_electrons_per_s=0.0,
        bias_dn=254.0,
    )
    zeros = np.zeros((1, 3))
    result = detect_block(zeros, params, 1, offset_electrons=np.array([[0.0, 10.0, 20.0]]))
    assert result.dn.tolist() == [[254, 255, 255]]
    assert result.saturated.tolist() == [[False, False, True]]


def test_item4_the_well_clip_flag_follows_the_documented_streams_exactly() -> None:
    """With a full well of 12 electrons and a mean signal of 12, about 17 % of the draws equal the
    well exactly (not clipped) and 46 % exceed it (clipped). The flag is compared with the
    comparison ``shot + dark > well`` computed from independently derived literal-key streams."""
    params = make_params(
        bit_depth=12,
        full_well_electrons=12.0,
        read_noise_electrons=0.0,
        dark_current_electrons_per_s=2_500.0,  # D = 5 e-
        bias_dn=0.0,
    )
    root = seed(13)
    signal = np.full((2, 300), 12.0)
    result = detect_block(signal, params, root, frame=1)
    for row in range(2):
        for group, lo, hi in ((0, 0, 256), (1, 256, 300)):
            shot = _oracle_stream(root, 4, 1, row, group, 0).poisson(signal[row, lo:hi])
            dark = _oracle_stream(root, 4, 1, row, group, 1).poisson(5.0, size=hi - lo)
            raw = shot + dark
            assert result.saturated[row, lo:hi].tolist() == (raw > 12).tolist()
    assert 0.2 < result.saturated.mean() < 0.98  # a mix: equality cases are present


def test_item4_saturated_is_false_for_unsaturated_and_for_invalid_elements() -> None:
    e = np.array([[100.0, 5000.0, np.nan, 1e7]])
    result = detect_block(e, PARAMS, seed(8, 2), valid=np.array([[True, True, True, False]]))
    assert result.saturated.tolist() == [[False, False, False, False]]
    assert result.valid.tolist() == [[True, True, False, False]]
    wet = detect_block(np.array([[1e7]]), PARAMS, seed(8, 2))
    assert wet.saturated.tolist() == [[True]]


def test_item4_an_invalid_element_is_never_flagged_saturated_even_with_a_huge_offset() -> None:
    """An invalid element is simulated as 0 signal, but a +1e7 e- offset map would still drive
    its reading into the converter clip; the flag is cleared there (mutation survivor)."""
    offset = np.array([[0.0, 1e7, 1e7]])
    result = detect_block(
        np.array([[100.0, 100.0, np.nan]]),
        PARAMS,
        seed(8, 3),
        valid=np.array([[True, True, False]]),
        offset_electrons=offset,
    )
    assert result.saturated.tolist() == [[False, True, False]]
    assert result.valid.tolist() == [[True, True, False]]
    assert result.dn[0, 2] == NO_DATA_DN


def test_item5_strict_mode_counts_masked_pixels_with_bad_radiance_instead_of_refusing_them() -> (
    None
):
    """``invalid="raise"`` on a masked pixel with negative radiance reports the count of invalid
    elements (the pre-pass applies the mask before the sign check); it must not complain about the
    sign of a value the caller masked (mutation survivor). Unmasked, the pixel is a sign error."""
    data = cube(2, 3)
    data[1, 1, 7] = -0.5
    mask = np.ones((2, 3), dtype=bool)
    mask[1, 1] = False
    with pytest.raises(InvalidSignalError, match=r"2 of 12 output elements are invalid"):
        simulate_dn(data, GRID, BANDS, PARAMS, 1, valid=mask, invalid="raise")
    with pytest.raises(InvalidSignalError, match="non-negative"):
        simulate_dn(data, GRID, BANDS, PARAMS, 1, invalid="raise")


def test_item4_simulate_dn_returns_the_saturation_mask() -> None:
    bright = np.full((2, 3, GRID.size), 5.0)  # far above saturation
    dim = np.full((2, 3, GRID.size), 0.0005)
    assert simulate_dn(bright, GRID, BANDS, PARAMS, 1).saturated.all()
    assert not simulate_dn(dim, GRID, BANDS, PARAMS, 1).saturated.any()


def test_item4_out_arrays_fill_a_memory_mapped_array_block_by_block(tmp_path: Any) -> None:
    """``out_dn``, ``out_valid`` and ``out_saturated`` of ``simulate_dn_block`` write into
    memory-mapped arrays; the tiles assemble to the whole-image result."""
    rows, cols = 4, 300
    data = cube(rows, cols)
    data[1, 5, :] = np.nan
    whole = simulate_dn(data, GRID, BANDS, PARAMS, seed(9))
    shape = (rows, cols, 2)
    dn = np.lib.format.open_memmap(tmp_path / "dn.npy", mode="w+", dtype=np.uint16, shape=shape)
    ok = np.lib.format.open_memmap(tmp_path / "ok.npy", mode="w+", dtype=np.bool_, shape=shape)
    sat = np.lib.format.open_memmap(tmp_path / "sat.npy", mode="w+", dtype=np.bool_, shape=shape)
    for r0, r1 in ((0, 1), (1, 4)):
        for c0, c1 in ((0, 256), (256, 300)):
            tile = simulate_dn_block(
                data[r0:r1, c0:c1],
                GRID,
                BANDS,
                PARAMS,
                seed(9),
                row_start=r0,
                column_start=c0,
                out_dn=dn[r0:r1, c0:c1],
                out_valid=ok[r0:r1, c0:c1],
                out_saturated=sat[r0:r1, c0:c1],
            )
            assert tile.dn.base is not None or tile.dn is dn  # the returned arrays are the outputs
    dn.flush()
    assert np.array_equal(np.asarray(dn), whole.dn)
    assert np.array_equal(np.asarray(ok), whole.valid)
    assert np.array_equal(np.asarray(sat), whole.saturated)
    assert not ok[1, 5].any()
    wrong = np.zeros((1, 3, 2), dtype=np.int32)
    with pytest.raises(InstrumentShapeError, match="out_dn"):
        simulate_dn_block(data[:1, :3], GRID, BANDS, PARAMS, 1, out_dn=wrong)
    with pytest.raises(InstrumentShapeError, match="out_saturated"):
        simulate_dn_block(
            data[:1, :3], GRID, BANDS, PARAMS, 1, out_saturated=np.zeros((1, 3, 3), dtype=bool)
        )


def test_item4_strict_mode_checks_before_simulating(monkeypatch: pytest.MonkeyPatch) -> None:
    """``invalid="raise"`` finds the NaN of the last row, and a masked pixel, before the noise of
    any block is drawn (``detect_block`` is never called), and names the total count."""
    calls: list[int] = []
    real = pipeline.detect_block

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(pipeline, "detect_block", spy)
    data = cube(6, 4)
    data[5, 2, 30] = np.nan  # the 550 nm grid point: inside the 550 nm band, so one pixel, one band
    row_bytes = 4 * GRID.size * 8
    with pytest.raises(InvalidSignalError, match=r"\d+ of 48 output elements are invalid"):
        simulate_dn(data, GRID, BANDS, PARAMS, 1, invalid="raise", max_chunk_bytes=row_bytes)
    assert calls == []
    clean = cube(6, 4)
    mask = np.ones((6, 4), dtype=bool)
    mask[0, 0] = False
    with pytest.raises(InvalidSignalError, match="2 of 48"):
        simulate_dn(
            clean, GRID, BANDS, PARAMS, 1, valid=mask, invalid="raise", max_chunk_bytes=row_bytes
        )
    assert calls == []
    result = simulate_dn(clean, GRID, BANDS, PARAMS, 1, invalid="raise", max_chunk_bytes=row_bytes)
    assert result.valid.all()
    assert len(calls) == 6


def test_item4_a_dn_result_maps_onto_an_orss_io_product() -> None:
    """The documented mapping builds valid ``orss.io`` layers: DN as DIGITAL_NUMBER with nodata=0
    (only when zero is reserved), masks as MASK (bool for Zarr, uint8 for ENVI)."""
    from orss.io import BandTable, Layer, LayerKind

    data = cube(2, 3)
    result = simulate_dn(data, GRID, BANDS, PARAMS, 1)
    bands = BandTable.from_band_set(BANDS)
    nodata = NO_DATA_DN if result.zero_reserved else None
    dn = Layer("dn", result.dn, LayerKind.DIGITAL_NUMBER, "DN", bands=bands, nodata=nodata)
    valid = Layer("dn_valid", result.valid, LayerKind.MASK, "1", bands=bands)
    saturated = Layer("dn_saturated", result.saturated.astype(np.uint8), LayerKind.MASK, "1")
    assert dn.nodata == 0
    assert valid.data.dtype == np.bool_
    assert saturated.data.dtype == np.uint8
    unreserved = simulate_dn(data, GRID, BANDS, PARAMS, 1, reserve_zero=False)
    assert unreserved.zero_reserved is False  # then no nodata value may be declared


# =============================================================================================
# Item 5: masks, input checks, size guards
# =============================================================================================


def test_item5_a_masked_pixel_may_hold_negative_or_infinite_radiance() -> None:
    """``valid`` is applied before the sign and finiteness check (atmospheric correction
    produces negative radiance); the same values on a valid pixel are still refused."""
    data = cube(3, 4)
    mask = np.ones((3, 4), dtype=bool)
    mask[1, 2] = False
    bad = data.copy()
    bad[1, 2, 10] = -0.3
    bad[1, 2, 20] = np.inf
    got = simulate_dn(bad, GRID, BANDS, PARAMS, 1, valid=mask)
    assert not got.valid[1, 2].any()
    assert (got.dn[1, 2] == NO_DATA_DN).all()
    assert got.valid.sum() == 3 * 4 * 2 - 2
    block = simulate_dn_block(bad, GRID, BANDS, PARAMS, 1, valid=mask)
    assert np.array_equal(block.dn, got.dn)
    assert np.array_equal(bad[1, 2, 10:11], [-0.3])  # the caller's array is not modified
    for call in (simulate_dn, simulate_dn_block):
        with pytest.raises(InvalidSignalError, match="non-negative"):
            call(bad, GRID, BANDS, PARAMS, 1)  # no mask: refused
        with pytest.raises(InvalidSignalError, match="non-negative"):
            call(bad, GRID, BANDS, PARAMS, 1, valid=np.ones((3, 4), dtype=bool))
    # a pixel masked in one band only is still a valid pixel in the other: refused
    band_mask = np.ones((3, 4, 2), dtype=bool)
    band_mask[1, 2, 0] = False
    with pytest.raises(InvalidSignalError, match="every band"):
        simulate_dn(bad, GRID, BANDS, PARAMS, 1, valid=band_mask)
    # masked in every band, given per band: accepted
    band_mask[1, 2, :] = False
    assert simulate_dn(bad, GRID, BANDS, PARAMS, 1, valid=band_mask).valid.sum() == 22


def test_item5_detect_block_applies_the_mask_before_the_sign_check() -> None:
    e = np.array([[100.0, -5.0, np.inf, 200.0]])
    ok = np.array([[True, False, False, True]])
    result = detect_block(e, PARAMS, 1, valid=ok)
    assert result.valid.tolist() == ok.tolist()
    assert result.dn[0, 1] == 0 == result.dn[0, 2]
    with pytest.raises(InvalidSignalError, match="non-negative"):
        detect_block(e, PARAMS, 1, valid=np.array([[True, True, False, True]]))
    with pytest.raises(InvalidSignalError, match="non-negative"):
        detect_block(e, PARAMS, 1)
    with pytest.raises(InvalidSignalError, match="2 of 4"):
        detect_block(e, PARAMS, 1, valid=ok, invalid="raise")


@pytest.mark.parametrize("ndim", [0, 1, 4])
def test_item5_a_mask_of_the_wrong_number_of_dimensions_is_refused(ndim: int) -> None:
    data = cube(3, 4)
    wrong = np.ones((2,) * ndim, dtype=bool) if ndim else np.ones((), dtype=bool)
    if ndim == 1:
        wrong = np.ones(2, dtype=bool)  # a 1-D mask of n_bands used to be read per band
    for call in (simulate_dn, simulate_dn_block):
        with pytest.raises(InstrumentShapeError, match="dimension"):
            call(data, GRID, BANDS, PARAMS, 1, valid=wrong)
    with pytest.raises(InstrumentShapeError, match="dimension"):
        detect_block(np.ones((3, 4, 2)), PARAMS, 1, valid=np.ones(2, dtype=bool))
    with pytest.raises(InstrumentShapeError, match="dimension"):
        detect_block(np.ones((3, 4, 2)), PARAMS, 1, valid=np.ones((3, 4), dtype=bool))
    # the two accepted forms: per pixel and per pixel and band
    assert simulate_dn(data, GRID, BANDS, PARAMS, 1, valid=np.ones((3, 4), dtype=bool)).valid.all()
    assert simulate_dn(
        data, GRID, BANDS, PARAMS, 1, valid=np.ones((3, 4, 2), dtype=bool)
    ).valid.all()


def test_item5_a_single_spectrum_accepts_a_scalar_or_per_band_mask() -> None:
    spectrum = cube(1, 1)[0, 0]
    assert simulate_dn(spectrum, GRID, BANDS, PARAMS, 1, valid=np.True_).valid.all()
    got = simulate_dn(spectrum, GRID, BANDS, PARAMS, 1, valid=np.array([True, False]))
    assert got.valid.tolist() == [True, False]
    with pytest.raises(InstrumentShapeError, match="dimension"):
        simulate_dn(spectrum, GRID, BANDS, PARAMS, 1, valid=np.ones((1, 2), dtype=bool))


def test_item5_a_masked_cube_equals_the_cube_with_zero_radiance_there_on_valid_elements() -> None:
    """Masking a pixel is the same as giving it 0 radiance: the valid elements are bit-identical
    (the masked pixel is simulated as 0 and overwritten)."""
    rows, cols = 4, 300
    data = cube(rows, cols)
    rng = np.random.default_rng(seed(10))
    mask = rng.random((rows, cols)) > 0.2
    masked = simulate_dn(data, GRID, BANDS, PARAMS, seed(10), valid=mask)
    zeroed = data.copy()
    zeroed[~mask] = 0.0
    reference = simulate_dn(zeroed, GRID, BANDS, PARAMS, seed(10))
    assert np.array_equal(masked.dn[mask], reference.dn[mask])
    assert np.array_equal(masked.saturated[mask], reference.saturated[mask])
    assert masked.valid[mask].all()
    assert not masked.valid[~mask].any()
    assert (~mask).sum() > 100  # many pixels were masked


def test_item5_masking_shifts_later_draws_in_its_row_and_group_only() -> None:
    """The documented limit: masking a pixel changes the later elements' draws within the same
    row and column group (statistically equivalent, not bitwise equal); other groups, rows and
    frames are unchanged."""
    e = np.full((2, 600), 5_000.0)
    ok = np.ones_like(e, dtype=bool)
    ok[0, 2] = False
    plain = detect_block(e, PARAMS, seed(11))
    masked = detect_block(e, PARAMS, seed(11), valid=ok)
    assert (plain.dn[0, 3:256] != masked.dn[0, 3:256]).any()  # later elements of the group moved
    assert np.array_equal(plain.dn[0, :2], masked.dn[0, :2])  # earlier ones did not
    assert np.array_equal(plain.dn[0, 256:], masked.dn[0, 256:])  # other groups
    assert np.array_equal(plain.dn[1], masked.dn[1])  # other rows
    other_frame = detect_block(e, PARAMS, seed(11), frame=1)
    other_frame_masked = detect_block(e, PARAMS, seed(11), frame=1, valid=ok)
    assert np.array_equal(other_frame.dn[0, 256:], other_frame_masked.dn[0, 256:])


@pytest.mark.parametrize(
    "build",
    [
        lambda **kw: FixedPatternMap("zzz", 0.1, 1, (3,), **kw),  # type: ignore[arg-type]
        lambda **kw: FixedPatternMap("prnu", 0.1001, 1, (3,), **kw),
        lambda **kw: FixedPatternMap("prnu", -0.1, 1, (3,), **kw),
        lambda **kw: FixedPatternMap("dark_current", 2.001, 1, (3,), **kw),
        lambda **kw: FixedPatternMap("offset", float("nan"), 1, (3,), **kw),
        lambda **kw: FixedPatternMap("offset", float("inf"), 1, (3,), **kw),
        lambda **kw: FixedPatternMap("offset", True, 1, (3,), **kw),  # type: ignore[arg-type]
        lambda **kw: FixedPatternMap("prnu", 0.01, None, (3,), **kw),  # type: ignore[arg-type]
        lambda **kw: FixedPatternMap("prnu", 0.01, np.random.default_rng(1), (3,), **kw),  # type: ignore[arg-type]
        lambda **kw: FixedPatternMap("prnu", 0.01, 1, (0,), **kw),
        lambda **kw: FixedPatternMap("prnu", 0.01, 1, (), **kw),
        lambda **kw: FixedPatternMap("prnu", 0.01, 1, (3,), np.int32, **kw),  # type: ignore[arg-type]
    ],
)
def test_item5_a_fixed_pattern_map_built_directly_is_validated_like_the_factories(
    build: Any,
) -> None:
    with pytest.raises((InvalidInstrumentParameterError, InstrumentShapeError)):
        build()


def test_item5_a_fixed_pattern_map_built_directly_matches_the_factory() -> None:
    direct = FixedPatternMap("prnu", 0.05, 7, (20, 2))  # an int seed is converted
    factory = prnu_pattern((20, 2), relative_std=0.05, seed=7)
    assert np.array_equal(direct.block(0, 2), factory.block(0, 2))
    assert direct.dtype is np.float32
    limits = [
        FixedPatternMap("prnu", 0.1, 1, (3,)),
        FixedPatternMap("dark_current", 2.0, 1, (3,)),
        FixedPatternMap("offset", 0.0, 1, (3,), np.float64),
    ]
    assert [m.kind for m in limits] == ["prnu", "dark_current", "offset"]
    assert limits[2].dtype is np.float64
    # the other two factories
    assert dark_current_pattern((3,), relative_std=0.1, seed=1).kind == "dark_current"
    assert offset_pattern((3,), std_electrons=1.0, seed=1).kind == "offset"


def test_item5_a_nan_gain_is_refused_and_a_denormal_gain_is_refused_without_a_warning() -> None:
    with pytest.raises(InvalidInstrumentParameterError, match="gain_electrons_per_dn"):
        make_params(gain_electrons_per_dn=float("nan"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for gain in (5e-324, 1e-300, 1e-7, 1e10):
            with pytest.raises(InvalidInstrumentParameterError, match="gain_electrons_per_dn"):
                make_params(gain_electrons_per_dn=gain)
        assert make_params(gain_electrons_per_dn=1e-6).gain_electrons_per_dn == 1e-6
        assert make_params(gain_electrons_per_dn=1e9).gain_electrons_per_dn == 1e9
    assert make_params(gain_electrons_per_dn=None).gain_electrons_per_dn == pytest.approx(
        100_000 / 65_535, rel=1e-12, abs=0
    )


def test_item5_analytic_snr_with_zero_total_variance_says_so() -> None:
    """The variance can only be 0 if ``gain^2 / 12`` underflows, which the parameters refuse; a
    parameters object forced past its own validation shows the guard (no silent NaN)."""
    params = make_params()
    object.__setattr__(params, "gain_electrons_per_dn", 1e-200)
    object.__setattr__(params, "read_noise_electrons", 0.0)
    object.__setattr__(params, "dark_current_electrons_per_s", 0.0)
    with pytest.raises(InvalidSignalError, match="variance is 0"):
        analytic_snr(np.array([0.0, 5.0]), params)


def test_item5_size_guards_refuse_before_allocating_and_are_exact_to_the_byte() -> None:
    """Each function refuses an output above ``max_output_bytes``: a limit of one byte below the
    need raises ``InstrumentOutputTooLargeError``, exactly the need passes."""
    data = cube(2, 3)  # 6 pixels, 2 bands -> 12 output elements
    n_out = 12
    cases: list[tuple[str, Any, int]] = [
        (
            "band_photon_radiance",
            lambda m: band_photon_radiance(data, GRID, BANDS, max_output_bytes=m),
            n_out * 8,
        ),
        (
            "band_radiance",
            lambda m: band_radiance(data, GRID, BANDS, max_output_bytes=m),
            n_out * 16,
        ),
        (
            "signal_electrons",
            lambda m: signal_electrons(data, GRID, BANDS, PARAMS, max_output_bytes=m),
            n_out * 16,
        ),
        (
            "snr_for_radiance",
            lambda m: snr_for_radiance(data, GRID, BANDS, PARAMS, max_output_bytes=m),
            n_out * 136,  # the larger of the electrons (16) and the budget (136)
        ),
        (
            "analytic_snr",
            lambda m: analytic_snr(np.ones(12), PARAMS, max_output_bytes=m),
            12 * 136,
        ),
        (
            "collect_charge",
            lambda m: collect_charge(np.ones((2, 6)), PARAMS, 1, max_output_bytes=m),
            12 * 16,
        ),
        (
            "add_read_noise",
            lambda m: add_read_noise(np.ones((2, 6)), PARAMS, 1, max_output_bytes=m),
            12 * 16,
        ),
        (
            "add_offset_pattern",
            lambda m: add_offset_pattern(np.ones((2, 6)), None, max_output_bytes=m),
            12 * 16,
        ),
        (
            "electrons_to_dn",
            lambda m: electrons_to_dn(np.ones((2, 6)), PARAMS, max_output_bytes=m),
            12 * (8 + 2),
        ),
    ]
    for name, call, needed in cases:
        call(needed)  # exactly enough
        with pytest.raises(InstrumentOutputTooLargeError, match="max_output_bytes"):
            call(needed - 1)
        assert name


def test_item5_size_guards_do_not_allocate_for_a_huge_view() -> None:
    """A broadcast view of 3e9 elements (no memory behind it) is refused by the default limit
    without reading or allocating anything."""
    import tracemalloc

    view = np.broadcast_to(np.zeros(3), (1000, 10**6, 3))
    tracemalloc.start()
    try:
        for call in (
            lambda: collect_charge(view, PARAMS, 1),
            lambda: add_read_noise(view, PARAMS, 1),
            lambda: add_offset_pattern(view, None),
            lambda: electrons_to_dn(view, PARAMS),
            lambda: analytic_snr(view, PARAMS),
        ):
            with pytest.raises(InstrumentOutputTooLargeError):
                call()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2**20


# =============================================================================================
# Item 6: tests the reviewers found missing or wrong
# =============================================================================================


def test_item6_snr_total_against_a_hand_value_with_the_default_include_fixed_pattern() -> None:
    """S = 5000 e-, D = 10 e-, read 10 e-, gain 100000/65535 = 1.5259 e-/DN, PRNU 0.02, DRNU 0.5,
    offset 6 e-:
        temporal = 5000 + 10 + 100 + gain^2 / 12 = 5110.194
        spatial  = (0.02 * 5000)^2 + (0.5 * 10)^2 + 6^2 = 10000 + 25 + 36 = 10061
        SNR_temporal = 5000 / sqrt(5110.194) = 69.944;  SNR_total = 5000 / sqrt(15171.194) = 40.594
    ``snr`` follows ``include_fixed_pattern`` (default False: the temporal one)."""
    params = make_params(
        prnu_relative_std=0.02, drnu_relative_std=0.5, offset_nonuniformity_electrons=6.0
    )
    result = analytic_snr(np.array([5000.0]), params)  # default include_fixed_pattern=False
    assert float(result.snr_total[0]) == pytest.approx(40.59383881507504, rel=1e-9, abs=0)
    assert float(result.snr_temporal[0]) == pytest.approx(69.9441358896911, rel=1e-9, abs=0)
    assert float(result.snr[0]) == float(result.snr_temporal[0])
    assert float(result.snr_total[0]) < 0.6 * float(result.snr_temporal[0])
    assert float(result.total_variance_e2[0]) == pytest.approx(5110.194031457703, rel=1e-9, abs=0)
    with_fp = analytic_snr(np.array([5000.0]), params, include_fixed_pattern=True)
    assert float(with_fp.snr[0]) == float(with_fp.snr_total[0])
    assert float(with_fp.total_variance_e2[0]) == pytest.approx(15171.194031457703, rel=1e-9, abs=0)
    # independent re-derivation of the hand value
    expected = 5000.0 / math.sqrt(5000 + 10 + 100 + (100_000 / 65_535) ** 2 / 12 + 10061)
    assert float(result.snr_total[0]) == pytest.approx(expected, rel=1e-12, abs=0)


def _flag_params(bias_dn: float, read: float) -> DetectorParameters:
    """gain 1 e-/DN, no dark: noise before quantisation = read (at S = 0), margin from DN 0 =
    (bias - 0.5) DN."""
    return make_params(
        bit_depth=16,
        gain_electrons_per_dn=1.0,
        read_noise_electrons=read,
        dark_current_electrons_per_s=0.0,
        bias_dn=bias_dn,
    )


@pytest.mark.parametrize(("read", "valid"), [(0.45, False), (0.55, True)])
def test_item6_validity_flag_at_the_noise_boundary(read: float, valid: bool) -> None:
    """EMVA C.4: noise before quantisation of at least 0.5 DN. 0.45 DN is invalid and 0.55 DN is
    valid (margins of 0.05 DN each side of the 0.5 boundary; bias 50 so the DN 0 clip is far)."""
    result = analytic_snr(np.array([0.0]), _flag_params(50.0, read))
    assert bool(result.approximations_valid[0]) is valid


@pytest.mark.parametrize(("bias", "valid"), [(3.4, False), (3.6, True)])
def test_item6_validity_flag_at_the_clear_of_zero_boundary(bias: float, valid: bool) -> None:
    """Read noise 1 DN: the reading must be 3 sigma above the zero clip, (bias - 0.5) DN >= 3 DN:
    bias 3.4 (2.9 DN) is invalid, 3.6 (3.1 DN) is valid (margin 0.1 DN each side of 3.5)."""
    result = analytic_snr(np.array([0.0]), _flag_params(bias, 1.0))
    assert bool(result.approximations_valid[0]) is valid


def test_item6_an_offset_map_of_100_electrons_raises_the_dn_by_100_over_gain() -> None:
    """gain 4 e-/DN, no read noise or dark: DN = rint(E / 4 + bias); a +100 e- offset map adds
    exactly 25 DN; with noise the mean rises by 25 (|z| < 5)."""
    params = make_params(
        bit_depth=16,
        gain_electrons_per_dn=4.0,
        read_noise_electrons=0.0,
        dark_current_electrons_per_s=0.0,
        bias_dn=10.0,
    )
    signal = np.zeros((4, 50))  # no signal, no noise: DN = bias exactly
    plain = detect(signal, params, 1)
    shifted = detect(signal, params, 1, offset_electrons=np.full((4, 50), 100.0))
    assert plain.tolist() == np.full((4, 50), 10).tolist()
    assert shifted.tolist() == np.full((4, 50), 35).tolist()
    noisy = make_params(
        bit_depth=16,
        gain_electrons_per_dn=4.0,
        read_noise_electrons=10.0,
        dark_current_electrons_per_s=0.0,
        bias_dn=10.0,
    )
    n = 20_000
    a = detect(np.full((1, n), 2000.0), noisy, seed(12)).astype(np.float64)
    b = detect(np.full((1, n), 2000.0), noisy, seed(12), offset_electrons=100.0 + np.zeros((1, n)))
    sigma_dn = math.sqrt((2000.0 + 100.0) / 16.0 + 1 / 12)
    shift = b.astype(np.float64).mean() - a.mean()
    # the same noise realisation: the difference of means is 25 up to the rounding of each
    # element (uniform, sd 0.29 / sqrt(n) of the mean, bounded by z)
    assert abs(shift - 25.0) / (0.3 / math.sqrt(n)) < Z_MAX
    assert sigma_dn > 0


def test_item6_se_ratio_bounds_are_the_five_sigma_chi_squared_bounds() -> None:
    """The bounds used by the Monte Carlo tests replace ``0.4 < se_ratio < 2.5``: 9 degrees of
    freedom, two-sided 5-sigma probability 5.7e-7 (so a false failure is a 5-sigma event)."""
    low, high = se_ratio_bounds(10, 5.0)
    p = 2 * norm.sf(5.0)
    # se_ratio = sigma / s with 9 s^2 / sigma^2 ~ chi2(9): P(se_ratio outside) = p
    assert chi2.sf(9.0 / low**2, 9) + chi2.cdf(9.0 / high**2, 9) == pytest.approx(
        p, rel=1e-6, abs=0
    )
    assert low == pytest.approx(0.4342, abs=5e-4, rel=0)
    assert high == pytest.approx(7.2308, abs=5e-3, rel=0)


def test_item6_stale_name_and_seed_hygiene() -> None:
    """The renamed determinism test exists; the parametrised Monte Carlo tests no longer spawn
    from module-level seeds inside the test body (``explicit_seed`` keys instead)."""
    import inspect

    import test_noise

    assert hasattr(test_noise, "test_same_seed_same_output_and_a_different_seed_differs")
    assert not hasattr(test_noise, "test_determinism_same_generator_state_same_output")
    for name in (
        "test_electron_mean_and_variance_match_analytic",
        "test_dn_mean_and_variance_match_analytic",
        "test_pixel_to_pixel_statistics_match_the_fixed_pattern_budget",
    ):
        source = inspect.getsource(getattr(test_noise, name))
        assert "explicit_seed" in source
        assert ".spawn(N_RENDERS)" not in source


# =============================================================================================
# Item 7: documentation that is testable
# =============================================================================================


def test_item7_output_too_large_error_hierarchy_is_as_documented() -> None:
    """``InstrumentOutputTooLargeError`` is an ``InstrumentError`` and, through
    ``OutputTooLargeError``, a ``SpectralError`` (moving that base would break ``orss.core``'s
    own test of the hierarchy); the docs say so."""
    from pathlib import Path

    from orss.errors import (
        InstrumentError,
        OutputTooLargeError,
        SpectralError,
    )

    assert issubclass(InstrumentOutputTooLargeError, InstrumentError)
    assert issubclass(InstrumentOutputTooLargeError, OutputTooLargeError)
    assert issubclass(OutputTooLargeError, SpectralError)
    doc = (Path(__file__).parents[2] / "docs" / "science" / "physics" / "instrument.md").read_text()
    for word in ("SpectralError", "OutputTooLargeError"):
        assert word in doc


def test_item7_the_pipeline_memory_statement_is_the_measured_one() -> None:
    from pathlib import Path

    text = (Path(pipeline.__file__)).read_text()
    assert "about 3 * block bytes" not in text
    assert "1.2 to 1.6 blocks" in text
    doc = (Path(__file__).parents[2] / "docs" / "science" / "physics" / "instrument.md").read_text()
    assert "measured 1.2" in doc
