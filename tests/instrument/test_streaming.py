"""WP-1.6b item 1 (streaming and reproducible noise at any block size) and item 6 (threads).

Oracles: the documented stream derivation written out independently with NumPy generators; the
whole-image result for every split of the image into blocks; ``tracemalloc`` for memory.
Seeds: one root ``SeedSequence(160_601)`` spawned once into the named ``S_...`` entries; a
entry needing several independent seeds spawns from itself once at import.
"""

from __future__ import annotations

import itertools
import math
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest
from instrument_kit import make_params, sensor_spec

from orss.core import SpectralGrid
from orss.instrument import (
    FixedPatternMap,
    add_read_noise,
    band_set_from_spec,
    collect_charge,
    dark_current_pattern,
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

(
    S_FRAME,
    S_PRNU,
    S_DRNU,
    S_OFFSET,
    S_CUBE,
    S_DERIVATION,
    S_INDEPENDENCE,
    S_MEMORY,
    S_THREADS,
    S_BLOCKS,
    S_ROOT_SEQUENCE,
    S_FLOAT32,
    *S_ORDER,  # four entries for the shuffles
    S_WORKERS_ROOT,
) = np.random.SeedSequence(160_601).spawn(17)
MEM_SEEDS = S_MEMORY.spawn(5)  # 0: scene, 1-3: the maps, 4: noise
S_WORKERS = S_WORKERS_ROOT.spawn(8)

ROWS, COLS = 7, 5
GRID = SpectralGrid.regular(400.0, 900.0, 2.0)
SPEC = sensor_spec(centres_nm=(480.0, 600.0, 720.0), fwhm_nm=40.0, bit_depth=12, bias_dn=5.0)
PARAMS = detector_parameters_from_spec(SPEC)
BANDS = band_set_from_spec(SPEC, GRID)
N_BANDS = 3
ROW_BYTES = COLS * GRID.size * 8  # float64 radiance bytes of one row


def cube() -> np.ndarray:
    return np.random.default_rng(S_CUBE).uniform(0.005, 0.08, (ROWS, COLS, GRID.size))


def lazy_maps() -> dict[str, FixedPatternMap]:
    row = (COLS, N_BANDS)
    return {
        "prnu_gain": prnu_pattern(row, relative_std=0.05, seed=S_PRNU),
        "dark_current_gain": dark_current_pattern(row, relative_std=0.5, seed=S_DRNU),
        "offset_electrons": offset_pattern(row, std_electrons=5.0, seed=S_OFFSET),
    }


def array_maps() -> dict[str, np.ndarray]:
    shape = (ROWS, COLS, N_BANDS)
    return {
        "prnu_gain": make_prnu_map(shape, relative_std=0.05, seed=S_PRNU),
        "dark_current_gain": make_dark_current_map(shape, relative_std=0.5, seed=S_DRNU),
        "offset_electrons": make_offset_map(shape, std_electrons=5.0, seed=S_OFFSET),
    }


# ----------------------------------------------------------------- bit-identical at any block size


@pytest.mark.parametrize("rows_per_block", [1, 2, 3, 6, ROWS, 100])
@pytest.mark.parametrize("maps", ["arrays", "lazy"])
def test_simulate_dn_is_bit_identical_for_every_block_size(rows_per_block: int, maps: str) -> None:
    """Item 1: the DN do not depend on the block size (1 row, a few rows, the whole image), with
    maps given as whole arrays or generated lazily block by block. ``max_chunk_bytes`` sets the
    rows per block (never fewer than one)."""
    kw = array_maps() if maps == "arrays" else lazy_maps()
    whole = simulate_dn(cube(), GRID, BANDS, PARAMS, S_FRAME, max_chunk_bytes=2**40, **kw)
    split = simulate_dn(
        cube(), GRID, BANDS, PARAMS, S_FRAME, max_chunk_bytes=rows_per_block * ROW_BYTES, **kw
    )
    assert np.array_equal(split.dn, whole.dn)
    assert np.array_equal(split.valid, whole.valid)
    assert whole.dn.mean() > 50  # the cube produced a signal, so the comparison is not trivial


def test_lazy_and_whole_array_maps_give_the_same_dn() -> None:
    """Item 1: ``FixedPatternMap`` objects and the arrays from ``make_*_map`` with the same seeds
    are the same map, so the DN agree bit for bit."""
    a = simulate_dn(cube(), GRID, BANDS, PARAMS, S_FRAME, **array_maps())
    b = simulate_dn(cube(), GRID, BANDS, PARAMS, S_FRAME, **lazy_maps())
    assert np.array_equal(a.dn, b.dn)


@pytest.mark.parametrize("order_seed", range(4))
def test_blocks_processed_in_shuffled_order_equal_the_whole_image(order_seed: int) -> None:
    """Item 1: tiles of uneven sizes simulated in a random order with ``simulate_dn_block``
    assemble into the whole-image result."""
    data = cube()
    maps = array_maps()
    whole = simulate_dn(data, GRID, BANDS, PARAMS, S_FRAME, **maps)
    rng = np.random.default_rng(S_ORDER[order_seed])
    edges = [0, *sorted(rng.choice(np.arange(1, ROWS), size=3, replace=False).tolist()), ROWS]
    tiles = list(itertools.pairwise(edges))
    out = np.zeros_like(whole.dn)
    for index in rng.permutation(len(tiles)):
        start, stop = tiles[index]
        tile = simulate_dn_block(
            data[start:stop],
            GRID,
            BANDS,
            PARAMS,
            S_FRAME,
            row_start=start,
            **{name: m[start:stop] for name, m in maps.items()},
        )
        out[start:stop] = tile.dn
    assert np.array_equal(out, whole.dn)


def test_detect_block_rows_equal_rows_of_the_whole_block() -> None:
    """Item 1: ``detect_block`` on one row at a time (``row_start`` = its absolute row) equals
    ``detect_block`` on the whole block, for every row."""
    rng = np.random.default_rng(S_ORDER[0])
    electrons = rng.uniform(0.0, 9e4, (ROWS, COLS, N_BANDS))
    maps = array_maps()
    whole = detect_block(electrons, PARAMS, S_FRAME, **maps)
    for row in rng.permutation(ROWS):
        one = detect_block(
            electrons[row : row + 1],
            PARAMS,
            S_FRAME,
            row_start=int(row),
            **{name: m[row : row + 1] for name, m in maps.items()},
        )
        assert np.array_equal(one.dn[0], whole.dn[row])


def test_a_row_does_not_depend_on_the_rows_around_it() -> None:
    """Changing another row's signal leaves this row's DN unchanged (no shared draw order)."""
    electrons = np.full((4, 6), 5_000.0)
    base = collect_charge(electrons, PARAMS, S_FRAME)
    changed = electrons.copy()
    changed[0] = 50_000.0
    changed[3] = 0.0
    again = collect_charge(changed, PARAMS, S_FRAME)
    assert np.array_equal(base[1:3], again[1:3])
    assert not np.array_equal(base[0], again[0])


def test_frames_are_independent_and_reproducible() -> None:
    """Item 1: the frame number is part of the stream key: frame 0 and 1 differ, each repeats
    exactly, and their noise is uncorrelated. A flat 32 x 32 cube without maps has the same
    mean DN everywhere, so the correlation of two frames measures the correlation of their
    noise: identical frames would give 1, independent ones 0 with SE 1 / sqrt(n); bound
    5 / sqrt(n), n = 32 x 32 x 3."""
    flat = np.full((32, 32, GRID.size), 0.03)
    f0 = simulate_dn(flat, GRID, BANDS, PARAMS, S_FRAME, frame=0).dn
    f1 = simulate_dn(flat, GRID, BANDS, PARAMS, S_FRAME, frame=1).dn
    f1_again = simulate_dn(flat, GRID, BANDS, PARAMS, S_FRAME, frame=1).dn
    assert not np.array_equal(f0, f1)
    assert np.array_equal(f1, f1_again)
    r = np.corrcoef(f0.ravel().astype(np.float64), f1.ravel().astype(np.float64))[0, 1]
    # Bands differ in mean, so remove the per-band mean before correlating the noise.
    n0 = f0.astype(np.float64) - f0.astype(np.float64).mean(axis=(0, 1))
    n1 = f1.astype(np.float64) - f1.astype(np.float64).mean(axis=(0, 1))
    r_noise = float((n0 * n1).sum() / np.sqrt((n0**2).sum() * (n1**2).sum()))
    assert r > 0.5  # the shared band means do correlate the raw frames
    assert abs(r_noise) < 5.0 / math.sqrt(f0.size)


def test_results_do_not_depend_on_other_use_of_the_seed_sequence() -> None:
    """Item 1: the derivation uses no global spawn counter: spawning children from the same
    ``SeedSequence`` before, between or after the calls does not change the output."""
    root = S_ROOT_SEQUENCE
    first = collect_charge(np.full((3, 4), 100.0), PARAMS, root)
    root.spawn(7)
    second = collect_charge(np.full((3, 4), 100.0), PARAMS, root)
    assert np.array_equal(first, second)
    fresh = collect_charge(
        np.full((3, 4), 100.0),
        PARAMS,
        np.random.SeedSequence(S_ROOT_SEQUENCE.entropy, spawn_key=S_ROOT_SEQUENCE.spawn_key),
    )
    assert np.array_equal(first, fresh)


def test_int_seed_and_seed_sequence_agree() -> None:
    """An int, a sequence of ints and the equivalent ``SeedSequence`` are the same seed."""
    x = np.full((2, 3), 300.0)
    value = 160_611  # an int entropy; the same value in each accepted spelling
    a = collect_charge(x, PARAMS, value)
    b = collect_charge(x, PARAMS, np.random.SeedSequence(value))
    c = collect_charge(x, PARAMS, [value])
    d = collect_charge(x, PARAMS, np.int64(value))
    assert np.array_equal(a, b)
    assert np.array_equal(a, c)
    assert np.array_equal(a, d)


# ------------------------------------------------------------------- the documented derivation


ORACLE_DOMAIN = 0x4F525353494E5354  # "ORSS" "INST": the first element of every key (literal)


def stream(root: np.random.SeedSequence, *key: int) -> np.random.Generator:
    """The documented derivation, written out with NumPy only and with the literal domain
    constant (independent of streams.py: nothing is imported from the implementation): the
    entropy words plus their number, and the spawn key ``root.spawn_key + (DOMAIN, *key)``."""
    entropy = root.entropy
    words = [entropy] if isinstance(entropy, int) else [int(w) for w in entropy]
    child = np.random.SeedSequence(
        entropy=[*words, len(words)],
        spawn_key=(*root.spawn_key, ORACLE_DOMAIN, *key),
        pool_size=root.pool_size,
    )
    return np.random.Generator(np.random.PCG64(child))


def test_noise_rows_follow_the_documented_stream_derivation() -> None:
    """WP-1.6c item 1: row ``r`` of frame ``f`` and column group ``g`` draws shot from the literal
    key ``(4, f, r, g, 0)``, dark from ``(4, f, r, g, 1)`` and read noise from
    ``(4, f, r, g, 2)`` (after the domain constant); reproduced here with plain NumPy generators
    and literal numbers, for rows starting at an offset (4 columns: one group, number 0)."""
    root = S_DERIVATION
    params = make_params(read_noise_electrons=7.0, dark_current_electrons_per_s=5_000.0)  # D = 10
    signal = np.random.default_rng(root).uniform(1.0, 5_000.0, (3, 4))
    row_start, frame = 11, 2
    charge = collect_charge(signal, params, root, row_start=row_start, frame=frame)
    noisy = add_read_noise(charge, params, root, row_start=row_start, frame=frame)
    for i in range(3):
        row = row_start + i
        shot = stream(root, 4, frame, row, 0, 0).poisson(signal[i])
        dark = stream(root, 4, frame, row, 0, 1).poisson(10.0, size=4)
        expected_charge = np.minimum(shot + dark, params.full_well_electrons)
        assert np.array_equal(charge[i], expected_charge)
        z = stream(root, 4, frame, row, 0, 2).standard_normal(4)
        assert np.array_equal(noisy[i], charge[i] + 7.0 * z)


def test_map_rows_follow_the_documented_stream_derivation() -> None:
    """Row ``r`` of a PRNU map is ``1 + s z`` with ``z`` from the literal key ``(1, r, 0)``
    (PRNU tag 1, row, column group 0); the block starting at row 3 reproduces rows 3.. of the
    whole map."""
    prnu = make_prnu_map((6, 4, 2), relative_std=0.05, seed=S_PRNU, dtype=np.float64)
    for row in range(6):
        z = stream(S_PRNU, 1, row, 0).standard_normal((4, 2))
        assert np.array_equal(prnu[row], 1.0 + 0.05 * z)
    block = prnu_pattern((4, 2), relative_std=0.05, seed=S_PRNU, dtype=np.float64).block(3, 2)
    assert np.array_equal(block, prnu[3:5])


# ---------------------------------------------------------------------------------------- maps


@pytest.mark.parametrize("kind", ["prnu", "dark_current", "offset"])
def test_map_blocks_equal_rows_of_the_whole_map_in_any_order(kind: str) -> None:
    """Item 1: whole-map and block generation agree bit for bit for blocks of 1, 2 and 3 rows
    generated in a shuffled order; the value of a pixel does not depend on its position in the
    block."""
    seed = S_BLOCKS
    shape = (9, 5, 3)
    if kind == "prnu":
        whole = make_prnu_map(shape, relative_std=0.05, seed=seed)
        pattern = prnu_pattern(shape[1:], relative_std=0.05, seed=seed)
    elif kind == "dark_current":
        whole = make_dark_current_map(shape, relative_std=0.7, seed=seed)
        pattern = dark_current_pattern(shape[1:], relative_std=0.7, seed=seed)
    else:
        whole = make_offset_map(shape, std_electrons=4.0, seed=seed)
        pattern = offset_pattern(shape[1:], std_electrons=4.0, seed=seed)
    rng = np.random.default_rng(S_ORDER[1])
    for size in (1, 2, 3):
        pieces = [(a, min(a + size, 9)) for a in range(0, 9, size)]
        out = np.empty_like(whole)
        for index in rng.permutation(len(pieces)):
            a, b = pieces[index]
            out[a:b] = pattern.block(a, b - a)
        assert np.array_equal(out, whole)


def test_float32_storage_is_the_float64_value_rounded_once() -> None:
    """Item 1: maps default to float32 (4 bytes per element). The values are computed in float64
    and rounded once, so the relative error is at most 2^-24 (half an ulp, 6e-8); against a
    pattern spread of s >= 1e-3 that is at most 6e-5 of it, and statistics are unchanged."""
    for factory, kwargs in (
        (make_prnu_map, {"relative_std": 0.02}),
        (make_dark_current_map, {"relative_std": 1.0}),
        (make_offset_map, {"std_electrons": 3.0}),
    ):
        f32 = factory((40, 40, 3), seed=S_FLOAT32, **kwargs)  # type: ignore[operator]
        f64 = factory((40, 40, 3), seed=S_FLOAT32, dtype=np.float64, **kwargs)  # type: ignore[operator]
        assert f32.dtype == np.float32
        assert f64.dtype == np.float64
        assert np.array_equal(f32, f64.astype(np.float32))
        error = np.abs(f32.astype(np.float64) - f64)
        assert (error <= np.abs(f64) * 2.0**-24 + 1e-300).all()


def test_maps_sharing_a_seed_value_are_not_copies_of_each_other() -> None:
    """Item 1: the stream tag is part of the key, so one seed can feed all three maps: their
    underlying standard normals are uncorrelated (|r| < 5 / sqrt(n) over n = 2e5 pixels)."""
    n, s_p, s_d, s_o = 200_000, 0.05, 0.5, 4.0
    f64 = {"dtype": np.float64}
    g = make_prnu_map((n,), relative_std=s_p, seed=S_INDEPENDENCE, **f64)
    k = make_dark_current_map((n,), relative_std=s_d, seed=S_INDEPENDENCE, **f64)
    o = make_offset_map((n,), std_electrons=s_o, seed=S_INDEPENDENCE, **f64)
    sigma2 = math.log1p(s_d**2)
    z_p = (g - 1.0) / s_p
    z_d = (np.log(k) + 0.5 * sigma2) / math.sqrt(sigma2)
    z_o = o / s_o
    bound = 5.0 / math.sqrt(n)
    assert abs(np.corrcoef(z_p, z_d)[0, 1]) < bound
    assert abs(np.corrcoef(z_p, z_o)[0, 1]) < bound
    assert abs(np.corrcoef(z_d, z_o)[0, 1]) < bound
    assert not np.array_equal(z_p, z_o)


def test_neighbouring_rows_are_uncorrelated() -> None:
    """Item 1: rows come from separate streams; neighbouring rows of a PRNU map are uncorrelated
    (|r| < 5 / sqrt(n), n = 2e5 values per row)."""
    n = 200_000
    m = make_prnu_map((4, n), relative_std=0.05, seed=S_INDEPENDENCE, dtype=np.float64)
    bound = 5.0 / math.sqrt(n)
    for a, b in ((0, 1), (1, 2), (2, 3), (0, 3)):
        assert abs(np.corrcoef(m[a], m[b])[0, 1]) < bound


def test_one_dimensional_map_is_a_single_row_that_broadcasts() -> None:
    """A ``(n_bands,)`` map is one row (stream of row 0) and broadcasts over the image."""
    per_band = make_prnu_map((N_BANDS,), relative_std=0.05, seed=S_PRNU)
    assert per_band.shape == (N_BANDS,)
    out = simulate_dn(cube(), GRID, BANDS, PARAMS, S_FRAME, prnu_gain=per_band)
    assert out.dn.shape == (ROWS, COLS, N_BANDS)


# ------------------------------------------------------------------------------------- memory


def _peak_extra_bytes(rows: int, cols: int, chunk_bytes: int, n_wavelengths: int, n_bands: int):
    grid = SpectralGrid.regular(400.0, 400.0 + 2.0 * (n_wavelengths - 1), 2.0)
    centres = tuple(np.linspace(460.0, 400.0 + 2.0 * (n_wavelengths - 1) - 60.0, n_bands))
    spec = sensor_spec(centres_nm=centres, fwhm_nm=20.0, bit_depth=12)
    params = detector_parameters_from_spec(spec)
    bands = band_set_from_spec(spec, grid)
    data = np.random.default_rng(MEM_SEEDS[0]).uniform(0.01, 0.06, (rows, cols, n_wavelengths))
    data = data.astype(np.float32)
    row = (cols, n_bands)
    maps = {
        "prnu_gain": prnu_pattern(row, relative_std=0.01, seed=MEM_SEEDS[1]),
        "dark_current_gain": dark_current_pattern(row, relative_std=0.3, seed=MEM_SEEDS[2]),
        "offset_electrons": offset_pattern(row, std_electrons=2.0, seed=MEM_SEEDS[3]),
    }
    tracemalloc.start()
    try:
        result = simulate_dn(
            data, grid, bands, params, MEM_SEEDS[4], max_chunk_bytes=chunk_bytes, **maps
        )
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    output = result.dn.nbytes + result.valid.nbytes + result.saturated.nbytes
    return peak - output, output


def test_peak_memory_is_a_small_multiple_of_one_block_whatever_the_cube_size() -> None:
    """Item 1 (memory): beyond the output (DN + two masks, 4 bytes per element), the peak traced
    memory is at most ``(1 + 8 n_bands / n_wavelengths) * block + 256 KiB``, where ``block`` is
    the float64 radiance bytes of one block of rows, and it does **not grow with the number of
    rows**. Measured: 1.2 to 1.6 blocks (the float64 copy of the block, the band integral and
    the noise arrays of the block); the coefficient 8 is about 3 times the measured one. The
    old whole-array noise stage needed about 48 bytes per output element at any size, i.e. it
    grew with the cube."""
    n_wavelengths, n_bands, cols = 200, 13, 64
    block = 8 * cols * n_wavelengths * 4  # 4 rows per block
    allowed = (1 + 8 * n_bands / n_wavelengths) * block + 256 * 1024
    extras = []
    for rows in (32, 64, 128):
        extra, output = _peak_extra_bytes(rows, cols, block, n_wavelengths, n_bands)
        extras.append(extra)
        assert extra < allowed, (rows, extra / block)
        assert output == rows * cols * n_bands * 4
    # No growth with the cube: quadrupling the rows changes the extra peak by a few percent.
    assert max(extras) < 1.1 * min(extras)
    # Per output element the extra memory *falls* as the cube grows; the old stage was constant 48.
    per_element = [e / (r * cols * n_bands) for e, r in zip(extras, (32, 64, 128), strict=True)]
    assert per_element[2] < 0.5 * per_element[0] < 48.0


def test_a_larger_block_uses_proportionally_more_memory_and_a_single_row_the_least() -> None:
    """The block size is what bounds the memory: 16-row blocks need about four times the extra
    memory of 4-row blocks, which need about three times that of 1-row blocks (a fixed overhead
    of about 0.3 row-blocks dilutes the smallest ratio)."""
    n_wavelengths, n_bands, cols = 200, 13, 64
    row_bytes = 8 * cols * n_wavelengths
    e1, _ = _peak_extra_bytes(64, cols, row_bytes, n_wavelengths, n_bands)
    e4, _ = _peak_extra_bytes(64, cols, 4 * row_bytes, n_wavelengths, n_bands)
    e16, _ = _peak_extra_bytes(64, cols, 16 * row_bytes, n_wavelengths, n_bands)
    assert e4 > 2.5 * e1  # measured 3.2
    assert e16 > 3.0 * e4  # measured 3.8


# ------------------------------------------------------------------------------------- threads


def test_simulate_dn_block_is_deterministic_when_called_from_several_threads() -> None:
    """Item 6: eight threads, each simulating tiles of the same image in a different order, all
    produce the whole-image DN bit for bit (the old shared ``Generator`` gave different output on
    different runs). Every call is pure: its generators are created inside the call."""
    data = cube()
    maps = array_maps()
    whole = simulate_dn(data, GRID, BANDS, PARAMS, S_THREADS, **maps).dn

    def work(worker: int) -> np.ndarray:
        rng = np.random.default_rng(S_WORKERS[worker])
        out = np.zeros_like(whole)
        for _ in range(3):  # repeat so that the threads overlap in time
            for row in rng.permutation(ROWS):
                tile = simulate_dn_block(
                    data[row : row + 1],
                    GRID,
                    BANDS,
                    PARAMS,
                    S_THREADS,
                    row_start=int(row),
                    **{name: m[row : row + 1] for name, m in maps.items()},
                )
                out[row] = tile.dn[0]
        return out

    with ThreadPoolExecutor(max_workers=8) as pool:
        results: list[Any] = list(pool.map(work, range(8)))
    for out in results:
        assert np.array_equal(out, whole)


def test_concurrent_detect_block_calls_do_not_interfere() -> None:
    """Item 6: the same seed and input in many threads at once give identical output."""
    electrons = np.random.default_rng(S_THREADS).uniform(0, 9e4, (16, 32))

    def work(_: int) -> np.ndarray:
        return detect_block(electrons, PARAMS, S_THREADS).dn

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(work, range(32)))
    for out in results[1:]:
        assert np.array_equal(out, results[0])
