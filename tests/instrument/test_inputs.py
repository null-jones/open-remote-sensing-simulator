"""WP-1.6b item 3: invalid input raises the package's own errors, naming the argument.

Every case below used to raise a raw Python error (``ZeroDivisionError``, ``AttributeError``,
``TypeError``), a warning, or was silently accepted (strings, a truncated shape, a dropped
imaginary part, an ignored mask, negative electrons). NumPy scalars are accepted wherever the
Python ones are.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from instrument_kit import make_params, sensor_spec

from orss.core import SpectralGrid
from orss.errors import (
    InstrumentError,
    InstrumentShapeError,
    InvalidInstrumentParameterError,
    InvalidSignalError,
)
from orss.instrument import (
    DetectorParameters,
    add_offset_pattern,
    add_read_noise,
    analytic_snr,
    band_photon_radiance,
    band_radiance,
    band_responsivity_electrons,
    band_set_from_spec,
    collect_charge,
    dark_current_pattern,
    detect,
    detect_block,
    detector_parameters_from_spec,
    electrons_to_dn,
    make_dark_current_map,
    make_offset_map,
    make_prnu_map,
    offset_pattern,
    photon_band_weights,
    prnu_pattern,
    signal_electrons,
    simulate_dn,
    simulate_dn_block,
    snr_for_radiance,
)

GRID = SpectralGrid.regular(400.0, 900.0, 2.0)
SPEC = sensor_spec(centres_nm=(500.0, 700.0), fwhm_nm=40.0)
PARAMS = detector_parameters_from_spec(SPEC)
BANDS = band_set_from_spec(SPEC, GRID)
GOOD = np.full((2, 3, GRID.size), 0.03)

CUBE_FUNCTIONS: dict[str, Any] = {
    "band_radiance": lambda cube, **kw: band_radiance(cube, GRID, BANDS, **kw),
    "band_photon_radiance": lambda cube, **kw: band_photon_radiance(cube, GRID, BANDS, **kw),
    "signal_electrons": lambda cube, **kw: signal_electrons(cube, GRID, BANDS, PARAMS, **kw),
    "simulate_dn": lambda cube, **kw: simulate_dn(cube, GRID, BANDS, PARAMS, 1, **kw),
    "simulate_dn_block": lambda cube, **kw: simulate_dn_block(cube, GRID, BANDS, PARAMS, 1, **kw),
}


# ------------------------------------------------------------------------ the radiance cube


def _masked(values: float) -> Any:
    return np.ma.masked_array(np.full((2, 3, GRID.size), values), mask=np.zeros((2, 3, GRID.size)))


BAD_CUBES = [
    pytest.param(np.zeros((3, 0, GRID.size)), InstrumentShapeError, "empty", id="zero-columns"),
    pytest.param(np.zeros((0, 3, GRID.size)), InstrumentShapeError, "empty", id="zero-rows"),
    pytest.param(np.zeros((2, 3, GRID.size - 1)), InstrumentShapeError, "match the grid", id="n"),
    pytest.param(-0.001 + GOOD * 0.0, InvalidSignalError, "non-negative", id="negative"),
    pytest.param(np.where(GOOD > 0, np.inf, 0.0), InvalidSignalError, "finite", id="inf"),
    pytest.param(GOOD + 1j * GOOD, InvalidSignalError, "complex", id="complex"),
    pytest.param(_masked(0.03), InvalidSignalError, "masked", id="masked"),
    pytest.param("radiance", InvalidSignalError, "real numbers", id="str"),
    pytest.param(np.full((2, GRID.size), "a"), InvalidSignalError, "real numbers", id="str-array"),
    pytest.param([[1.0, 2.0], [3.0]], InvalidSignalError, "rectangular", id="ragged"),
    pytest.param(None, InvalidSignalError, "real numbers", id="None"),
    pytest.param(GOOD.astype(object), InvalidSignalError, "real numbers", id="object"),
    pytest.param(GOOD > 0, InvalidSignalError, "real numbers", id="bool"),
]


@pytest.mark.parametrize("function", list(CUBE_FUNCTIONS))
@pytest.mark.parametrize(("cube", "error", "match"), BAD_CUBES)
def test_bad_radiance_cube_is_refused_with_the_arguments_name(
    function: str, cube: Any, error: type[Exception], match: str
) -> None:
    """Item 3: shape (3, 0, n), negative, infinite, complex, masked, string, ragged and None
    radiance raise InstrumentError subclasses; the message names ``radiance_w_m2_sr_nm`` (or
    what is wrong with the shape)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a ComplexWarning or a RuntimeWarning must not leak
        with pytest.raises(error, match=match) as info:
            CUBE_FUNCTIONS[function](cube)
    assert isinstance(info.value, InstrumentError)
    if error is InvalidSignalError:
        assert "radiance_w_m2_sr_nm" in str(info.value)


def test_nan_radiance_is_still_allowed_by_the_band_functions() -> None:
    """NaN is the missing-value convention: it propagates to the bands that depend on it."""
    cube = GOOD.copy()
    cube[0, 0, 100] = np.nan
    out = signal_electrons(cube, GRID, BANDS, PARAMS)
    assert np.isnan(out[0, 0]).any()
    assert np.isfinite(out[1]).all()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"grid": None}, "grid"),
        ({"grid": "grid"}, "grid"),
        ({"grid": GRID.wavelength_nm}, "grid"),
        ({"band_set": None}, "band_set"),
        ({"band_set": "bands"}, "band_set"),
        ({"band_set": [1, 2]}, "band_set"),
        ({"params": None}, "params"),
        ({"params": {"quantum_efficiency": 0.8}}, "params"),
        ({"params": "params"}, "params"),
    ],
)
@pytest.mark.parametrize("function", ["signal_electrons", "simulate_dn", "simulate_dn_block"])
def test_wrong_object_types_are_refused(function: str, kwargs: dict[str, Any], match: str) -> None:
    """Item 3: ``None``, strings, a bare array for the grid, a dict for the parameters."""
    args: dict[str, Any] = {"grid": GRID, "band_set": BANDS, "params": PARAMS}
    args.update(kwargs)
    call = {
        "signal_electrons": lambda: signal_electrons(
            GOOD, args["grid"], args["band_set"], args["params"]
        ),
        "simulate_dn": lambda: simulate_dn(GOOD, args["grid"], args["band_set"], args["params"], 1),
        "simulate_dn_block": lambda: simulate_dn_block(
            GOOD, args["grid"], args["band_set"], args["params"], 1
        ),
    }[function]
    with pytest.raises(InvalidInstrumentParameterError, match=match):
        call()


def test_band_set_and_grid_type_checks_in_the_small_functions() -> None:
    with pytest.raises(InvalidInstrumentParameterError, match="band_set"):
        band_responsivity_electrons(None, PARAMS)  # type: ignore[arg-type]
    with pytest.raises(InvalidInstrumentParameterError, match="params"):
        band_responsivity_electrons(BANDS, None)  # type: ignore[arg-type]
    with pytest.raises(InvalidInstrumentParameterError, match="grid"):
        photon_band_weights("grid", BANDS)  # type: ignore[arg-type]
    with pytest.raises(InvalidInstrumentParameterError, match="params"):
        collect_charge(np.ones(3), None, 1)  # type: ignore[arg-type]
    with pytest.raises(InvalidInstrumentParameterError, match="params"):
        electrons_to_dn(np.ones(3), "params")  # type: ignore[arg-type]
    with pytest.raises(InvalidInstrumentParameterError, match="params"):
        analytic_snr(np.ones(3), None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------- scalar arguments


@pytest.mark.parametrize("bad", [True, 1.5, "100", None, 0, -5])
@pytest.mark.parametrize(
    "function", [name for name in CUBE_FUNCTIONS if name != "simulate_dn_block"]
)
def test_max_chunk_bytes_must_be_a_positive_integer(function: str, bad: Any) -> None:
    with pytest.raises(InvalidInstrumentParameterError, match="max_chunk_bytes"):
        CUBE_FUNCTIONS[function](GOOD, max_chunk_bytes=bad)


@pytest.mark.parametrize("bad", [True, 1.5, "100", None, 0, -5])
def test_max_output_bytes_must_be_a_positive_integer(bad: Any) -> None:
    with pytest.raises(InvalidInstrumentParameterError, match="max_output_bytes"):
        simulate_dn(GOOD, GRID, BANDS, PARAMS, 1, max_output_bytes=bad)
    with pytest.raises(InvalidInstrumentParameterError, match="max_output_bytes"):
        make_prnu_map((2, 2), relative_std=0.01, seed=1, max_output_bytes=bad)


def test_numpy_scalars_are_accepted_wherever_python_scalars_are() -> None:
    """Item 3: ``bit_depth=np.int64(12)``, ``max_chunk_bytes=np.int64(...)`` and the like give
    the same result as the Python values, and the parameters compare and hash equal."""
    assert make_params(bit_depth=np.int64(12)) == make_params(bit_depth=12)
    assert hash(make_params(bit_depth=np.int32(12))) == hash(make_params(bit_depth=12))
    assert type(make_params(bit_depth=np.uint8(12)).bit_depth) is int
    numpy_params = make_params(
        quantum_efficiency=np.float32(0.5),
        integration_time_s=np.float64(2e-3),
        full_well_electrons=np.int64(100_000),
        read_noise_electrons=np.int32(10),
        prnu_relative_std=np.float32(0.01),
        gain_electrons_per_dn=np.float32(2.0),
    )
    assert type(numpy_params.quantum_efficiency) is float
    assert numpy_params.gain_electrons_per_dn == 2.0
    expected = simulate_dn(GOOD, GRID, BANDS, PARAMS, 3, max_chunk_bytes=10**6).dn
    got = simulate_dn(
        GOOD,
        GRID,
        BANDS,
        PARAMS,
        np.int64(3),
        max_chunk_bytes=np.int64(10**6),
        max_output_bytes=np.int64(10**9),
        frame=np.int32(0),
    ).dn
    assert np.array_equal(got, expected)
    assert make_prnu_map(
        (np.int64(2), np.int32(3)), relative_std=np.float32(0.01), seed=np.uint32(5)
    ).shape == (2, 3)
    block = detect_block(np.ones((2, 3)), PARAMS, 1, row_start=np.int64(4), frame=np.int8(1))
    assert block.dn.shape == (2, 3)


@pytest.mark.parametrize(
    "field",
    [
        "quantum_efficiency",
        "integration_time_s",
        "optics_transmission",
        "aperture_area_m2",
        "pixel_solid_angle_sr",
        "full_well_electrons",
        "read_noise_electrons",
        "dark_current_electrons_per_s",
        "bit_depth",
        "bias_dn",
        "prnu_relative_std",
        "drnu_relative_std",
        "offset_nonuniformity_electrons",
        "gain_electrons_per_dn",
    ],
)
@pytest.mark.parametrize(
    "bad", ["1.0", [1.0], 1 + 1j, object()], ids=["str", "list", "complex", "obj"]
)
def test_detector_fields_refuse_non_numbers(field: str, bad: Any) -> None:
    with pytest.raises(InvalidInstrumentParameterError, match=field):
        make_params(**{field: bad})


def test_bit_depth_must_be_an_integer_not_a_float() -> None:
    for bad in (12.0, 12.5, "12", None):
        with pytest.raises(InvalidInstrumentParameterError, match="bit_depth"):
            make_params(bit_depth=bad)


def test_dark_electrons_above_the_poisson_limit_are_refused_at_construction() -> None:
    """Item 3: dark rate times integration time above 9e18 electrons cannot be sampled (it
    used to surface as a raw numpy ValueError from ``Generator.poisson``)."""
    with pytest.raises(InvalidInstrumentParameterError, match="dark_current_electrons_per_s"):
        make_params(dark_current_electrons_per_s=1e19, integration_time_s=1.0)
    with pytest.raises(InvalidInstrumentParameterError, match="integration_time_s"):
        make_params(dark_current_electrons_per_s=1e10, integration_time_s=1e9)
    just_below = make_params(dark_current_electrons_per_s=8.9e18, integration_time_s=1.0)
    assert just_below.dark_electrons == 8.9e18
    charge = collect_charge(np.ones(3), just_below, 1)  # samples without a raw error
    assert charge.max() == just_below.full_well_electrons


def test_dark_factor_times_dark_electrons_above_the_limit_is_refused() -> None:
    params = make_params(dark_current_electrons_per_s=1e18, integration_time_s=1.0)
    with pytest.raises(InvalidInstrumentParameterError, match="dark_current_gain"):
        collect_charge(np.ones(3), params, 1, dark_current_gain=np.array([1.0, 20.0, 1.0]))


# ------------------------------------------------------------------------------ signals


@pytest.mark.parametrize("function", [collect_charge, detect, detect_block])
def test_zero_dimensional_signal_is_refused(function: Any) -> None:
    """Item 3: a 0-d signal used to raise ``AttributeError``; now InstrumentShapeError."""
    with pytest.raises(InstrumentShapeError, match="mean_signal_electrons"):
        function(np.float64(5.0), PARAMS, 1)
    with pytest.raises(InstrumentShapeError, match="mean_signal_electrons"):
        function(5.0, PARAMS, 1)


def test_zero_size_signals_are_refused_everywhere() -> None:
    empty = np.zeros((3, 0, 2))
    for call in (
        lambda: collect_charge(empty, PARAMS, 1),
        lambda: add_read_noise(empty, PARAMS, 1),
        lambda: add_offset_pattern(empty, None),
        lambda: electrons_to_dn(empty, PARAMS),
        lambda: detect(empty, PARAMS, 1),
        lambda: analytic_snr(empty, PARAMS),
    ):
        with pytest.raises(InstrumentShapeError, match="empty"):
            call()


@pytest.mark.parametrize(
    "bad",
    [
        np.array([1.0 + 2.0j]),
        ["a", "b"],
        [[1.0], [2.0, 3.0]],
        None,
        np.ma.masked_array([1.0, 2.0], mask=[False, True]),
    ],
    ids=["complex", "str", "ragged", "None", "masked"],
)
def test_signal_functions_refuse_non_real_input(bad: Any) -> None:
    for call in (
        lambda: collect_charge(bad, PARAMS, 1),
        lambda: add_read_noise(bad, PARAMS, 1),
        lambda: electrons_to_dn(bad, PARAMS),
        lambda: detect(bad, PARAMS, 1),
        lambda: analytic_snr(bad, PARAMS),
    ):
        with pytest.raises(InvalidSignalError):
            call()


def test_complex_input_is_refused_without_a_warning() -> None:
    """Item 3: complex input used to emit a ComplexWarning and drop the imaginary part."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(InvalidSignalError, match="complex"):
            detect(np.array([1.0 + 1.0j]), PARAMS, 1)
        with pytest.raises(InvalidSignalError, match="complex"):
            signal_electrons(GOOD + 0.0j, GRID, BANDS, PARAMS)


def test_negative_radiance_no_longer_gives_negative_electrons() -> None:
    """Item 3: ``signal_electrons`` of a negative radiance used to return negative electrons."""
    with pytest.raises(InvalidSignalError, match="non-negative"):
        signal_electrons(np.full((1, GRID.size), -0.01), GRID, BANDS, PARAMS)
    with pytest.raises(InvalidSignalError, match="non-negative"):
        band_radiance(np.full((1, GRID.size), -0.01), GRID, BANDS)
    with pytest.raises(InvalidSignalError, match="non-negative"):
        detect(np.array([[-1.0, 2.0]]), PARAMS, 1)
    assert signal_electrons(np.zeros((1, GRID.size)), GRID, BANDS, PARAMS).max() == 0.0


# ------------------------------------------------------------------------------- the maps


MAP_FUNCTIONS: dict[str, Any] = {
    "prnu_gain": lambda m, **kw: collect_charge(np.ones((4, 3)), PARAMS, 1, prnu_gain=m, **kw),
    "dark_current_gain": lambda m, **kw: collect_charge(
        np.ones((4, 3)), PARAMS, 1, dark_current_gain=m, **kw
    ),
    "offset_electrons": lambda m, **kw: detect(
        np.ones((4, 3)), PARAMS, 1, offset_electrons=m, **kw
    ),
}


@pytest.mark.parametrize("name", list(MAP_FUNCTIONS))
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "-inf"])
def test_maps_with_nan_or_infinity_are_refused(name: str, bad: float) -> None:
    """Item 3: NaN, infinity in a PRNU, dark-factor or offset map (NaN used to give a
    misleading message), naming the map."""
    values = np.ones((4, 3))
    values[1, 2] = bad
    with pytest.raises(InvalidInstrumentParameterError, match=f"{name}.*(finite|NaN)"):
        MAP_FUNCTIONS[name](values)


@pytest.mark.parametrize("name", ["prnu_gain", "dark_current_gain"])
def test_negative_gain_and_dark_factor_are_refused_but_offsets_may_be_negative(name: str) -> None:
    values = np.ones((4, 3))
    values[0, 0] = -1e-9
    with pytest.raises(InvalidInstrumentParameterError, match=f"{name}.*non-negative"):
        MAP_FUNCTIONS[name](values)
    MAP_FUNCTIONS[name](np.zeros((4, 3)))  # zero is a valid gain / factor
    negative_offsets = np.full((4, 3), -5.0)
    assert MAP_FUNCTIONS["offset_electrons"](negative_offsets).shape == (4, 3)


@pytest.mark.parametrize("name", list(MAP_FUNCTIONS))
@pytest.mark.parametrize(
    "bad",
    ["1.0", np.ones((4, 3), dtype=complex), [[1.0], [1.0, 2.0]], np.ones((4, 3), dtype=object)],
    ids=["str", "complex", "ragged", "object"],
)
def test_non_real_maps_are_refused(name: str, bad: Any) -> None:
    with pytest.raises(InvalidInstrumentParameterError, match=name):
        MAP_FUNCTIONS[name](bad)


@pytest.mark.parametrize("name", list(MAP_FUNCTIONS))
def test_a_masked_map_is_refused(name: str) -> None:
    masked = np.ma.masked_array(np.ones((4, 3)), mask=np.zeros((4, 3), dtype=bool))
    with pytest.raises(InvalidInstrumentParameterError, match="masked"):
        MAP_FUNCTIONS[name](masked)


@pytest.mark.parametrize(
    ("shape", "match"),
    [
        ("12", "sequence of positive integers"),
        (b"12", "sequence of positive integers"),
        (12, "sequence of positive integers"),
        (None, "sequence of positive integers"),
        ((2.7, 3), r"shape\[0\] must be an integer"),
        ((2, 3.0), r"shape\[1\] must be an integer"),
        ((2, "3"), r"shape\[1\] must be an integer"),
        ((True, 3), r"shape\[0\] must be an integer"),
        ((2, None), r"shape\[1\] must be an integer"),
        ((), "non-empty"),
        ((2, 0), "positive sizes"),
        ((2, -1), "positive sizes"),
    ],
)
@pytest.mark.parametrize(
    "factory",
    [
        lambda shape: make_prnu_map(shape, relative_std=0.01, seed=1),
        lambda shape: make_dark_current_map(shape, relative_std=0.1, seed=1),
        lambda shape: make_offset_map(shape, std_electrons=1.0, seed=1),
        lambda shape: prnu_pattern(shape, relative_std=0.01, seed=1),
        lambda shape: dark_current_pattern(shape, relative_std=0.1, seed=1),
        lambda shape: offset_pattern(shape, std_electrons=1.0, seed=1),
    ],
    ids=["prnu", "drnu", "offset", "prnu_pattern", "drnu_pattern", "offset_pattern"],
)
def test_map_shapes_must_be_sequences_of_integers(factory: Any, shape: Any, match: str) -> None:
    """Item 3: ``make_prnu_map("12", ...)`` used to build a (1, 2) map and 2.7 was truncated."""
    with pytest.raises(InstrumentShapeError, match=match):
        factory(shape)


@pytest.mark.parametrize("bad", ["0.01", None, True, [0.01], 1 + 0j, np.array([0.01])])
def test_relative_std_must_be_a_real_number(bad: Any) -> None:
    """Item 3: ``relative_std="0.01"`` used to be accepted."""
    for factory in (
        lambda: make_prnu_map((2, 2), relative_std=bad, seed=1),
        lambda: make_dark_current_map((2, 2), relative_std=bad, seed=1),
        lambda: make_offset_map((2, 2), std_electrons=bad, seed=1),
    ):
        with pytest.raises(InvalidInstrumentParameterError, match=r"(relative_std|std_electrons)"):
            factory()


@pytest.mark.parametrize("bad", [np.int32, "int8", "float16", None, 5, "foo"])
def test_map_dtype_must_be_float32_or_float64(bad: Any) -> None:
    with pytest.raises(InvalidInstrumentParameterError, match="dtype"):
        make_prnu_map((2, 2), relative_std=0.01, seed=1, dtype=bad)


def test_pattern_block_arguments_are_validated() -> None:
    pattern = prnu_pattern((3,), relative_std=0.01, seed=1)
    for kwargs in (
        {"row_start": -1, "n_rows": 1},
        {"row_start": 0, "n_rows": 0},
        {"row_start": 1.5, "n_rows": 1},
        {"row_start": 0, "n_rows": "2"},
    ):
        with pytest.raises(InvalidInstrumentParameterError, match=r"(row_start|n_rows)"):
            pattern.block(**kwargs)
    assert pattern.block(0, 2).shape == (2, 3)


def test_pattern_kind_and_row_shape_must_match_the_signal() -> None:
    wrong_kind = offset_pattern((3,), std_electrons=1.0, seed=1)
    with pytest.raises(InvalidInstrumentParameterError, match="prnu_gain"):
        collect_charge(np.ones((2, 3)), PARAMS, 1, prnu_gain=wrong_kind)
    too_few_columns = prnu_pattern((2,), relative_std=0.01, seed=1)
    with pytest.raises(InstrumentShapeError, match="prnu_gain"):
        collect_charge(np.ones((2, 3)), PARAMS, 1, prnu_gain=too_few_columns)
    wrong_bands = prnu_pattern((3, 4), relative_std=0.01, seed=1)
    with pytest.raises(InstrumentShapeError, match="prnu_gain"):
        collect_charge(np.ones((2, 3, 5)), PARAMS, 1, prnu_gain=wrong_bands)
    wrong_ndim = prnu_pattern((3, 4), relative_std=0.01, seed=1)
    with pytest.raises(InstrumentShapeError, match="prnu_gain"):
        collect_charge(np.ones((2, 3)), PARAMS, 1, prnu_gain=wrong_ndim)


# -------------------------------------------------------------------------- analytic SNR


@pytest.mark.parametrize("signal", [1e200, 1e300, 1.7e308])
def test_analytic_snr_overflow_raises_instead_of_warning(signal: float) -> None:
    """Item 3: an overflowing variance used to emit RuntimeWarnings and return inf or NaN."""
    params = make_params(prnu_relative_std=0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(InvalidSignalError, match="overflow"):
            analytic_snr(np.array([signal]), params, include_fixed_pattern=True)
        with pytest.raises(InvalidSignalError, match="overflow"):
            analytic_snr(np.array([signal]), params)


def test_analytic_snr_overflow_from_a_huge_gain_and_in_snr_for_radiance() -> None:
    # A huge gain can no longer overflow the budget: the parameters refuse it (1e-6 to 1e9).
    with pytest.raises(InvalidInstrumentParameterError, match="gain_electrons_per_dn"):
        make_params(gain_electrons_per_dn=1e200)
    with pytest.raises(InvalidSignalError, match="overflow"):
        snr_for_radiance(np.full((1, GRID.size), 1e300), GRID, BANDS, PARAMS)
    ok = analytic_snr(np.array([1e100]), make_params(prnu_relative_std=0.1))
    assert np.isfinite(ok.noise_electrons).all()


def test_analytic_snr_argument_types() -> None:
    with pytest.raises(InvalidInstrumentParameterError, match="include_fixed_pattern"):
        analytic_snr(np.ones(2), PARAMS, include_fixed_pattern="yes")  # type: ignore[arg-type]
    assert analytic_snr(np.ones(2), PARAMS, include_fixed_pattern=np.True_).include_fixed_pattern
    result = analytic_snr(np.ones(2), PARAMS)
    for bad in (np.array([-1.0]), np.array([np.nan]), np.array([np.inf])):
        with pytest.raises(InvalidSignalError):
            analytic_snr(bad, PARAMS)
        with pytest.raises(InvalidSignalError):
            result.noise_equivalent_radiance(bad)
    with pytest.raises(InvalidSignalError, match="real numbers"):
        result.noise_equivalent_radiance("radiance")


def test_the_detector_parameters_type_is_exported() -> None:
    assert isinstance(PARAMS, DetectorParameters)


# ------------------------------------------------------------------ remaining argument checks


def test_a_huge_python_int_is_refused_not_overflowed() -> None:
    with pytest.raises(InvalidInstrumentParameterError, match="float64 range"):
        make_params(read_noise_electrons=10**400)


def test_odd_seed_types_are_refused_with_the_argument_name() -> None:
    for bad in ({1, 2}, object(), 1 + 2j):
        with pytest.raises(InvalidInstrumentParameterError, match="noise_seed"):
            collect_charge(np.ones(3), PARAMS, bad)  # type: ignore[arg-type]


def test_detect_block_mask_and_charge_checks() -> None:
    electrons = np.ones((2, 3))
    with pytest.raises(InvalidInstrumentParameterError, match=r"valid.*boolean"):
        detect_block(electrons, PARAMS, 1, valid=np.ones((2, 3)))
    with pytest.raises(InstrumentShapeError, match="valid"):
        detect_block(electrons, PARAMS, 1, valid=np.ones((3, 3), dtype=bool))
    with pytest.raises(InstrumentShapeError, match="masked"):
        detect_block(electrons, PARAMS, 1, valid=np.ma.masked_array(np.ones((2, 3), dtype=bool)))
    with pytest.raises(InvalidSignalError, match="charge_electrons"):
        add_read_noise(np.array([1.0, np.nan]), PARAMS, 1)


def test_a_single_spectrum_runs_through_simulate_dn_as_one_row() -> None:
    """A 1-D radiance (one spectrum) gives ``(n_bands,)`` DN; maps may be per-band vectors."""
    spectrum = np.full(GRID.size, 0.03)
    result = simulate_dn(
        spectrum,
        GRID,
        BANDS,
        PARAMS,
        7,
        prnu_gain=np.array([1.0, 1.01]),
        valid=np.array([True, False]),
    )
    assert result.dn.shape == (2,)
    assert result.valid.tolist() == [True, False]
    assert result.dn[1] == 0
    again = simulate_dn_block(spectrum, GRID, BANDS, PARAMS, 7, prnu_gain=np.array([1.0, 1.01]))
    assert again.dn[0] == result.dn[0]


def test_simulate_dn_refuses_maps_that_do_not_broadcast_to_the_output() -> None:
    for name in ("prnu_gain", "dark_current_gain", "offset_electrons"):
        with pytest.raises(InstrumentShapeError, match=name):
            simulate_dn(GOOD, GRID, BANDS, PARAMS, 1, **{name: np.ones((5, 3, 2))})
        with pytest.raises(InvalidInstrumentParameterError, match=name):
            simulate_dn(GOOD, GRID, BANDS, PARAMS, 1, **{name: "map"})
