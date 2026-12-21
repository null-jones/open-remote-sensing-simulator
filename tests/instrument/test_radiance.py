"""WP-1.6 AC1 and AC2: band radiance and the radiometric equation.

Oracles: a hand-computed number, and an independent implementation of the equation in this
file that integrates the response and radiance on a very fine grid with explicit constants.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from instrument_kit import C_M_S, H_J_S, make_params, sensor_spec

from orss.core import BandSet, GaussianResponse, SpectralGrid, SuperGaussianResponse
from orss.errors import (
    BandCoverageError,
    GridMismatchError,
    InstrumentShapeError,
    InvalidInstrumentParameterError,
    MissingApertureError,
    ResponseUndersampledError,
)
from orss.instrument import (
    DetectorParameters,
    band_radiance,
    band_set_from_spec,
    detector_parameters_from_spec,
    signal_electrons,
)

GRID = SpectralGrid.regular(400.0, 900.0, 1.0)
SEEDS = np.random.SeedSequence(160_001).spawn(5)  # 0-3: random band sets; 4: chunking test


def test_hand_computed_electrons() -> None:
    """AC2: constant radiance, Gaussian band, numbers worked by hand.

    t QE tau = 2e-3 * 0.8 * 0.9 = 1.44e-3; A = pi (0.1/2)^2 = 7.854e-3 m^2; Omega = (10e-6 /
    0.5)^2 = 4e-10 sr; L = 0.05 W m^-2 sr^-1 nm^-1; for a symmetric Gaussian,
    int R lam dlam = EW * lam_c with EW = FWHM sqrt(pi / (4 ln 2)) = 21.2893 nm (closed form).
    N = 1.44e-3 * 7.854e-3 * 4e-10 * 0.05 * 21.2893 * 600e-9 / (h c) = 14545.18 electrons.
    The literal below was computed from that expression. Tolerance: the nodal quadrature of a
    constant times a Gaussian sampled at FWHM/20 is exact to far below 1e-9 relative; 1e-8.
    """
    spec = sensor_spec(camera="framing", centres_nm=(600.0,), fwhm_nm=20.0)
    params = detector_parameters_from_spec(spec)
    bands = band_set_from_spec(spec, GRID)
    cube = np.full((2, 3, GRID.size), 0.05)
    electrons = signal_electrons(cube, GRID, bands, params)
    assert electrons.shape == (2, 3, 1)
    assert electrons == pytest.approx(14545.179760906787, rel=1e-8, abs=0)


def test_gsd_camera_hand_computed() -> None:
    """AC2 (GSD camera): same case with Omega = (GSD / altitude)^2 = (10 / 800000)^2.

    Ratio to the framing case is Omega_gsd / Omega_framing = (1.25e-5)^2 / (2e-5)^2 = 0.390625.
    """
    spec = sensor_spec(camera="gsd", centres_nm=(600.0,), fwhm_nm=20.0)
    params = detector_parameters_from_spec(spec)
    assert params.pixel_solid_angle_sr == pytest.approx((10 / 800_000) ** 2, rel=1e-12, abs=0)
    electrons = signal_electrons(
        np.full((1, 1, GRID.size), 0.05), GRID, band_set_from_spec(spec, GRID), params
    )
    assert electrons[0, 0, 0] == pytest.approx(14545.179760906787 * 0.390625, rel=1e-8, abs=0)


def reference_electrons(
    spec_values: dict[str, float],
    centre_nm: float,
    fwhm_nm: float,
    order: float,
    radiance: object,
) -> float:
    """Independent implementation: fine-grid trapezoid of R L lam / (h c), explicit formula."""
    lam = np.arange(centre_nm - 3 * fwhm_nm, centre_nm + 3 * fwhm_nm, 0.02)
    response = np.exp(-math.log(2.0) * np.abs(2.0 * (lam - centre_nm) / fwhm_nm) ** order)
    integrand = response * radiance(lam) * lam * 1e-9 / (H_J_S * C_M_S)  # type: ignore[operator]
    integral = float(np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(lam)))
    return (
        spec_values["t"]
        * spec_values["qe"]
        * spec_values["tau"]
        * spec_values["area"]
        * spec_values["omega"]
        * integral
    )


@pytest.mark.parametrize("camera", ["framing", "gsd"])
@pytest.mark.parametrize("seed_index", range(4))
def test_random_band_sets_match_independent_implementation(camera: str, seed_index: int) -> None:
    """AC2: random band sets (Gaussian and order-4 super-Gaussian), smooth random radiance.

    Tolerance 2e-4 relative: the difference between the core's nodal rule on a 1 nm grid and a
    0.02 nm trapezoid for a band at least 15 nm wide and a radiance varying over >= 100 nm
    (measured about 1e-6; 200 times margin). Seeds: one root SeedSequence(160_001), spawned once
    into ``SEEDS``.
    """
    rng = np.random.default_rng(SEEDS[seed_index])
    n_bands = 5
    centres = np.sort(rng.uniform(480.0, 820.0, n_bands))
    fwhm = rng.uniform(15.0, 45.0, n_bands)
    orders = rng.choice([2.0, 4.0], n_bands)
    amplitude, slope, phase, period = (
        rng.uniform(0.5, 2.0),
        rng.uniform(-1e-3, 1e-3),
        rng.uniform(0, 6),
        rng.uniform(120.0, 300.0),
    )

    def radiance(lam: object) -> object:
        x = np.asarray(lam)
        return amplitude * (1.0 + slope * (x - 650.0) + 0.3 * np.sin(x / period + phase))

    responses = [
        GaussianResponse(float(c), float(f))
        if o == 2.0
        else SuperGaussianResponse(float(c), float(f), float(o))
        for c, f, o in zip(centres, fwhm, orders, strict=True)
    ]
    bands = BandSet(responses, GRID)
    spec = sensor_spec(camera=camera, centres_nm=(600.0,))
    params = detector_parameters_from_spec(spec)
    cube = np.broadcast_to(radiance(GRID.wavelength_nm), (2, 2, GRID.size)).copy()
    got = signal_electrons(cube, GRID, bands, params)
    values = {
        "t": params.integration_time_s,
        "qe": params.quantum_efficiency,
        "tau": params.optics_transmission,
        "area": math.pi * (0.1 / 2) ** 2,
        "omega": (10e-6 / 0.5) ** 2 if camera == "framing" else (10 / 800_000) ** 2,
    }
    expected = [
        reference_electrons(values, float(c), float(f), float(o), radiance)
        for c, f, o in zip(centres, fwhm, orders, strict=True)
    ]
    assert got[1, 1] == pytest.approx(expected, rel=2e-4, abs=0)


def test_band_radiance_mean_and_integral() -> None:
    """AC1: mean of a linear radiance across a symmetric band equals the value at the centre;
    the integral is the mean times the equivalent width (FWHM sqrt(pi / (4 ln 2)))."""
    bands = BandSet([GaussianResponse(600.0, 20.0)], GRID)
    lam = GRID.wavelength_nm
    cube = np.stack([0.01 * lam, np.full_like(lam, 2.0)])[np.newaxis]  # (1, 2, n)
    result = band_radiance(cube, GRID, bands)
    width_nm = 20.0 * math.sqrt(math.pi / (4 * math.log(2)))
    assert result.mean_radiance_w_m2_sr_nm[0, :, 0] == pytest.approx([6.0, 2.0], rel=1e-9, abs=0)
    assert result.integrated_radiance_w_m2_sr[0, :, 0] == pytest.approx(
        [6.0 * width_nm, 2.0 * width_nm], rel=1e-8, abs=0
    )


def test_band_radiance_refuses_unresolved_bands() -> None:
    """AC1: the core's guard applies: a grid coarser than the band is refused at BandSet build,
    so no integration on it is possible; the sensor-document route refuses too."""
    coarse = SpectralGrid.regular(400.0, 900.0, 20.0)
    spec = sensor_spec(centres_nm=(600.0,), fwhm_nm=10.0)
    with pytest.raises(ResponseUndersampledError):
        band_set_from_spec(spec, coarse)


def test_grid_mismatch_and_shape_errors() -> None:
    bands = BandSet([GaussianResponse(600.0, 20.0)], GRID)
    other = SpectralGrid.regular(400.0, 900.0, 0.5)
    with pytest.raises(GridMismatchError, match="band set was compiled"):
        band_radiance(np.ones((1, 1, other.size)), other, bands)
    with pytest.raises(InstrumentShapeError, match="shape"):
        band_radiance(np.ones((2, 2, 7)), GRID, bands)
    with pytest.raises(InvalidInstrumentParameterError, match="max_chunk_bytes"):
        band_radiance(np.ones((1, GRID.size)), GRID, bands, max_chunk_bytes=0)
    with pytest.raises(InvalidInstrumentParameterError, match="max_chunk_bytes"):
        band_radiance(np.ones((1, GRID.size)), GRID, bands, max_chunk_bytes=True)  # type: ignore[arg-type]


def test_chunking_does_not_change_results_and_one_dimensional_input() -> None:
    """The result is independent of the block size (rows are independent; only BLAS summation
    order differs, so 1e-12 relative, about 1e4 times the rounding error); a single spectrum
    (1-D) gives a ``(n_bands,)`` result."""
    rng = np.random.default_rng(SEEDS[4])
    bands = BandSet.from_gaussians(GRID, centre_nm=[500.0, 700.0], fwhm_nm=30.0)
    cube = rng.uniform(0.0, 1.0, (7, 5, GRID.size))
    params = make_params()
    whole = signal_electrons(cube, GRID, bands, params)
    tiny = signal_electrons(cube, GRID, bands, params, max_chunk_bytes=1)
    assert tiny == pytest.approx(whole, rel=1e-12, abs=0)
    band_whole = band_radiance(cube, GRID, bands)
    band_tiny = band_radiance(cube, GRID, bands, max_chunk_bytes=1)
    assert band_tiny.mean_radiance_w_m2_sr_nm == pytest.approx(
        band_whole.mean_radiance_w_m2_sr_nm, rel=1e-12, abs=0
    )
    one = signal_electrons(cube[2, 3], GRID, bands, params)
    assert one.shape == (2,)
    assert one == pytest.approx(whole[2, 3], rel=1e-12, abs=0)
    assert band_radiance(cube[2, 3], GRID, bands).mean_radiance_w_m2_sr_nm.shape == (2,)


def test_nan_radiance_propagates_to_dependent_bands_only() -> None:
    """Core NaN rule: a band is NaN iff an input with positive weight is NaN."""
    bands = BandSet.from_gaussians(GRID, centre_nm=[450.0, 800.0], fwhm_nm=20.0)
    cube = np.ones((1, 1, GRID.size))
    cube[0, 0, int(np.searchsorted(GRID.wavelength_nm, 450.0))] = np.nan
    electrons = signal_electrons(cube, GRID, bands, make_params())
    assert np.isnan(electrons[0, 0, 0])
    assert np.isfinite(electrons[0, 0, 1])


def test_missing_aperture_refused_with_field_name() -> None:
    """AC2: no aperture -> specific error naming the field to set."""
    spec = sensor_spec(aperture_diameter_mm=None)
    with pytest.raises(MissingApertureError, match=r"optics\.aperture_diameter_mm"):
        detector_parameters_from_spec(spec)


def test_parameters_from_spec_values_and_default_gain() -> None:
    spec = sensor_spec(camera="framing", bit_depth=12, full_well_electrons=40_950)
    params = detector_parameters_from_spec(spec)
    assert params.pixel_solid_angle_sr == pytest.approx(4e-10, rel=1e-12, abs=0)
    assert params.aperture_area_m2 == pytest.approx(math.pi * 0.05**2, rel=1e-12, abs=0)
    assert params.gain_electrons_per_dn == pytest.approx(40_950 / 4095, rel=1e-12, abs=0)
    assert params.max_dn == 4095
    assert params.dark_electrons == pytest.approx(10.0, rel=1e-12, abs=0)


def test_view_zenith_does_not_change_solid_angle() -> None:
    doc_flat = sensor_spec(camera="gsd")
    doc = doc_flat.model_copy(
        update={"platform": doc_flat.platform.model_copy(update={"view_zenith_deg": 30.0})}
    )
    assert detector_parameters_from_spec(doc) == detector_parameters_from_spec(doc_flat)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("quantum_efficiency", 0.0),
        ("quantum_efficiency", 1.5),
        ("optics_transmission", float("nan")),
        ("integration_time_s", -1.0),
        ("aperture_area_m2", 0.0),
        ("pixel_solid_angle_sr", float("inf")),
        ("full_well_electrons", 0.0),
        ("read_noise_electrons", -1.0),
        ("dark_current_electrons_per_s", -0.1),
        ("bit_depth", 0),
        ("bit_depth", 33),
        ("bit_depth", True),
        ("gain_electrons_per_dn", 0.0),
        ("quantum_efficiency", "0.5"),
    ],
)
def test_detector_parameters_validation_names_the_field(field: str, value: object) -> None:
    with pytest.raises(InvalidInstrumentParameterError, match=field):
        make_params(**{field: value})


def test_etendue_property() -> None:
    p = make_params()
    assert p.etendue_time_m2_sr_s == pytest.approx(
        2e-3 * p.aperture_area_m2 * 4e-10, rel=1e-12, abs=0
    )
    assert isinstance(p, DetectorParameters)


def test_super_gaussian_bands_from_spec() -> None:
    """Spec bands with a super-Gaussian shape become SuperGaussianResponse bands (flat top:
    equivalent width of order 8 is nearer the boxcar's FWHM = 20 nm than the Gaussian's 21.29)."""
    doc = sensor_spec(centres_nm=(600.0,)).model_dump()
    doc["bands"]["shape"] = {"type": "super_gaussian", "order": 8}
    from orss.instrument.spec import SensorSpec

    bands = band_set_from_spec(SensorSpec.model_validate(doc), GRID)
    assert isinstance(bands.responses[0], SuperGaussianResponse)
    assert 19.0 < bands.equivalent_width_nm[0] < 20.5


@pytest.mark.parametrize("min_coverage", [0.0, 0.5, 0.85])
def test_a_band_cut_by_the_grid_edge_is_refused_whatever_min_coverage_was_used(
    min_coverage: float,
) -> None:
    """A band at 410 nm with FWHM 20 on a grid starting at 400 nm has coverage about 0.88; its
    integral would treat the radiance below 400 nm as zero while its mean is renormalised
    (12% low). Both radiometric functions refuse it, naming the coverage, however low the
    ``min_coverage`` was set when the band set was built."""
    spec = sensor_spec(centres_nm=(410.0,), fwhm_nm=20.0)
    params = detector_parameters_from_spec(spec)
    bands = band_set_from_spec(spec, GRID, min_coverage=min_coverage)
    assert 0.85 < float(bands.coverage[0]) < 0.95
    cube = np.full(GRID.size, 0.05)
    with pytest.raises(BandCoverageError, match="coverage"):
        signal_electrons(cube, GRID, bands, params)
    with pytest.raises(BandCoverageError, match="Extend the grid"):
        band_radiance(cube, GRID, bands)


def test_coverage_limit_is_one_minus_one_thousandth() -> None:
    """Gaussian FWHM 20 (sigma 8.49 nm) cut 25 nm below its centre has coverage 0.9984 (one-sided
    tail 0.0016, refused); cut 27 nm below, 0.99926 (accepted). Oracle: the normal CDF."""
    params = make_params()
    sigma = 20.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    for cut_nm, accepted in ((25.0, False), (27.0, True)):
        grid = SpectralGrid.regular(600.0 - cut_nm, 800.0, 1.0)
        bands = BandSet([GaussianResponse(600.0, 20.0)], grid, min_coverage=0.0)
        tail = 0.5 * math.erfc(cut_nm / sigma / math.sqrt(2.0))
        assert float(bands.coverage[0]) == pytest.approx(1.0 - tail, rel=1e-3, abs=0)
        cube = np.full(grid.size, 0.05)
        if accepted:
            assert signal_electrons(cube, grid, bands, params).shape == (1,)
            assert band_radiance(cube, grid, bands).mean_radiance_w_m2_sr_nm.shape == (1,)
        else:
            with pytest.raises(BandCoverageError):
                signal_electrons(cube, grid, bands, params)
