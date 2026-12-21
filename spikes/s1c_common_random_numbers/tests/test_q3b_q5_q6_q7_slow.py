"""Q3b (interreflection), Q5 (sources and units), Q6 (in-place update), Q7 (limits). CPU ``scalar_rgb``."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from conftest import run_spike_script

import crn
import q3_groove as Q3
import q5_sources as Q5
import q7_limits as Q7
import s1lib

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("emitter", ["sun", "constant"])
@pytest.mark.parametrize("rr_depth", [5, 100])
def test_q3b_groove_matches_independent_radiosity_solution(emitter, rr_depth):
    """Q3b. Oracle: 2-D radiosity of the infinite V-groove (Nystrom + Richardson, self-consistent to 2e-4; not a render). 12 hashed seeds,
    256 spp, two wavelengths of the S1b library; per pixel column |z| < 5 with the oracle's own 5e-4 relative uncertainty added to the SE,
    image-mean error < 0.5% (observed <= 0.15%). rr_depth 5 (default roulette) and 100 are both unbiased: roulette changes variance only."""
    seeds = s1lib.derive_seeds(Q3.BASE_SEED, 12)
    sp = crn.library()
    sc = crn.groove_scene(emitter, rr_depth=rr_depth, max_depth=-1 if rr_depth == 5 else 60)
    for wl in (500.0, 2300.0):
        rl, rr = (float(sp[k].evaluate(np.array([wl]))[0]) for k in (0, 1))
        r = Q3.run_case(sc, emitter, rl, rr, 256, seeds)
        assert r["max_abs_z"] < 5
        assert abs(r["image_mean_rel_err"]) < 5e-3


def test_q3b_closed_form_uniform_radiosity_is_not_exact():
    """Q3b: the textbook B = rho (E + F B) with F = 1 - sin(alpha/2) assumes uniform radiosity; the oracle differs from it by > 3% at rho = 0.9
    (nadir sun), which is why the oracle solves the integral equation. Guards against 'simplifying' the oracle."""
    f = 1.0 - math.sin(math.radians(30.0))
    naive = 0.9 * 0.5 / (1.0 - f * 0.9) / math.pi
    assert crn.groove_radiosity_oracle(0.9, 0.9, "sun").mean() / naive - 1 > 0.03


def test_q5_value_semantics_in_the_non_spectral_variant():
    """Q5. Hand values (nadir sun, irradiance 1, plate rho): pixel = rho / pi. Float, `uniform`, a 1-channel bitmap and a grey `rgb` agree to
    float32 (3e-6 relative, observed 5e-7); tabulated spectra raise; a `spectrum` list silently ignores the SWIR (0.9 beyond 700 nm: expected
    0.9/pi = 0.2865 would be seen, 0.4/pi = 0.1273 is measured)."""
    sun = {"sun": {"type": "directional", "direction": [0, 0, -1], "irradiance": 1.0}}
    hand = 0.4 / math.pi
    for refl in (0.4, {"type": "uniform", "value": 0.4}, Q5._bitmap([0.4]), {"type": "rgb", "value": [0.4, 0.4, 0.4]}):
        assert Q5._value(Q5._plate_scene(refl, sun), spp=4)[0] == pytest.approx(hand, rel=3e-6, abs=0)
    with pytest.raises(RuntimeError, match="not implemented"):
        Q5._value(Q5._plate_scene({"type": "regular", "wavelength_min": 400.0, "wavelength_max": 2500.0, "values": "0.4, 0.4"}, sun), spp=1)
    swir = {"type": "spectrum", "value": [(400.0, 0.4), (700.0, 0.4), (701.0, 0.9), (2500.0, 0.9)]}
    v = Q5._value(Q5._plate_scene(swir, sun), spp=4)[0]
    assert v < 0.5 * 0.9 / math.pi + 0.5 * hand  # far from 0.9/pi
    assert v == pytest.approx(hand, rel=0.02, abs=0)
    rgb = Q5._value(Q5._plate_scene({"type": "rgb", "value": [0.2, 0.5, 0.8]}, sun), spp=4)
    assert rgb[0] == pytest.approx(0.2 / math.pi, rel=3e-6, abs=0) and rgb[2] == pytest.approx(
        0.8 / math.pi, rel=3e-6, abs=0
    )  # channel 0 is the red value only


def test_q5_sources_k_dir_k_sky_iso_and_textured_dome_match_hand_values():
    """Q5. K_dir (hand: rho cos/pi, deterministic, 3e-5), `constant` sky (hand: rho) and the textured dome (iso: rho; zenith basis with a well:
    rho G/pi, G closed form of S1b a5) at 500 and 2300 nm, 12 seeds, |z| < 5 and |rel| < 0.5% (the dome's own representation error is 0.1-0.3%)."""
    import a5_sky_basis as A5

    A5.DOME_RADIUS_M = 1.0e7
    sp = crn.library()
    seeds = s1lib.derive_seeds(Q5.BASE_SEED, 12)
    for source, basis, geometry, g in [
        ("sun", "iso", "open", math.cos(math.radians(35.0)) / math.pi),
        ("constant", "iso", "open", 1.0),
        ("texdome", "iso", "open", A5.g_continuous("iso", "open") / math.pi),
        ("texdome", "zenith", "well", A5.g_continuous("zenith", "well") / math.pi),
    ]:
        scene, params = Q5._k_scene(source, basis, geometry)
        for wl in (500.0, 2300.0):
            rho = float(sp[0].evaluate(np.array([wl]))[0])
            params["plate.bsdf.reflectance.value"] = rho
            params.update()
            means = np.array([crn.render(scene, 256, s).mean() for s in seeds])
            exp = rho * g
            se = means.std(ddof=1) / math.sqrt(len(seeds))
            assert abs(means.mean() / exp - 1) < (3e-5 if source == "sun" else 5e-3)
            assert se == 0 or abs(means.mean() - exp) / se < 5


def test_q5_tilted_plate_constant_emitter_lights_from_below_the_horizon_dome_does_not():
    """Q5 (reviewer 3a). Plate tilted 60 deg, no ground, rho = 0.5, L = 1. Hand values: `constant` 0.5 (whole hemisphere about the normal);
    dome 0.5 (1 + cos 60)/2 = 0.375. Dome radius 1e7 m. |z| < 5, |rel| < 0.5%. The two differ by 25%, so the test discriminates."""
    rows = Q5.tilted_plate_checks(1.0e7, n_seeds=8, spp=256)
    for r in rows:
        assert abs(r["z"]) < 5
        assert abs(r["rel_err"]) < 5e-3
    assert rows[0]["expected"] / rows[1]["expected"] == pytest.approx(4.0 / 3.0, rel=1e-12, abs=0)


def test_q5_shared_seed_shares_camera_samples_between_sun_and_sky_renders():
    """Q5 (reviewer 3c). Deviation of each pixel from its oracle expectation (material-0 area fraction) is the camera-sample noise: it correlates
    > 0.9 between a sun render and a constant-sky render with the same seed, and < 0.5 in magnitude with different seeds."""
    r = Q5.shared_camera_samples_check()
    assert min(r["corr_sun_vs_sky_same_seed"]) > 0.9
    assert max(abs(x) for x in r["corr_sun_vs_sky_different_seed"]) < 0.5


def test_q5_units_film_value_over_response_integral_is_the_transfer(tmp_path):
    """Q5 units. Spectral variant, flat rho = 0.4 and E = 1: film_j / integral R_j dl = rho cos/pi (hand) within 1.5% for every band (SE ~0.4%, 16
    seeds, 5 sigma); the monochrome route's pixel value is that hand value itself (previous test), i.e. the film value there has no integral of R."""
    run_spike_script(["q5_units.py"], tmp_path)
    rows = json.loads((tmp_path / "q5_units.json").read_text())["rows"]
    assert max(abs(r["ratio_to_hand_K"] - 1) for r in rows) < 0.015
    assert min(r["integral_R_nm"] for r in rows) > 20.0  # film_j itself is ~21x the transfer


def test_q6_in_place_update_equals_reload():
    """Q6. Image after params.update() of the reflectances equals (bit for bit, same seed) the image of a freshly loaded scene with those
    reflectances, and the update leaves the set of traverse keys unchanged (no structural change). The cost claim (update ~0.2 ms against a
    14-40 ms reload) is a measurement in ``q6_cost.py`` / RESULT.md, not asserted here: a timing ratio is flaky on a loaded runner."""
    sp = crn.library()
    r = crn.rho_at(sp, 1234.0)
    sc, p, _, present = crn.mixed_pixel_scene("B2")
    keys_before = set(p.keys())  # noqa: SIM118
    crn.set_reflectances(p, {k: r[k] for k in present})
    assert set(p.keys()) == keys_before  # noqa: SIM118
    a = crn.render(sc, 8, 77)
    sc2, p2, _, present2 = crn.mixed_pixel_scene("B2")
    crn.set_reflectances(p2, {k: r[k] for k in present2})
    b = crn.render(sc2, 8, 77)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("name", [n for n, v in Q7.CASES.items() if v[2] == "safe"])
def test_q7_safe_bsdfs_share_noise_exactly(name):
    """Q7. Safe cases: diffuse, roughconductor with wavelength-dependent eta/k/specular_reflectance (fixed alpha), blendbsdf with a constant weight.
    Correlation of relative noise 1 to 1e-5 and SD of ln(x_B/x_A) < 1e-4 (float32)."""
    bsdf, pab, _ = Q7.CASES[name]
    r = Q7.measure(None, bsdf, pab, s1lib.derive_seeds(Q7.BASE_SEED, 16))
    assert r["corr_relative_noise"] > 1 - 1e-5
    assert r["sd_log_ratio_BA"] < 1e-4


@pytest.mark.parametrize("name", [n for n, v in Q7.CASES.items() if v[2] == "unsafe" and v[1]])
def test_q7_unsafe_bsdfs_decorrelate(name):
    """Q7. Unsafe cases (blendbsdf with wavelength-dependent weight, plastic, roughplastic with wavelength-dependent diffuse reflectance):
    correlation < 0.97 and ratio jitter > 1% at 16 spp (observed 0.71-0.93 and 2.6-7.1% with 32 seeds). The safe cases above sit at 1.0 and 0."""
    bsdf, pab, _ = Q7.CASES[name]
    r = Q7.measure(None, bsdf, pab, s1lib.derive_seeds(Q7.BASE_SEED, 32))
    assert r["corr_relative_noise"] < 0.97
    assert r["sd_log_ratio_BA"] > 0.01
