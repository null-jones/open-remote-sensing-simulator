"""WP-0.3b C2: the textured dome's radius and a receiver that is not at its centre.

A receiver displaced by d from the centre of a dome of radius R sees the basis with parallax. Oracle (no Mitsuba):
``w3b_numerics.g_parallax``, an integral over the receiver's hemisphere of g at the point where each ray meets the
dome, midpoint rule 1500 x 3000 (doubling both resolutions changes G by < 7e-7 at the offsets used, and the centred value
agrees with the independent sun-centred integral ``w3b_numerics.g_cusp_suncentred`` to 1e-6).

Cases (basis ``cs_hz``: 5 deg circumsolar cusp, sun at 40 deg zenith and azimuth 180 deg, plus the horizon band):
- open plate, R = 20 m, receiver offset by d = 0.05 R towards +x (away from the sun azimuth): predicted -4.5 % against the
  centred value; asserted against the offset prediction (|rel| < 1 %, |z| < 5) and against the centred prediction (> 10 SE away).
- 45 deg well centred on the receiver, d = 0.05 R: predicted -18.5 %; within 3 % of the prediction (5 SE of this noisier
  case) and |z| < 5; the centred prediction is rejected at > 10 SE.
- R = 1e7 m, centred, open and well: matches the continuous G (|rel| < 1 % open, 3 % well, |z| < 5 against the discretised
  value) and agrees with R = 1e3 m rendered with independent seeds (difference within 5 combined SE).

Tolerances: 16 hashed seeds x 512 spp x 256 px (2.1 M samples); the committed iso/cs_hz results have per-sample relative
SD 2.0 (open) and 5.8 (well) (outputs/a5_texdome_scalar_spectral.json), so the worst band's relative SE is about 1.4e-3
(open) and 4.0e-3 (well); 1 % and 3 % are 7 and 7.5 SE. Seeds: SeedSequence bases below, independent of every committed run.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

mi = pytest.importorskip("mitsuba")

import a5_sky_basis as A5  # noqa: E402
import s1lib  # noqa: E402
import w3b_lib as W  # noqa: E402
from w3b_numerics import g_parallax  # noqa: E402

N_SEEDS, SPP = 16, 512
M45 = math.cos(math.radians(45.0))
BASE_PARALLAX, BASE_R3, BASE_R7 = 4411, 4412, 4413
TOL = {"open": 0.01, "well": 0.03}


def _render(basis: str, geometry: str, radius_m: float, offset_over_r: float, base: int) -> dict:
    mi.set_variant("scalar_spectral")
    bs = W.bands14()
    scene = W.texdome_scene(bs, basis, geometry, radius_m, target=(offset_over_r * radius_m, 0.0, 0.0))
    return {"per_seed": W.band_means(scene, s1lib.derive_seeds(base, N_SEEDS), SPP), "rho_int": W.rho_integrals(bs)}


def _g(basis: str, geometry: str, offset_over_r: float) -> float:
    m0 = M45 if geometry == "well" else 0.0
    if basis == "iso":
        return math.pi * (1.0 - m0**2)
    return g_parallax((offset_over_r, 0.0, 0.0), A5.CS_WIDTH_DEG, m0, A5.SUN_ZENITH_DEG)


@pytest.mark.slow
@pytest.mark.parametrize("geometry", ["open", "well"])
def test_wp03b_offcentre_receiver_matches_parallax_prediction(geometry: str) -> None:
    d = 0.05
    r = _render("cs_hz", geometry, 20.0, d, BASE_PARALLAX)
    pred, centred = _g("cs_hz", geometry, d), _g("cs_hz", geometry, 0.0)
    c = s1lib.compare_bands(r["per_seed"], pred / math.pi * r["rho_int"])
    assert np.all(np.abs(c["rel_err"]) < TOL[geometry]), c["rel_err"]
    assert np.all(np.abs(c["z"]) < 5.0), c["z"]
    # the centred prediction is wrong by 4.5 % (open) / 18.5 % (well): rejected
    wrong = centred / math.pi * r["rho_int"]
    assert abs(pred / centred - 1.0) > 0.04
    assert np.all(np.abs(c["mean"] - wrong) > 10.0 * c["se"])


@pytest.mark.slow
@pytest.mark.parametrize("geometry", ["open", "well"])
def test_wp03b_dome_radius_1e7_reproduces_1e3_for_centred_receiver(geometry: str) -> None:
    exp = _g("cs_hz", geometry, 0.0)
    r3 = _render("cs_hz", geometry, 1.0e3, 0.0, BASE_R3)
    r7 = _render("cs_hz", geometry, 1.0e7, 0.0, BASE_R7)
    c7 = s1lib.compare_bands(r7["per_seed"], exp / math.pi * r7["rho_int"])
    assert np.all(np.abs(c7["rel_err"]) < TOL[geometry]), c7["rel_err"]
    # |z| against the discretised value (representation error up to 3e-3 of the continuous G, a5 output)
    g_disc = A5.g_texdome_discretised("cs_hz", geometry)
    z7 = (c7["mean"] - g_disc / math.pi * r7["rho_int"]) / c7["se"]
    assert np.all(np.abs(z7) < 5.0), z7
    # R = 1e7 against R = 1e3 with independent seeds: z of the difference of the band means
    m3, se3 = s1lib.seed_statistics(r3["per_seed"])
    z = (c7["mean"] - m3) / np.sqrt(c7["se"] ** 2 + se3**2)
    assert np.all(np.abs(z) < 5.0), z
    assert np.all(np.abs(c7["mean"] / m3 - 1.0) < TOL[geometry])
