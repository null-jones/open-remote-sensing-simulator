"""Measured against simulated: the uncertainty table and the limits A1 to A4 of step A.

    mise exec -- uv run python -m validation.l5.compare

No network and no ORSS solver: the window round the mast (``stored/``), and the mast's band
values and ORSS's simulated reflectances from the folder outside git
(:func:`validation.l5.desert.derived_dir`). The full results are written there. The HYPERNETS
files' licence is not settled, so ``stored/`` gets no number from which the mast's reflectance
could be computed back: per band only whether it is judged and passed, and over the judged bands
the mean and range of the difference in whole percent. The satellite is Sentinel-2B.

**The mast's azimuth** is read as the pointing azimuth (:func:`validation.l5.prepare.ground`),
which was corrected after the first result had been seen; the files' own reading (``stated``) is
reported beside it.

**The budget** was changed after review: the mast-to-pixel term is the scatter between single
near-nadir views of the mast, 3.1 % (upper end of 2.2 to 3.1 %), not the 1.5 % allowed before.
The limit A1 stays the one fixed before, with 1.5 %, so the wider budget loosens nothing. Twice
``u`` per band cannot see an error that all bands share. Polarisation is also a bias with a
sign: ORSS is expected low in the blue (the design), so correcting it would move ORSS up.

For each band ``d = (simulated - measured) / measured``. The combined uncertainty (one standard
uncertainty, relative) is the root sum of squares of the components of :func:`budget`.

* **A1** every judged band has ``|d| <= 2 u``.
* **A2** the mean of ``|d|`` over the judged bands is at most 5 %.
* **A3** with ``r = simulated / measured`` and ``r0`` its mean over the judged bands,
  ``|r / r0 - 1| <= 4 %`` for each.
* **A4** without gas absorption the largest ``|r / r0 - 1|`` must grow.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from validation.l5 import crops, jp2
from validation.l5.desert import BANDS, DATA, GROUND_STEP, derived_dir, read

#: judged bands; B09, B10 and B12 are reported only
JUDGED = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11")
#: the pixel of the window that holds the mast (row, column of 60 m)
CENTRE = (crops.GOBABEB_HALF, crops.GOBABEB_HALF)
#: stated by the design, not computed: relative standard uncertainties
CALIBRATION = 0.03
MAST_TO_PIXEL = 0.031  # measured scatter between near-nadir views, changed after review
MAST_TO_PIXEL_AS_FIXED = 0.015  # what the design allowed; the limit A1 keeps it
#: what ignoring polarisation costs, from the design's table; other bands 0
POLARISATION = {"B01": 0.011, "B02": 0.007, "B03": 0.003, "B04": 0.001}
A2_LIMIT = 0.05
A3_LIMIT = 0.04


def measured(crop: Mapping[str, Any], scene: Mapping[str, Any]) -> dict[str, tuple[float, float]]:
    """Each band's reflectance on the 3 by 3 pixels of 60 m round the mast, and the standard
    deviation of the nine 60 m means."""
    out = {}
    for band in BANDS:
        entry = crop["bands"][band]
        rho = jp2.to_reflectance(
            entry["values"],
            offset=scene["offsets"][band],
            quantification=scene["quantification"],
        )
        out[band] = crops.block_mean_60m(rho, entry["resolution_m"], *CENTRE)
    return out


def budget(band: str, sim: Mapping[str, Any], ground: Mapping[str, Any] | None) -> dict[str, float]:
    """The components of one band's uncertainty, relative standard uncertainties.

    ``ground`` is the mast's entry (``None`` for B12, which it does not measure: its component
    is then B11's ground uncertainty as stated by the caller).
    """
    assert ground is not None  # noqa: S101 - the caller passes B11's for B12
    base = sim["simulated"]
    perturbed = sim["perturbed"]

    def half(name: str) -> float:
        plus, minus = perturbed[name]
        return abs(plus - minus) / 2 / base

    slope = (perturbed["ground"][0] / base - 1) / GROUND_STEP
    parts = {
        "ground": abs(slope) * math.hypot(ground["u_random"], ground["u_systematic"]),
        "calibration": CALIBRATION,
        "mast_to_pixel": MAST_TO_PIXEL,
        "aerosol": math.sqrt(half("aod") ** 2 + half("ssa") ** 2 + half("asymmetry") ** 2),
        "gases": math.hypot(half("water"), half("ozone")),
        "pressure": half("pressure"),
        "polarisation": POLARISATION.get(band, 0.0),
    }
    parts["combined"] = math.sqrt(sum(v**2 for v in parts.values()))
    parts["combined_as_fixed"] = math.sqrt(
        parts["combined"] ** 2 - MAST_TO_PIXEL**2 + MAST_TO_PIXEL_AS_FIXED**2
    )
    return parts


def residuals(ratios: Mapping[str, float]) -> dict[str, float]:
    """``r / r0 - 1`` with ``r0`` the mean ratio of the judged bands."""
    common = float(np.mean([ratios[b] for b in JUDGED]))
    return {b: ratios[b] / common - 1 for b in BANDS}


def limits(
    difference: Mapping[str, float],
    combined: Mapping[str, float],
    ratios: Mapping[str, float],
    ratios_no_gas: Mapping[str, float],
) -> dict[str, Any]:
    """The four limits."""
    a1 = {b: abs(difference[b]) <= 2 * combined[b] for b in JUDGED}
    mean = float(np.mean([abs(difference[b]) for b in JUDGED]))
    rest, without = residuals(ratios), residuals(ratios_no_gas)
    a3 = {b: abs(rest[b]) <= A3_LIMIT for b in JUDGED}
    worst = max(abs(rest[b]) for b in JUDGED)
    worst_without = max(abs(without[b]) for b in JUDGED)
    return {
        "A1": {"bands": a1, "pass": all(a1.values())},
        "A2": {"mean_abs_difference": mean, "limit": A2_LIMIT, "pass": mean <= A2_LIMIT},
        "A3": {
            "residual": rest,
            "bands": a3,
            "largest": worst,
            "limit": A3_LIMIT,
            "pass": all(a3.values()),
        },
        "A4": {
            "residual_no_gas": without,
            "largest_no_gas": worst_without,
            "pass": worst_without > worst,
        },
    }


def compare(
    crop: Mapping[str, Any],
    scene: Mapping[str, Any],
    ground: Mapping[str, Any],
    sim: Mapping[str, Any],
) -> dict[str, Any]:
    """The whole comparison.

    Args:
        crop: the window round the mast (:func:`validation.l5.crops.read_crop`).
        scene: the stored angles and offsets (``gobabeb_scene.json``).
        ground: the mast's ``pointing`` band values (``gobabeb_ground.json``).
        sim: ORSS's simulation per band (``desert_simulation.json``, ``gobabeb``).
    """
    seen = measured(crop, scene)
    bands: dict[str, Any] = {}
    for band in BANDS:
        s = sim[band]
        truth, spread = seen[band]
        mast = ground["bands"][band]
        parts = budget(band, s, mast if mast is not None else ground["bands"]["B11"])
        bands[band] = {
            "measured": truth,
            "spread_3x3": spread,
            "simulated": s["simulated"],
            "difference": s["simulated"] / truth - 1,
            "uncertainty": parts,
            "limit": 2 * parts["combined_as_fixed"] if band in JUDGED else None,
            "polarisation_bias": -POLARISATION.get(band, 0.0),
            "judged": band in JUDGED,
            "ground_measured": mast is not None,
        }
        for name in ("no_gas", "nominal_response", "stated_ground", "one_exponent"):
            bands[band][name] = s[name]
    combined = {b: v["uncertainty"]["combined_as_fixed"] for b, v in bands.items()}
    without = {b: v["no_gas"] / v["measured"] for b, v in bands.items()}
    outcome = limits(
        {b: v["difference"] for b, v in bands.items()},
        combined,
        {b: v["simulated"] / v["measured"] for b, v in bands.items()},
        without,
    )
    variants = {}
    for name in ("nominal_response", "stated_ground", "one_exponent"):
        other = limits(
            {b: v[name] / v["measured"] - 1 for b, v in bands.items()},
            combined,
            {b: v[name] / v["measured"] for b, v in bands.items()},
            without,
        )
        variants[name] = {
            "mean_abs_difference": other["A2"]["mean_abs_difference"],
            "largest_residual": other["A3"]["largest"],
            "A1_bands": other["A1"]["bands"],
            "A3_bands": other["A3"]["bands"],
            "A4": other["A4"]["pass"],
            "A1": other["A1"]["pass"],
            "A2": other["A2"]["pass"],
            "A3": other["A3"]["pass"],
        }
    return {"bands": bands, "limits": outcome, "variants": variants}


def _summary(
    differences: Mapping[str, float], a1: Mapping[str, bool], a3: Mapping[str, bool],
    verdicts: Mapping[str, bool],
) -> dict[str, Any]:  # fmt: skip
    judged = [differences[b] for b in JUDGED]
    return {
        "bands": {
            b: {"judged": b in JUDGED} | ({"A1": a1[b], "A3": a3[b]} if b in JUDGED else {})
            for b in BANDS
        },
        "mean_difference_percent": round(100 * float(np.mean(judged))),
        "lowest_difference_percent": round(100 * min(judged)),
        "highest_difference_percent": round(100 * max(judged)),
        "limits": dict(verdicts),
    }


def publishable(result: Mapping[str, Any]) -> dict[str, Any]:
    """What may be committed while the licence is not settled: verdicts, and the mean and range
    of the difference over the judged bands in whole percent. No reflectance, no uncertainty."""
    lim = result["limits"]
    stated = result["variants"]["stated_ground"]
    bands = result["bands"]
    return {
        "satellite": "Sentinel-2B",
        "main_reading": "pointing",
        "readings": {
            "pointing": _summary(
                {b: v["difference"] for b, v in bands.items()},
                lim["A1"]["bands"],
                lim["A3"]["bands"],
                {name: lim[name]["pass"] for name in ("A1", "A2", "A3", "A4")},
            ),
            "stated": _summary(
                {b: v["stated_ground"] / v["measured"] - 1 for b, v in bands.items()},
                stated["A1_bands"],
                stated["A3_bands"],
                {name: stated[name] for name in ("A1", "A2", "A3", "A4")},
            ),
        },
    }


def compare_stored() -> dict[str, Any]:
    """:func:`compare` of the committed window and the local files."""
    folder = derived_dir()

    def local(name: str) -> Any:
        return json.loads((folder / name).read_text("utf-8"))

    return compare(
        crops.read_crop(DATA / "gobabeb_crop.json"),
        read("gobabeb_scene.json"),
        local("gobabeb_ground.json")["pointing"],
        local("desert_simulation.json")["gobabeb"],
    )


def table(result: Mapping[str, Any]) -> str:
    """The results as text, both readings of the mast's azimuth."""
    lines = [
        "band  Sentinel-2B  ORSS    diff %  stated: ORSS  diff %   u %  limit %  polar. bias %"
        "  result"
    ]
    for band, v in result["bands"].items():
        limit = f"{100 * v['limit']:5.1f}" if v["limit"] else "    -"
        verdict = (
            ("pass" if abs(v["difference"]) <= v["limit"] else "FAIL")
            if v["judged"]
            else "reported"
        )
        other = v["stated_ground"]
        lines.append(
            f"{band:4}  {v['measured']:.4f}       {v['simulated']:.4f}  "
            f"{100 * v['difference']:+6.1f}  {other:.4f}        "
            f"{100 * (other / v['measured'] - 1):+6.1f}  "
            f"{100 * v['uncertainty']['combined']:5.1f}  {limit}    "
            f"{100 * v['polarisation_bias']:+5.1f}          {verdict}"
        )
    lim = result["limits"]
    for name in ("A1", "A2", "A3", "A4"):
        lines.append(f"{name} {lim[name]['pass']} (stated: "
                     f"{result['variants']['stated_ground'][name]})")  # fmt: skip
    lines.append(
        f"A2 mean |d| {100 * lim['A2']['mean_abs_difference']:.2f} %; A3 largest residual "
        f"{100 * lim['A3']['largest']:.2f} %; A4 without gases "
        f"{100 * lim['A4']['largest_no_gas']:.2f} %"
    )
    lines.append("Twice u per band cannot see an error that all bands share.")
    return "\n".join(lines) + "\n"


def main(arguments: Sequence[str]) -> int:
    result = compare_stored()
    for path, data in (
        (derived_dir() / "desert_results.json", result),
        (DATA / "desert_results.json", publishable(result)),
    ):
        text = json.dumps(data, separators=(",", ":"), allow_nan=False, sort_keys=True) + "\n"
        path.write_bytes(text.encode("utf-8"))
    sys.stdout.write(table(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
