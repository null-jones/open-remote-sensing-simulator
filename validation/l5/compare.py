"""Measured against simulated: the uncertainty table and the limits A1 to A4 of step A.

    mise exec -- uv run python -m validation.l5.compare

No network and no ORSS solver: the window round the mast (``stored/``), and the mast's band
values and ORSS's simulated reflectances from the folder outside git
(:func:`validation.l5.desert.derived_dir`). The full results, with everything that holds the
mast's values, are written there; ``stored/`` gets the simulated and measured reflectances, the
differences between them and the verdicts, and no uncertainty and nothing else from which the
mast's reflectance could be read directly. The limits are those of the design, fixed before
anyone looked at a result.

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
MAST_TO_PIXEL = 0.015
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
        ground: the mast's ``stated`` band values (``gobabeb_ground.json``).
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
            "limit": 2 * parts["combined"] if band in JUDGED else None,
            "judged": band in JUDGED,
            "ground_measured": mast is not None,
        }
        for name in ("no_gas", "nominal_response", "pointing_ground", "one_exponent"):
            bands[band][name] = s[name]
    combined = {b: v["uncertainty"]["combined"] for b, v in bands.items()}
    without = {b: v["no_gas"] / v["measured"] for b, v in bands.items()}
    outcome = limits(
        {b: v["difference"] for b, v in bands.items()},
        combined,
        {b: v["simulated"] / v["measured"] for b, v in bands.items()},
        without,
    )
    variants = {}
    for name in ("nominal_response", "pointing_ground", "one_exponent"):
        other = limits(
            {b: v[name] / v["measured"] - 1 for b, v in bands.items()},
            combined,
            {b: v[name] / v["measured"] for b, v in bands.items()},
            without,
        )
        variants[name] = {
            "mean_abs_difference": other["A2"]["mean_abs_difference"],
            "largest_residual": other["A3"]["largest"],
            "A1": other["A1"]["pass"],
            "A2": other["A2"]["pass"],
            "A3": other["A3"]["pass"],
        }
    return {"bands": bands, "limits": outcome, "variants": variants}


def publishable(result: Mapping[str, Any]) -> dict[str, Any]:
    """What may be committed: simulated and measured reflectances, their differences and the
    verdicts. No uncertainty (it holds the mast's) and nothing that compares the mast with
    another value."""
    keep = ("measured", "spread_3x3", "simulated", "difference", "judged", "ground_measured",
            "no_gas", "nominal_response", "one_exponent")  # fmt: skip
    lim = result["limits"]
    bands = {}
    for name, v in result["bands"].items():
        bands[name] = {k: v[k] for k in keep}
        bands[name]["A1"] = lim["A1"]["bands"].get(name)
        bands[name]["A3"] = lim["A3"]["bands"].get(name)
    return {
        "bands": bands,
        "limits": {
            "A1": {"pass": lim["A1"]["pass"]},
            "A2": lim["A2"],
            "A3": {k: lim["A3"][k] for k in ("pass", "largest", "limit")},
            "A4": {k: lim["A4"][k] for k in ("pass", "largest_no_gas")},
        },
        "variants": {k: v for k, v in result["variants"].items() if k != "pointing_ground"},
    }


def compare_stored() -> dict[str, Any]:
    """:func:`compare` of the committed window and the local files."""
    folder = derived_dir()

    def local(name: str) -> Any:
        return json.loads((folder / name).read_text("utf-8"))

    return compare(
        crops.read_crop(DATA / "gobabeb_crop.json"),
        read("gobabeb_scene.json"),
        local("gobabeb_ground.json")["stated"],
        local("desert_simulation.json")["gobabeb"],
    )


def table(result: Mapping[str, Any]) -> str:
    """The results as text."""
    lines = ["band  measured  simulated  difference  u (1 sd)  limit 2u  judged"]
    for band, v in result["bands"].items():
        limit = f"{100 * v['limit']:6.1f} %" if v["limit"] else "     -  "
        verdict = (
            ("pass" if abs(v["difference"]) <= v["limit"] else "FAIL")
            if v["judged"]
            else "reported"
        )
        lines.append(
            f"{band:4}  {v['measured']:.4f}    {v['simulated']:.4f}   "
            f"{100 * v['difference']:+6.1f} %"
            f"    {100 * v['uncertainty']['combined']:5.1f} %  {limit}  {verdict}"
        )
    lim = result["limits"]
    lines.append(f"A1 {lim['A1']['pass']}")
    lines.append(f"A2 {lim['A2']['pass']}: mean |d| {100 * lim['A2']['mean_abs_difference']:.2f} %")
    lines.append(f"A3 {lim['A3']['pass']}: largest residual {100 * lim['A3']['largest']:.2f} %")
    lines.append(f"A4 {lim['A4']['pass']}: without gases {100 * lim['A4']['largest_no_gas']:.2f} %")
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
