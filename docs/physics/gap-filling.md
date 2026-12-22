# Spectra that stop just short of a sensor's range

Many measured spectra end at 2400 to 2455 nm, or lack a few tens of nanometres at an instrument's
own gap. A run that needs those wavelengths estimates them **at use** (`orss.materials.GapBridge`,
behind `MaterialPack.for_run(..., bridge=...)`), for the renderer, the 3D view and the labels
alike. The pack keeps NaN. `strict_spectra: true` in the run document refuses such spectra
instead.

## Rules

| Missing stretch | Estimate | Limit |
|---|---|---|
| Between two measurements | straight line | 50 nm, not counting wavelengths the run leaves out (water vapour) |
| Long-wave end, green vegetation (NDVI >= 0.5) | see below | every needed wavelength within 100 nm of the last measurement |
| Long-wave end, everything else | see below | 75 nm |
| Short-wave end | mean of the first 10 nm | the same limits |

**Long-wave end.** Start at the mean `m` of the last 10 nm. If the least-squares slope of the
last 25 nm is negative, follow it, never below `m / 2`; otherwise hold `m`. Values are kept in
0 to 1.

**Never filled**, because a line or a held value there removes a real absorption feature:

* a stretch containing 970 or 1200 nm (liquid water), in any spectrum;
* for soil, rock, sand, mineral and concrete classes, a stretch overlapping 2160 to 2210 nm
  (clay) or 2300 to 2350 nm (carbonate);
* for vegetation, green or dry, a gap between measurements that overlaps the red edge, 680 to
  750 nm.

A spectrum with any needed stretch outside these rules is left out, as before.

**Past the pack's last wavelength** (2500 nm) the renderer holds the pack's last value, for
complete and filled spectra alike, up to the 2515 nm that sensors here reach. It is the same
kind of assumption as the end rule.

**Leaves.** Reflectance and transmittance are filled by the same rule over the same range. Where
their sum exceeds 1 the transmittance is lowered, as for measured values.

## What a run records

Provenance `gap_fills`: class, spectrum, quantity, the whole missing range (water-vapour bands
included), the width the limit applies to, the method and the typical error (95th percentile
from the table below). One warning names the classes and the sensor bands that hold estimated
values; **radiance and the `surface_reflectance` label both contain them**. Below 3000 m the
water-vapour bands are not opaque, and the warning says which of them contain filled spectra.

## Measured errors

`validation/gap_filling/measure.py` cuts spectra that are complete from 400 to 2500 nm (3779 of
10260 laboratory and field spectra of OpenSpecLib v0.3.0), fills them with the library's own
function and compares. It writes `catalog/fill_errors.yaml`, which the runs quote. Re-run it on
a new release.

95th percentile of the absolute reflectance error (worst in brackets):

| End of | 25 nm | 55 nm | 75 nm | 100 nm |
|---|---|---|---|---|
| green vegetation | .009 (.06) | .012 (.25) | .011 (.14) | .009 (.21) |
| dry vegetation | .017 (.03) | .012 (.03) | .030 (.05) | .068 (.10) |
| soil and rock | .015 (.07) | .032 (.09) | .048 (.22) | .081 (.37) |
| man-made | .011 (.25) | .013 (.16) | .022 (.14) | .025 (.24) |
| snow | .005 (.01) | .005 (.01) | .005 (.01) | .006 (.01) |

The 100 nm column is why only green vegetation may go that far.

| Gap of (nine centres from 500 to 2250 nm, the rules above applied) | 10 nm | 25 nm | 50 nm |
|---|---|---|---|
| green vegetation | .002 | .007 | .018 |
| dry vegetation | .001 | .004 | .009 |
| soil and rock | .003 | .004 | .006 |
| man-made | .001 | .005 | .012 |
| snow | .002 | .007 | .017 |

Without the red-edge rule, a 50 nm gap centred from 680 to 740 nm is wrong by 0.07 to 0.13 (95th
percentile) in vegetation, against 0.002 to 0.046 elsewhere.

### Held-out check, and the slope window

The end rule was first chosen on all the complete spectra at once. It was then checked on two
halves split by material name (1616 and 2163 spectra, no name on both sides). The errors by
group hold from one half to the other for the limits above, **but the slope window did not**:
the first choice, 50 nm, was worse than shorter windows on both halves, and it was changed to
25 nm after that check. So the 25 nm window has not been tested on data that played no part in
choosing it.

p95 of a 75 nm end, by slope window:

| | 10 nm | 25 nm | 50 nm |
|---|---|---|---|
| soil and rock, half A | .039 | .040 | .056 |
| dry vegetation, half A | .019 | .032 | .051 |
| soil and rock, all, no noise | .042 | .048 | .066 |
| dry vegetation, all, no noise | .019 | .030 | .047 |
| soil and rock, all, 1 % noise | .060 | .052 | .065 |
| dry vegetation, all, 1 % noise | .036 | .037 | .048 |
| man-made, all, 1 % noise | .031 | .025 | .024 |

10 nm is as good or better on clean spectra, but the slope then rests on three points, and with
noise of 1 % of the signal added, as many instruments have past 2400 nm, 25 nm is equal or
better (at 55 nm clearly: soil and rock .034 against .049, dry vegetation .016 against .039).

## Limits

* The table is measured on spectra that are complete; the ones that are filled may differ from
  them.
* The worst cases are far above the 95th percentile (0.37 for soil at 100 nm, 0.25 for some
  man-made materials at any width).
* Mineral features other than the two listed are not guarded.
