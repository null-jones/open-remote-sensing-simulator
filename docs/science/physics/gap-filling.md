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
| Long-wave end, green vegetation | see below | every needed wavelength within 100 nm of the last measurement |
| Long-wave end, everything else | see below | 75 nm |
| Short-wave end | mean of the first 10 nm | 25 nm |

Green vegetation means a `vegetation.*` or `surface.*` class with NDVI >= 0.5; a green paint is
not one.

**Long-wave end.** Start at the mean `m` of the last 10 nm. If the least-squares slope of the
last 25 nm is negative, follow it, never below `m / 2`; otherwise hold `m`. Values are kept in
0 to 1.

**Never filled**, because a line or a held value there removes a real absorption feature. A
stretch that contains or overlaps:

| Classes | Ends and gaps | Gaps only |
|---|---|---|
| all | 970 and 1200 nm (liquid water) | |
| soil, rock, sand, mineral, concrete | 2160 to 2210 nm (clay), 2300 to 2350 nm (carbonate) | 2110 to 2290 and 2290 to 2400 nm |
| `polymer.*` | 1710 to 1755 nm (C-H overtone) | |
| vegetation, surface, npv | 680 to 750 nm (red edge) | |

A spectrum with any needed stretch outside these rules is left out. A run that then has nothing
to draw from says which stretch is missing and which limit or guarded range stops it.

**A class with complete spectra draws only from them.** A class (or `class.*` pattern) draws from
the spectra that need no estimate, so an estimate never changes the draw of an existing scene;
completed spectra are drawn only where there is no complete one for the run. A `library` source
that names a completed spectrum gets it.

**Past the pack's last wavelength** (2500 nm) the renderer holds the pack's last value, for
complete and filled spectra alike, up to the 2515 nm that sensors here reach. It is the same
kind of assumption as the end rule.

**Wavelengths the run does not need** are filled as before, without limit and without a record
in `gap_fills`: the view's linear fill ([the materials notes](materials.md) section 5.3) draws a line
across a gap and holds the end value beyond the ends. They are the water-vapour bands and the
far tails of the bands (between a response of 2^-9 and 2^-4, which the run does not require).
This applies with `strict_spectra: true` too.

**Leaves.** Reflectance and transmittance are filled by the same rule over the same range. Where
their sum exceeds 1 the transmittance is lowered, as for measured values.

## What a run records

Provenance `gap_fills`: class, spectrum, quantity, the whole missing range (water-vapour bands
included), the width the limit applies to, the method, the estimated value at the far edge
(`level`; the middle of a gap) and the typical error from the tables below, with the error inside
the water band where a gap crosses one. One warning, also in the key warnings, names the classes
and the sensor bands that hold estimated values; the terminal shows one line. **Radiance and the
`surface_reflectance` label both contain them.** Below 3000 m the water-vapour bands are not
opaque, and the warning says which of them contain filled spectra and how wrong they may be. The
3D view says which materials' colours use an estimate in the visible.

**The error of a filled transmittance is not measured** (`typical_error_p95: null`). The
scientific review of WP-2.0e estimated it indirectly for the starter leaves, from the wavelength
near 1960 to 2150 nm where the same leaf absorbs as much as at 2500 nm: the fill is higher than
that value by a median 0.016 at 2500 nm, and by 0.036 or less for 95 of 100.

## Measured errors

`validation/gap_filling/measure.py` cuts spectra that are complete from 400 to 2500 nm (3779 of
10260 laboratory and field spectra of OpenSpecLib v0.3.0), fills them with the library's own
function and compares. It writes `catalog/fill_errors.yaml`, which the runs quote. Re-run it on
a new release.

Each figure is the 95th percentile of the absolute reflectance error: **at the far edge of an
end**, and at the worst point of a gap, one value per filled spectrum (worst case in brackets).
"Level" is the median measured reflectance at that far edge, to set the error against.

| Long-wave end of | level | 25 nm | 55 nm | 75 nm | 100 nm | spectra |
|---|---|---|---|---|---|---|
| green vegetation | .048 | .014 (.04) | .021 (.04) | .020 (.06) | .017 (.05) | 2420 |
| dry vegetation | .175 | .021 (.03) | .017 (.03) | .030 (.05) | .081 (.10) | 97 |
| soil and rock | .267 | .027 (.07) | .045 (.08) | .077 (.21) | .137 (.37) | 345 |
| concrete | .297 | .014 (.02) | .014 (.01) | .037 (.05) | .046 (.05) | 7 |
| man-made | .004 | .020 (.25) | .027 (.25) | .040 (.14) | .057 (.24) | 904 |
| snow | .014 | .006 (.01) | .008 (.01) | .009 (.01) | .011 (.01) | 6 |

The 100 nm column is why only green vegetation may go that far. Half of the man-made spectra are
nearly black at 2500 nm, so the error there is large against the level.

| Short-wave end of | level | 10 nm | 25 nm |
|---|---|---|---|
| green vegetation | .055 | .009 (.03) | .018 (.05) |
| dry vegetation | .072 | .023 (.03) | .042 (.06) |
| soil and rock | .163 | .024 (.04) | .048 (.08) |
| concrete | .184 | .013 (.01) | .027 (.03) |
| man-made | .083 | .053 (.34) | .077 (.45) |
| snow | .975 | .003 (.00) | .005 (.01) |

A held value is a poor estimate where a pigment or a filler absorbs towards the ultraviolet,
hence the limit of 25 nm.

| Gap of (nine centres from 500 to 2250 nm, the rules above applied) | 10 nm | 25 nm | 50 nm |
|---|---|---|---|
| green vegetation | .002 | .008 | .025 |
| dry vegetation | .001 | .005 | .013 |
| soil and rock | .003 | .005 | .007 |
| concrete | .000 | .001 | .003 |
| man-made | .002 | .008 | .022 |
| snow | .003 | .009 | .023 |

**Gaps across a water-vapour band.** Field spectrometers leave out more than the band a run
leaves out. Cuts of 1340 to 1450 and 1790 to 1970 nm, on the spectra also measured there, have
these errors in the needed part (the shoulders) and inside the band. A run quotes the first for
such a gap (or the table above if larger) and the second where it says that filled spectra are in
the vapour bands (below 3000 m).

| | 1400 shoulders | 1400 inside | 1900 shoulders | 1900 inside |
|---|---|---|---|---|
| green vegetation | .006 | .088 | .028 | .097 |
| dry vegetation | .004 | .084 | .035 | .109 |
| soil and rock | .006 | .104 | .021 | .087 |
| concrete | .001 | .007 | .022 | .057 |
| man-made | .003 | .068 | .020 | .069 |
| snow | .025 | .225 | .022 | .181 |

Without the red-edge rule, a 50 nm gap centred from 680 to 740 nm is wrong by 0.07 to 0.13 (95th
percentile of all filled points) in vegetation, against 0.002 to 0.046 elsewhere.

### Held-out check, and the slope window

The end rule was first chosen on all the complete spectra at once. It was then checked on two
halves split by material name (1616 and 2163 spectra, no name on both sides). At the limits the
two halves agree to about a third (75 nm ends: soil and rock .057 and .080, man-made .054 and
.033), **but the choice of the slope window did not survive**:
the first choice, 50 nm, was worse than shorter windows on both halves, and it was changed to
25 nm after that check. So the 25 nm window has not been tested on data that played no part in
choosing it.

p95 of all filled points of a 75 nm end, by slope window:

| | 10 nm | 25 nm | 50 nm |
|---|---|---|---|
| soil and rock, half A | .039 | .040 | .056 |
| dry vegetation, half A | .019 | .032 | .051 |
| soil and rock, all, no noise | .042 | .048 | .066 |
| dry vegetation, all, no noise | .019 | .030 | .047 |
| soil and rock, all, 1 % noise | .060 | .052 | .065 |
| dry vegetation, all, 1 % noise | .036 | .037 | .048 |
| man-made, all, 1 % noise | .033 | .027 | .027 |

10 nm is as good or better on clean spectra, but the slope then rests on three points, and with
noise of 1 % of the signal added, as many instruments have past 2400 nm, 25 nm is equal or
better (at 55 nm clearly: soil and rock .034 against .049, dry vegetation .016 against .038).

## Limits

* The table is measured on spectra that are complete; the ones that are filled may differ from
  them.
* Noisy canopy spectra are worse than the table (p95 0.035 to 0.060, measured in the scientific
  review of WP-2.0e).
* The snow and concrete rows rest on 6 and 7 spectra.
* The worst cases are far above the 95th percentile (0.37 for soil at 100 nm, 0.45 for a
  man-made material at a short-wave end).
* Only the features in the table of rules are guarded.
