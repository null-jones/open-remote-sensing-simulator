# Spectral core: grids, resampling, band integration and radiometry

This note documents the equations and numerical rules in `orss.core` (work package WP-1.1).
Every other ORSS package that touches a spectrum relies on these conventions, so the rules
are written so that they can be checked by hand.

Contents:

1. [Conventions](#1-conventions)
2. [Grids and bins](#2-grids-and-bins)
3. [Integration](#3-integration)
4. [Resampling: `interpolate` and `rebin`](#4-resampling-interpolate-and-rebin)
5. [Spectral response functions and band averages](#5-spectral-response-functions-and-band-averages)
6. [Minimum sampling rules](#6-minimum-sampling-rules)
7. [Missing values (NaN)](#7-missing-values-nan)
8. [Radiometry](#8-radiometry)
9. [Changing the spectral variable: point samples and densities](#9-changing-the-spectral-variable-point-samples-and-densities)
10. [How the implementation is tested](#10-how-the-implementation-is-tested)
11. [References](#11-references)

## 1. Conventions

| Quantity | Unit inside ORSS |
|---|---|
| Wavelength | nm **in vacuum**, float64, strictly increasing, finite, > 0 |
| Spectral radiance | W m⁻² sr⁻¹ nm⁻¹ |
| Spectral irradiance | W m⁻² nm⁻¹ |
| Reflectance, transmittance, emissivity | fraction |
| Spectral response | relative energy response, dimensionless (scale irrelevant) |
| Missing value | NaN (masked elements of a NumPy masked array are read as NaN) |

A `Spectrum` carries a `Quantity` saying which of these its values are. Radiance and
irradiance are *spectral densities* (per nm); the others are *point samples*. The
distinction matters when the spectral variable changes (section 9) and for arithmetic:
`+` and `−` need equal quantities; a density times or divided by a dimensionless quantity
stays that density; the same dimensionless quantity multiplied or divided by itself keeps
its label; anything else (two densities, two *different* dimensionless quantities such as
reflectance × transmittance) is refused by the operators, which never guess a label. To
compute such a product or quotient, say what the result is with `Spectrum.multiply(other,
quantity=...)` and `Spectrum.divide(other, quantity=...)` (`other` is a `Spectrum` on the same
grid or a finite scalar; `quantity` is required). `Spectrum.complement(quantity=...)` gives
`1 - values` of a dimensionless spectrum. `Spectrum.with_quantity` only relabels existing
values.

```python
import math
from orss.core import Quantity, SpectralGrid, Spectrum

grid = SpectralGrid([400.0, 500.0, 600.0])
E = Spectrum(grid, [1.5, 1.8, 1.7], Quantity.IRRADIANCE)  # W m-2 nm-1
rho = Spectrum(grid, [0.2, 0.3, 0.4], Quantity.REFLECTANCE)
tau = Spectrum(grid, [0.9, 0.8, 0.7], Quantity.TRANSMITTANCE)

# radiance reflected by a Lambertian surface: L = E rho / pi
L = E.multiply(rho / math.pi, quantity="radiance")
# reflectance factor from radiance and irradiance: rho = pi L / E
rho_back = L.multiply(math.pi, quantity="radiance").divide(E, quantity="reflectance")
# a product of two different dimensionless quantities, labelled by the caller
rho_tau = rho.multiply(tau, quantity="reflectance")
# emissivity of an opaque surface by Kirchhoff's law: eps = 1 - rho
emissivity = rho.complement(quantity="emissivity")
```

Operands other than a `Spectrum` or a real Python or NumPy scalar (arrays, masked arrays,
lists, complex numbers, booleans) raise `TypeError`.

ORSS never resamples implicitly. Arithmetic between spectra on different grids raises
`GridMismatchError`; the caller chooses `interpolate` or `rebin`.

**Scope of `Spectrum`.** It is an immutable value for spectra and small stacks (library
spectra, solar irradiance, atmosphere tables, a few hundred Monte Carlo draws). Its values are
copied once into immutable storage. Image cubes stay plain NumPy arrays and use
`interpolate_array`, `rebin_array` and `BandSet.apply`, which work in chunks of at most
64 MiB with the same rules.

**Hashes are per process.** `hash()` of `SpectralGrid`, `Spectrum` and `TabulatedResponse`
depends on `PYTHONHASHSEED` (it hashes bytes and strings), so it is stable only within one
process. Do not persist it or use it as a cache key across processes; use the values.

**Vacuum wavelengths.** Library spectra and laboratory response functions are sometimes
tabulated in air wavelengths. λ_air = λ_vac / n_air with n_air − 1 ≈ 2.7 × 10⁻⁴ in standard
air, a shift of about 0.14 nm at 500 nm and 0.68 nm at 2500 nm, which matters for narrow
bands and absorption lines. Convert air wavelengths to vacuum (for example with the Ciddor
1996 refractive index) before building a grid.

Vacuum is the convention for everything ORSS computes. The gas table is in vacuum (HITRAN
wavenumbers), and so is the TSIS-1 HSRS (its variable is "Vacuum Wavelength"), so neither is
converted. The material library states no medium for its spectra (laboratory and field
spectrometers normally report air wavelengths); they are used as given, so their features may
sit up to 0.7 nm short, well inside their sampling and the band widths of 1 nm and more that
they are smooth on.

## 2. Grids and bins

A `SpectralGrid` holds `n ≥ 2` wavelengths λ₀ < λ₁ < … < λₙ₋₁. It describes a spectrum on
the closed interval [λ₀, λₙ₋₁] and nothing outside it.

**Bins.** Sample *i* owns the wavelengths closer to it than to any other sample, clipped to
the grid's span. With *n* samples there are *n* + 1 edges:

```
e_0 = λ_0
e_i = (λ_{i-1} + λ_i) / 2        i = 1 … n-1     (computed as λ_{i-1} + (λ_i − λ_{i-1})/2,
e_n = λ_{n-1}                                     which cannot overflow)
```

and the bin widths are `w_i = e_{i+1} - e_i`:

```
w_0     = (λ_1 - λ_0) / 2
w_i     = (λ_{i+1} - λ_{i-1}) / 2      i = 1 … n-2
w_{n-1} = (λ_{n-1} - λ_{n-2}) / 2
```

Consequences, all deliberate:

- **The two end bins are half bins.** On a uniform 1 nm grid from 400 to 2500 nm the widths
  are 0.5, 1, 1, …, 1, 0.5 and sum to 2100 nm, the span. No bin reaches past an end sample,
  so no operation ever needs a value outside the grid.
- **On a non-uniform grid a sample is not at the middle of its bin.** For λ = 1, 2, 4, 8 the
  edges are 1, 1.5, 3, 6, 8: sample 4 sits in the bin [3, 6].
- **The widths are exactly the trapezoid-rule weights** (section 3). This is what ties
  integration, `rebin` and nodal band averaging together.

A grid is refused (`InvalidGridError`) if it is empty or has one point, is not 1-D, is masked,
contains NaN, ±∞ or a value ≤ 0, is not strictly increasing, or has two neighbours so close
that their float64 midpoint rounds onto one of them (a zero-width bin).
`SpectralGrid.regular(start_nm, stop_nm, step_nm)` takes real numbers, requires
`stop − start` to be a whole multiple of `step` (relative tolerance 1e-9 on the step count,
so `regular(350, 900, 1.1)` works although 550/1.1 is 499.99999999999994 in float64),
produces both end points exactly, and refuses grids of 10⁷ points or more.

## 3. Integration

`integrate(spectrum)` returns, along the last axis,

```
I = Σ_i f_i w_i = Σ_{i=0}^{n-2} (f_i + f_{i+1}) / 2 · (λ_{i+1} - λ_i)
```

This single number is both the exact integral of the **piecewise-linear interpolant** through
the samples (the trapezoid rule) and the exact integral of the **histogram** that gives each
bin the value of its sample.

**Accuracy.** Exact for functions linear between samples. For smooth *f* on a uniform grid of
step *h* the error is `−(b − a) h² f''(ξ) / 12` (Press et al. 2007). For example ∫₄₀₀⁴¹⁰ λ² dλ
on a 1 nm grid is over-estimated by exactly 10 · 1 · 2 / 12 = 5/3; a test checks this. For
smooth integrands that decay to zero inside the grid (a Gaussian response several steps wide)
the trapezoid rule on a uniform grid converges faster than any power of *h* (Trefethen &
Weideman 2014): the error is of order exp(−2π²σ²/h²). An integral beyond the float64 range
raises.

## 4. Resampling: `interpolate` and `rebin`

The two functions answer different questions. Both have array-level twins,
`interpolate_array(values, source_grid, target_grid)` and `rebin_array(...)`, with identical
results.

### 4.1 `interpolate`: the value at a wavelength

For a target λ with λₖ ≤ λ ≤ λₖ₊₁,

```
f(λ) = (1 - t) f_k + t f_{k+1},     t = (λ - λ_k) / (λ_{k+1} - λ_k)
```

Exact for linear functions; error ≤ h² max|f''| / 8. It treats samples as point values of a
smooth function. **Use it** for smooth quantities that you want to evaluate elsewhere: library
reflectance, emissivity, the transmittance of a smooth filter, or any spectrum moved to a
*finer* grid.

### 4.2 `rebin`: the average over a bin

Each source sample is taken as the mean over its bin [eᵢ, eᵢ₊₁]. Each target value is the mean
of that histogram over the target bin [Eⱼ, Eⱼ₊₁]:

```
F_j = Σ_i f_i · |[e_i, e_{i+1}] ∩ [E_j, E_{j+1}]| / (E_{j+1} - E_j)
```

This is the bin-overlap scheme of SpectRes (Carnall 2017), except at the ends: SpectRes gives
the end samples full-width bins that extend beyond them, ORSS half bins that stop at them.
Properties, each tested:

- a constant is unchanged;
- rebinning onto the source grid is the identity (each target bin is exactly one source bin);
- `Σ_j F_j W_j` equals the integral of the source histogram over the target span. When the two
  spans are equal this is the source's trapezoid integral, so **the integral is conserved to
  rounding for any target grid with the same span**, nested or not (WP-1.1 AC4 asks for
  1e-10 on nested grids; the observed error is ~1e-15);
- on nested grids (every target edge is a source edge) it is idempotent: rebinning in two
  steps equals rebinning once.

**Use it** to move a quantity to a grid **much coarser than, or nested in,** the source, when
its fine structure must be averaged rather than sampled: a line-by-line or REPTRAN
transmittance, a solar spectrum, path radiance in gas absorption bands.

**Not for similar, non-nested grids.** Each target value is a histogram average, which is not
exact even for linear spectra when the bins do not nest: rebinning f = 0.01 λ from a 10 nm
to a 13 nm grid gives interior errors up to 0.0069 (an apparent shift of 0.69 nm on a 1 %/nm
slope). Use `interpolate` between grids of similar spacing.

**Products must be formed on the fine grid.** Bin averaging does not commute with
multiplication: the average of a product of structured spectra is not the product of their
averages. With the absorption line of section 4.3, the two-way transmittance formed from
rebinned one-way values is 4.7 % too low, and 10.7 % too low at air mass 3. Multiply
transmittances, irradiance × transmittance and the like on the fine grid, then rebin the
product, or use a band model built for that purpose.

**End bins.** The first and last bins of the *target* grid are always half bins, so its end
values average over [λ₀, (λ₀ + λ₁)/2] and [(λₘ₋₂ + λₘ₋₁)/2, λₘ₋₁]. On a sloped spectrum they
are biased by a quarter of a target step times the slope (on f = λ, a 10 nm target starting
at 400 nm gives about 402.5 at 400 nm, a bias of 2.5). Moving the target grid does not help:
its own end bins are always half bins. The working remedy is to rebin onto a target one step
wider at each end and drop its first and last samples; the remaining values are full-bin
averages (tested: exact for a linear spectrum on nested grids).

Rebinning onto a *finer* grid gives a staircase: correct for "the mean over this smaller bin,
given only the coarse bin means", but rarely what is wanted; use `interpolate`.

### 4.3 Worked example: what goes wrong with the wrong method

Take a 0.1 nm transmittance with one absorption line of depth 0.8 and FWHM 1 nm
(σ = 0.425 nm) at 760.3 nm, and move it to a 10 nm grid with a sample at 760 nm (bin
[755, 765]).

- `rebin` gives the bin mean: the line removes its equivalent width,
  0.8 · σ · √(2π) = 0.852 nm, from a 10 nm bin, so F = 1 − 0.0852 = **0.915**. The
  integral, and therefore the energy reaching a broad-band detector, is preserved.
- `interpolate` gives the transmittance *at* 760 nm:
  1 − 0.8 exp(−0.3²/(2σ²)) = **0.377**, a dip seven times too deep. Had the line been at
  765.3 nm, 5 nm from both neighbouring coarse samples, `interpolate` would return 1.000 at
  760 and at 770 nm and the line would vanish, while `rebin` would still remove its 0.852 nm
  equivalent width, shared between the 760 and 770 nm bins. Small shifts of the line, or of
  the grid, change the interpolated answer by tens of per cent: sampling aliases fine
  structure.

The reverse mistake is milder but real: `rebin` of a smooth library reflectance onto a finer
grid produces a staircase with jumps at the coarse bin edges, which then shows up as spurious
structure in band values.

### 4.4 Out-of-range targets

Neither method extrapolates.

- `interpolate`: a target outside [λ₀, λₙ₋₁] is NaN. The end points themselves are in range.
- `rebin`: a target bin not wholly inside [λ₀, λₙ₋₁] is NaN, because its mean would need
  values outside the source. A bin ending exactly at λₙ₋₁ is in range.
- A target grid that cannot receive any value raises `GridMismatchError` instead of returning
  all NaN: it is almost always a units mistake, such as micrometres passed as nanometres. The
  rule follows each method. For `interpolate`, spans that share no wavelength raise; spans that
  share exactly one point (the target's end node equals the source's) do not: that node gets
  its value and the rest is NaN. For `rebin`, the spans must overlap with positive width;
  spans that are disjoint or merely touch raise. Partial overlap gives NaN where uncovered.

The comparisons are exact, with no tolerance: grids built with `SpectralGrid.regular` have
exact end points, so the common case of equal spans works as expected.

### 4.5 Gaps must be stored as NaN

A gap *left out of a grid* (no samples between 1350 and 1450 nm, say) is indistinguishable
from a smooth stretch: `interpolate` bridges it with a straight line and `rebin` with the two
neighbouring bins, without any warning. Store unmeasured wavelengths as NaN samples on the
grid instead; the NaN rule (section 7) then marks every result that depends on them.

## 5. Spectral response functions and band averages

### 5.1 The band average and what R means

A band with relative response R(λ) ≥ 0 measures the normalised average

```
L_band = ∫ L(λ) R(λ) dλ / ∫ R(λ) dλ
```

(Schott 2007). The scale of R does not matter. Three conventions are built into this:

- **The measure is dλ.** An average over wavenumber, ∫ L R dν̃ / ∫ R dν̃, is a different
  number, because dν̃ = 10⁷ λ⁻² dλ weights the short-wavelength side of the band more. To
  reproduce a per-wavenumber average, pass R(λ) · λ⁻² as the response.
- **R is an energy response.** A detector that counts photons has a per-photon (quantum
  efficiency) response R_q; the energy-equivalent response is R_E(λ) = λ · R_q(λ), because
  the photon rate per unit energy is λ/(hc). Multiply a QE curve by λ before using it here.
- **R is on vacuum wavelengths** (section 1).

### 5.2 Quadrature: nodal and projected

Band weights qᵢ on the grid are non-negative and sum to 1, so `L_band = Σ_i q_i L_i` lies
between the minimum and maximum of L over the wavelengths where qᵢ > 0, and a constant
spectrum is returned to rounding (in float32 by about 1e-6 relative, because float32 weights
do not sum to exactly one). `quadrature=` is `"auto"` (the default everywhere), `"nodal"` or
`"projected"`. `"auto"` means nodal for Gaussian and super-Gaussian responses and projected for
tabulated ones; a `BandSet` may therefore mix rules, `BandSet.quadratures` reports the rule used
per band and `BandSet.quadrature` what the caller asked for.

**Nodal** (`"auto"` for analytic bands): R is evaluated at the grid wavelengths and both integrals use the
trapezoid rule on the products,

```
q_i = w_i R(λ_i) / Σ_k w_k R(λ_k)
```

with wᵢ the bin widths of section 2. Exact whenever L·R is linear between grid wavelengths.
On a **uniform** grid, for a smooth response a few steps wide, its error falls faster than any
power of the step. On **non-uniform** grids it is only second order: inside a band where the
step doubles abruptly (FWHM/step ≈ 3) the reviewer measured a 0.33 nm centroid error and a
2.1 % band value error; such bands are refused by the guard (5.3). It is also only second
order at a hard cut by a grid end, so truncated bands are often refused (5.7).

**Projected**: qᵢ is the exact integral of the response against the grid's hat function φᵢ
(1 at λᵢ, 0 at its neighbours, linear between),

```
q_i = ∫ φ_i(λ) R(λ) dλ / ∫ R(λ) dλ
```

computed from closed forms (section 5.4–5.6), not by sampling. It integrates the
piecewise-linear interpolant of the spectrum exactly against the true response. Its centroid
Σ qᵢ λᵢ equals the response's exactly on any grid (measured 1e-13 nm). But because it
linearly interpolates the spectrum, the effective response is wider: Σ qᵢ λᵢ² exceeds ∫ λ² R
by ∫ (λ − λₖ)(λₖ₊₁ − λ) R, about h²/6 in variance on a uniform grid. Use it for steep-edged
responses, non-uniform grids, bands cut by a grid end, and FWHM/step below the nodal threshold
(1.51 for a Gaussian, 5.3). **The guard does not protect this rule**: its centroid is exact by
construction and its expected width already includes its own broadening, so the comparison could
never fail (20,000 of 20,000 random cases were accepted, including a 1 nm Gaussian on a 10 nm
grid). The band value is exact *for the linearly interpolated spectrum*; that the spectrum is
resolved by the grid is the caller's responsibility (section 6).

**Trade-off, measured.** Gaussian band of FWHM 10 nm at 710 nm on a red-edge-like spectrum
(0.05 + 0.45 / (1 + exp(−(λ − 715 nm)/12 nm))), worst case over 20 grid offsets per step,
truth from `scipy.integrate.quad`:

| FWHM/step | nodal: band error | nodal: centroid error (nm) | nodal guard | projected: band error | projected guard |
|---|---|---|---|---|---|
| 0.5 | 2.5e-1 | 6.3 | refuses 20/20 | 3.0e-2 | accepts (unguarded) |
| 1 | 2.6e-2 | 0.65 | refuses 20/20 | 5.2e-3 | accepts (unguarded) |
| 1.5 | 5.0e-4 | 1.1e-2 | refuses 20/20 (5.3) | 2.2e-3 | accepts (unguarded) |
| 2 | 1.5e-6 | 3.0e-5 | accepts | 1.2e-3 | accepts |
| 3 | 3.7e-9 | 1.2e-7 | accepts | 5.5e-4 | accepts |
| 5 | 1.9e-9 | 5.7e-8 | accepts | 2.0e-4 | accepts |
| 10 | 9.5e-10 | 3.2e-8 | accepts | 5.0e-5 | accepts |

Band errors are relative to the band value; centroid errors are in nm (FWHM is 10 nm). On a
uniform grid with a resolved spectrum, nodal is far more accurate; the projected errors are
the linear-interpolation error of the spectrum itself (at FWHM/step 0.5 the 20 nm step no
longer resolves the 12 nm-wide edge, see section 6). A third scheme, integrating the product
of the two piecewise-linear interpolants exactly (a "mass matrix"), was rejected: it is only
second-order accurate for a Gaussian R, with errors up to 3.9e-3 on the AC7 test where the
nodal rule reaches 1e-8.

### 5.3 The resolution guard (nodal rule)

Every nodal band's weights are checked before use. The realised centroid Σ qᵢ λᵢ and rms width
of the weights are compared with the response's own exact values over the grid's span. A band is
refused with `ResponseUndersampledError`, whose message gives the local step and suggests a finer
grid or `quadrature="projected"`, if

- the centroid differs by more than **10⁻³ FWHM**, or
- the rms width differs by more than **5 %**.

These tolerances apply to **every** band, cut by a grid end or not. For a band cut by a grid end
(accepted with a lowered `min_coverage`) the realised moments are compared with the exact moments
of the truncated, renormalised response over the grid span. The nodal rule is only second order at
a hard cut (centroid error about h²R(cut)/(12 ∫R), 1.6 × 10⁻³ FWHM for a Gaussian cut at its peak
at FWHM/step 10, 6 × 10⁻³ at FWHM/step 5), so many truncated bands are refused; the message then
says that the band is cut by the grid end and recommends `quadrature="projected"` (exact in
centroid at a cut, measured 2 × 10⁻¹³ nm) or extending the grid. An earlier version relaxed the
tolerances to 0.05 FWHM and 15 % for such bands and thereby switched the guard off: a Gaussian at
FWHM/step 1.1 with coverage 0.998 was accepted with a 0.023 FWHM centroid error.

**Acceptance does not depend on where the band sits relative to the nodes.** The check is made
for the band as given and for the band shifted by 16 equally spaced sub-step offsets (j/16 of
the local grid step, j = 0…15), against the exact moments of the shifted response over the span;
the band is refused if any offset fails. The offsets are evaluated together as one vectorised
array operation per band, at construction. Without this a Gaussian centred exactly on a node or
exactly midway between two has zero centroid error by symmetry and passed on width alone down to
FWHM/step 1.21, while the same band at other offsets was refused below 1.5; a `BandSet` could be
accepted and then raise when shifted by a fraction of a nanometre (30 of 101 smile shifts between
0 and 1 nm for a 1.5 nm band on a 1 nm grid).

**Threshold.** With this rule a nodal Gaussian is accepted at every offset from **FWHM/step
about 1.51** upward (measured 1.512) and refused at every offset below it (tested: refused at all
of 40 offsets for FWHM/step 1.2, 1.3, 1.4, 1.45; accepted at all of 40 for 1.6, 2, 3). The limit
is set by the centroid (worst node phase, a quarter step from a node); the width is within about a
tenth of its tolerance there.

The width tolerance sits between two measured regimes: a Gaussian at FWHM/step 2 is realised to
2 × 10⁻⁵ and at FWHM/step 1 is off by up to 20 %. It must also tolerate a property of tabulated
responses requested with the nodal rule: a table is a piecewise-linear model, and sampled on a
grid aligned with its own table it is realised narrower by h_table²/6 in variance (1.8 % in rms
for a 5 nm Gaussian tabulated every 1 nm).

**Limits.** The guard compares whole-band moments, so it can miss sub-structure whose errors
cancel between parts of a band; this is why a table defaults to the projected rule. A table
requested explicitly with `"nodal"` is not reliably protected (the shifted offsets catch most
cases: a two-lobed table of 1.2 nm lobes 40 nm apart on a 1 nm grid, whose unshifted nodal band
was off by 0.031 of the spectrum amplitude although the whole-band moments agreed, is now refused;
the worst accepted case among 160 random comb-like tables was 0.4 % of the amplitude). Under the
projected rule there is no guard at all (5.2).

### 5.4 Gaussian responses

```
R(λ) = exp(-(λ - c)² / (2σ²))   for |λ - c| ≤ kσ,   else 0
σ = FWHM / (2 √(2 ln 2)) ≈ FWHM / 2.354820
```

R(c ± FWHM/2) = 1/2 exactly. The truncation at ±kσ (default k = 6, **minimum 4**) removes
erfc(k/√2) of the area, 2.0 × 10⁻⁹ for k = 6. It exists so that band integration is local: a
NaN or a feature 7σ away from a band cannot affect it, whereas exp(−z²/2) only underflows to
exactly zero beyond about 38σ. At k = 3 the cut would discard 0.27 % of the area and make a
0.34 % jump in the band value whenever a node crosses the cut, visible as striping under smile.
Moments are closed forms; the rms width of the truncated Gaussian is
σ (1 − 2kφ(k)/(2Φ(k) − 1))^½ and its equivalent width (∫R / max R) is σ√(2π) erf(k/√2).

### 5.5 Super-Gaussian (flat-topped) responses

Real multispectral bands are flat-topped. A Gaussian of the published width can bias wide-band
averages by up to 17 %. `SuperGaussianResponse(centre_nm, fwhm_nm, order)` is

```
R(λ) = exp(-ln 2 · |2 (λ - c) / FWHM|^p)       where R ≥ exp(-k²/2), else 0
```

so R(c ± FWHM/2) = 1/2 for every order p; p = 2 is exactly the Gaussian of that FWHM with the
same truncation, and higher orders have flatter tops and steeper edges. An order-8 band stays
within 0.3 % of the boxcar of the same FWHM on a sloped, curved spectrum (tested). Orders 2 to
100 are accepted. Integrals and moments are exact closed forms in the regularised incomplete
gamma function P (`scipy.special.gammainc`, accurate to about 1e-15):

```
∫_0^y t^m R(c + t) dt = (FWHM/2)^(m+1) Γ(s) P(s, ln2 (2y/FWHM)^p) / (p (ln 2)^s),   s = (m+1)/p
```

with the complementary function used in the tails so that differences of nearly equal values
keep their precision. Steeper edges need finer grids; the guard enforces it.

### 5.6 Tabulated responses

R is the piecewise-linear interpolant of the table on [λ₀, λₙ₋₁] and zero outside, so a table
that does not end in zeros is cut off at its ends. Values must be finite, non-negative and
positive somewhere. Moments are exact for that piecewise-linear R: Simpson's rule on each table
interval is exact for the cubic λ²R. The centroid is ∫ λ R dλ / ∫ R dλ; the FWHM is the
distance between the outermost points where R crosses half its maximum, located by linear
interpolation, and NaN if R is at or above half maximum at an end of the table.

A tabulated copy of a Gaussian reproduces the analytic band values to 1e-7 when its nodes
include the grid's, and to ~5e-6 when they are offset (the linear-interpolation bias
h²R''/12 of the table itself); both are tested.

### 5.7 Responses cut by the grid

The integrals run over the grid's span only. `SpectralResponse.coverage(grid)` and
`BandSet.coverage` report the fraction of the response's own integral inside the span,
computed exactly from its definition.

- **Below `min_coverage`** (default 0.999): `ResponseTruncatedError`, stating the coverage and
  how far the grid must extend (computed by bisection on the exact integral, with the printed
  start rounded down and the end rounded up at the 6 digits shown, so that a grid extended to
  the advised value is accepted; the coverage and `min_coverage` are printed with enough digits
  to tell them apart). A 10 nm Gaussian
  band centred on the grid start has coverage 0.5, and renormalising it moves its effective
  centre 3.4 nm inwards (σ√(2/π)), a 3.4 % bias on a 1 %/nm slope;
  this is the same no-silent-renormalisation rule as for NaN and for partly covered `rebin`
  bins. A caller who accepts truncation passes a lower `min_coverage`; the band is then
  truncated at the grid end and renormalised, and `BandSet.centroid_nm` shows where its
  effective centre moved.
- **Wholly outside** (coverage 0): `ResponseOutsideGridError`, saying whether the support
  misses the grid or overlaps it only where R is zero or negligible.
- **Unresolved**: `ResponseUndersampledError` (5.3), nodal rule only.

### 5.8 BandSet and smile

`BandSet(responses, grid, *, quadrature="auto", min_coverage=0.999)` and
`BandSet.from_gaussians(grid, *, centre_nm, fwhm_nm, order=2, ...)` compile all bands into a
dense weight matrix Q of shape (n_bands, n), rows summing to 1, and are immutable.
`apply(values)` on an array of shape (…, n) (any real dtype or memory order, masked elements
as NaN) is a dense matrix product over chunks of at most 64 MiB. float32 input is computed and
returned in float32, anything else in float64. The NaN rule (section 7) is kept exactly: NaN
inputs are zeroed for the product and a second product of the NaN mask with the
positive-weight pattern marks the affected bands. A (512, 512, 2101) float32 cube through 200
bands takes 0.63 s with a peak of 0.4 GiB above the input (the previous sparse implementation
took 12.9 s and peaked 6.6 GiB above it). That timing holds for NaN-free input; a cube with
NaN in every pixel takes about three times as long.

**Accuracy of float32 `apply`.** Measured against a float64 reference on the same numbers it is
about 1e-5 relative in the worst case and typically a few 1e-6 (float32 rounding, summed over
the nodes of a band).

**Chunking.** `apply` works in chunks (or, when the caller tiles a cube, in tiles). Because the
matrix product sums in an order that depends on the number of rows it is given, results can
differ at rounding level (up to about 2e-6 relative in float32, 4e-15 in float64) between
different chunk or tile sizes. Tile-wise processing is therefore not bit-reproducible against
whole-array processing; NaN patterns are identical.

**Size limit.** Any 4-byte float input, in either byte order, is computed in native float32;
all other real input in float64. Before allocating, `apply` (and `interpolate_array` and
`rebin_array`, whose output is always float64) compute the output size and raise
`OutputTooLargeError` if it exceeds `max_output_bytes` (default 8 GiB), so that a huge input
fails at once instead of exhausting memory; process such a cube in tiles.

`BandSet` also exposes per-band `coverage`, `centroid_nm`, `fwhm_nm` and `equivalent_width_nm`,
all read-only, and `quadratures`, the rule used for each band. A `BandSet` pickles (it is rebuilt
from its responses, grid and options) and compares and hashes by those and the requested
quadrature and `min_coverage`.

Spectral smile is modelled by `BandSet.shifted(shift_nm)`, which returns a new band set with
band *b* moved by `shift_nm[b]` nm (or one scalar for all bands), keeping the quadrature and
coverage threshold. A shift that moves a band off the grid raises `ResponseOutsideGridError`
or `ResponseTruncatedError`.

## 6. Minimum sampling rules

| Situation | Rule |
|---|---|
| Gaussian band, uniform grid, nodal | FWHM/step ≥ 2, 3 recommended; refused below 1.51 (the nodal threshold, 5.3) |
| Below the nodal threshold | use `quadrature="projected"` or a finer grid; the projected rule is not guarded, so the *spectrum* must be resolved by the grid |
| Spectral features (lines, edges) | at least 2 steps per feature FWHM, or compute on a finer grid and `rebin` first; neither quadrature can recover structure the grid does not resolve |
| Tabulated or steep-edged responses (nodal) | step no larger than the narrowest edge (rise or fall) of the response; tables default to projected |
| Non-uniform grids | the nodal rule is second order; prefer projected, or a uniform grid |
| Grid ends | extend the grid at least 1.3 FWHM beyond the outermost band centres (coverage 0.999 for a Gaussian, at 3.09σ), preferably 2.55 FWHM (the full ±6σ support) |
| Simulation grid | the plan's 1 nm grid from 400 to 2500 nm (section 6.3) resolves Gaussian bands of FWHM ≥ 3 nm (≥ 2 nm at the minimum); it must be extended for bands centred within 1.3 FWHM of its ends (13 nm for a 10 nm band) |

## 7. Missing values (NaN)

NaN means "missing" (for example a water-vapour band removed from a field spectrum). One rule
covers every linear operation in the core: **an output is NaN if and only if a NaN input
contributes to it with positive weight.** Inputs with zero weight never take part (NaN × 0 is
NaN in IEEE arithmetic, so resampling stores only positive weights and band integration zeroes
NaN inputs and marks affected bands by a separate product). There is no silent
renormalisation over the valid inputs.

| Operation | Output is NaN when |
|---|---|
| `interpolate` | a bracketing sample with non-zero weight is NaN. A target exactly on a sample uses that sample alone. Targets out of range are NaN. |
| `rebin` | a source bin overlapping the target bin by a positive length is NaN. A bin that only touches at an edge does not count. Target bins not wholly in range are NaN. |
| band average / `BandSet.apply` | the spectrum is NaN at a grid wavelength where the band weight is positive. NaN beyond a peaked response's truncation, or where a table is exactly 0, is ignored. With projected weights, the nodes adjacent to the support also carry weight. |
| `integrate` | any sample is NaN. |
| arithmetic | element-wise IEEE propagation. |

Masked elements of NumPy masked arrays are treated as NaN wherever values are expected, and
refused where coordinates are expected (wavelengths, wavenumbers, temperatures, shifts),
because silently dropping a mask would let its hidden fill values through. Infinities are not
missing values: they are refused, and division by zero or overflow beyond float64 raises
instead of creating one. Filling gaps is a materials-pack decision (plan section 4.3, rule 5),
not something the core does.

## 8. Radiometry

Constants come from `scipy.constants` (the installed SciPy carries CODATA 2022; h, c and k
are exact in the 2019 SI, so CODATA 2018 and 2022 give the same values). Tests compare
against CODATA values typed into the tests, not against scipy.

### 8.1 Planck's law per nanometre

```
B(λ, T) = 2hc² / λ⁵ · 1 / (exp(hc / (λkT)) − 1)      [W m⁻² sr⁻¹ m⁻¹],  λ in m
```

returned per nm (× 10⁻⁹ m nm⁻¹). The denominator uses `expm1`, accurate in the
Rayleigh–Jeans limit x = hc/(λkT) ≪ 1 where exp(x) − 1 loses about ε/x relative. The exponent
is formed in log space, and a log form is used for x > 700 (Wien limit, where 1/(eˣ − 1) = e⁻ˣ
to within e⁻⁷⁰⁰), for x below the normal float64 range (where log(eˣ − 1) = log x + x/2 is
computed from the exact log x) and where λ⁵ leaves the float64 range. No floating-point
warnings are raised for any finite positive temperature and any wavelength from 10⁻⁶ nm to
10¹² nm (1 fm to 1 km); wavelengths outside that range raise `InvalidPhysicalInputError`,
here and in the photon conversions below, so that λ⁵ and hc/λ stay normal float64 numbers.
B underflows to 0 deep in the Wien tail, and an input whose radiance exceeds 1.8 × 10³⁰⁸ raises.

Checks (WP-1.1 AC8), each passing far inside the 0.1 % required:

- Wien's displacement law: the maximum of B(λ) is at b/T, b = 2.897771955 × 10⁻³ m K
  (9.659 µm at 300 K; 502.0 nm at 5772 K), found numerically to 1e-6.
- Stefan–Boltzmann: π ∫ B dλ = σT⁴, σ = 5.670374419 × 10⁻⁸ W m⁻² K⁻⁴, to 1e-9 (the
  Rayleigh–Jeans tail beyond the 3000 λ_peak integration limit is 2.3 × 10⁻¹⁰).
- Agreement with the frequency form B_ν converted with |dν/dλ| = c/λ² to 1e-12.
- The Rayleigh–Jeans series 2ckT/λ⁴ · (1 − x/2 + x²/12) for x from 5e-5 to 5e-9 to 1e-11,
  the bare Rayleigh–Jeans form where x underflows, and the Wien form either side of x = 700.

### 8.2 Energy and photon units

A photon of wavelength λ carries hc/λ, so

```
L_photon [photons s⁻¹ m⁻² sr⁻¹ nm⁻¹] = L [W m⁻² sr⁻¹ nm⁻¹] · λ / (hc)      λ in m
```

The same factor converts irradiance. At 1000 nm one photon carries 1.239841984 eV.
`radiance_to_photon_radiance(*, radiance, wavelength_nm)` and its inverse take keyword
arguments only and plain arrays only (there is no photon quantity for a `Spectrum`).

## 9. Changing the spectral variable: point samples and densities

Data from other codes arrives in µm or in wavenumber ν̃ (cm⁻¹). Two separate things change.

**The axis.** λ[nm] = 1000 · λ[µm] and λ[nm] = 10⁷ / ν̃[cm⁻¹]. Increasing wavenumbers give
*decreasing* wavelengths, so the axis, and the values' last axis with it, must be reversed.

**The values.**

- A *point sample* (reflectance, transmittance, emissivity, a relative response) is a number
  at a spectral position. It is unchanged; only its position is relabelled.
- A *spectral density* (radiance, irradiance) is "per unit spectral variable". Energy in an
  interval must be the same in either variable, ∫X_ν̃ dν̃ = ∫X_λ dλ, so

```
X_λ = X_ν̃ · |dν̃/dλ| = X_ν̃ · 10⁷ / λ²  = X_ν̃ · ν̃² / 10⁷        [per nm]
X_nm = X_µm / 1000
```

The wavenumber Jacobian 10⁷/λ² is largest at the short-wavelength end: 62.5 cm⁻¹ per nm at
400 nm and 1.6 at 2500 nm, so 1 W m⁻² sr⁻¹ (cm⁻¹)⁻¹ is 62.5 W m⁻² sr⁻¹ nm⁻¹ at 400 nm and
1.6 W m⁻² sr⁻¹ nm⁻¹ at 2500 nm. Applying the Jacobian to a reflectance, or forgetting it for
a radiance, are both silent errors of up to a factor of 62.5 across the optical range.

The API keeps the two apart:

| Function | Does |
|---|---|
| `um_to_nm`, `nm_to_um`, `wavenumber_cm1_to_nm`, `nm_to_wavenumber_cm1` | axis only, element-wise, order unchanged; refuse results beyond float64 |
| `density_per_um_to_per_nm`, `density_per_cm1_to_per_nm` | values of a density only, element-wise |
| `spectrum_from_um`, `spectrum_from_wavenumber_cm1` | both, choosing the value rule from the `Quantity`, reversing a wavenumber axis that increases, and reporting errors in the caller's argument and unit |

These change only the spectral denominator; converting W cm⁻² to W m⁻² is the caller's job.

Tests: Planck's law written per cm⁻¹ and converted with the Jacobian equals the per-nm
function to 1e-12; a Gaussian line in wavenumber keeps its analytic area after conversion
to a per-nm density.

## 10. How the implementation is tested

Tests live in `tests/core/` and name the acceptance criterion they prove (AC9, this document,
is a documentation criterion and has no test). Oracles are independent of the implementation:
closed forms (integrals of polynomials, the Gaussian convolution, triangle centroid
(a + b + c)/3, truncated-Gaussian moments, super-Gaussian equivalent width, Wien,
Stefan–Boltzmann, the Rayleigh–Jeans series), CODATA values typed into the tests, or another
implementation (`scipy.integrate.quad` for every response moment, coverage and projected
weight, `scipy.integrate.trapezoid`, the frequency form of Planck's law). Every tolerance
carries a comment saying where it comes from. Property tests (hypothesis, derandomised and
without an example database) cover constants, linear exactness, integral conservation, weight
non-negativity and normalisation, boundedness, the NaN rule, dtype and memory-order invariance,
broadcasting, and band values against quad for Gaussian, super-Gaussian and tabulated
responses with FWHM/step from 0.1 to 10 on uniform and jittered grids, partly covered or not.
Deliberate mutations of the implementation (dropped factors of 2, π and 10⁻⁹, λ⁴ for λ⁵, a
wrong FWHM–σ constant, shifted bin edges, `interpolate` and `rebin` swapped, extrapolation,
NaN weights, guard and coverage checks removed) are each confirmed to fail at least one test.

## 11. References

- A. C. Carnall, "SpectRes: A fast spectral resampling tool in Python", arXiv:1705.05165
  (2017). Bin-overlap resampling (with full-width end bins, unlike ORSS).
- P. E. Ciddor, "Refractive index of air: new equations for the visible and near infrared",
  Applied Optics 35(9), 1566–1573 (1996).
- W. H. Press, S. A. Teukolsky, W. T. Vetterling, B. P. Flannery, *Numerical Recipes*, 3rd ed.,
  Cambridge University Press (2007). Interpolation; the trapezoid rule and its error.
- L. N. Trefethen, J. A. C. Weideman, "The exponentially convergent trapezoidal rule", SIAM
  Review 56(3), 385–458 (2014).
- J. R. Schott, *Remote Sensing: The Image Chain Approach*, 2nd ed., Oxford University Press
  (2007). Spectral response and band-effective radiance; radiometric units.
- M. Planck, "Ueber das Gesetz der Energieverteilung im Normalspectrum", Annalen der Physik
  309(3), 553–563 (1901).
- E. Tiesinga, P. J. Mohr, D. B. Newell, B. N. Taylor, "CODATA recommended values of the
  fundamental physical constants: 2018", Rev. Mod. Phys. 93, 025010 (2021). (The 2022
  adjustment carried by SciPy leaves h, c, k and e unchanged.)
- C. F. Bohren, E. E. Clothiaux, *Fundamentals of Atmospheric Radiation*, Wiley-VCH (2006).
  Spectral densities under a change of variable.
