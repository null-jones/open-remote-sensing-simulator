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
6. [Missing values (NaN)](#6-missing-values-nan)
7. [Radiometry](#7-radiometry)
8. [Changing the spectral variable: point samples and densities](#8-changing-the-spectral-variable-point-samples-and-densities)
9. [How the implementation is tested](#9-how-the-implementation-is-tested)
10. [References](#10-references)

## 1. Conventions

| Quantity | Unit inside ORSS |
|---|---|
| Wavelength | nm (vacuum), float64, strictly increasing, finite, > 0 |
| Spectral radiance | W m⁻² sr⁻¹ nm⁻¹ |
| Spectral irradiance | W m⁻² nm⁻¹ |
| Reflectance, transmittance, emissivity | fraction |
| Spectral response | relative, dimensionless (scale irrelevant) |
| Missing value | NaN |

A `Spectrum` carries a `Quantity` saying which of these its values are. Radiance and
irradiance are *spectral densities* (per nm); the others are *point samples*. The
distinction matters only when the spectral variable changes (section 8).

ORSS never resamples implicitly. Arithmetic between spectra on different grids raises
`GridMismatchError`; the caller chooses `interpolate` or `rebin`.

## 2. Grids and bins

A `SpectralGrid` holds `n ≥ 2` wavelengths λ₀ < λ₁ < … < λₙ₋₁. It describes a spectrum on
the closed interval [λ₀, λₙ₋₁] and nothing outside it.

**Bins.** Sample *i* owns the wavelengths closer to it than to any other sample, clipped to
the grid's span. With *n* samples there are *n* + 1 edges:

```
e_0 = λ_0
e_i = (λ_{i-1} + λ_i) / 2        i = 1 … n-1
e_n = λ_{n-1}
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
- **The widths are exactly the trapezoid-rule weights** (section 3). This is what ties the
  three operations together: integration, `rebin` and band averaging all use the same
  weights, so they agree with one another to rounding.

The alternative, extending the end bins symmetrically beyond the end samples, was rejected:
it makes the histogram integral differ from the trapezoid integral at the ends, and it makes
`rebin` onto the same grid need values outside the grid.

A grid is refused (`InvalidGridError`) if it is empty or has one point, is not 1-D, contains
NaN, ±∞ or a value ≤ 0, is not strictly increasing (unsorted or duplicated), or has two
neighbours so close that their float64 midpoint rounds onto one of them (a zero-width bin).
`SpectralGrid.regular(start_nm, stop_nm, step_nm)` requires `stop − start` to be a whole
multiple of `step` (relative tolerance 1e-9 on the step count), produces both end points
exactly (`numpy.linspace`), and refuses grids of 10⁷ points or more.

## 3. Integration

`integrate(spectrum)` returns, along the last axis,

```
I = Σ_i f_i w_i = Σ_{i=0}^{n-2} (f_i + f_{i+1}) / 2 · (λ_{i+1} - λ_i)
```

This single number has two readings:

1. the exact integral of the **piecewise-linear interpolant** through the samples (the
   trapezoid rule), and
2. the exact integral of the **histogram** that gives each bin the value of its sample.

**Accuracy.** Exact for functions linear between samples. For smooth *f* on a uniform grid of
step *h* the error is `−(b − a) h² f''(ξ) / 12` (Press et al. 2007, §4.1). For example
∫₄₀₀⁴¹⁰ λ² dλ on a 1 nm grid is over-estimated by exactly 10 · 1 · 2 / 12 = 5/3; a test
checks this. For smooth integrands that decay to zero inside the grid (a Gaussian response
several steps wide) the trapezoid rule on a uniform grid converges faster than any power of
*h* (Trefethen & Weideman 2014): the error is of order exp(−2π²σ²/h²).

## 4. Resampling: `interpolate` and `rebin`

The two functions answer different questions.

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

This is the bin-overlap scheme of SpectRes (Carnall 2017). Properties, each tested:

- a constant is unchanged;
- rebinning onto the source grid is the identity (each target bin is exactly one source bin);
- `Σ_j F_j W_j` equals the integral of the source histogram over the target span. When the two
  spans are equal this is the source's trapezoid integral, so **the integral is conserved to
  rounding for any target grid with the same span**, nested or not (WP-1.1 AC4 asks for
  1e-10 on nested grids; the observed error is ~1e-15);
- on nested grids (every target edge is a source edge) it is idempotent: rebinning in two
  steps equals rebinning once.

**Use it** to move a quantity to a *coarser* grid when its fine structure must be averaged,
not sampled: a line-by-line or REPTRAN transmittance, a solar spectrum, path radiance in gas
absorption bands.

**End bins.** Because the target's end bins are half bins, the first and last target values
average over [λ₀, (λ₀ + λ₁)/2] and [(λₘ₋₂ + λₘ₋₁)/2, λₘ₋₁]. On a sloped spectrum they are
biased by about a quarter of a target step times the slope (e.g. on f = λ, a 10 nm grid
starting at 400 nm gives 402.5 at 400 nm). If that matters, choose a target grid whose end
samples lie half a step inside the source span.

Rebinning onto a *finer* grid gives a staircase. That is correct for "the mean over this
smaller bin, given only the coarse bin means", but it is rarely what is wanted; use
`interpolate`.

### 4.3 Worked example: what goes wrong with the wrong method

Take a 0.1 nm transmittance with one absorption line of depth 0.8 and FWHM 1 nm
(σ = 0.425 nm) at 760.3 nm, and move it to a 10 nm grid with a sample at 760 nm (bin
[755, 765]).

- `rebin` gives the bin mean: the line removes its equivalent width,
  0.8 · σ · √(2π) = 0.852 nm, from a 10 nm bin, so F = 1 − 0.0852 = **0.915**. The
  integral, and therefore the energy reaching a broad-band detector, is preserved.
- `interpolate` gives the transmittance *at* 760 nm:
  1 − 0.8 exp(−0.3²/(2σ²)) = **0.377**, a dip seven times too deep. Had the line been at
  765.3 nm, about 5 nm from the nearest coarse samples, `interpolate` would return 1.000 at
  both 760 and 770 nm and the line would vanish, while `rebin` would still remove its
  0.852 nm equivalent width from the 770 nm bin. Small shifts of the line, or of the grid,
  change the interpolated answer by tens of per cent: sampling aliases fine structure.

The reverse mistake is milder but real: `rebin` of a smooth library reflectance onto a finer
grid produces a staircase with jumps at the coarse bin edges, which then shows up as spurious
structure in band values.

### 4.4 Out-of-range targets

Neither method extrapolates.

- `interpolate`: a target outside [λ₀, λₙ₋₁] is NaN. The end points themselves are in range.
- `rebin`: a target bin not wholly inside [λ₀, λₙ₋₁] is NaN, because its mean would need
  values outside the source. A bin ending exactly at λₙ₋₁ is in range.

The comparisons are exact, with no tolerance: grids built with `SpectralGrid.regular` have
exact end points, so the common case of equal spans works as expected.

## 5. Spectral response functions and band averages

### 5.1 The band average

A band with relative response R(λ) ≥ 0 measures the normalised average

```
L_band = ∫ L(λ) R(λ) dλ / ∫ R(λ) dλ
```

(Schott 2007, ch. 7). The scale of R does not matter.

### 5.2 Quadrature on the grid

R is evaluated at the grid wavelengths and both integrals use the trapezoid rule on the
products:

```
L_band = Σ_i q_i L_i,      q_i = w_i R(λ_i) / Σ_k w_k R(λ_k)
```

with wᵢ the bin widths of section 2. Properties:

- **Exact whenever L·R is linear between grid wavelengths**, on uniform and non-uniform grids
  alike (tested with a boxcar response on random non-uniform grids against
  `scipy.integrate.trapezoid`).
- For a smooth spectrum and a Gaussian response on a uniform grid the error decreases faster
  than any power of the step (section 3). Measured errors: a Gaussian response on a linear
  spectrum returns the value at its centre to 4e-12 relative on a 0.1 nm grid and 5e-11 on a
  1 nm grid (FWHM 10–30 nm); a Gaussian response on a Gaussian line matches the analytic
  convolution to < 1e-8 on a 0.1 nm grid (the AC asks for 1e-6).
- The weights qᵢ are non-negative and sum to 1, so **a band value always lies between the
  minimum and maximum of L over the grid wavelengths where R > 0**, and a constant spectrum
  is returned exactly.
- Rule of thumb for the grid: step ≤ FWHM / 3 (measured centroid error ~1e-10 relative).
  At FWHM / 2 the error rises to ~5e-8; much coarser grids start to miss narrow tabulated
  responses altogether (`ResponseUndersampledError`).

A finer alternative, integrating the product of the two piecewise-linear interpolants exactly
(a "mass matrix"), was rejected: it is exact for linear L but only second-order accurate for a
Gaussian R, about 3e-5 relative on the AC7 test, while the rule above is spectrally accurate
there.

### 5.3 Gaussian responses

```
R(λ) = exp(-(λ - c)² / (2σ²))   for |λ - c| ≤ kσ,   else 0
σ = FWHM / (2 √(2 ln 2)) ≈ FWHM / 2.354820
```

R(c ± FWHM/2) = 1/2 exactly. The truncation at ±kσ (default k = 6, minimum 3) removes
erfc(k/√2) of the area, 2.0 × 10⁻⁹ for k = 6. It exists so that band integration is local: a
NaN or a feature 7σ away from a band cannot affect it, whereas exp(−z²/2) only underflows to
exactly zero beyond about 38σ. The effective centre (centroid) is c and the effective FWHM is
the given FWHM.

### 5.4 Tabulated responses

R is the piecewise-linear interpolant of the table on [λ₀, λₙ₋₁] and zero outside, so a table
that does not end in zeros is cut off at its ends. Values must be finite, non-negative and
positive somewhere. Effective values are computed exactly for that piecewise-linear R:

- centroid `∫ λ R dλ / ∫ R dλ`, using the exact segment integral
  `∫_a^b λ R dλ = (b − a)/6 · [R_a (2a + b) + R_b (a + 2b)]`;
- FWHM: the distance between the outermost points where R crosses half its maximum, located
  by linear interpolation; NaN if R is still at or above half maximum at an end of the table.

A tabulated copy of a Gaussian reproduces the analytic band values to 1e-7 when its nodes
include the grid's, and to ~5e-6 when they are offset (the linear-interpolation bias
h²R''/12 of the table itself); both are tested.

### 5.5 Responses that leave the grid

The integrals run over the grid's span only.

- **Partly outside:** the response is truncated at the grid end and renormalised.
  `SpectralResponse.coverage(grid)` and `BandSet.coverage` report the fraction of the
  response's own integral that lies inside the span, computed from its definition (erf for
  a Gaussian, the exact piecewise-linear integral for a table), not by sampling. A value
  below 1 means the band was truncated; `BandSet.centroid_nm` then shows where the band's
  effective centre moved to on this grid.
- **Wholly outside** (coverage 0, including a table that only touches the grid end):
  `ResponseOutsideGridError`.
- **Overlapping but unresolved** (no grid wavelength falls where R > 0, e.g. a 4 nm tabulated
  band between two samples of a 10 nm grid): `ResponseUndersampledError`.

### 5.6 BandSet and smile

`BandSet(responses, grid)` stores the weights of all bands as one sparse matrix Q of shape
(n_bands, n), rows summing to 1. `apply(values)` on an array of shape (…, n) (any real dtype,
any memory order) returns (…, n_bands) with one sparse matrix product; results are bit-identical
for float32 or integer input and their float64 conversion, for C and Fortran order, and for a
stack versus a loop over its rows. `BandSet.weights` gives Q as a dense array.

Spectral smile is modelled by `BandSet.shifted(shift_nm)`, which returns a new band set with
band *b* moved by `shift_nm[b]` nm (or by one scalar for all bands). The instrument model
builds one shifted band set per detector column.

## 6. Missing values (NaN)

NaN means "missing" (for example a water-vapour band removed from a field spectrum). One rule
covers every linear operation in the core: **an output is NaN if and only if a NaN input
contributes to it with positive weight.** Inputs with zero weight are never multiplied, so
they cannot poison the result (NaN × 0 is NaN in IEEE arithmetic, so the weights are stored
sparsely and zero weights are not stored at all). There is no silent renormalisation over the
valid inputs.

| Operation | Output is NaN when |
|---|---|
| `interpolate` | a bracketing sample with non-zero weight is NaN. A target exactly on a sample uses that sample alone. Targets out of range are NaN. |
| `rebin` | a source bin overlapping the target bin by a positive length is NaN. A bin that only touches at an edge does not count. Target bins not wholly in range are NaN. |
| band average / `BandSet.apply` | the spectrum is NaN at a grid wavelength where R > 0. NaN beyond a Gaussian's ±kσ, or where a table is exactly 0, is ignored. |
| `integrate` | any sample is NaN. |
| arithmetic | element-wise IEEE propagation. |

Infinities are not missing values: `Spectrum` and `BandSet.apply` refuse them
(`InvalidSpectrumError`), and division by zero raises instead of creating one.

Filling gaps is a materials-pack decision (plan §4.3, rule 5), not something the core does.

## 7. Radiometry

Constants come from `scipy.constants` (CODATA; h, c and k are exact in the 2019 SI). Tests
compare against CODATA 2018 values typed into the tests, not against scipy.

### 7.1 Planck's law per nanometre

```
B(λ, T) = 2hc² / λ⁵ · 1 / (exp(hc / (λkT)) − 1)      [W m⁻² sr⁻¹ m⁻¹],  λ in m
```

returned per nm (× 10⁻⁹ m nm⁻¹). The denominator uses `expm1`, accurate in the
Rayleigh–Jeans limit x = hc/(λkT) ≪ 1 where exp(x) − 1 loses about ε/x relative; the
exponent is formed in log space and a log form is used for x > 700 (Wien limit, where
1/(eˣ − 1) = e⁻ˣ to within e⁻⁷⁰⁰) and where λ⁵ leaves the float64 range. No floating-point
warnings are raised for any finite positive input; B underflows to 0 deep in the Wien tail
and overflows only where it exceeds 1.8 × 10³⁰⁸.

Checks (WP-1.1 AC8), each passing far inside the 0.1 % required:

- Wien's displacement law: the maximum of B(λ) is at b/T, b = 2.897771955 × 10⁻³ m K
  (9.659 µm at 300 K; 502.0 nm at 5772 K), found numerically to 1e-6.
- Stefan–Boltzmann: π ∫ B dλ = σT⁴, σ = 5.670374419 × 10⁻⁸ W m⁻² K⁻⁴, to 1e-6.
- Agreement with the frequency form B_ν converted with |dν/dλ| = c/λ² to 1e-12.
- The Rayleigh–Jeans series 2ckT/λ⁴ · (1 − x/2 + x²/12) for x from 5e-5 to 5e-9 to 1e-11,
  and the Wien form either side of x = 700 to 1e-10.

### 7.2 Energy and photon units

A photon of wavelength λ carries hc/λ, so

```
L_photon [photons s⁻¹ m⁻² sr⁻¹ nm⁻¹] = L [W m⁻² sr⁻¹ nm⁻¹] · λ / (hc)      λ in m
```

The same factor converts irradiance. At 1000 nm one photon carries 1.239841984 eV.

## 8. Changing the spectral variable: point samples and densities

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

Applying the Jacobian to a reflectance, or forgetting it for a radiance, are both silent
errors that grow towards the long-wavelength end (at 2500 nm, 1 W m⁻² sr⁻¹ (cm⁻¹)⁻¹ is
0.0016 W m⁻² sr⁻¹ nm⁻¹; at 400 nm it is 0.0625).

The API keeps the two apart:

| Function | Does |
|---|---|
| `um_to_nm`, `nm_to_um`, `wavenumber_cm1_to_nm`, `nm_to_wavenumber_cm1` | axis only, element-wise, order unchanged |
| `density_per_um_to_per_nm`, `density_per_cm1_to_per_nm` | values of a density only, element-wise |
| `spectrum_from_um`, `spectrum_from_wavenumber_cm1` | both, choosing the value rule from the `Quantity`, and reversing a wavenumber axis that increases |

These change only the spectral denominator; converting W cm⁻² to W m⁻² is the caller's job.

Tests: Planck's law written per cm⁻¹ and converted with the Jacobian equals the per-nm
function to 1e-12; a Gaussian line in wavenumber keeps its analytic area after conversion
to a per-nm density.

## 9. How the implementation is tested

Tests live in `tests/core/` and name the acceptance criterion they prove. Oracles are
independent of the implementation: closed forms (integrals of polynomials, the Gaussian
convolution, triangle centroid (a + b + c)/3, Wien, Stefan–Boltzmann, the Rayleigh–Jeans
series), CODATA values typed into the tests, or another implementation (`scipy.integrate.quad`,
`scipy.integrate.trapezoid`, the frequency form of Planck's law). Every tolerance carries a
comment saying where it comes from. Property tests (hypothesis, derandomised and without an
example database) cover constants, linear exactness, integral conservation, weight
non-negativity and normalisation, boundedness, dtype and memory-order invariance and
broadcasting. Before review, 40+ deliberate mutations of the implementation (dropped factors
of 2, π and 10⁻⁹, λ⁴ for λ⁵, a wrong FWHM–σ constant, shifted bin edges, `interpolate` and
`rebin` swapped, extrapolation allowed, NaN weights stored) were each confirmed to fail at
least one test.

## 10. References

- A. C. Carnall, "SpectRes: A fast spectral resampling tool in Python", arXiv:1705.05165
  (2017). Bin-overlap resampling.
- W. H. Press, S. A. Teukolsky, W. T. Vetterling, B. P. Flannery, *Numerical Recipes*, 3rd ed.,
  Cambridge University Press (2007), §3.1 (interpolation), §4.1 (trapezoid rule and its
  error).
- L. N. Trefethen, J. A. C. Weideman, "The exponentially convergent trapezoidal rule", SIAM
  Review 56(3), 385–458 (2014).
- J. R. Schott, *Remote Sensing: The Image Chain Approach*, 2nd ed., Oxford University Press
  (2007). Spectral response and band-effective radiance; radiometric units.
- M. Planck, "Ueber das Gesetz der Energieverteilung im Normalspectrum", Annalen der Physik
  309(3), 553–563 (1901).
- E. Tiesinga, P. J. Mohr, D. B. Newell, B. N. Taylor, "CODATA recommended values of the
  fundamental physical constants: 2018", Rev. Mod. Phys. 93, 025010 (2021).
- C. F. Bohren, E. E. Clothiaux, *Fundamentals of Atmospheric Radiation*, Wiley-VCH (2006),
  ch. 1. Spectral densities under a change of variable.
