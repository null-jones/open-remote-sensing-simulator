# Atmosphere: conventions, tables and the analytic backend

Code: `src/orss/atmosphere/` (`sun.py`, `solar_irradiance.py`, `model.py`,
`analytic.py`). Decision record: [ADR-0001](../../development/adr/0001-render-decomposition.md).

## 1. Conventions

* **Frame.** Local east-north-up, z up.
* **Azimuth** is measured clockwise from north (north 0°, east 90°). `solar_azimuth_deg` is the
  direction *towards* the sun; `view_azimuth_deg` is the direction *from the scene towards the
  sensor*.
* **Zenith angles** are geometric: no atmospheric refraction. Both are in [0°, 90°).
* **Scattering angle** `Θ` is the angle between the direction of propagation of the sunlight
  (`-s`, with `s` the unit vector towards the sun) and the direction of the light travelling to
  the sensor (`v`): `cos Θ = -s·v`. Looking straight towards the sun is forward scattering
  (`Θ = 0`); the sun directly behind the sensor is backscatter (`Θ = 180°`).
  (`SunViewGeometry.scattering_angle_deg`.)
* **Units.** Wavelength nm; irradiance W m⁻² nm⁻¹; radiance W m⁻² sr⁻¹ nm⁻¹; angles in degrees
  at every public boundary.

## 2. Solar position (`sun.py`)

The Sun's geometric zenith, azimuth and the Earth-Sun distance come from the NREL Solar Position
Algorithm of Reda and Andreas (2004), implemented from the published equations and tables. The
module states an accuracy of ±0.0003° for the years −2000 to 6000 and enforces years 1 to 6000;
the default ΔT is a constant 69 s, which the module estimates is adequate at the 0.01° level for
2000-2050. No refraction correction is applied (consistent with §1). Read the module docstring
for the details; this page does not restate them.

**Input ranges and errors.** `height_m` is the height of an *observer* and is limited to
[-500, 100 000] m: the lower end is just below the Dead Sea shore (-430 m, the lowest exposed
land), the upper end is beyond any aircraft or balloon sensor (the balloon record is about 53
km). A satellite's position is not an observer height for the parallax correction (Eqs. 34-36),
so use the sub-satellite point instead. `delta_t_s` is limited by an envelope that depends on
the year `y` (for several times, the year nearest 1820): |ΔT| ≤ min(86 400, 7200 + 64 u²) s
with u = (y − 1820)/100. `64 u²` is twice the leading term of the long-term parabola ΔT = −20 +
32 u² s that the NASA eclipse site's polynomial expressions use before −500 and after 2150
(Espenak and Meeus, after Morrison and Stephenson 2004:
<https://eclipse.gsfc.nasa.gov/SEhelp/deltatpoly2004.html>). The envelope is a generous guard
against unit mistakes, not an estimate: about 7500 s in the 2020s (so 69 000, which is 69 s
written in milliseconds and would move the Sun by about 0.5°, is refused), about 28 000 s at
year 1 (where the page's polynomial gives about 1.06×10⁴ s), and 86 400 s from about year 5300.
From about year 4900 on, 69 000 s is inside the envelope and is accepted. Booleans, strings,
`None` and complex numbers are refused for every numeric argument (numpy would convert `True`
and `"1.5"` silently); arguments that do not broadcast raise `InputShapeError` naming the
shapes; `numpy.datetime64` times are refused with their own message (they carry no timezone).
At the zenith and nadir the azimuth is exactly 0.0, whatever the signs of the zero horizontal
components; `angles_from_vector` rescales by a power of two before taking norms, so vectors
near the float maximum give no overflow warning. All of these raise subclasses of
`SolarPositionError`. The azimuth of `solar_position` needs no wrap guard: `degrees(γ) + 180`
with γ from `atan2` lies in [0, 360] exactly, so the modulo cannot round up to 360.0.

## 3. Solar irradiance (`solar_irradiance.py`)

`E0(λ)` is the extraterrestrial spectral irradiance on a plane normal to the beam. Two kinds of
source, neither tied to a grid:

* **Analytic.** `synthetic_solar_irradiance()` is a 5772 K Planck shape scaled to a stated total
  solar irradiance (default 1361 W m⁻²; no Fraunhofer lines, up to tens of percent from the
  measured spectrum at single wavelengths). It is defined at every wavelength and takes no grid
  (it took one up to WP-1.4g). It must be `is_synthetic=True`. It is biased over broad bands:
  against published Landsat 7 ETM+ band solar irradiances (box means over the band limits, the
  review's comparison) it is −10 % at 450-515 nm, −7 % at 525-605, −2 % at 630-690, +1 % at
  775-900, −16 % at 1550-1750 and −11 % at 2090-2350 nm.
* **Tabulated.** `solar_irradiance_from_arrays` and `load_solar_irradiance_text` keep the samples
  the user supplies. No measured spectrum is bundled.

**The measured sun (`solar_file.py`).** A run reads the TSIS-1 Hybrid Solar Reference Spectrum,
version 2 (Coddington et al. 2021, doi:10.1029/2020GL091709; data doi:10.25980/ta3f-7h90; 0.1 nm
samples of `Vacuum Wavelength` and `SSI` at 1 AU, 202 to 2730 nm), if the user has it: see
`ORSS_SOLAR_SPECTRUM` in `docs/guides/running.md`. It is under
CC BY 4.0, which LASP states on the data set's page in LISIRD
(`https://lasp.colorado.edu/lisird/data/tsis1_hsrs_p1nm`, tab Acknowledgments; read
2026-12-23). The file is version 2, described by Coddington et al. 2023, Earth and Space
Science 10, e2022EA002637, doi:10.1029/2022EA002637; ORSS passes it on unchanged in data
release `data-v1`, with that citation.
Its wavelengths are vacuum ones, as ORSS's and the gas table's are. Checked against independent
figures: the Ca II, H-alpha and Ca-triplet cores lie within 0.04 nm of the published air
wavelengths converted to vacuum; box means over the Landsat 7 ETM+ band limits are within 4 % of
the USGS band irradiances (ChKur spectrum: +2.3, +0.6, +0.3, -1.1, -1.5, -3.5 % for bands 1-5
and 7); it integrates to 1325.8 W m⁻² over 202-2730 nm (97.4 % of a total solar irradiance of
1361) and 1202.3 W m⁻² over 400-2400 nm (no published figure for that interval was found).

**Sun times gas: what remains.** A band radiance is the average of sun × transmittance over the
band. The gas table holds one solar value per 1 nm cell (the cell's mean) and resolves
transmittance inside it. Line by line (standard atmosphere, 1/cos 40° + 1), comparing this with
sun × transmittance averaged inside each cell, the neglected correlation is at most 0.27 % for a
1 nm band, 0.14 % for 5 nm and 0.04 % for 10 nm (all at the O2 A band; under 0.02 % at the
Fraunhofer lines). Multiplying whole-band averages instead would be 0.5 to 0.7 % off at O2 A.
The larger limit is the **1 nm cells themselves**: a band is rebuilt from values constant over
1 nm, so at the centre of a line the error for Gaussian bands of 1 / 5 / 10 nm width is about
33 / 0.5 / 0.2 % at Ca H and K, 8 / 0.1 / 0.01 % at H-alpha, 12 / 0.15 / 0.02 % at the Ca triplet
and 37 / 1.0 / 0.2 % at O2 A. (An emulation of the cells with exact band integrals, not the
run's response matrix.) **Bands near 1 nm wide at strong lines are not to be trusted:** they can be 8 to 37 % off.
Bands of 5 nm and wider are within about 1 %.
The bundled library states no wavelength medium for material spectra (see `spectral.md`). The
h5py wheel (BSD-3-Clause) bundles HDF5 (BSD-style, `hdf5.txt` in the wheel) and zlib; its licence
files and the libraries' links showed no GPL or LGPL part (macOS arm64 wheel checked).

Irradiance scales as `1/d²` with `d` the Earth-Sun distance in AU. A `SolarSpectrum` is **always
the spectrum at 1 AU** (the constructors take no distance); only the atmosphere backends divide
it by `d²`, once.

`SolarSpectrum.on_grid(grid)` brings it onto a run grid. Each grid point owns a full bin, its
edges at the midpoints to its neighbours (symmetric about the point at the two ends); the value
is the **mean of the spectrum over that bin**, always, with no exception for a source that
happens to sit on the grid. A value therefore depends only on the source and its own bin:
computing a chunk of a (uniform) grid gives the values of the whole grid's slice, to rounding:
a relative difference of order `2e-15 · λ/width`, about 1e-12 for a 1 nm bin at 500 nm; on a
non-uniform grid the first and last point of a chunk have a symmetric bin about the point,
which is a different bin than in the whole grid.

*Analytic Planck source.* With `t = hc/(λkT)` and `σ = 2π⁵k⁴/(15h³c²)`,

```
E_bin = TSI · (15/π⁴) · [G(t_lo) − G(t_hi)] / Δλ,      G(t) = ∫_t^∞ s³/(eˢ − 1) ds,
```

with `t_hi = hc/(kT e_j)` and `t_lo = hc/(kT e_(j+1))` the exponents at the bin's lower and upper
edge (Δλ in nm; the constants cancel). `G` is summed from two convergent series: for `t ≥ 2`
`Σₙ e^(−nt)(t³/n + 3t²/n² + 6t/n³ + 6/n⁴)` (40 terms, truncation below 1e-34), for `t < 2`
`π⁴/15 − Σ_k (B_k/k!) t^(k+3)/(k+3)` (100 Bernoulli terms, ratio 0.32 per term at the switch);
a bin that straddles `t = 2` uses `π⁴/15` for the head. This is exact to rounding, with a
relative error of about `2e-15 · λ/Δλ` (two nearby values of `G` are subtracted): 1e-13 for a
10 nm bin at 1000 nm, 1e-12 for 1 nm, 2e-9 for a 0.001 nm bin at 11000 nm. The tests compare it
with `scipy.integrate.quad` of the Planck function at T from 300 to 20000 K, in the Wien tail,
at the series switch, at the peak and in the Rayleigh-Jeans tail. A bin that would start at or
below 0 nm is refused.

*Tabulated source.* The mean of the piecewise-linear interpolant over each bin, computed exactly
(trapezoids over the samples inside the bin and its two edges). A bin that is not fully covered
is refused with `InvalidSolarSpectrumError` naming the range needed, which includes half a step
beyond each end of the grid. **Supply a tabulated spectrum at a resolution finer than any run
grid and covering half a step beyond it.** A coarse source introduces two errors: the
interpolant misses structure between its samples (a line narrower than the source step can
vanish, an error of its whole equivalent width) and linear interpolation of a smooth spectrum is
off by up to `h²|f''|/8` for source step `h` (0.02 % for the solar continuum at 5 nm in the
visible). A source whose step equals the grid step is smoothed to 3/4, 1/8, 1/8 of the point
and its neighbours: it is not returned unchanged. With Fraunhofer lines this smoothing costs up
to about 10 to 20 % in the strongest line cores and 1 to 4 % RMS (1 and 5 nm steps, 380-450 nm,
on the review's surrogate line spectrum, not a measured one).

**Grid choice.** The assembly grid must be several times finer than the narrowest response
function that will be applied to it. A line-resolving backend must multiply the solar spectrum
by the gas transmittance at its own resolution *before* averaging; the product of two bin means
is not the bin mean of the product.

## 4. The table data model and the assembly equation

ADR-0001 (decision 2, as revised by Amendment 1) assembles the at-sensor signal outside the
renderer. With `L_surf(x) = E_dir·K_dir(x) + Σ_j E_sky,j·K_sky,j(x)` the surface-leaving
radiance of pixel `x` under the atmosphere's own sun and sky:

```
E_g      = E_dir·μ0 + E_diff                         ground irradiance, horizontal, before coupling
ρ_env    = π·⟨L_surf⟩_env / E_g                      environment reflectance
c        = 1 / (1 − s·ρ_env)                         coupling gain
ΔL_sky   = s·ρ_env·E_g·c / π                         extra isotropic sky radiance from coupling
L_surf'  = L_surf + ΔL_sky·K_sky,iso                 pixel under the coupled illumination
L_sensor = L_path + T_up·L_surf' + t_d·⟨L_surf'⟩_env
S_b      = ∫ SRF_b(λ) · L_sensor(λ) dλ
```

`⟨·⟩_env` is the average around the pixel weighted by the atmosphere's point-spread function
(the first implementation uses the scene mean), and `T_up` is the direct upward transmittance.

`AtmosphereTables` holds the atmosphere's side of this equation on one `SpectralGrid`:

| Field | Symbol in the equation | Meaning |
|---|---|---|
| `solar_irradiance_toa_w_m2_nm` | | `E0(λ)` at the actual Earth-Sun distance (bound for `E_dir`) |
| `direct_irradiance_normal_w_m2_nm` | `E_dir` | direct beam at the surface on a plane normal to the beam |
| `sky_bases`, `sky_radiance_coeff_w_m2_sr_nm` | `E_sky,j` | the sky as `L_sky(λ, ω) = Σ_j coeff_j(λ) basis_j(ω)`; the coefficient times the basis's `horizontal_irradiance_factor` is the sky's horizontal irradiance |
| `transmittance_up` | `T_up` | direct transmittance from surface to sensor along the view path |
| `transmittance_up_diffuse` | `t_d` | diffuse upward transmittance for the view geometry (ADR-0001, Amendment 1); `T_up + t_d <= 1` |
| `path_radiance_w_m2_sr_nm` | `L_path` | radiance scattered into the view direction without touching the surface |
| `spherical_albedo` | `s` | the surface-atmosphere multiple-reflection factor `1 / (1 - ρ s)` |
| `two_way_direct_w_m2_nm`, `two_way_sky_w_m2_sr_nm` | `T_up·E_dir`, `T_up·E_sky,j` | the products formed by the backend |
| `solar_label`, `solar_is_synthetic`, `approximation` | | which solar spectrum and which method produced the tables, for provenance |

The geometry carries the sensor position
(`sensor_altitude_m`, `None` for a sensor above the atmosphere; the multiple-scattering
backend of §7 also takes a height inside it, the analytic backend does not). A sky basis is identified by its name and spec and must be reproducible
from the registry (`register_sky_basis`); tables refuse any other.

**Why the two-way products are stored separately.** Gas absorption lines are far narrower than
the grid. The band average of a product is not the product of band averages: `<T_up E_dir> ≠
<T_up><E_dir>`. ADR-0001 quantifies the error of multiplying the averages as 0.6 % at 95 % mean
transmittance, 7 % at 80 % and 29 % at 50 %, and it does not shrink with a finer grid. A
line-resolving backend must form the product at its own spectral resolution and average
afterwards, so it hands over the product. A backend with no line structure, such as the analytic
one, has no such bias and uses `AtmosphereTables.from_simple_products` (`two_way_resolved =
False`); that constructor is correct only for such a backend, and assembly must always use the
two-way fields.

The isotropic sky basis has `horizontal_irradiance_factor = π sr`, so `E_diff = π · coeff`.
`sky_bounce_weights` (optional, one row per basis, each column summing to 1) says which bases make
up the light the ground throws back (§7, "The sky lit by the ground"); without it that light is
level.

## 5. The analytic backend (`analytic.py`)

**This backend is the explicit preview; the default is §7.** §5.1 to §5.4 (optical depths and
phase functions) apply to both backends. §5.5 applies to both (the air mass and direct beam).
§5.6 to §5.12 (single-scattering solutions, limits and omissions) are the analytic backend only.

A deliberately simple model for tests, previews and the first validation suite: one homogeneous,
plane-parallel, non-absorbing-by-gas layer containing molecules (Rayleigh) and aerosol, treated in
the **single-scattering approximation** (light is scattered at most once). It has no gas
absorption. Section 5.10 lists what it omits and §5.9 the validity limits.

**Accuracy: this backend is for previews and tests.** The project's review of 2026-12-20
measured it, inside the accepted range, against a scalar multiple-scattering solver (so
polarisation is omitted). "Reference case" below means `aod_550nm` 0.1, sun zenith 30°, nadir
view. All cases use 1013.25 hPa, Ångström exponent 1.3, aerosol single-scattering albedo 0.95
and asymmetry 0.7. "Slant depth" is `τ / min(μ0, μ)`. Entries are single against multiple
scattering in percent; the last column is the at-sensor radiance of a uniform Lambertian scene
of reflectance 0.05 and 0.3. These are specific cases, not bounds.

| case | slant depth | `L_path` | `E_diff` | `t_d` | `s` | radiance, ρ = 0.05; 0.3 |
|---|---|---|---|---|---|---|
| reference, 550 nm | 0.23 | −21 | −16 | −15 | −31 | −12; −7 |
| reference, 450 nm | 0.41 | −30 | −27 | −25 | −40 | −25; −18 |
| reference, 865 nm | 0.08 | −11 | −6 | −5 | −19 | −2; −1 |
| reference, 1610 nm | 0.03 | −6 | −2 | −2 | −11 | −0.3; −0.2 |
| AOD 0.2, 550 nm | 0.34 | −31 | −20 | −19 | −41 | −20; −13 |
| AOD 0.5, 550 nm | 0.69 | −52 | −33 | −30 | −58 | −41; −31 |
| AOD 0.1, 450 nm, sun 60°, view 60° towards the sun (Θ = 60°) | 0.70 | −41 | −33 | −33 | −40 | −39; −34 |
| AOD 0.3, 550 nm, sun 65° | 0.94 | −50 | −36 | −23 | −48 | −42; −32 |
| AOD 0.75, 550 nm | 0.98 | −64 | −42 | −39 | −66 | −56; −46 |

In words: path radiance is about 50 % low at slant depth 0.7 and 64 % low at the limit; at
slant depth 0.23 and above sky (diffuse) irradiance is 16 to 42 % low, `t_d` 15 to 39 % low and
`s` 31 to 66 % low; the at-sensor radiance of a uniform scene is 7 to 12 % low at 550 nm in the
reference case, rising to about 50 % at the limit. The path radiance also depends on the
scattering angle (in the 60°/60° case it is −36 % rather than −41 % with the sun behind the
sensor). The isotropic sky misstates the diffuse irradiance on a 30° slope by 20 to 65 % and in
shadow by a factor of 2 to 4.

**The accuracy note in the tables.** `AtmosphereTables.approximation` of this backend names the
method and states the estimated path radiance shortfall at the largest slant depth on the grid,
interpolated linearly in the slant depth through (0, 0 %), (0.03, 6), (0.08, 11), (0.23, 21),
(0.34, 31), (0.69, 52), (0.98, 64). It is an estimate from the cases above, not a bound, and it
ignores geometry other than through the slant depth.

The 70° zenith limit, the slant-depth limit of 1, the aerosol-asymmetry limit and the
wavelength range (§5.9) are refusal limits, not accuracy guarantees. The slant-depth limit only
stops the error from growing without bound; inside it the error is still large (at the limit the
path radiance is low by a factor of nearly 3). Quantitative work needs the multiple-scattering
backend and a measured solar spectrum (ADR-0001, Consequences).

Notation: `λ` wavelength; `μ0 = cos(solar zenith)`; `μ = cos(view zenith)`; `Θ` scattering
angle (§1); `E0` extraterrestrial irradiance at the actual Earth-Sun distance; `τ` total
optical depth; `ω` the layer's single-scattering albedo; `P` its phase function.

### 5.1 Rayleigh optical depth

The parameterisation is Eq. (30) of Bodhaine, Wood, Dutton and Slusser (1999), which I read in the
paper itself. With `x = λ` in micrometres, for dry air with 360 ppm CO₂ at 1013.25 hPa (the
paper says "mb"; 1 mb = 1 hPa), sea level and 45° latitude:

```
τ_R(x, P0) = 0.0021520 · (1.0455996 − 341.29061 x⁻² − 0.90230850 x²)
                       / (1 + 0.0027059889 x⁻² − 85.968563 x²)
```

and, because the molecular column is proportional to the surface pressure at fixed gravity and
composition,

```
τ_R(x, P) = τ_R(x, P0) · P / 1013.25 hPa
```

* **Stated accuracy and range.** The authors state that the ratio-of-polynomials fit of the
  cross-section (their Eq. 29, of which Eq. 30 is a scaled copy) is accurate to better than
  0.01 % over 250-850 nm and better than 0.05 % to 1000 nm, and Fig. 2 of the paper stops at
  1000 nm. The paper itself recommends first-principles calculation over curve fits.
* **Beyond 1000 nm** the paper states no accuracy. To size the effect I evaluated the first
  principles chain of the same paper (Peck and Reeder refractive index, Eq. 4; Bates King
  factor, Eqs. 5-6; Eq. 2 for the cross-section) myself: normalised to agree at 1000 nm, the fit
  is 0.7 % above it at 1500 nm, 3 % at 2000 nm, 8.5 % at 2500 nm and 10.1 % at 2600 nm. This is an own calculation;
  Peck and Reeder's stated wavelength range was not checked. It is harmless because the optical
  depth is tiny there: the fit gives `τ_R = 2.4×10⁻⁴` at 2500 nm (1013.25 hPa), so the 8.5 %
  overestimate is an absolute error of 2×10⁻⁵, far below the aerosol term. Wavelengths outside
  250-2600 nm are refused. **The fit is stated for 250-1000 nm; 1000-2600 nm is an
  extrapolation** whose optical depth is below 0.0087 (1013.25 hPa; 0.0094 at 1100 hPa) and
  falls steeply: 0.00864 at 1000 nm, 0.00132 at 1600 nm and 0.000238 at 2500 nm. The test
  asserts that beyond 1000 nm the function is positive, strictly decreasing and below 0.01.
* **Not modelled:** the variation of gravity with latitude and height (Bodhaine Eqs. 9-11, up
  to about 0.5 % over the globe), water vapour and CO₂ concentration other than 360 ppm
  (0.01 %-0.1 %, per the paper).
* **Test.** Ten wavelength/value pairs from Table 3 of the paper (300-1000 nm) at 2×10⁻⁴ (up to
  850 nm) and 7×10⁻⁴ relative tolerance. The ratio `τ_R(400)/τ_R(800)` is 16.97 in the table, not
  16: the refractive index of air falls with wavelength and the King factor rises towards the blue,
  so the effective exponent is about 4.08 rather than 4.

### 5.2 Aerosol optical depth

```
τ_a(λ) = AOD_550 · (λ / 550 nm)^(−α)          (extinction)
```

`α` is the Ångström exponent. The aerosol scattering optical depth is `ω_a τ_a`; the rest,
`(1 − ω_a) τ_a`, is absorbed. This is an empirical power law; real aerosol optical depth spectra
curve, so the error over 400-2500 nm can be tens of percent for a single mode. No reference was
consulted for the law.

### 5.3 Layer optical properties

```
τ   = τ_R + τ_a                     total extinction
τ_s = τ_R + ω_a τ_a                 scattering
ω   = τ_s / τ                       layer single-scattering albedo (0 where τ = 0)
```

### 5.4 Phase functions

Both are normalised so that `(1/4π) ∮ P dΩ = 1`:

```
Rayleigh:            P_R(Θ)  = 1 + 5 χ₂ P₂(cos Θ) = 0.76 + 0.72 cos²Θ,   χ₂ = 0.096
Henyey-Greenstein:   P_HG(Θ) = (1 − g²) / (1 + g² − 2 g cos Θ)^(3/2),    <cos Θ> = g
layer:               P = (τ_R P_R + ω_a τ_a P_HG) / τ_s       (P_R where τ_s = 0)
```

and `ω P = (τ_R P_R + ω_a τ_a P_HG) / τ` is the combination that appears in every formula below.
The tests verify normalisation and `<cos Θ> = g` by quadrature for `g ∈ {−0.5, 0, 0.3, 0.7,
0.9}`. The Rayleigh function includes the depolarisation of air (`χ₂ = 0.1` without it), as
the cross-section (§5.1) does. The Henyey-Greenstein shape has
no rainbow or glory and typically underestimates aerosol backscatter. (Henyey and Greenstein 1941:
the DOI resolves; I did not read the paper.)

### 5.5 Air mass, direct beam and transmittance

The plane-parallel air mass is `m = 1/cos(zenith)`. The direct beam at the surface on a plane
normal to the beam, and the direct transmittance along the view path, are

```
E_dir = E0 exp(−τ / μ0)            T_up = exp(−τ / μ)
```

(Beer-Lambert). The plane-parallel `sec z` overestimates the air mass of a spherical atmosphere;
this limits the zenith angle (§5.9).

### 5.6 Path radiance (derivation)

Take `t` as the optical depth measured down from the top of the layer (`t = 0` top, `t = τ`
bottom). The beam reaching depth `t` is `E0 exp(−t/μ0)` (irradiance on a plane normal to the
beam). The layer scatters it towards the sensor with radiance per unit optical depth along the
slant path `dt/μ` equal to `ω P(Θ)/(4π)` times the beam, and the scattered light is attenuated
by `exp(−t/μ)` on its way up to the top. With no light entering at the bottom in this direction
(no surface term):

```
L_path = ∫₀^τ (E0/4π) ω P(Θ) exp(−t/μ0) exp(−t/μ) dt/μ
       = (E0/4π) ω P(Θ) (1/μ) [1 − exp(−τ(1/μ0 + 1/μ))] / (1/μ0 + 1/μ)
       = (E0/4π) ω P(Θ) · μ0/(μ0 + μ) · [1 − exp(−τ(1/μ0 + 1/μ))]
```

(the last step uses `(1/μ)/(1/μ0 + 1/μ) = μ0/(μ0 + μ)`). Units: W m⁻² nm⁻¹ / sr = W m⁻² sr⁻¹
nm⁻¹ (`E0/4π` carries the per-steradian). This is Eq. (6.65) of Grainger, *An Atmospheric
Radiative Transfer Primer* (Oxford lecture notes, chapter 6, section 6.5.1, in which `E_Sun`
is the irradiance normal to the beam), which I read online; the derivation there is the same
(Eqs. 6.56-6.65). Thin limit: `τ ≪ 1` gives `L ≈ (E0/4π) ω P τ/μ (1 − x/2 + …)`, `x = τ(1/μ0 +
1/μ)` (Grainger Eq. 6.77 gives the leading term). The test integrates the source function with
`scipy.integrate.quad` for seven combinations and agrees to 1×10⁻⁹.

### 5.7 Diffuse sky at the surface

*Radiance from one direction.* For a downward-going ray arriving at the bottom from a direction
with zenith cosine `μ_d` (the sky direction), the beam at depth `t` is scattered into it with
strength `ω P(Θ_d)/(4π)` per `dt/μ_d` and attenuated over the remaining depth by
`exp(−(τ − t)/μ_d)`:

```
I_down = ∫₀^τ (E0/4π) ω P(Θ_d) exp(−t/μ0) exp(−(τ − t)/μ_d) dt/μ_d
       = (E0/4π) ω P(Θ_d) · μ0/(μ0 − μ_d) · [exp(−τ/μ0) − exp(−τ/μ_d)]          (μ_d ≠ μ0)
I_down = (E0/4π) ω P(Θ_d) · (τ/μ0) exp(−τ/μ0)                                   (μ_d = μ0)
```

(Grainger Eqs. 6.73 and 6.76.) `Θ_d` is the angle between the sun direction `s` and the sky
direction `v_sky`: `cos Θ_d = s·v_sky = μ0 μ_d + sin z0 sin z_d cos φ`, where `φ` is the azimuth
difference.

*Removable singularity.* With `a = 1/μ_d − 1/μ0` and `x = τ a`, the algebra
`μ0 [e^{−τ/μ0} − e^{−τ/μ_d}] / (μ0 − μ_d) = e^{−τ/μ0} (τ/μ_d) (1 − e^{−x})/x` has no `μ0 − μ_d`
in a denominator; `(1 − e^{−x})/x` is evaluated as `−expm1(−x)/x`, with the value 1 at `x = 0`.
No division by zero, no cancellation, no warning, and the limit above is recovered exactly.

*Irradiance.* The diffuse horizontal irradiance is the cosine-weighted integral over the
downward hemisphere, `E_diff = ∫ I_down μ_d dΩ`. The azimuth mean of the phase function is
computed analytically: with `cos Θ = A + B cos φ`,

```
(1/2π) ∫ P_R dφ  = 0.76 + 0.72 (A² + B²/2)
(1/2π) ∫ P_HG dφ = (1 − g²) (2/π) E(m) / ((a − b) √(a + b)),   a = 1 + g² − 2gA,  b = 2g|B|,  m = 2b/(a + b)
```

(`E` the complete elliptic integral of the second kind with parameter `m`; this closed form is
an elementary integral that I did not look up, and is verified by the brute-force test below).
Then

```
E_diff = (E0/2) ∫₀¹ ω P̄(μ_d) · μ0/(μ0 − μ_d) [e^{−τ/μ0} − e^{−τ/μ_d}] μ_d dμ_d
```

evaluated by Gauss-Legendre panels (8 nodes each) whose edges are geometrically graded towards
`μ_d = 0` (the kernel changes character at `μ_d ≈ τ`, as small as 10⁻⁴ in the short-wave
infrared) and towards `μ_d = μ0` (the forward peak of the aerosol phase function), with 20
refinements on each side of `μ0`.

*Accuracy of this integral, measured* (WP-1.4f) against a brute-force `scipy.integrate.quad`
integral over `μ_d` and the azimuth of the phase function itself (kernel written out from the
integral over optical depth; the oracle is converged to 10⁻¹⁰), `ω = 1`, solar zenith 0°, 45°
and 70°, `τ` = 10⁻⁴ and 0.3 (maximum relative error over those six cases):

| `g` | −0.999 | −0.9 | 0 | 0.9 | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|---|---|---|---|
| max error | 1×10⁻¹⁵ | 1×10⁻¹⁵ | 3×10⁻¹⁵ | 5×10⁻¹³ | 1×10⁻¹² | 1.2×10⁻⁹ | 2.6×10⁻⁹ (45°, 70° only) |

The worst case is the forward peak at nadir sun (the peak sits at the end `μ_d = 1`), which at
`g = 0.999` needs the full 20 refinements: **halving them to 10 changes the nadir result by
0.30 % at `g = 0.99` and by 71 % at `g = 0.999`** (the 0.29 % that the review found), but changes
nothing above 10⁻¹¹ at 45° and 70°. At 0.9999 the nadir oracle itself failed (the peak is 10⁻⁸
wide), so that case is unverified. The earlier claim of 10⁻¹² "up to `g = 0.99`" is therefore
correct (measured ≤ 10⁻¹²); at 0.999 the accuracy is 1.2×10⁻⁹, not 10⁻¹². The tests assert
10⁻⁹ at `g = 0.99` and 5×10⁻⁹ at 0.999 against the oracle.

**The sky is then represented as isotropic.** The backend sets the single `IsotropicSky`
coefficient to `E_diff/π`, so that `AtmosphereTables.diffuse_horizontal_irradiance_w_m2_nm()`
returns `E_diff`. *The angular distribution of the real sky, which is brighter near the sun and
near the horizon, is discarded; only its horizontal irradiance is kept.* A surface that is not
horizontal, or a shaded or sloped one, will therefore see the wrong sky radiance
distribution, though the right horizontal irradiance.

### 5.8 Spherical albedo (single-scattering estimate, low accuracy)

Definition used: let the surface illuminate the bottom of the layer with isotropic radiance
`L0` (flux `π L0`). The albedo `s` is the fraction of that flux that is scattered once in the
layer and returns to the bottom boundary. At depth `t` the upward ray of cosine `μ_u`
has radiance `L0 e^{−(τ−t)/μ_u}`. It is scattered into a downward direction `μ_d` with strength
`ω P(Θ)/(4π) dt/μ_d`, and attenuated by `e^{−(τ−t)/μ_d}` on the way down. Writing `z = τ − t`
and integrating `z` from 0 to `τ`:

```
s = (ω/4π²) ∮ dΩ_d ∮ dΩ_u  P(Θ) · μ_u μ_d/(μ_u + μ_d) · [1 − exp(−τ(1/μ_u + 1/μ_d))]
  = ω ∫₀¹ dμ_u ∫₀¹ dμ_d  P̄(μ_u, μ_d) · μ_u μ_d/(μ_u + μ_d) · [1 − exp(−τ(1/μ_u + 1/μ_d))]
```

with `cos Θ = −μ_u μ_d + sin z_u sin z_d cos Δφ` (upward-travelling light, downward-travelling
scattered light) and `P̄` the azimuth mean as in §5.7. In the thin limit `s → ω τ ∫∫P̄ dμ_u
dμ_d`, and for Rayleigh (and any phase function that sends half its light into each hemisphere)
that integral is 1, so `s → ω τ`; the first correction is of order `τ ln(1/τ)`. The test checks
this limit, and the quadrature against an independent three-fold integral (§5.8 table).

**Quadrature (changed in WP-1.4f).** The azimuth-mean phase function of a *backscattering*
aerosol (`g < 0`) has a peak along the diagonal `μ_u = μ_d` of the integration square: for two
coincident upward directions `cos Θ = −1` and `P_HG = (1 − g²)/(1 − |g|)³`. The previous
quadrature graded its panels only towards 0 and 1 on each axis, so it missed this ridge:
at `τ = 0.1` it was wrong by +0.008 % at `g = −0.9`, +0.77 % at −0.95, +69 % at −0.99 and by a
factor of 14 at −0.999 (where `s` exceeded 1 and `AnalyticBackend.compute` failed with the data
model's own `TableValueError`). The integrand is symmetric under `μ_u ↔ μ_d`, so the integral is
twice that over the triangle `μ_u ≤ μ_d`, which is mapped to a square by `μ_d = x`,
`μ_u = x t` (`dμ_u dμ_d = x dx dt`); the diagonal becomes the edge `t = 1`, and the panels in
`t` are graded towards 1 and 0 (14 refinements, 6 nodes per panel) as those in `x` are towards 1
and 0. Positive `g` has its maximum at the corner `μ_u = μ_d = 0` and needed no change.

*Accuracy, measured against brute force.* The oracle is `scipy.integrate.quad` over `μ_u`, `μ_d`
and the azimuth of the Henyey-Greenstein function itself (`ω = 1`, aerosol only; break points at
the decades and at the diagonal; converged to 10⁻⁹). Relative error of the default quadrature:

| `g` \ `τ` | 10⁻⁴ | 10⁻² | 0.3 | 1.0 |
|---|---|---|---|---|
| −0.999 | 2.0×10⁻⁸ | 2.1×10⁻⁸ | 2.9×10⁻⁸ | 3.7×10⁻⁸ |
| −0.99 | 6.4×10⁻¹⁰ | 6.5×10⁻¹⁰ | 8.0×10⁻¹⁰ | 8.6×10⁻¹⁰ |
| −0.95 | 1.5×10⁻¹⁰ | 1.6×10⁻¹⁰ | 2.3×10⁻¹⁰ | 2.8×10⁻¹⁰ |
| −0.9 | 4.3×10⁻¹¹ | 4.9×10⁻¹¹ | 6.1×10⁻¹¹ | 8.5×10⁻¹¹ |
| −0.5 | 1.2×10⁻¹¹ | 4.2×10⁻¹² | 3.8×10⁻¹² | 4.0×10⁻¹² |
| 0 | 3.1×10⁻¹¹ | 1.1×10⁻¹¹ | 2.5×10⁻¹² | 5.5×10⁻¹⁴ |
| 0.5 | 3.1×10⁻¹¹ | 1.5×10⁻¹¹ | 4.5×10⁻¹² | 5.2×10⁻¹³ |
| 0.9 | 1.5×10⁻¹⁰ | 1.4×10⁻¹⁰ | 3.1×10⁻¹² | 6.0×10⁻¹² |
| 0.95 | 9.2×10⁻¹¹ | 1.3×10⁻¹⁰ | 2.3×10⁻¹¹ | 2.2×10⁻¹¹ |
| 0.99 | 1.9×10⁻¹⁰ | 9.1×10⁻¹² | 6.2×10⁻¹² | 8.3×10⁻¹² |
| 0.999 | 4.0×10⁻¹⁰ | 6.3×10⁻¹¹ | 2.6×10⁻¹² | 1.1×10⁻¹² |
| 0.9999 | 3.1×10⁻¹⁰ | 6.2×10⁻¹¹ | 2.5×10⁻¹² | 1.1×10⁻¹² |

For the Rayleigh integral (independent of `g`) the error is below 10⁻¹⁰. The path radiance
needs no quadrature (closed form of §5.6 with the phase function evaluated at the scattering
angle), so it is exact for every `g`. See §5.9 for the range the backend accepts.

**Wavelength dependence and the fast path (changed in WP-1.4f).** `ω P = w_R P_R + w_a P_HG`
with `w_R = τ_R/τ` and `w_a = ω_a τ_a/τ`, so `s(λ) = w_R S_R(τ) + w_a S_a(τ)`, where `S_R` and
`S_a` are the two double integrals with unit weights and depend on the wavelength only through
the total optical depth `τ(λ)` (for fixed `g`). They are evaluated at distinct `τ` only; with
more than 32 distinct values, `S(τ)/τ`, a smooth function of `ln τ` (it tends to a constant for
small `τ`), is interpolated by a Chebyshev series from 32 nodes in `ln τ` across the range of
`τ` of the grid; the number of nodes is doubled (at most twice) until the last three
coefficients are below 10⁻⁹ of the largest, and if that fails every `τ` is evaluated directly.
The convergence of the series is geometric (measured at 32 nodes over `τ` from 3×10⁻⁵ to 1:
maximum error 8×10⁻¹², 3×10⁻¹² and 5×10⁻¹⁰ for `g` = 0.7, −0.99 and 0.999; 16 nodes give
6×10⁻⁶, which is why the default is 32). The stated tolerance is **10⁻⁸ relative change of the
albedo** with respect to direct evaluation at every wavelength, valid for `τ` up to 1
(it degrades beyond: 7×10⁻⁹ at `τ` = 50 and 1.1×10⁻⁶ at 1000, far outside what the backend
accepts); the test asserts it for
`g` = −0.999, 0, 0.7 and 0.999 on 211 and 2101 points and for every output table of `compute`
(all other tables are unaffected). Timing (minimum of 7 runs, one machine, `g = 0.7`): `compute` takes 8.6 ms instead of 30 ms
on 211 points and 25 ms instead of 221 ms on 2101 points; the albedo had been about 95 % of the
time.

**Confidence.** The derivation is mine and I have not checked the expression against a
published value. It is exact *within* single scattering, but single scattering is a poor
approximation for the albedo of any layer thick enough to matter. Against the review's
multiple-scattering solver `s` is 16 % low for pure Rayleigh at depth 0.10, 27 % at depth 0.22,
31 % in the reference case at 550 nm, 40 % at 450 nm and 58 % at AOD 0.5. It does not even rise
with aerosol load as the true value does: 0.0725, 0.0732 and 0.0709 at AOD 0.1, 0.2 and 0.5
(550 nm), against 0.104, 0.124 and 0.170. It only matters for a bright surface, where the
coupling is `1/(1 − ρ s)`: at reflectance 0.5 the error in `s` changes the surface-reflected
signal by −1.7 % at 550 nm and −3.8 % at 450 nm (reference case). Use a multiple-scattering
backend when that matters.

### 5.9 Validity limits and what the backend refuses

`AnalyticBackend.compute` raises `OutsideAnalyticValidityError` (a subclass of
`AtmosphereError`) when any of these hold:

1. **Zenith angle above 70°** (sun or sensor). The plane-parallel air mass `sec z` exceeds the
   air mass of a spherical atmosphere. I integrated the density of an exponential atmosphere
   (Earth radius 6371 km, scale height 7, 8.4 or 9 km, no refraction) along the ray: `sec z`
   exceeds it by 0.8-1.0 % at 70° and 1.5-1.9 % at 75°, 3-4 % at 80° and 12-17 % at 85°
   (the test uses 8 km). The limit 70° keeps the error at about 1 %. (An atmosphere with a
   lower scale height, such as the aerosol layer, is closer to plane-parallel.) A cited
   figure was used; the numbers are my calculation. They include no refraction, which
   (not quantified here) changes the true air mass further at large zenith angles.
2. **Slant optical depth above 1**, `τ(λ) / min(μ0, μ) > 1` at *any* wavelength of the grid.
   At slant optical depth 1 the direct beam is attenuated to 37 %. This limit is generous: the
   multiply-scattered share is not small there (§5.10: the doubly scattered flux is 55 % of all
   light removed from the beam, more than the flux the model keeps, for an overhead sun at
   `τ = 1`). Treat results near the limit as
   previews.
3. **Wavelengths outside 250-2600 nm** (the range of the Rayleigh fit and its harmless
   extrapolation, §5.1).
4. **Aerosol asymmetry with `|g|` above 0.999.** The data model allows any `g` in (−1, 1). The
   angular quadratures (spherical albedo, diffuse irradiance, diffuse upward transmittance) were
   verified against brute force (tables in §5.7 and §5.8) for `|g| ≤ 0.999` to better than
   4×10⁻⁸ for every quantity, both signs. Beyond that the peak of the phase function is narrower
   than the panels: the diffuse irradiance at nadir sun needs more than the 20 refinements
   (§5.7), and the verification could not be extended (the brute-force oracle itself fails at
   `g = 0.9999` at nadir). The backend refuses rather than extrapolate, with a message giving
   the accepted range `[−0.999, 0.999]`. Aerosol asymmetry is positive and below 0.9 in
   practice; the whole range of real aerosol is accepted.

All four are **refusal limits, not accuracy guarantees** (see the accuracy statement at the top
of §5): inside them the backend is still a single-scattering preview model (§5.10).

Every public function of `analytic.py` checks its arguments against the range in its docstring and raises
`InvalidAnalyticArgumentError` naming the argument and the valid range (no NaN, no infinity, no
warning, no `ZeroDivisionError`). `compute` raises nothing but `OutsideAnalyticValidityError`
and `InvalidSolarSpectrumError` for any `AtmosphereState`, `SunViewGeometry` and grid the data
model accepts (property test, derandomised, over the whole accepted range).

No warnings are issued. A tabulated solar spectrum must cover every bin of the grid (`InvalidSolarSpectrumError`, as for
`NoAtmosphereBackend`; an analytic one covers any grid), and a geometry with a finite `sensor_altitude_m` is refused
(`OutsideAnalyticValidityError`). The tables are top-of-atmosphere quantities: used for an
airborne sensor they would make the path radiance 2 to 3 times too high at 3 km and about 30 %
too high at 10 km (review's two-layer multiple-scattering calculation, AOD 0.1, sun 30°,
nadir).

### 5.10 What the backend omits, and how large it is

* **Gas absorption** (all of it). Main bands in 400-2500 nm (approximate band centres from
  general knowledge, not from a fetched source): ozone Chappuis band, broad, 500-700 nm; O₂ B
  band 690 nm and A band 760 nm; water vapour near 720, 820, 940, 1130, 1380 and 1880 nm; O₂
  1270 nm; CO₂ near 1600, 2010 and 2060 nm; CH₄ near 1660 and 2200-2350 nm. Within the water
  bands (1380 nm, 1880 nm) the real transmittance is near zero; the analytic backend there
  returns nothing like that, so do not use it for those spectral regions.
* **Multiple scattering.** The size of the omission, from my own energy-balance calculation
  (the `test_energy_*` tests): for a conservative layer (`ω = 1`), the light that single
  scattering removes from the beam and that is then scattered a second time on its way out
  equals the residual `R = E0 μ0 − (direct + single-scattered diffuse down + single-scattered
  flux up)`. The percentages below are `R` as
  a fraction of all the light removed from the beam. For a pure Rayleigh atmosphere at 1013.25 hPa and 450 nm (`τ_R = 0.221`) and 550 nm
  (`τ_R = 0.097`), this fraction is
  24 % and 14 % for an overhead sun, 26 % and 15 % at 30°, 28 % and 16 % at 60° (that is, `R` is 32 to 39 %
  at 450 nm and 16 to 19 % at 550 nm of the singly scattered flux that the model keeps). At `τ = 0.2`,
  `0.1`, `0.05` (60 % molecular, 40 % aerosol, sun 35°) `R/(E0 μ0)` = 0.0476, 0.0153, 0.00463.
  So *a blue Rayleigh sky is under-represented by roughly 25 % in flux in this model*; the
  radiance in individual directions differs more. `R` scales as `τ² ln(1/τ)`, not `τ²` (the
  log arises from light leaving near the horizon, whose slant path `1/μ` diverges until `μ ~ τ`).
  I did not compare with a published multiple-scattering value (no source consulted).
* **Polarisation.** The sky and the path radiance are scalar (unpolarised) quantities.
  Rayleigh-scattered light is strongly polarised; a polarisation-sensitive sensor, or a surface
  with a polarising reflectance, differs. The error in the scalar radiance of omitting
  polarisation in Rayleigh atmospheres is not quantified here and no source was consulted.
* **Sky anisotropy.** The sky is isotropic (§5.7); the horizontal irradiance is correct (within
  single scattering), the radiance in a given direction is not (aureole around the sun,
  brighter horizon). Measured by the review of 2026-12-20 (specific cases, not bounds): an
  isotropic sky misstates the diffuse irradiance on a 30° slope by 20 to 65 % and in shadow by a
  factor of 2 to 4.
* **Measured error of the model inside its range:** see the table at the top of §5.
* **Surface coupling and adjacency.** The surface and the atmosphere are coupled by the
  spherical albedo `s` (§5.8) and by the diffuse upward transmittance `t_d` (§5.12), which is the
  adjacency term (ADR-0001, Amendment 1): a uniform surround at the scene mean, single
  scattering only. The spatial weighting by the point-spread function is not modelled.
* **Refraction and sphericity.** Zenith angles are geometric; the air mass is plane-parallel.
  Accounted for only by the 70° limit (§5.9).
* **Single scattering in the aerosol layer** with a Henyey-Greenstein shape; real aerosol
  phase functions differ, especially in backscatter.
* **A homogeneous layer.** All molecules and aerosol are in one slab, with no vertical
  structure and no height of the surface above sea level except through the surface pressure.

### 5.11 Reference case (hand check)

`P = 1013.25 hPa`, `AOD_550 = 0.1`, `α = 1.3`, `ω_a = 0.95`, `g = 0.7`, solar zenith 30°, view
zenith 0°, both azimuths 0° (so `Θ = 150°`), `d = 1 AU`, the synthetic solar spectrum (5772 K,
1361 W m⁻²). Values from independent code in `test_reference_case_table` (the Planck law written
out; `quad` for the path radiance; a brute-force grid for `E_diff` and `s`):

| λ (nm) | τ_R | τ_a | E0 (W m⁻² nm⁻¹) | E_dir | T_up | L_path (W m⁻² sr⁻¹ nm⁻¹) | E_diff | s |
|---|---|---|---|---|---|---|---|---|
| 450 | 0.221106 | 0.129806 | 1.729736 | 1.153465 | 0.704046 | 2.878841e-02 | 0.2160616 | 0.110857 |
| 550 | 0.097065 | 0.100000 | 1.748291 | 1.392481 | 0.821137 | 1.448667e-02 | 0.1583972 | 0.072508 |
| 865 | 0.015490 | 0.055507 | 0.9919065 | 0.9138337 | 0.931465 | 1.589227e-03 | 0.04043665 | 0.026531 |
| 1610 | 0.001290 | 0.024751 | 0.2019797 | 0.1959967 | 0.974295 | 7.988038e-05 | 0.00493071 | 0.009300 |
| 2200 | 0.000383 | 0.016494 | 0.07458258 | 0.07314322 | 0.983265 | 1.394502e-05 | 0.001080449 | 0.006114 |

### 5.12 Diffuse upward transmittance `t_d` (WP-1.4f)

ADR-0001 Amendment 1 defines `t_d` as the fraction of the radiance leaving a uniform
Lambertian surround, in all upward directions, that is scattered once into the view direction
and reaches the top of the atmosphere, so that the environment adds `t_d · <L_surface>` to the
at-sensor radiance.

*Derivation.* Let the surround radiate `L_s` in every upward direction `u` (zenith cosine `μ_u`).
At optical depth `t` below the top (`t = τ` is the surface) this radiance has fallen to
`L_s e^{−(τ−t)/μ_u}`. The source function in the view direction `v` (zenith cosine `μ`, upward
propagation) is
`J(t) = (1/4π) ∮ dΩ_u ω P(Θ) L_s e^{−(τ−t)/μ_u}`, `cos Θ = u·v = μ μ_u + sin z sin z_u cos φ`,
and the radiance at the top is `L = ∫₀^τ J(t) e^{−t/μ} dt/μ`. The depth integral is
`∫₀^τ e^{−(τ−t)/μ_u} e^{−t/μ} dt = μ μ_u [e^{−τ/μ} − e^{−τ/μ_u}] / (μ − μ_u)`, so, with the azimuth
mean `P̄` of §5.7 and `dΩ_u = dμ_u dφ`:

```
t_d = L / L_s = (ω / 2μ) ∫₀¹ dμ_u  μ_u P̄(μ_u; μ) · μ/(μ − μ_u) [e^{−τ/μ} − e^{−τ/μ_u}]
```

**Reciprocity.** This is, term by term, the integral of §5.7 with `μ0 → μ` and `μ_d → μ_u`:

```
t_d(μ) = E_diff(sun at the view zenith) / (E0 μ)
```

the downward diffuse horizontal irradiance for a unit beam incident along the view direction,
divided by that beam's horizontal irradiance at the top of the layer (`cos Θ` is symmetric
under exchanging the beam and view directions). The implementation evaluates that form, which
shares its quadrature and its accuracy with `E_diff` (§5.7 table); the tests prove the
equivalence numerically with two independent brute-force oracles (one from the definition above
with the depth integral done numerically, one the hemisphere integral for the sun at the view
zenith) agreeing to 10⁻⁶ before comparing either with the code.

*Limits (hand-derived, tested).* `τ = 0` gives `t_d = 0`. For `τ ≪ μ`, `K → τ/μ_u` and
`t_d → (ω τ / 2μ) ∫₀¹ P̄ dμ_u`; the integral over the upward hemisphere of the azimuth-mean
Rayleigh phase function is `0.75 [1 + μ²/3 + (1 − μ²)/3] = 1` for every `μ` (and 1 for an
isotropic phase function), so a conservative thin Rayleigh layer has `t_d = τ/(2μ)`. The sum
rule `T_up + t_d ≤ 1` holds throughout the validity range, for every `g` accepted (tested on a
grid of `g`, zenith and `τ` up to the slant limit, `ω = 1`): the sum tends to 1 as `g → 1`
(forward scattering does not redirect the light) and is at most 1 − 3×10⁻⁸ at `g = 0.999`,
`τ = 10⁻⁴`.

*Sample values* (`P = 1013.25 hPa`, `AOD_550 = 0.15`, `α = 1.3`, `ω_a = 0.93`, `g = 0.7`, view
zenith 10°):

| λ (nm) | τ | `T_up` | `t_d` |
|---|---|---|---|
| 450 | 0.4158 | 0.6556 | 0.1576 |
| 550 | 0.2471 | 0.7781 | 0.1266 |
| 865 | 0.0988 | 0.9046 | 0.0695 |
| 1600 | 0.0388 | 0.9614 | 0.03124 |

*Validity.* Single scattering, uniform Lambertian surround at the full extent of the layer (the
real environment is weighted by the atmosphere's point-spread function; the first
implementation of the assembly uses the scene mean), accuracy degrading as `τ/μ → 1`. Multiply
scattered light into the line of sight, which for the real atmosphere is a substantial part of
the adjacency term in the blue, is omitted.

## 6. The table cache and the backend version rule (`cache.py`)

`TableCache` stores `AtmosphereTables` on disk, one `<key>.npz` per entry. The key is SHA-256
over the format version (`orss.atmosphere.cache.v3`), the backend **name, version and fully
qualified class name** (`<module>.<qualname>`), the atmosphere state, the sun-view geometry and
the grid; the byte encoding is in the module docstring. The class name keeps a subclass from
receiving its parent's tables when it inherits `name` and `version`.

**Rule for backend authors.** `Backend.version` identifies the backend's *output*: *any change
that can alter an output value — a coefficient, a table, a solver setting, the bundled solar
spectrum, a bug fix — requires a new `version`.* The cache cannot see code: if you change the
physics and keep the version string, every existing entry (same class, same name, same
version) is still a valid hit and **the old tables are served silently**. The only protection is
the format version, which the cache's authors bump when the *key encoding* changes; it does not
track backend code. A change to the class's module or name also changes the key, but that is a
side effect, not a mechanism to rely on.

**Failures.** An entry that cannot be read or fails validation is a miss and is deleted; other
errors (`MemoryError`, `KeyboardInterrupt`, bugs) propagate. A failed store never loses a
computed result: `get_or_compute` returns the tables and emits `CacheStoreWarning`; `put` raises
`CacheStoreError` (original `OSError` as `__cause__`). A deleted directory reads as empty and is
recreated on write; a relative directory is made absolute at construction. Text that cannot be
encoded (lone surrogates) is refused with `CacheKeyError` naming the field. Within one process
threads asking for the same missing key compute it once; if that computation raises, each waiter
computes for itself. Across processes duplicate computation is possible and harmless.

**Re-entry.** A backend that asks the cache for the key it is computing would wait on its own
lock for ever; `get_or_compute` detects the same thread asking for the same key and raises
`CacheReentryError`. Asking for a different key works.

**Format versions.** The format version is part of the key, so an entry of an earlier format is
never requested again. `keys()` and `len()` count only entries of the current format (read from
each file's metadata); `prune()` removes the others and the unreadable files and returns their
names.

**Custom sky bases and worker processes.** The sky-basis registry is per process. A custom basis
must be registered **when the module that defines it is imported** (at module level), so that a
worker process started with `spawn` or `forkserver`, which imports the module again, can unpickle
tables that use it and read cache entries that use it. A process that has not registered a basis
treats an entry that uses it as a miss and **keeps the file** (another process needs it).

**What the cache does not protect against.**
- `fork` while another thread holds a key lock of a `TableCache` copies the locked lock into the
  child, where nothing can release it: the child can deadlock in `get_or_compute` for that key.
  Start workers with `spawn` (or fork before any thread uses the cache).
- The class in the key is `<module>.<qualname>`. Two classes with the same qualified name, for
  example two backends in different scripts that both run as `__main__`, or two classes defined
  locally in functions of the same name, share cache entries. A backend defined in a script must
  therefore change its `version` whenever its output changes.

## 7. The multiple-scattering backend (`discrete_ordinates.py`, `sky.py`)

`DiscreteOrdinatesBackend` solves the scalar plane-parallel transfer equation with the discrete
ordinates method (PythonicDISORT 2.0.3, MIT; depends on NumPy and SciPy only). It has **no gas
absorption** in `compute` (see `solve_points` below) and **ignores polarisation**.

**Optics and layers.** Column Rayleigh and aerosol optical depths, `omega_a`, `g` and the phase
functions are those of §5.1 to §5.4. The column is divided at 0, 2, 5, 9, 15, 25 and 100 km, at
the heights where 75, 50, 25, 10 and 2 % of the aerosol lies above, and at the sensor. Rayleigh
is shared by the pressure of the US Standard Atmosphere 1976; aerosol as `exp(-h / H)`, `H`
2 km by default (`aerosol_scale_height_m` in the atmosphere document). Each layer is
homogeneous. Against 49 layers the outputs change by less than 0.06 %. The Rayleigh profile is
taken from the site upwards: `h0` with `p(h0)` equal to the surface pressure (0 above
1013.25 hPa), and the share below `h` is `(p(h0) − p(h0+h)) / (p(h0) − p(h0+top))`. Below
about 3 km with `aod_550nm` above 0.3 the scale height can change at-sensor radiance by up to
14 % (a run is warned).

**Measured aerosol.** A document may give the optical depth at several wavelengths
(`aod_measured`) with a single-scattering albedo and an asymmetry parameter. Between
measurements `l_i <= lambda <= l_(i+1)`, `ln tau` is linear in `ln lambda`. Outside them
`tau = tau_end (lambda / l_end)^-alpha`, with `alpha` the least-squares slope of `-ln tau`
against `ln lambda` over all the measurements (not of the last pair, which a small error moves
a great deal). With one measurement the document's Ångström exponent gives the whole law. The
albedo and `g` are each one number, or values at several wavelengths, linear in wavelength
between them and held at the nearest outside (`spectral_value`); each solve takes the value at
its own wavelength. Without a gas table the solves are at 32 nodes and interpolated, which across
a kink at a listed wavelength is off by up to 0.3 % (dust example of the specs guide). The
single-scattering preview takes one number only.
The phase function is Henyey-Greenstein, without the coarse particles' backscatter peak. Past
the last measurement (1020 or 1640 nm for AERONET) the depth is an extrapolation. At 1610 and
2200 nm it can be 30 to 50 % too low with coarse particles and too high with purely fine ones;
over dark ground that makes the result 6 to 9 % too dark at reflectance 0.02, below 2 % at 0.1.

**Solves.** Per wavelength, with 32 streams, delta-M scaling and the Nakajima-Tanaka correction:

1. The sun on a black surface gives `L_path` (upward radiance at the sensor's height), the
   diffuse irradiance `E_diff` and the sky radiance at the surface.
2. A unit isotropic radiance from below, no sun: the upward radiance at the sensor along the view
   is `T_dir + t_d` (computed directly, at any height; for a sensor in space it agrees with the
   reciprocal form, flux transmittance of a sun at the view zenith, to 0.01 %), and the returning
   flux over `pi` is the spherical albedo `s`.

With a uniform Lambertian surface the assembly of §4 then equals a solve with that surface to
0.2 % at 0.5, 3 and 12 km and in space. `E_dir` and `T_dir` are exact at every wavelength.

**Wavelength.** Without gases everything else is smooth, so 32 geometrically spaced wavelengths
are solved and interpolated (cubic spline of `ln Q` against `ln lambda`). Against solving 210
wavelengths the error in the flux quantities and path radiance is below 0.01 %. 400 to 2500 nm
at 1 nm takes about 3 s on an Apple laptop.

**Sky radiance basis** (`sky.py`, `_sky_fit.py`). The first basis is isotropic (the adjacency
term needs it). The others, `sky_shapes` of them (10 by default, up to 12; at most 8 without
a gas table), are `TabulatedSky`: the
solver's own sky at a fixed list of wavelengths and absorption depths
(`points.SKY_SHAPE_ANCHORS`: 1858, 518, 746, 432, 2229 and 1075 nm, then weak absorption, then
two of deep absorption). The wavelengths asked for have no say in the shapes; the two of deep
absorption are used with a gas table only.

*Table format.* A table `radiance[i][k]`, 13 by 36, dimensionless, `>= 0`, constant in a bin.

* Zenith bin `i`, direction the light comes from, has edges
  0, 10, 20, 30, 40, 50, 60, 68, 74, 79, 83, 86, 88, 90 degrees (lower edge included, 90 in the
  last bin).
* Azimuth bin `k` covers `[10k − 5, 10k + 5)` degrees of `azimuth − solar_azimuth`, clockwise:
  bin 0 is centred on the sun, bin 18 faces away. Every shape is mirror symmetric,
  `radiance[i][k] == radiance[i][36 − k]`.
* Each shape is scaled to `horizontal_irradiance_factor = pi`, the sum of
  `radiance * sky_bin_irradiance_factors()`.
* Serialised as `{solar_azimuth_deg, zenith_edges_deg, radiance}` under `"tabulated-sky"`,
  with `mirror_samples` (base64 of little-endian `float32`) where the shape has them.
* A renderer that bins, per pixel, the response `H[i][k]` to unit radiance from each bin
  (cosine and visibility included) has `sum_ik radiance[i][k] H[i][k]` for any shape.

*The fit.* The solver's radiance is averaged over each bin (3 by 3 Gauss points). Each output
wavelength is fitted with non-negative coefficients to the *relative* error of the sky at a
thinned set of the mirror nodes below (every third zenith angle to 75 degrees, every fourth
azimuth, weighted by solid angle) and to the relative error of 16 irradiances of generic
surfaces (upright walls and street floors, `_sky_fit._receivers`), each with weight `sqrt(5)`,
taken as first tried and not tuned. The nodes stop at 75 degrees, so without those rows nothing
held down the light of the low sky, and walls turned from the sun were too bright wherever the
gases absorb in part. The result is scaled so that `E_diff` is exact. Without a gas table the
target is splined from the wavelengths solved; with one it is interpolated between the anchors
of the point solver. The first eight shapes were chosen once, offline, by the worst error of
the fitted sky at 450, 560, 670, 865, 1240, 1640 and 2200 nm over sun 20 to 70 degrees and AOD
0.1 and 0.6. The two of deep absorption were added after, because matt walls inside gas bands
were lit up to 54 % wrong without them.

*Error of matt light.* Irradiance of walls and roofs against the solver's own sky, as a share of
all the light (sky and sun) the surface receives; a wall turned from the sun gets no direct sun.
Without a gas table, over sun 0 to 70 degrees, AOD 0.05 to 0.6 and 450 to 2200 nm: at most
3.6 % on a wall turned from the sun and 1.1 % on one facing it. With a gas table, over 100
states drawn at random by a reviewer, median / 90th percentile / worst, in percent:

| gases pass | walls turned from the sun | wall facing it |
|---|---|---|
| more than 70 % | 0.8 / 3.8 / 12 | 0.1 / 0.3 / 3.2 |
| 3 to 70 % | 3.7 / 8.1 / 48 | 0.1 / 0.2 / 1.8 |

Without the wall rows of the fit the turned walls were 2.2 / 9.7 / 30 and 5.7 / 13 / 53. The
largest values are walls inside deep water vapour bands, where the light is faint. The diffuse
horizontal irradiance is the solver's exactly.

**Mirror lookups** (WP-8.2b). A mirror shows the radiance of one direction, so it showed the
edges of the bins: steps of 1 to 22 % across flat water, and a nadir value that moved with the
sun's azimuth. Each shape therefore also carries the sky at the points the solver was asked at
anyway, 39 zenith angles by 57 azimuths from the sun (0 to 180 degrees; the other half mirrors
it), and one more row, the sky straight up, which the solver gives once. They are scaled by the
same factor as the shape, so the same fitted coefficients serve them, and
`TabulatedSky.evaluate_mirror` interpolates them linearly in zenith angle and azimuth. Below the
lowest row (zenith 89.77 degrees) and within 0.6 degrees of the sun's plane the value is held.

*Which lookups use them.* The sky seen in a level water surface, and every ray that leaves a
narrow lobe or a mirror: glass, bare metal and gloss of roughness below 0.1
(`specular.CAUSTIC_ALPHA`), and water's mirrored paths. Where next-event estimation of the sky
meets such a surface, its lobe uses the samples too, so that both estimators of the multiple
importance sampling integrate the same function; the energy lobe, a pane's interior and a
paint's substrate keep the bins, as do rougher surfaces, matt surfaces, leaves, the light that
enters water and the sampling density of the sky. So matt scenes are unchanged, and the bins
still hold each bin's irradiance exactly (interpolated samples do not: a surface that collects
light from the whole sky must not use them). The Rust loop has none of these surfaces and leaves
such scenes to Python. A sky without samples (built by hand, or by the analytic backend, which
is uniform) is looked up as before.

*Error of the mirrored radiance*, against the solver's own sky with 64 streams (32 and 64 agree
to 0.002 % at 2200 nm and AOD 0.6). There are two sets of cases.

*Drawn before the run.* 18 states and 21 wavelengths drawn at random (NumPy
`SeedSequence(2026122401)`), written down, then run once, after the list was closed: sun 2 to 58
degrees; AOD 0.02 to 0.78; continental, maritime, urban and desert aerosol; asymmetry 0.62 to
0.75 in 14 states and 0.80 or 0.85 in 4; pressure 764 to 1021 hPa; ground or a sensor at 1300
to 4503 m; water vapour 0.3 to 4.3 cm; ozone 231 to 435 DU; five gas profiles; 438 to 2273 nm,
half of them inside absorption bands. They count as seen from that run on. Largest error where
the sky is brighter than 1 % of its brightness at 865 nm, to 60 degrees from the zenith and
from 60 to 80:

| case | to 60 degrees | 60 to 80 |
|---|---|---|
| without a gas table, asymmetry to 0.76 | 1.7 % | 3.6 % |
| without a gas table, asymmetry 0.80 and 0.85 | 3.9 % | 3.9 % |
| with the gas table, asymmetry to 0.76, outside 1389 to 1453 nm | 6.2 % | 8.5 % |
| with the gas table, asymmetry 0.80 and 0.85, outside 1389 to 1453 nm | 6.8 % | 7.8 % |
| 1389 to 1453 nm, asymmetry to 0.76 | 28 % | 45 % |
| 1389 to 1453 nm, asymmetry 0.80 and 0.85 | 46 % | 57 % |

**The 1.4 micrometre water vapour band is not followed.** Where the gases pass 12 to 25 % of the
light there, the reflected sky can be off by 28 to 46 % to 60 degrees; its brightness is 1 to
3 % of that at 865 nm. No shape of the list is like that sky. Light on a wall is less
affected than a mirror, but not spared: off by 7 to 17 % of all the light it receives in three of
those states at 1453 nm.

**Against the sky as it was** (shapes picked per case, or with a gas table solved at 518 and
896 nm). The same references, every third case by index, to 60 degrees from the zenith, sky
over 1 % of its brightness at 865 nm: 185 cases in the bands (gases pass 3 to 70 %) and 388
outside them. "Nearer" and "farther" count the cases that moved by more than half a point;
errors in percent, median / worst.

| | before | now | nearer / farther |
|---|---|---|---|
| mirrored sky, in the bands | 13 / 149 | 4.1 / 42 | 132 / 14 |
| mirrored sky, outside | 2.5 / 249 | 1.2 / 9 | 176 / 9 |
| worst upright wall, in the bands | 7.3 / 131 | 2.3 / 16 | 120 / 10 |
| worst upright wall, outside | 0.7 / 129 | 0.4 / 12 | 143 / 34 |
| wall facing the sun, in the bands | 0.2 / 2.3 | 0.1 / 1.7 | 13 / 0 |
| wall facing the sun, outside | 0.1 / 8.5 | 0.0 / 8.5 | 50 / 7 |
| level ground | 0.0 / 0.0 | 0.0 / 0.0 | 0 / 0 |

A wall's error is a share of all its light (black ground, so a wall turned from the sun has
the sky alone). The mirrored sky is slightly less near than it was without the wall rows of
the fit (in the bands 3.0 / 42, outside 1.1 / 7.7), and the walls much nearer (worst wall 4.9 /
38 and 0.5 / 39). **The hazy 1453 nm state of the drawn cases below is one where the new sky is
farther than the old** (23 % against 19 %); it is inside the 1.4 micrometre band.

**Inside the bands, over every case** (`validation/sky_in_gas_bands.py`, table in
`sky_in_gas_bands.json`: 40 wavelengths, sun 0 to 70 degrees, AOD 0.05 and 0.4, water vapour
0.5 and 3.5 cm; reference with 16 streams, within 0.11 % of 64), the largest error of the sky
to 60 degrees, percent:

| band, nm | sun 0 | 30 | 45 | 60 | 70 |
|---|---|---|---|---|---|
| 720 | 1.9 | 5.0 | 4.8 | 5.0 | 7.9 |
| 760 | 1.4 | 5.1 | 5.2 | 6.5 | 12 |
| 820 | 1.6 | 3.9 | 4.0 | 4.9 | 6.9 |
| 940 | 5.5 | 10 | 14 | 37 | 62 |
| 1130 | 7 | 11 | 20 | 42 | 15 |
| 1270 | 1.5 | 3.3 | 4.3 | 5.5 | 8.2 |
| 1400 | 3 | 7 | 13 | 25 | 30 |
| 1900 | 2 | 9 | 14 | 17 | 21 |
| 2000 to 2060 | 1.5 | 4.3 | 6.2 | 5.0 | 6.2 |

Above 2350 nm the sky is under 1 % everywhere; where it is that faint errors reach 160 %.
Level ground's light is right within 0.25 %. The two shapes of deep absorption make walls
nearer than eight shapes did (202 cases, farther in 1) and the sky with a low sun farther (in
the bands, 195 cases against 79 nearer). The drawn cases above have no wavelength deep in a
band with a low sun, so their figures understate what a band can do.

* **At 2200 nm with a low sun**, outside the bands, the mirrored sky is up to 12 % off (sun 70,
  AOD 0.05, where the sky is faint, about 1 % of its brightness at 865 nm); with today's sky
  before this work it was up to 140 %.
* **Where the air passes very little** the sky is faint and the relative error large: at 1380 nm
  (transmittance 0.008) and at 2350 nm in clear air it is under 1 % of its brightness at
  865 nm, and errors reach 190 %.
* **Ends of the range**, with gas and the sun at 60 to 70 degrees:
  400 nm up to 7 %, 2400 nm up to 14 % (sun 70, AOD 0.1).
* **Around the sun** there is no special failure: at asymmetry to 0.76 the error without gas is
  2 to 3 % at every angle from the sun, from 0 to 180 degrees.

**The sky lit by the ground** (WP-1.4p). Over a uniform, endless Lambertian ground of
reflectance `rho` under a plane-parallel atmosphere, the ground's radiance is the same
everywhere, `L_g = rho E / pi`, `E` the irradiance on it. The radiance the atmosphere sends back
down is then `L_g` times what it sends down when lit from below by a unit isotropic radiance,
`I_1(zenith)`, whose irradiance is `s pi` (`s` the spherical albedo). With `E0` the irradiance
of black ground, the multiple bounces sum to `E = E0 / (1 - rho s)`, so

```
L_down(direction) = L_down,black(direction) + [s rho E0 / (pi (1 - rho s))] b(zenith)
b(zenith)         = I_1(zenith) / s,       integral over the half sky of b cos(zenith) = pi
```

This is exact for that ground. The amplitude in brackets is the `ΔL_sky` of
[the assembly](assembly.md) that was added as a level sky (`b = 1`) before: the light on level
ground is the same, its distribution over the sky is not. `b` rises from the zenith towards the
horizon, about as `1 / cos(zenith)` where the air is thin (2200 nm) and more gently where it is
thick (440 nm). `b` depends on the wavelength and the air, not on the sun or the ground.

*The shapes.* One solve from below is made already at every solve (it gives `s` and `t_d`), and
`b` is read from it at 35 zenith angles to 85 degrees. It is written as a sum of the level sky
and four fixed shapes,

```
g_a(zenith) = N_a / (cos(zenith) + a),   N_a = 1 / (2 (1 - a ln(1 + 1/a))),   a = 0.003, 0.03, 0.15, 0.6
b = w_0 + sum_a w_a g_a,                 w_0 + sum_a w_a = 1
```

so that each has `integral g_a cos = pi` and the sum has it exactly. The weights of each
wavelength are a least-squares fit of the relative radiance, and of the light on an upright
wall; some are negative, and over the real atmospheres tried their sum of shapes is not. The four shapes are further sky bases of
the tables, with no sky of their own: `AtmosphereTables.sky_bounce_weights` says how much of
each makes the bounce, and the assembly uses `K_bounce = sum_j w_j K_sky_j` where it used the
level sky's `K_sky_iso` (the pixel's light, the surroundings' and the gain of further bounces).
They take no part in the sampling of the sky, so every other transfer of a render is as it was,
to the bit. With a gas table the profile `b` of each point is the 8-stream solve's, corrected
by the ratio to the full solve at the anchors like the other quantities (interpolating the
profile between anchors instead was off by up to 8 % near the horizon), and the weights of a
bin are averaged with the light each point throws back.

A bin of the sky table holds one value. These shapes' bins are means weighted by
`sin(zenith)`, as an upright wall weighs them, then scaled so that level ground gets exactly
`pi`; weighted by `cos(zenith)` like the other shapes' they would leave a wall up to a quarter
short of the bounce where the air is thin. Mirrors read the functions themselves, level beyond 89
degrees: nearer the horizon no solved angle constrains them; not held, the worst error at 89.8
degrees would be twice as large, and their sum can turn negative.

*Error against a solve over that ground* (PythonicDISORT with its own Lambertian surface, 32
streams, which shares only the layers' optics with the tables), sky radiance in 17 zenith angles
to 85 degrees by 9 azimuths, sun 0, 30, 45, 60 and 70 degrees, AOD 0.05 and 0.4, ground 0.05,
0.3 and 0.6. Without gas: 440, 550, 670, 865, 1240, 1640 and 2200 nm. With gas: one
monochromatic point of the gas table in each of the cells nearest 720, 760, 820, 940, 1130,
1400, 1900 and 2050 nm, those where the black sky is brighter than 1 % of that at 865 nm.

| | without gas | with gas |
|---|---|---|
| the bounced light alone, worst direction | 2.5 % | 1.5 % |
| downward irradiance | 0.004 % | 0.05 % |
| whole sky, ground 0.6, worst case (before: level sky) | 4.7 % (73 %) | 48 % (64 %) |
| whole sky, ground 0.6, median case (before) | 1.3 % (54 %) | 9 % (48 %) |
| cases over 3 %, ground 0.6 | 5 of 70 | 38 of 44 |
| light on the worst upright wall, of all it receives, ground 0.6 (before) | 2.2 % (62 %) | 5.5 % (35 %) |

The table's sample is AOD 0.05 and more, from 440 nm up. At 400 nm without aerosol the whole sky
over ground of 0.6 is off by 3.8 % (sun overhead) to 9.1 % (sun 70), where the black-ground sky
alone is off by 9 to 12 %; the bounced light is within 0.3 %.

*Past 85 degrees* the bounced light's error grows towards the horizon, which matters for mirrors
and calm water seen at grazing angles. Without gas, sun 30, ground 0.6, 440 to 2200 nm, worst
azimuth: with AOD 0.05 to 1.5, up to 7 % at 86 degrees, 30 % at 88 degrees (24 % at 550 nm, AOD
0.4), 42 % at 89.5 degrees and 64 % at 89.9 degrees; without aerosol up to 85 % at 89.9 degrees.

*How much pictures change.* Level open ground is lit as before. In a car park (matt asphalt,
paint and walls, sun 33 degrees, clear mid-latitude summer air with gas, five bands from blue
to near infrared) 3 to 21 % of pixels change by more than 0.1 % and at most 0.2 % by more than
1 %; the largest change is 3.9 %, in shade. With snow on the ground of the same scene 77 to 89 %
of pixels change by more than 0.1 %, 2 to 21 % by more than 1 %, shaded pixels by 2.0 to 3.5 %
in the median, and the largest change is 14 %. Other layouts were not rendered; a surface that
sees little but sky may change more.

**What is over 3 % (sky) or 1 % (walls) is the black-ground sky's error, not the bounce's.**
Without gas, the five cases over 3 % at ground 0.6 are sun 60 or 70 degrees at 550 or 670 nm,
where the sky over black ground alone is off by 3.4 to 7.0 % near the horizon; with the bounce
added they are off by 3.0 to 4.7 %. Walls over 1 % (up to 2.2 %) are those states too and
865 nm with sun 70 (black ground: 2.1 to 3.4 %). With gas the black-ground shapes are far less
good to 85 degrees at single points inside bands (up to 64 %; see above for 60 and 80 degrees);
over bright ground the whole sky is now nearer than over black.

*Cost.* The four further bases make the transfer pass of a car park about 6 to 11 % slower in the
Rust loop and about 18 % in the Python loop, a whole preview run about 4 to 7 %; planning (the
solve) is within 2 % of before.

The backend refuses a sun more than 70 degrees from the zenith, so 75 degrees was not run; the
shapes do not depend on the sun. The ground is uniform and endless here: what a real scene's
ground throws back varies across it, and the tables use its mean, as before.

*The step at roughness 0.1.* A lobe below 0.1 looks up the samples and one from 0.1 up the
bins, so the sky that a surface reflects jumps between roughness 0.0999 and 0.1: by -3.4 to
+1.9 % for bare metal and gloss and -2.4 to +0.2 % for a glass pane (sun 35 degrees, AOD 0.1,
450 to 1640 nm, views to 65 degrees).

The sun's disc is not in the sky; the glow around it is, sampled every 3 degrees.

Each shape's samples are 9 kB; a table with ten shapes keeps about 125 kB of them (in
base64), in memory, in the cache and in its content hash. A run's record holds their SHA-256
instead.

**Evidence** (tests in `tests/atmosphere/test_discrete_ordinates.py`).

| comparison | largest difference |
|---|---|
| Chandrasekhar `H` function, thick isotropic layer (arXiv:1611.10197, Tables 2 and 3) | 0.01 % |
| DISORT test problems 1a, 1b, 2a, 2b (**recalled from memory, unverified**) | 0.002 % |
| independent adding-doubling (review), nine cases of §5 made homogeneous | 0.02 % |
| SASKTRAN2 2026.11.0 scalar (MIT, run once, not a dependency), four cases | 0.003 % |

The same nine cases with the layered atmosphere differ from the homogeneous ones by up to 0.4 %
in `L_path` (2.8 % looking towards the sun), 0.4 % in `E_diff` and `t_d` and 1.4 % in `s`. The
single-scattering shortfalls of §5 are reproduced.

**Polarisation** (ignored). SASKTRAN2 with three Stokes components against one, nadir view, sun
30 degrees: scalar `L_path` is 4.5 % low for a molecular atmosphere at 450 nm, 3.3 % low at
450 nm and 2.1 % low at 550 nm with AOD 0.1, 0.7 % low at AOD 0.5; with sun and view at 60
degrees it is 4.0 % low on one side of the principal plane and 1.1 % high on the other. The
aerosol was given no polarising terms of its own. Over a bright surface the relative error in the
at-sensor radiance is smaller.

**Limits.** Zenith angles up to 70 degrees (plane parallel), `|g|` up to 0.95, 250 to 2600 nm.
The adjacency kernel, terrain, sphericity, refraction and gases are not modelled.

**Gas absorption** (`solve_points`, `points.py`). `solve_points(state, geometry, wavelength_nm,
absorption)` takes `absorption[n, layers]`, the gas optical depth of each layer between
`layer_boundaries_m`, top first (the transpose of `GasOpticalDepth.optical_depth`), and returns
per unit solar irradiance, per point: direct transmittances, diffuse irradiance, diffuse upward
transmittance, path radiance, spherical albedo and sky coefficients. Form products per point,
then `cell_mean`. `compute` itself still has no gas absorption.

pydisort takes one wavelength at a time, so each point is solved with 8 streams and multiplied
by the 32/8-stream ratio at anchors: fixed wavelengths a factor 1.2 apart from 250 nm; column
gas depths 0, 0.03, 0.2, 0.8, 2.5, 8 and 30; and three vertical distributions (exponential,
scale heights 8, 4.2 and 1.4 km: 0.22, 0.38 and 0.76 of the depth below 2 km). The ratio is
interpolated linearly in `ln lambda`, `log10` depth and the point's own share below 2 km, and
the point's sky between the anchors' 32-stream skies. The sky shapes are chosen from a fixed
set of anchors, so no point's result depends on which other bands are asked for (up to the
review of WP-1.4k an anchor took the profile of the nearest requested point, and walls were 4
to 22 % low in O2 A on wide grids). Against 32 streams at the same point (688 to 935 nm,
depths 0.5 to 4, scale heights 1.4, 4.2 and 8 km, sun 45 degrees), the diffuse irradiance on
vertical walls relative to the horizontal one is within 3 % facing the sun or sideways and 8.4 %
facing away. Scattering is evaluated at the centre of a point's 1 nm cell, whatever its own
wavelength.

**Beyond the ends of the table.** Band tails may reach up to 25 nm past it. Cells of 1 nm are
added there with the gas cross-sections of the end cell only; solar irradiance and scattering
are the added cell's own. The absorption there is an extrapolation: the run names every band
with more than 1 % of its response there, with the share. The table ends at 2529.5 nm
([building the gas table](gas-table-build.md), "Range"). The one exception is just below 399.5 nm.

**Near ultraviolet, 384.5 to 399.5 nm.** Below a table that starts at or below 399.5 nm, added
cells down to 384.5 nm hold ozone only (the end cell's cross-section), no warning is raised
for them, and the run's provenance says so. Two-way, down and up, sun at 70 degrees (air mass
3.92), on a 10 nm Gaussian band, what this gets wrong is at most about:

| Absorber | Effect | Basis |
|---|---|---|
| O2-O2 collision band, left out | 0.009 % | Calculated from `O2-O2_2024.cia`, US Standard 1976, sea level |
| Ozone, the 399.5 nm value held | 0.02 % | Serdyuchenko cross-sections: 6e-24 to 1.1e-23 cm2 here; whole depth at 500 DU is 1.7e-4 |
| Water, left out | about 0.04 %, an estimate | See below |
| Line absorption by other gases | none | No lines of CO2, CH4, N2O, CO here |

Water is the weakest of these. No line list held here goes below 399 nm. From the lines that
are held, the mean optical depth of 4 cm of water over 10 nm bins from 400 to 440 nm is about
1e-4 (0.04 % two-way), and near-ultraviolet water bands are weaker still towards the blue: the
largest detected near 363 nm is 2.7e-27 cm2 at 0.5 nm resolution (Lampel et al. 2017, Atmos.
Chem. Phys. 17, 1271), 0.14 % if it filled a whole 10 nm band. Measurements at 393 to 397 nm
are reported to agree with HITRAN2020 (Dupre et al. 2005, as cited in Atmos. Meas. Tech. 15,
4463, 2022). The laboratory upper limit, 5e-26 cm2 from 340 to 420 nm (Wilson et al. 2016,
JQSRT 170, 194), would allow 2.6 %, so it does not by itself prove the 0.1 %. These papers
were read on the web as abstracts and summaries.

Below 384.5 nm the warning stays. The O2-O2 band at 380 nm would change a 10 nm band by 0.30 %
two-way and no file holding it reaches a run.

**NO2 is not modelled**, here or anywhere in the table, and near 400 nm it absorbs far more
than the above: with about 6e-19 cm2, a clean column (4e15 cm-2) changes the two-way value by
about 0.9 % and a polluted one (5e16 cm-2) by about 11 % at the same air mass (0.55 % and 7 %
with the sun at 40 degrees). The cross-section and columns are typical values from memory,
not checked against a source.

`points_in_intervals(table, band_supports)` selects the cells a sensor uses.

Measured on the first table of WP-1.9b, since being rebuilt (10,281 points in 2101 cells; standard profile, AOD 0.2, sun 30
degrees, nadir):

| 32 streams at every point, 300 random points | median | 99th percentile | largest |
|---|---|---|---|
| path radiance | 0.01 % | 0.13 % | 0.23 % |
| diffuse irradiance | 0.01 % | 0.09 % | 0.12 % |
| diffuse upward transmittance | 0.01 % | 0.11 % | 0.23 % |
| spherical albedo (small) | 0.09 % | 1.9 % | 2.5 % (absolute 0.0004) |

The table's points were fitted to transmittance only, so whole 1 nm cells were also compared
with line-by-line (same line data, 0.02 cm-1, 16 streams) at 550, 720, 760, 765, 820, 940,
1130, 1400, 1600, 1650, 2000 and 2300 nm: cell means of path radiance, diffuse irradiance and
diffuse transmittance agree to 0.25 % (0.11 % of the value without gas). The exception is
relative only: in the 1400 nm cell, which is opaque, the diffuse light is 90 % off a value that
is zero to six decimals of the clear-sky one.

Time with 4 worker processes, on a loaded Mac (load average 60 to 80, lowest priority): 38 s for
all 10,281 points, 7 s for five visible and near-infrared bands (663 points).

### 7.9 Tables with gas absorption (`gas_tables.py`)

With a gas table (`orss.atmosphere.gas`) the backend solves every representative point of the
cells under the grid, with that point's layer optical depths, and averages only finished
products: `E T`, `E t_d`, the two-way terms, `t_d E` and the coupling terms
`T E_k (s / (1 - s r0))^m`, `m = 1..3`, `r0 = 0.5` (`LineProducts`). Assembly expands the
coupling in `<K_sky,iso> - r0`, whose truncation error is below `(s / (1 - s r0))^3 |r - r0|^3`,
under 0.1 % for `s <= 0.2`. Solar irradiance is constant within a cell. Gas pressures,
temperatures and the heights of water vapour and ozone are those of the document's `profile`
([the gas absorption notes](gas-absorption.md), "Profiles"), and the document's water vapour and ozone
columns, where given, scale it. The adjacent ground's mean transfer is
still a band value: line structure in the *surface* terms is not resolved (surfaces are
smooth in wavelength).

Ozone enters only through the gas table: the Rayleigh depth is molecular scattering and the
aerosol depth is the document's particle depth, so neither holds it. With no `ozone_du` the
profile's column is used (344 DU for US Standard at sea level; 300 DU gives an optical depth of 0.0415 at 603 nm with
the HITRAN-based table). What the table says it does not hold (`absent`) is in the run's
warnings, key notes and provenance.

## References

Only works that I consulted, or whose existence a DOI resolver confirmed, are listed.

* B. A. Bodhaine, N. B. Wood, E. G. Dutton and J. R. Slusser, "On Rayleigh optical depth
  calculations", *J. Atmos. Oceanic Technol.* 16, 1854-1861 (1999).
  doi:10.1175/1520-0426(1999)016<1854:ORODC>2.0.CO;2. Read in full (a PDF copy at
  <https://reef.atmos.colostate.edu/~odell/at721/resources/rayleighOpticalDepth.pdf>):
  Eqs. 2, 4-6, 28-31 and Table 3 used.
* R. G. Grainger, *An Atmospheric Radiative Transfer Primer*, Oxford lecture notes (the author is
  taken from the URL path), chapter 6, "Single Scattering Approximation for a Plane-Parallel
  Atmosphere", Eqs. 6.56-6.77. <https://eodg.atm.ox.ac.uk/user/grainger/research/book/protected/Chapter6.pdf>.
  Read online; Eqs. 6.65, 6.73, 6.76 are the forms in §5.6-5.7.
* I. Reda and A. Andreas, "Solar position algorithm for solar radiation applications", *Solar
  Energy* 76(5), 577-589 (2004), doi:10.1016/j.solener.2003.12.003 (via the module docstring of
  `sun.py`; not re-read here).
* L. G. Henyey and J. L. Greenstein, "Diffuse radiation in the galaxy", *Astrophys. J.* 93,
  70-83 (1941), doi:10.1086/144246. The DOI resolves; the paper was not read.

Not accessed: Hansen and Travis (1974) and Liou's textbook. The single-scattering results
therefore rest on the derivations above, Grainger's notes and the numerical confirmation in the
tests.

## Many views from one solve (ADR-0005)

The solves at a wavelength (or gas point) do not depend on the direction of view: PythonicDISORT
returns a function of `mu`, optical depth and `phi`. `compute_views` evaluates it at the lattice
of `orss.atmosphere.views` (view zenith 0, 5, ..., 75 degrees; relative azimuth
`view - sun` 0, 7.5, 15, 30, ..., 150, 165, 172.5, 180 degrees, the rest following by symmetry about the principal plane)
and returns ordinary tables for the nodes asked for. Irradiances, the sky and the spherical
albedo are shared; path radiance, the upward transmittances and, with gases, the two-way,
adjacency and coupling products differ from node to node.

A node's tables equal those `compute` gives for that view to better than 1e-10 (vectorised
evaluation differs from a single one only in rounding), so a node has its own cache key and never
stands in for a single view. The whole lattice is evaluated whichever nodes are asked for, so a
node's bytes do not depend on the request. Nodes above 70 degrees lie outside the range of the
plane-parallel solution and serve interpolation only. `compute` itself is unchanged.

### Between the nodes

`view_stencil` and `interpolate_tables` use a cubic Hermite in view zenith and relative azimuth,
four nodes each way, with slopes from the parabola through a node and its neighbours (on equal
spacing Catmull-Rom; Keys 1981, IEEE Trans. ASSP 29, 1153), so values pass through the nodes and
the first derivative has no jump. Through nadir the stencil continues at the azimuth 180 degrees
away, and at relative azimuth 0 and 180 it is mirrored. At zenith 0 one
node is used, so nothing depends on the azimuth there. The blended variables are:

* `T_up`: `-mu ln T_up`, the vertical depth, which does not change with view without gas lines;
* path radiance, `t_d`, adjacency and diffuse coupling: the logarithm;
* two-way products and direct coupling: the logarithm of their ratio to `T_up`.

Where a stencil holds a zero the values are blended and kept at zero or more.
`T_up` and `T_up + t_d` stay at most 1; two-way products stay at most their un-attenuated values.
The weights include negative ones, so these bounds are imposed and not automatic.

The atmosphere is plane-parallel and the aerosol phase function Henyey-Greenstein, so there is
no sharp hot spot: the backscatter direction is smooth. With both zeniths at most 70 degrees the
upwelling scattering angle is at least 40 degrees, so the forward peak of the aerosol itself
never enters the path radiance. Surface glint is computed per pixel and is not interpolated.

**Error against `compute`**, path radiance, relative. The largest errors are on the side away from
the sun at large view zenith, with little aerosol, at long wavelengths and a low sun. With the
shipped aerosol types (g up to 0.76; AOD 0.1 and 0.5; sun 65 and 70 degrees; sensor at 3 km and
in space; 450, 865 and 2300 nm; eight views chosen for the worst places):

| view zenith, relative azimuth | 69, 170 | 68, 172.5 | 69, 157 | 69, 8 | 57.5, 172.5 |
|---|---|---|---|---|---|
| percent | 0.07 | 0.05 | 0.17 | 0.06 | 0.01 |

At (69, 170) a lattice without the azimuths at 172.5 and 7.5 is 0.40 percent off (maritime, sun
70, 2300 nm), which is why they are there. On views drawn at random, with a lattice of 15 degrees
throughout (840 comparisons, sun 30 to 70), path radiance was within 0.14 percent, `t_d` 0.05 and
`T_up + t_d` 0.03; those samples missed the worst place. `T_up` and the two-way products are
exact to rounding without gas lines.

With the HITRAN table in O2, water and CO2 bands (two cases, 16 views, a small sample), maximum /
95th percentile: `T_up` 0.04 / 0.004, path radiance 0.13 / 0.12, `t_d` 0.08 / 0.04, two-way direct
0.06 / 0.006, adjacency 0.14 / 0.04, direct coupling 0.39 / 0.03. The total two-way sky term is
within 0.07 percent (independent review). Single sky shapes can be off far more (0.69 percent
seen) while carrying under 0.001 percent of the light.

**Sharp aerosol.** Above `|g|` 0.85 the streams do not resolve the forward peak: interpolation
is off by up to 20 percent at 0.95 and `compute` itself by about 8 percent. `compute_views`
refuses such a state and `compute` says so in its `approximation`. No aerosol type offered
exceeds 0.76.

### Pixel geometry and control points

`orss.render.view_geometry` meets each pixel's ray with a sphere (mean radius 6 371 008.8 m) at
the height of what the pixel sees, and gives the angles from the vertical there, the range and
the pixel's size on the ground. The one sun of the image is seen from each point's own vertical.
The camera's distance is `sqrt((R cos z)^2 + h^2 + 2Rh) - R cos z` where the flat `h / cos z`
differs by more than 0.1 %: a satellite 30 degrees off nadir at 600 km is 1.7 % nearer than on
a flat Earth. Aircraft keep their bytes except at steep views (10 km beyond about 49 degrees,
3 km beyond about 65). Refraction and the scene's own curvature are not
modelled (the ground is the target's tangent plane).

Tables are to be formed at control points of the image at most 1 degree apart in view direction
as seen from the ground, each point from its own vertical (from 35 786 km that angle changes
nine times faster than the angle at the camera), and blended bilinearly between them.
Measured against interpolation at the cell's middle and edge middles
(two atmospheres, sun 30 and 70 degrees, 65 cell centres each, turned at random; 450, 670 and
1650 nm; no gas), maximum / 95th percentile in percent:

| Spacing | path radiance | `T_up` | `t_d` |
|---|---|---|---|
| 1 degree | 0.11 / 0.04 | 0.12 / 0.02 | 0.02 / 0.01 |
| 2 degrees | 0.43 / 0.16 | 0.46 / 0.07 | 0.08 / 0.04 |

The maxima are at view zenith 60 to 70; below 45 degrees 2 degrees of spacing gives 0.18.

### Radiance with each pixel's view

`orss.render.view_assembly` writes a pixel's radiance as `G S + D`. `S` is the light leaving the
pixel, formed with the two-way fields of the centre's view divided by its `T_up`; `D` is the path
radiance plus the light of the surroundings; `G = T_up q`, with `q` the change with the view of the
direct two-way field over `T_up`. Without gas lines the other two-way fields over `T_up` do not
depend on the view either, so this is exact; with gas lines `q` stands for all of them. At each
control point `G` and `D` come from the lattice nodes (`T_up` as a vertical depth, `q` linearly,
`D` in the logarithm), and between control points they are blended bilinearly over the image. The
environment is one for the frame.
Checked on uniform ground seen 35 degrees off nadir
from 120 m, 59 degrees corner to corner, against a solution of the atmosphere at each pixel's own
angles (one view is over 1 percent off there). Without gas lines the worst difference is 0.26
percent. With them the agreement depends on the case: the tests hold 0.5 percent for that frame,
but in a hazy atmosphere with the sun at 70 degrees and a 90 degree field of view it is 0.6 to
1.0 percent at 1470 nm and 0.8 to 1.3 percent at 1350 nm, deep water-vapour bands where next to
no radiance reaches the sensor.
