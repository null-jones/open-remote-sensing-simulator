# Atmosphere: conventions, tables and the analytic backend

Code: `src/orss/atmosphere/` (`solar_position.py`, `solar_irradiance.py`, `model.py`,
`analytic.py`). Decision record: [ADR-0001](../adr/0001-render-decomposition.md).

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

## 2. Solar position (`solar_position.py`)

The Sun's geometric zenith, azimuth and the Earth-Sun distance come from the NREL Solar Position
Algorithm of Reda and Andreas (2004), implemented from the published equations and tables. The
module states an accuracy of ±0.0003° for the years −2000 to 6000 and enforces years 1 to 6000;
the default ΔT is a constant 69 s, which the module estimates is adequate at the 0.01° level for
2000-2050. No refraction correction is applied (consistent with §1). Read the module docstring
for the details; this page does not restate them.

**Input ranges and errors.** `height_m` is the height of an *observer* and is limited to
[-500, 100 000] m: the lower end is just below the Dead Sea shore (-430 m, the lowest exposed
land), the upper end is beyond any aircraft or balloon sensor (the balloon record is about
53 km). A satellite's position is not an observer height for the parallax correction (Eqs.
34-36), so use the sub-satellite point instead. `delta_t_s` is limited to |ΔT| ≤ 86 400 s: the
long-term parabola ΔT = −20 + 32 u² s (u in centuries from 1820; Morrison and Stephenson 2004, quoted from memory and not checked against the paper here)
gives about 1.1e4 s at year 1 and 5.6e4 s at year 6000, the ends of the accepted years, so one
day covers them with margin and refuses unit mistakes. Booleans, strings, `None` and complex
numbers are refused for every numeric argument (numpy would convert `True` and `"1.5"`
silently); arguments that do not broadcast raise `InputShapeError` naming the shapes;
`numpy.datetime64` times are refused with their own message (they carry no timezone). At the
zenith and nadir the azimuth is exactly 0.0, whatever the signs of the zero horizontal
components; `angles_from_vector` rescales by a power of two before taking norms, so vectors
near the float maximum give no overflow warning. All of these raise subclasses of
`SolarPositionError`. The azimuth of `solar_position` needs no wrap guard: `degrees(γ) + 180`
with γ from `atan2` lies in [0, 360] exactly, so the modulo cannot round up to 360.0.

## 3. Solar irradiance (`solar_irradiance.py`)

`E0(λ)` is the extraterrestrial spectral irradiance on a plane normal to the beam. Two sources:
`synthetic_solar_irradiance` (a 5772 K Planck shape scaled to a stated total solar irradiance,
default 1361 W m⁻²; no Fraunhofer lines, up to tens of percent from the measured spectrum at
single wavelengths) and a loader for a user-supplied measured spectrum. No measured spectrum is
bundled. Irradiance scales as `1/d²` with `d` the Earth-Sun distance in AU. A `SolarSpectrum` is
**always the spectrum at 1 AU** (the three constructors take no distance); only the atmosphere
backends divide it by `d²`, once.

`SolarSpectrum.on_grid(grid)` brings it onto a grid. Each grid point owns a full bin, its edges
at the midpoints to its neighbours (symmetric about the point at the two ends); the value is the
exact average over that bin of the source's piecewise-linear interpolant. It is the bin average
where the source is finer than the grid and tends to the interpolated value where it is coarser,
with no switch between methods, and a value depends only on the source and its own bin. The
source must cover every bin, including half a step beyond each end, else
`InvalidSolarSpectrumError` names the range needed; a spectrum already on the grid is returned
unchanged.

## 4. The table data model and the assembly equation

ADR-0001 assembles the at-sensor signal in band `b` outside the renderer:

```
S_b = ∫ SRF_b(λ) · [ L_path(λ) + T_up(λ) · ( E_dir(λ)·K_dir(λ) + Σ_j E_sky,j(λ)·K_sky,j(λ) ) ] dλ
```

`AtmosphereTables` holds the atmosphere's side of this equation on one `SpectralGrid`:

| Field | Symbol in the equation | Meaning |
|---|---|---|
| `solar_irradiance_toa_w_m2_nm` | | `E0(λ)` at the actual Earth-Sun distance (bound for `E_dir`) |
| `direct_irradiance_normal_w_m2_nm` | `E_dir` | direct beam at the surface on a plane normal to the beam |
| `sky_bases`, `sky_radiance_coeff_w_m2_sr_nm` | `E_sky,j` | the sky as `L_sky(λ, ω) = Σ_j coeff_j(λ) basis_j(ω)`; the coefficient times the basis's `horizontal_irradiance_factor` is the sky's horizontal irradiance |
| `transmittance_up` | `T_up` | direct transmittance from surface to sensor along the view path |
| `transmittance_up_diffuse` | `t_d` | diffuse upward transmittance for the view geometry (ADR-0001, Amendment 1); `T_up + t_d <= 1` |
| `path_radiance_w_m2_sr_nm` | `L_path` | radiance scattered into the view direction without touching the surface |
| `spherical_albedo` | | `s`, for the surface-atmosphere multiple-reflection factor `1 / (1 - ρ s)` (not in the equation above, which is first order in the surface) |
| `two_way_direct_w_m2_nm`, `two_way_sky_w_m2_sr_nm` | `T_up·E_dir`, `T_up·E_sky,j` | the products formed by the backend |
| `solar_label`, `solar_is_synthetic`, `approximation` | | which solar spectrum and which method produced the tables, for provenance |

The assembly equation above is first order in the surface; ADR-0001 Amendment 1 adds `t_d` and
the coupling through the spherical albedo. The geometry carries the sensor position
(`sensor_altitude_m`, `None` for a sensor above the atmosphere, the only case the current
backends support). A sky basis is identified by its name and spec and must be reproducible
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

## 5. The analytic backend (`analytic.py`)

A deliberately simple model for tests, previews and the first validation suite: one homogeneous,
plane-parallel, non-absorbing-by-gas layer containing molecules (Rayleigh) and aerosol, treated in
the **single-scattering approximation** (light is scattered at most once). It has no gas
absorption. Section 5.10 lists what it omits and §5.9 the validity limits.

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
  is 0.7 % above it at 1500 nm, 3 % at 2000 nm and 8.5 % at 2500 nm. This is an own calculation;
  Peck and Reeder's stated wavelength range was not checked. It is harmless because the optical
  depth is tiny there: the fit gives `τ_R = 2.4×10⁻⁴` at 2500 nm (1013.25 hPa), so the 8.5 %
  overestimate is an absolute error of 2×10⁻⁵, far below the aerosol term. Wavelengths outside
  250-2600 nm are refused.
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
Rayleigh:            P_R(Θ)  = (3/4)(1 + cos²Θ)
Henyey-Greenstein:   P_HG(Θ) = (1 − g²) / (1 + g² − 2 g cos Θ)^(3/2),    <cos Θ> = g
layer:               P = (τ_R P_R + ω_a τ_a P_HG) / τ_s       (P_R where τ_s = 0)
```

and `ω P = (τ_R P_R + ω_a τ_a P_HG) / τ` is the combination that appears in every formula below.
The tests verify normalisation and `<cos Θ> = g` by quadrature for `g ∈ {−0.5, 0, 0.3, 0.7,
0.9}`. The Rayleigh function ignores the depolarisation of air (about 1 % in shape); the
depolarisation factor is included in the cross-section (§5.1). The Henyey-Greenstein shape has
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
(1/2π) ∫ P_R dφ  = (3/4)(1 + A² + B²/2)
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
infrared) and towards `μ_d = μ0` (the forward peak of the aerosol phase function). The result
was converged to about 10⁻¹² relative against a much finer rule for `|g| ≤ 0.99` in
development checks; the tests assert 10⁻⁶ for `|g| ≤ 0.95` and 10⁻⁷ against an independent
two-dimensional grid integral.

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
this limit, and the quadrature against an independent three-fold integral to 10⁻⁷.

**Confidence.** The derivation is mine and I have not checked the expression against a
published value or a multiple-scattering code. It is exact *within* single scattering, but
single scattering is a poor approximation for the albedo of any layer thick enough to matter:
multiple scattering is omitted (the doubly scattered flux is about 20 % of the single-scattered
flux at `τ = 0.2`, §5.10). It only matters for a bright surface, where the coupling is
`1/(1 − ρ s)`: at `τ = 0.35`, `s ≈ 0.11` (450 nm in the reference case) and a surface of
reflectance 0.5 changes the signal by about 6 %, so an error of 20 % in `s` is about a 1 % error in
the signal. Use a multiple-scattering backend when that matters.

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
   multiply-scattered share is not small there (§5.10: the doubly scattered flux is 55 % of the
   single-scattered flux for an overhead sun at `τ = 1`). Treat results near the limit as
   previews.
3. **Wavelengths outside 250-2600 nm** (the range of the Rayleigh fit and its harmless
   extrapolation, §5.1).

No warnings are issued. The solar spectrum must cover every bin of the grid (`InvalidSolarSpectrumError`, as for
`NoAtmosphereBackend`), and a geometry with a finite `sensor_altitude_m` is refused
(`OutsideAnalyticValidityError`).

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
  flux up)`. For a pure Rayleigh atmosphere at 1013.25 hPa and 450 nm (`τ_R = 0.221`) and 550 nm
  (`τ_R = 0.097`), the doubly scattered flux as a fraction of the singly scattered flux is
  24 % and 14 % for an overhead sun, 26 % and 15 % at 30°, 28 % and 16 % at 60°. At `τ = 0.2`,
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
  brighter horizon).
* **Adjacency effect and surface coupling.** Only the single-scattering albedo `s` of §5.8
  couples the surface and the atmosphere; there is no adjacency (blurring of the surface
  signal by scattering between neighbouring pixels).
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
| 450 | 0.221106 | 0.129806 | 1.729736 | 1.153465 | 0.704046 | 2.939436e-02 | 0.2187570 | 0.110883 |
| 550 | 0.097065 | 0.100000 | 1.748291 | 1.392481 | 0.821137 | 1.567805e-02 | 0.1699808 | 0.072517 |
| 865 | 0.015490 | 0.055507 | 0.9919065 | 0.9138337 | 0.931465 | 1.931079e-03 | 0.0487778 | 0.026531 |
| 1610 | 0.001290 | 0.024751 | 0.2019797 | 0.1959967 | 0.974295 | 6.865214e-05 | 0.00422211 | 0.009300 |
| 2200 | 0.000383 | 0.016494 | 0.07458258 | 0.07314322 | 0.983265 | 1.341263e-05 | 0.00103704 | 0.006114 |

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
  `solar_position.py`; not re-read here).
* L. G. Henyey and J. L. Greenstein, "Diffuse radiation in the galaxy", *Astrophys. J.* 93,
  70-83 (1941), doi:10.1086/144246. The DOI resolves; the paper was not read.

Not accessed: Hansen and Travis (1974) and Liou's textbook. The single-scattering results
therefore rest on the derivations above, Grainger's notes and the numerical confirmation in the
tests.
