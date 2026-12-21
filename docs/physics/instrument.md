# Instrument model v0: radiance to digital numbers

Code: `orss.instrument` (`radiance.py`, `noise.py`, `snr.py`, `pipeline.py`, `params.py`).
Spatial effects (point spread function, smile, keystone, pushbroom geometry) are not modelled.

## 1. Band radiance

With a band response `R(λ)` (normalised as below),

```
L_mean = ∫ R L dλ / ∫ R dλ          [W m⁻² sr⁻¹ nm⁻¹]   (core BandSet.apply)
L_int  = ∫ R L dλ = L_mean · W_eff   [W m⁻² sr⁻¹],  W_eff = coverage · equivalent width [nm]
```

`R` is **peak-normalised (max R = 1)**. The core's `BandSet` weights are normalised to unit sum
(they are `R / ∫R`), which is right for an average but discards the scale; the electron equation
needs the scale of `R`, because the detector collects `∫ R L λ/(hc) dλ`, which grows with the band
width. With `R` peak-normalised the quantum efficiency `QE` is the band's peak value and
`∫ R dλ` is the equivalent width `W_eff` (`BandSet.equivalent_width_nm`, times `coverage` for the
part inside the grid). Normalising `R` to unit area would silently drop `W_eff`.

The `BandSet` constructor applies the core's resolution and coverage guard; a grid too coarse for
a band is refused (`ResponseUndersampledError`), so no band is integrated on a grid that failed it.

## 2. Radiance to electrons

Photons arriving in a pixel during `t` from a uniform extended source of radiance `L`:
`dΦ = L · A · Ω · t · (λ/hc) dλ` photons (energy `L A Ω t dλ` joules, `hc/λ` per photon), where `A`
is the entrance-pupil area and `Ω` the pixel's solid angle seen from the aperture. Detected
electrons, with optics transmission `τ`:

```
N_e = t · QE · τ · A · Ω · ∫ R(λ) L(λ) λ/(h c) dλ        (λ in m, dλ in nm, L per nm)
    = t QE τ A Ω · W_eff · Σ_i q_i L_i λ_i /(h c)
```

`A = π (D/2)²`. `Ω = (p/f)²` for a framing camera (pixel pitch `p`, focal length `f`); `Ω = (GSD/H)²`
for a GSD camera at nadir (altitude `H`). Both are the pixel's instantaneous field of view and do not
depend on the view zenith. Consistency check: the familiar image-plane irradiance
`E = L τ π /(4 N²)` times pixel area `p²` equals `L τ A Ω` for `A = π D²/4`, `Ω = p²/f²`, `N = f/D`.

**Assumptions.** On-axis; small-angle field of view (`Ω` is the solid angle of a small square);
no cos⁴ fall-off, vignetting or stray light; radiance uniform across the pixel's field of view;
QE and transmission flat across each band (`R` carries all spectral shape); no polarisation
sensitivity; no transmission of the atmosphere between target and sensor beyond what is in `L`.

Units: `t` s, `A` m², `Ω` sr, `L` W m⁻² sr⁻¹ nm⁻¹, `λ/(hc)` photons J⁻¹ (λ in m), `dλ` nm:
`s · m² · sr · W m⁻² sr⁻¹ nm⁻¹ · nm · photons J⁻¹ = photons`.

## 3. Noise, order of operations

1. PRNU gain `g` (mean 1, relative std `s`, `g = 1 + s z`) multiplies the mean signal:
   `S → g S`. It is multiplicative because a pixel's responsivity scales the light it collects.
2. Shot noise `N_sig ~ Poisson(g S)`.
3. Dark current `N_dark ~ Poisson(max(D + d, 0))`, `D = dark rate · t`, `d` the DSNU offset
   (std in electrons, additive on the mean dark signal, so it also gets Poisson noise).
4. Saturation: `Q = min(N_sig + N_dark, full well)`. The well holds the collected charge.
5. Read noise `E = Q + σ_read z`: added by the readout chain *after* charge collection, so it can
   take the reading above the full well or below 0.
6. `DN = clip(rint(E / gain), 0, 2^bits − 1)`.

Poisson sampling uses `Generator.poisson`: exact multiplication of uniforms below a mean of 10, the
PTRS transformed-rejection algorithm (Hörmann 1993) from 10 up, whose cost does not depend on the
mean; counts are int64, means above 9e18 are refused. All draws come from the caller's generator in
the order signal, dark, read, each over the whole array in C order.

Fixed-pattern maps are generated once from their own generators (`make_prnu_map`, `make_dsnu_map`),
independent of the frame generator, and passed to each frame. The PRNU relative std is limited to
0.1 so that a Gaussian gain is never negative (a 10σ event, 7.6e-24).

**Rounding rule: round half to even (`numpy.rint`).** Round-to-nearest has zero mean error and error
variance Δ²/12; `floor` would add a −Δ/2 bias to every reading. Ties go to even so that exact halves
(common with integer gains) add no bias either. The sensor document has no bias level: a negative
reading clips to DN 0, which biases very dark pixels upward when `σ_read` is not much smaller than
the mean; the analytic SNR assumes no such clipping. Default gain is `full well / (2^bits − 1)`, so
a full well is the largest DN; a smaller gain makes the DN clip before the well is full.

## 4. Analytic SNR

```
var = S + D + σ_read² + gain²/12 + (s_prnu S)² + s_dsnu²        [e⁻²]
SNR = S / sqrt(var),     NEΔL = L_mean / SNR      [W m⁻² sr⁻¹ nm⁻¹]
```

`gain²/12` is the variance of a uniform rounding error of width `gain` electrons (Sheppard 1898;
valid when the pre-quantisation noise is at least about half a DN). Fixed-pattern terms are
pixel-to-pixel (spatial) noise in one frame and are zero unless requested. `NEΔL` holds the spectral
shape of the scene fixed, so the signal is proportional to `L_mean`. Bands with `S + D` at or above
the full well are flagged and their SNR is NaN. In DN the variance is `var/gain²` (the 1/12 is
already inside `var` as `gain²/12`).

## 5. Not modelled

Spatial effects (PSF, smile, keystone, pushbroom); non-flat QE; bias/offset level; non-linearity;
blooming and charge transfer; 1/f and reset noise; dark-current temperature dependence; ADC
differential non-linearity; pixel-to-pixel crosstalk; cos⁴ fall-off; stray light; off-nadir change of
pixel footprint (the sensor document's Ω is the optics' IFOV). The sensor document has no fields for
PRNU and DSNU; they are explicit function arguments with default 0 (no fixed pattern).

## References

- J. R. Janesick, *Photon Transfer* (SPIE Press, 2007).
- J. R. Schott, *Remote Sensing: The Image Chain Approach*, 2nd ed. (2007).
- W. F. Sheppard (1898), Proc. London Math. Soc. 29, 353.
- W. Hörmann (1993), "The transformed rejection method for generating Poisson random variables", Insurance: Mathematics and Economics 12, 39.
