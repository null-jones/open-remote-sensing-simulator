# Instrument model v0: radiance to digital numbers

Code: `orss.instrument` (`radiance.py`, `noise.py`, `snr.py`, `pipeline.py`, `params.py`, `streams.py`).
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

**Responsivity and photon-weighted integration (WP-1.6b).** The equation is split in two so that
the spatial blur of a later work package can sit between band integration and the radiometric
scale, and so that a user interface can show the sensitivity of each band:

```
P_b = Σ_i q_bi L_i λ_i / (h c)          photon-weighted band integration  [photons s⁻¹ m⁻² sr⁻¹ nm⁻¹]
K_b = t · QE · τ · A · Ω · W_eff,b      per-band responsivity             [electrons per unit P_b]
N_e = K_b · P_b                          (signal_electrons is exactly this product)
```

`band_photon_radiance` computes `P_b`, with `λ/(hc)` **folded once into the weights**
(`photon_band_weights`, shape `(n_bands, n)`, built once per call rather than converting every
block of the cube) and the core's NaN rule (a band is NaN where an input with positive weight is
NaN); `band_responsivity_electrons` returns `K_b`. Radiance must be non-negative: negative
radiance has no photon count and is refused (`InvalidSignalError`), as are infinity, complex
numbers and masked arrays (NaN is the missing-value convention; see section 3b).

## 3. Noise, order of operations

The dark variance of a real sensor has two parts (EMVA Standard 1288 Release 4.0 Linear, section
3.1): `σ_d² = σ_d0² + μ_I t`, a temporal part that does not depend on the exposure time (read noise,
fixed offsets) and a thermal part that grows with it and is Poisson. Only the thermal part is
sampled from a Poisson distribution here. Per pixel and band, in this order:

1. PRNU gain `g` (mean 1, relative std `s_p`, `g = 1 + s_p z`) multiplies the mean signal:
   `S → g S`. Multiplicative because a pixel's responsivity scales the light it collects.
2. Shot noise `N_sig ~ Poisson(g S)`.
3. Dark current `N_dark ~ Poisson(k D)`, `D = dark rate · t`, with the **dark-current
   non-uniformity** factor `k` (mean 1, relative std `s_d`) multiplying the dark rate. `k` is
   log-normal, `k = exp(−σ²/2 + σ z)`, `σ² = ln(1 + s_d²)`: a rate cannot be negative, which a
   Gaussian `1 + s_d z` cannot guarantee; real dark current is right-skewed (hot pixels); and the
   moments are closed-form (`E k^j = exp(σ² j (j−1)/2)`). `s_d` is limited to 2.
4. Saturation: `Q = min(N_sig + N_dark, full well)`. The well holds the collected charge.
5. Read noise `E = Q + σ_read z`, added by the readout chain *after* charge collection, so it can
   take the reading above the full well or below 0.
6. **Offset non-uniformity** `E → E + o` (EMVA's DSNU), `o` Gaussian with std `s_o` electrons. It is
   an electronic fixed offset: added after read noise, not Poisson-sampled, can be negative about
   the bias. There is **no floor anywhere**: the previous model (a Gaussian offset on the mean dark
   electrons, floored at 0 and then Poisson-sampled) conflated the two effects and was wrong in the
   mean and variance (at `D = 2`, `s_o = 6`: dark mean +76%, offset variance −52%).
7. **Bias, gain, quantisation**: `DN = clip(rint(E / gain + bias_dn), 0, 2^bits − 1)`.

**Bias (offset level).** Real converters add a positive offset so that read noise on a dark pixel is
not clipped at DN 0. EMVA 1288 (sections 2.7, 6.5) requires the mean dark value to be high enough
that fewer than about 0.5% of pixels read zero. Without a bias, half of the dark pixels read 0 and
the dark mean is biased high (2.7 e⁻ at the default sensor; 58% zeros at 12 bits). The sensor
document's `detector.bias_dn` defaults (null) to **2 DN**. Choice: for Gaussian noise of `σ_dn` DN a pixel
reads 0 when `E/gain + bias < 0.5`, so 0.5% zeros needs `bias − 0.5 ≥ 2.58 σ_dn`. The default
detector (12 bits, gain 24.4 e⁻/DN, read 10 e⁻) has `σ_dn = 0.41`, so `bias ≥ 1.56`; 2 gives
`(2 − 0.5)/0.41 = 3.7 σ`, 1.3×10⁻⁴ of pixels. A detector with more noise in DN needs a larger bias
(about `0.5 + 2.6 σ_dn`); the document does not adjust it. `DetectorParameters.bias_dn` itself
defaults to 0. `bias_dn` must be below the largest DN; the default resolves to 0 for a 1-bit detector, whose largest DN is 1. The
signal `S` of the budget is the signal above the bias.

Poisson sampling uses `Generator.poisson`: exact multiplication of uniforms below a mean of 10, the
PTRS transformed-rejection algorithm (Hörmann 1993) from 10 up, whose cost does not depend on the
mean; counts are int64, means above 9e18 are refused (a dark rate times integration time above that
is refused when the `DetectorParameters` are built).

The PRNU relative std is limited to 0.1 so that a Gaussian gain is never negative (a 10σ event,
7.6e-24). The detector values `prnu_relative_std`, `drnu_relative_std` and
`offset_nonuniformity_electrons` (sensor document and `DetectorParameters`) describe the maps the
caller builds; they are what the analytic SNR uses.

### 3a. Random streams: bit-identical at any block size (WP-1.6b)

A single sequential `Generator` makes the noise of a pixel depend on how many numbers were drawn
before it, so a cube could only be processed whole (about 48 bytes per output element, 1 TB for
10 000 × 10 000 × 200) and threads sharing one generator gave non-reproducible output. Every random
quantity is now drawn from a stream **derived from the caller's seed and the detector row alone**:

```
root   = SeedSequence(seed)                  # int, sequence of ints, or a SeedSequence (used as is)
stream = Generator(PCG64(SeedSequence(entropy=root.entropy,
                                       spawn_key=root.spawn_key + key,
                                       pool_size=root.pool_size)))

frame noise, shot   key = (FRAME=4, frame, row, SHOT=0)    Poisson on the signal
frame noise, dark   key = (FRAME=4, frame, row, DARK=1)    Poisson on the dark mean
frame noise, read   key = (FRAME=4, frame, row, READ=2)    standard normal
PRNU map            key = (PRNU=1, row)                    standard normal
dark-current map    key = (DRNU=2, row)                    standard normal
offset map          key = (OFFSET=3, row)                  standard normal
```

`row` is the **absolute** detector row (axis 0 of the cube; a 1-D array is one row) and `frame` the
exposure number (default 0); each stream draws its row's values in C order over `(columns,
n_bands)`. Properties:

* The value in a row depends only on the seed, the frame, the row and that row's inputs. Any split
  into blocks (1 row, a few rows, the whole image), any order of the blocks and any number of
  threads give **bit-identical** results (`tests/instrument/test_streaming.py`).
* No global counter: `SeedSequence.spawn` is not used (it hands out children in call order, which
  would make the result depend on the order of the blocks), so spawning from the seed elsewhere
  does not change the output. The stream tag separates the three maps and the frames, so one seed
  may safely feed all of them; they are independent, not copies.
* Noise of different frames is independent (the frame is in the key). Different seeds give
  independent streams as usual.
* **Not pixel-addressable.** A Poisson draw consumes a number of uniforms that depends on its
  mean, so changing the signal of one pixel changes the noise realisation of the *later elements
  of the same row*. Other rows are untouched. (The distribution is unchanged; this matters only
  for bitwise comparisons, e.g. a masked pixel in `test_nodata.py`.)
* Cost: three stream creations per row (about 11 µs each) and three generator calls: about
  0.1 ms per row, negligible beside the draws of a row of hundreds of pixels and bands. Lay
  signals out with the detector row first.

**Fixed-pattern maps** use the same scheme (`FixedPatternMap`, `make_*_map`): a block of rows can be
generated alone and equals the same rows of the whole map, so a map never has to exist whole.
`make_prnu_map(shape, relative_std=, seed=)` returns the whole map; `prnu_pattern(row_shape, ...)`
returns a lazily generated `FixedPatternMap` whose `.block(row_start, n_rows)` generates a block;
both are accepted wherever a map array is (`detect_block`, `simulate_dn`). **Storage is float32**
by default: the value is computed in float64 and rounded once, so its relative error is at most
2⁻²⁴ = 6e-8, against a pattern spread of at least 1e-3 (PRNU) and a map mean of 1; `dtype=np.float64`
is available. A 1-D map shape is one row (broadcast over the image). NaN, infinity and negative
values are refused in PRNU gains and dark factors (offsets may be negative).

**Streaming.** `simulate_dn_block(radiance_block, ..., row_start)` simulates a tile (what the render
backend calls); `simulate_dn` walks the cube in blocks of at most `max_chunk_bytes` of radiance (never
less than one row), doing band integration and noise per block and writing into a preallocated
output. Peak memory beyond the output (3 bytes per element: DN plus a validity mask) and any
whole-array maps passed in is at most `(1 + 8 n_bands/n_wavelengths) × block + 256 KiB`, with `block`
the float64 radiance bytes of one block: measured 1.2–1.6 blocks (the float64 copy of the block, the
band integral, the noise arrays of the block). It does not grow with the cube
(`test_peak_memory_is_a_small_multiple_of_one_block_whatever_the_cube_size`).

**Size guard.** `simulate_dn`, `detect_block`, `simulate_dn_block`, the map builders and
`FixedPatternMap.block` refuse, before allocating, an output above `max_output_bytes` (default
8 GiB, as `BandSet.apply`) with `InstrumentOutputTooLargeError` naming the size and the limit.

**Thread safety.** Every public function is pure: it reads its arguments, creates its generators
inside the call and shares no state, so any may be called from several threads at once; arrays
passed in are never modified. Output arrays passed as `out_dn`/`out_valid` must not be shared
between concurrent calls.

### 3b. No-data pixels (WP-1.6b)

NaN radiance (the missing-value convention) marks the pixel and band invalid (NaN propagates through
the band integral only to the bands that use the wavelength); so does `valid=False` in a mask
given per pixel or per pixel and band. **Decision: the DN of an invalid element is `NO_DATA_DN = 0`
and the boolean mask is returned beside the DN (`DnResult.dn`, `.valid`).** Not the largest code,
because that is what a saturated pixel reads, so missing data would look like the brightest data;
and the mask, not `dn == 0`, is authoritative, because a valid dark pixel can also read 0 on a
detector with no bias. An invalid element is simulated as a signal of 0 and then overwritten, so the
streams of other rows do not move. `invalid="raise"` (strict) raises `InvalidSignalError` naming
the number of invalid elements; `detect` is strict. Infinity and negative values are errors, never
no-data.

**Rounding rule: round half to even (`numpy.rint`).** Round-to-nearest has zero mean error and error
variance Δ²/12; `floor` would add a −Δ/2 bias to every reading. Ties go to even so that exact halves
(common with integer gains) add no bias either. Default gain is `full well / (2^bits − 1)`, so a
full well is the largest DN; a smaller gain makes the DN clip before the well is full.

**One gain field.** `DetectorParameters.gain_electrons_per_dn` is the only gain name and always
holds the resolved float (`default_gain_electrons_per_dn(full_well, bits)` when none is given, as in
the sensor document). The default rule and the largest code (`max_dn_for_bit_depth`) are computed in
one place in the package (`params.py`); the sensor-document models (`spec/`, which must import
without this package) state the same rule in their field description and evaluate `2**bit_depth - 1`
inline, and `test_package_api.py` checks that the two agree for bit depths 1 to 32.

## 4. Analytic SNR

```
var_temporal = S + D + σ_read² + gain²/12                               [e⁻²]
var_spatial  = (s_p S)² + (s_d D)² + s_o²
SNR_temporal = S / sqrt(var_temporal)
SNR_total    = S / sqrt(var_temporal + var_spatial)
NEΔL = L_mean / SNR      [W m⁻² sr⁻¹ nm⁻¹]
```

Following EMVA 1288 the **temporal SNR** counts only noise that changes frame to frame; the **total
SNR** adds the fixed-pattern (spatial) noise, the pixel-to-pixel scatter inside one frame.
`analytic_snr(..., include_fixed_pattern=False)` makes `result.snr` the temporal one; both are
always in the result. The spatial terms are exactly what the simulation does: PRNU multiplies the
signal before its Poisson draw (pixel variance `S + (s_p S)²`), the dark factor multiplies the dark
mean (`D + (s_d D)²`), the offset is added unsampled. `gain²/12` is the variance of a uniform
rounding error (Sheppard 1898). `NEΔL` holds the spectral shape of the scene fixed. In DN the
variance is `var/gain²`.

**Flags.** `saturated`: `S + D + 3σ ≥ min(full well, gain · (max_dn − bias_dn + 0.5))`, the largest
charge the well holds and the converter can represent (with an explicit gain the DN range can clip
first: 8 bits at 100 e⁻/DN is full scale at 25.5 ke⁻); the 3σ margin exists because the clip
removes the upper tail before the mean reaches the limit (at 99.5 ke⁻ of a 100 ke⁻ well the
variance is already 10% low). The SNRs are NaN there.
`approximations_valid` is False where the Gaussian-plus-uniform-rounding model fails: noise before
quantisation `sqrt(var − gain²/12)` below 0.5 DN (EMVA Annex C.4), or the reading within 3σ of the
DN 0 clip (`bias·gain + S + D − gain/2 < 3σ`). Example: the default sensor's dark pixel has 0.41 DN
of noise, and the exact variance of a rounded Gaussian is 11% below `σ² + 1/12` when the mean sits
on an integer DN (and 11% above on a half-integer): the budget is flagged.

## 5. Not modelled, and how large each omission is

Sizes are the scientific reviewer's figures or labelled estimates.

| Omission | Size | Source |
|---|---|---|
| cos⁴ fall-off off axis | 0.985 at 5°, 0.94 at 10°, 0.78 at 20° half-field | cos⁴θ, closed form |
| Central obscuration (reflective telescopes) | typically 9–16% of the area | estimate; ratio of obscuration to pupil diameter of 0.3–0.4 |
| Band shape (Gaussian vs flat-top of equal FWHM) | +6.4% signal; +3% SNR in the HYPSO-1 check | closed form, `test_real_sensor.py` |
| Grating obliquity | about 0.98 (cos 10.4° = 0.984 for HYPSO-1) | Grøtte et al. 2021 |
| One scalar QE and transmission for all bands | largest omission for multispectral sensors: silicon QE falls several-fold from about 600 to 950 nm | e.g. manufacturer curves; estimate |
| Stray light, ghosts | a few percent | estimate |
| Polarisation sensitivity | a few percent | estimate |

Also not modelled: spatial effects (PSF, smile, keystone, pushbroom); non-linearity; blooming and
charge transfer; 1/f and reset noise; dark-current temperature dependence; ADC differential
non-linearity; pixel-to-pixel crosstalk; off-nadir change of pixel footprint (the sensor document's
Ω is the optics' IFOV).

**Fields still missing from the sensor document for real sensors (future work):** spectral QE and
spectral transmission curves; tabulated band responses; per-band integration time; time-delay
integration and binning; central obscuration; spectrometer slit and dispersion; per-band full well,
read noise and gain.

## 6. Validation against a real sensor

`tests/instrument/test_real_sensor.py` builds HYPSO-1 (Grøtte et al. 2021, doi:10.1109/TGRS.2021.3080175;
parameters also at eoportal.org/satellite-missions/hypso) from a sensor document and reproduces the
paper's design SNR of about 133 at L = 0.042 W m⁻² sr⁻¹ nm⁻¹ within 1%, and the full-well SNR of
181.6. This is the mission's design-model prediction, not an on-orbit measurement. Assumptions:
500 nm, cos β folded into the transmission (0.8³ × 0.73 × 0.984 = 0.3677), an order-8
super-Gaussian band of equivalent width 3.33 nm.

## References

- J. R. Janesick, *Photon Transfer* (SPIE Press, 2007).
- J. R. Schott, *Remote Sensing: The Image Chain Approach*, 2nd ed. (2007).
- EMVA Standard 1288, Release 4.0 Linear (2021), sections 2.7, 3.1, 6.5 and Annex C.4.
- W. F. Sheppard (1898), Proc. London Math. Soc. 29, 353.
- W. Hörmann (1993), "The transformed rejection method for generating Poisson random variables", Insurance: Mathematics and Economics 12, 39.
