# Instrument model v0: radiance to digital numbers

Code: `orss.instrument` (`radiance.py`, `noise.py`, `snr.py`, `ratio.py`, `pipeline.py`, `params.py`, `streams.py`, `_defaults.py`).
Smile, keystone and pushbroom geometry are not modelled; the spatial blur is section 7.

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
7. **Bias, gain, quantisation**: `DN = clip(rint(E / gain + bias_dn), lo, 2^bits − 1)`, with `lo = 1` by default (DN 0 is reserved for no-data, section 3b) and `lo = 0` with `reserve_zero=False`.

**Bias (offset level).** Real converters add a positive offset so that read noise on a dark pixel is
not clipped at DN 0. EMVA 1288 (sections 2.7, 6.5) requires the mean dark value to be high enough
that fewer than about 0.5% of pixels read zero. A dark pixel reads 0 when `E/gain + bias < 0.5`
(rounding), so for dark noise `σ_dn` DN the bias must be `0.5 + k σ_dn` for a margin of `k`
standard deviations. **Rule (WP-1.6c)**, used when `bias_dn` is not given (sensor document
`detector.bias_dn: null`, `DetectorParameters(bias_dn=None)`; `default_bias_dn` in `_defaults.py` is
the one implementation both use):

```
σ_dark  = sqrt(σ_read² + D + s_o² + (s_d D)²)        [e⁻]  read, Poisson dark, offset and dark-current non-uniformity
bias_dn = min( max( ceil(0.5 + 3 σ_dark / gain), 2 ), 2^bits − 2 )     [DN, a whole number]
```

`k = 3` leaves at most 0.13% of a Gaussian dark pixel below the clip (fewer for the right-skewed
dark counts), inside the EMVA 0.5%; the floor of 2 is the earlier default; the cap keeps `bias_dn`
below the largest code (a 1-bit detector gets 0). The earlier fixed 2 DN clipped 0.0%, 18% and 41%
of dark pixels at 12, 14 and 16 bits, because the noise in DN grows as the gain `full well /
(2^bits − 1)` falls (default detector: read 10 e⁻, dark 0.01 e⁻, 100 ke⁻ well): with the rule the bias
is 2, 6 and 21 DN and the fractions of dark pixels at DN 0 are 1.2e-4, 4.0e-4 and 8.7e-4 (4e6
pixels each; `test_wp16c_final_fixes.py` asserts below 0.5%). **Effect on existing documents: a sensor document without `bias_dn`
now gets a larger bias above 12 bits (for example 22 DN instead of 2 at 16 bits and the default
detector with 10 e⁻ dark), so the DN of existing documents change.** An explicit `bias_dn` is never
changed. `bias_dn` must be below the largest DN. The signal `S` of the budget is the signal above
the bias.

Poisson sampling uses `Generator.poisson`: exact multiplication of uniforms below a mean of 10, the
PTRS transformed-rejection algorithm (Hörmann 1993) from 10 up, whose cost does not depend on the
mean; counts are int64, means above 9e18 are refused (a dark rate times integration time above that
is refused when the `DetectorParameters` are built).

The PRNU relative std is limited to 0.1 so that a Gaussian gain is never negative (a 10σ event,
7.6e-24). The detector values `prnu_relative_std`, `drnu_relative_std` and
`offset_nonuniformity_electrons` (sensor document and `DetectorParameters`) describe the maps of the
sensor; the analytic SNR uses them. A call of `detect` or `simulate_dn` applies only the maps it is
given. A run gives it those of `detector_pattern`: drawn from `pattern_seed`, never from the run's
seed, one row of the detector for a camera given by GSD and swath (a pushbroom) and one value per
pixel for a framing camera. A band with its own, coarser pixels has its pattern on those pixels.

### 3a. Random streams: bit-identical at any tile size (WP-1.6b, WP-1.6c)

A single sequential `Generator` makes the noise of a pixel depend on how many numbers were drawn
before it, so a cube could only be processed whole (about 48 bytes per output element, 1 TB for
10 000 × 10 000 × 200) and threads sharing one generator gave non-reproducible output. Every random
quantity is now drawn from a stream **derived from the caller's seed, the frame, the detector row and
the column group**:

```
root    = SeedSequence(seed)                 # int, sequence of ints, or a SeedSequence (used as is)
words   = entropy words of root, then their number          # [5] -> [5, 1];  [5, 0] -> [5, 0, 2]
stream  = Generator(PCG64(SeedSequence(entropy=words,
                                        spawn_key=root.spawn_key + (DOMAIN, *key),
                                        pool_size=root.pool_size)))

DOMAIN = 0x4F525353_494E5354  ("ORSS" "INST")

frame noise, shot   key = (4, frame, row, group, 0)    Poisson on the signal
frame noise, dark   key = (4, frame, row, group, 1)    Poisson on the dark mean
frame noise, read   key = (4, frame, row, group, 2)    standard normal
noise by ratio      key = (5, frame, row, group, 0 | 2)  Poisson, standard normal (section 3d)
PRNU map            key = (1, row, group)              standard normal
dark-current map    key = (2, row, group)              standard normal
offset map          key = (3, row, group)              standard normal
```

`row` is the **absolute** detector row (axis 0 of the cube; a 1-D array is one row of columns),
`group = column // 256` the **absolute** column group (axis 1 is the column axis; the width of 256
pixels is the module constant `COLUMN_GROUP_WIDTH`) and `frame` the exposure number (default 0).
Each stream draws the values of its row and group in C order over `(columns in the group, bands)`,
so a group is drawn whole, bands included, in a fixed order. **Why 256:** the three streams of a
row and group cost about 50 µs to create, a fixed cost per group; a row of 256 pixels with 10 bands
takes 0.30 ms, so the set-up is 17% of it (1% with 200 bands); groups of 16 pixels would spend three
quarters of the time on set-up at 10 bands; 256 is also a common tile width.

**Reserved top-level domains.** The first element of every key is a 64-bit domain constant (the
ASCII bytes of `ORSS` and a four-letter package tag), so that nothing that `SeedSequence.spawn`
produces can equal it (spawn builds keys from the counters 0, 1, 2, …: reaching `0x494E5354` takes
1.2 billion children at one level) and so that stages that share the run seed (one integer in the
provenance) are independent. Other packages take their own constant and list it here:

| Domain constant | Package | Tags below it |
|---|---|---|
| `0x4F525353_494E5354` (`ORSSINST`) | `orss.instrument` | 1 PRNU map, 2 dark-current map, 3 offset map, 4 frame noise, 5 noise by ratio |
| (next package adds its row) | | |

**Sequence seeds.** NumPy pads the entropy of a seed with zeros, so `5`, `[5, 0]` and `[5, 0, 0, 0]`
would be one seed. The number of entropy words is appended to the entropy (it is at least 1, so the
last word is never 0): `5`, `[5, 0]` and `[5, 0, 0, 0]` are three different seeds, and `5`, `[5]` and
`SeedSequence(5)` remain one.

Properties:

* The value in a row and group depends only on the seed, the frame, the row, the group and that
  row's inputs. Any split into **tiles whose first column is a multiple of 256** (whole rows,
  groups, any block of rows), any order and any number of threads give **bit-identical** results
  (`tests/instrument/test_streaming.py`, `test_wp16c_final_fixes.py`). A tile starting inside a
  group is refused (`column_start` must be a multiple of 256).
* No global counter: `SeedSequence.spawn` is not used on the seed, so spawning from the seed
  elsewhere does not change the output; and, because of the domain constant, no key coincides with
  one that `spawn` chains produce (tested: depth up to 3, counters below 1000).
* Noise of different frames is independent (the frame is in the key). Different seeds give
  independent streams as usual. The tag separates the three maps and the frames, so one seed may
  safely feed all of them; they are independent, not copies.
* **Not pixel-addressable.** A Poisson draw consumes a number of uniforms that depends on its
  mean, so changing the signal of one pixel changes the noise realisation of the *later elements
  of the same row and column group*. Other groups, rows and frames are untouched. (The distribution
  is unchanged.) A masked pixel is simulated as signal 0 (section 3b), so masking shifts the later
  draws of its row and group but gives exactly the DN of the same image with 0 radiance there.
* **Cost**: about 50 µs of stream set-up per row and column group plus the draws. Measured on the
  development machine: a row of 1 pixel × 10 bands costs 0.05 ms, a row of 256 pixels × 10 bands
  0.30 ms (1.2 µs per spectrum), a row of 256 pixels × 200 bands 5.5 ms (21 µs per spectrum). **A
  table of many spectra should therefore be laid out as the rows of an image (256 or more spectra
  per row), not as one spectrum per row**: 1 000 000 spectra of 10 bands cost about 1.2 s as
  `(3907, 256, 10)` and about 50 s as `(1 000 000, 1, 10)`. Lay signals out with the detector row
  first and the columns second.

**Fixed-pattern maps** use the same scheme (`FixedPatternMap`, `make_*_map`): a block of rows (and of
columns from a multiple of 256, `FixedPatternMap.block(row_start, n_rows, column_start=, n_columns=)`)
can be generated alone and equals the same part of the whole map, so a map never has to exist whole.
A `FixedPatternMap` built directly is validated like the factories (kind, amount limits, seed, shape,
dtype). **Pushbroom sensors.** A pushbroom detector is one row of pixels that every image line reads
again, so its pattern is the same on every line; a `FixedPatternMap` is generated per image row
(axis 0), which would give every line its own pattern. For a pushbroom pass the array of one
detector row, shape `(1, columns, n_bands)` (`make_prnu_map((1, columns, n_bands), ...)`), which
broadcasts over the lines.
`make_prnu_map(shape, relative_std=, seed=)` returns the whole map; `prnu_pattern(row_shape, ...)`
returns a lazily generated `FixedPatternMap` whose `.block(row_start, n_rows)` generates a block;
both are accepted wherever a map array is (`detect_block`, `simulate_dn`). **Storage is float32**
by default: the value is computed in float64 and rounded once, so its relative error is at most
2⁻²⁴ = 6e-8, against a pattern spread of at least 1e-3 (PRNU) and a map mean of 1; `dtype=np.float64`
is available. A 1-D map shape is one row (broadcast over the image). NaN, infinity and negative
values are refused in PRNU gains and dark factors (offsets may be negative).

**Streaming.** `simulate_dn_block(radiance_tile, ..., row_start, column_start)` simulates a tile (what the
render backend calls); `simulate_dn` walks the cube in blocks of at most `max_chunk_bytes` of radiance
(never less than one row), doing band integration and noise per block and writing into a preallocated
output. `simulate_dn_block` also takes `out_dn`, `out_valid` and `out_saturated` (preallocated or
memory-mapped arrays, written in place) so that a caller fills a stored array tile by tile. Peak memory
beyond the output (itemsize + 2 bytes per element: the DN and two boolean masks) and any whole-array
maps passed in is at most `(1 + 8 n_bands/n_wavelengths) × block + 256 KiB`, with `block` the float64
radiance bytes of one block: measured 1.2 to 1.6 blocks (the float64 copy of the block, the band
integral, the noise arrays of the block). It does not grow with the cube
(`test_peak_memory_is_a_small_multiple_of_one_block_whatever_the_cube_size`). In strict mode
(`invalid="raise"`) `simulate_dn` checks the whole cube for invalid pixels (NaN radiance in a used
wavelength, masked pixels, bad values) **before** any noise is drawn.

**Size guard.** `simulate_dn`, `detect_block`, `simulate_dn_block`, `signal_electrons`, `band_radiance`,
`band_photon_radiance`, `analytic_snr`, `snr_for_radiance`, `collect_charge`, `add_read_noise`,
`add_offset_pattern`, `electrons_to_dn`, the map builders and `FixedPatternMap.block` refuse, before
allocating, an output above `max_output_bytes` (default 8 GiB, as `BandSet.apply`) with
`InstrumentOutputTooLargeError` naming the size and the limit (each function documents its bytes
per element). `InstrumentOutputTooLargeError` is an `InstrumentError` and, through
`OutputTooLargeError`, also a `SpectralError` (and a `ValueError`): `orss.core` has its own test that
`OutputTooLargeError` is a `SpectralError`, so the base was not moved; catch `InstrumentError` (or
`OrssError`) to treat instrument-model errors alone.

**Thread safety.** Every public function is pure: it reads its arguments, creates its generators
inside the call and shares no state, so any may be called from several threads at once; arrays
passed in are never modified. Output arrays passed as `out_dn`/`out_valid` must not be shared
between concurrent calls.

### 3b. No-data pixels (WP-1.6b, WP-1.6c)

NaN radiance (the missing-value convention) marks the pixel and band invalid (NaN propagates through
the band integral only to the bands that use the wavelength); so does `valid=False` in a mask. The
mask has one dimension fewer than the radiance (one flag per pixel) or as many as the output
(per pixel and band); **any other number of dimensions is refused** (a 1-D mask used to be read per
band). **`valid` is applied before the sign and finiteness check**: a masked pixel may hold negative
or infinite radiance (atmospheric correction produces negative radiance) and is simulated as 0; a pixel
with such values is accepted only if it is masked in every band, otherwise it is refused as before.
**Decision: the DN of an invalid element is `NO_DATA_DN = 0` and the boolean mask is returned beside
the DN (`DnResult.dn`, `.valid`).** Not the largest code, because that is what a saturated pixel
reads, so missing data would look like the brightest data.

**DN 0 is reserved for no-data (`reserve_zero=True`, the default).** A valid reading can be 0
(a dark pixel with read noise below the bias), and a reader that treats DN 0 as missing would
discard real pixels. With the option on, valid readings are clipped to at least 1, as Sentinel-2
Level 1C does (its DN 0 is no-data): `DN = clip(rint(E/gain + bias), 1, 2^bits − 1)`. With the default
bias this changes under 0.5% of dark pixels (`DnResult.zero_reserved` records the option;
`test_wp16c_final_fixes.py`). With `reserve_zero=False` a valid pixel can read 0 and the mask is
the only authority. A 1-bit detector has no code left, so the option needs at least 2 bits.

An invalid element is simulated as a signal of 0 and then overwritten, so the streams of other
rows, other column groups and other frames do not move; within the **same row and column group the
later elements' draws shift** (a Poisson draw uses a number of uniforms that depends on its mean):
statistically equivalent, not bitwise equal. A masked cube equals the same cube with zero radiance
at the masked pixels on every valid element, bit for bit. `invalid="raise"` (strict) raises
`InvalidSignalError` naming the number of invalid elements, before anything is simulated; `detect`
is strict. Infinity and negative values on valid pixels are errors, never no-data.

### 3c. A `DnResult` as an `orss.io` product (WP-1.6c)

| `DnResult` field | `orss.io` layer | dtype |
|---|---|---|
| `dn` | `LayerKind.DIGITAL_NUMBER`, unit `"DN"`, band table `BandTable.from_band_set`, `nodata=0` **only if `zero_reserved`** (otherwise a valid reading can be 0 and no value may be declared no-data) | unsigned integer: `uint8` (≤ 8 bits), `uint16` (9–16), `uint32` (17–32) |
| `valid` | `LayerKind.MASK`, unit `"1"` | `bool` for Zarr; `uint8` for ENVI (cannot store bool) |
| `saturated` | `LayerKind.MASK`, unit `"1"` | as `valid` |

ENVI stores `uint8`, `uint16` and `int32` DN: DN of **17 to 31 bits are cast to `int32`** (the largest
code, 2^31 − 1, fits), and **32-bit DN cannot be stored in ENVI** (`uint32` is not an ENVI type;
use Zarr). `saturated` is True where the full-well clip or the converter's upper clip acted on the
reading, recorded when the clip is applied (not inferred from the DN: read noise can take a clipped
well back below the largest code). `tests/instrument/test_wp16c_final_fixes.py` builds the layers.

**Rounding rule: round half to even (`numpy.rint`).** Round-to-nearest has zero mean error and error
variance Δ²/12; `floor` would add a −Δ/2 bias to every reading. Ties go to even so that exact halves
(common with integer gains) add no bias either. Default gain is `full well / (2^bits − 1)`, so a
full well is the largest DN; a smaller gain makes the DN clip before the well is full.

**One gain field.** `DetectorParameters.gain_electrons_per_dn` is the only gain name and always
holds the resolved float (`default_gain_electrons_per_dn(full_well, bits)` when `None` is given, as in
the sensor document; NaN and values outside 1e-6 to 1e9 e⁻/DN are refused). `bias_dn` works the same
way (`None` resolves by the rule of section 3). The default rule and the largest code (`max_dn_for_bit_depth`) are computed in
one place in the package (`params.py`); the sensor-document models (`spec/`, which must import
without this package) state the same rule in their field description and evaluate `2**bit_depth - 1`
inline, and `test_package_api.py` checks that the two agree for bit depths 1 to 32. The default bias
rule is one function (`_defaults.default_bias_dn`, standard library only) used by both.

### 3d. Noise from a published signal-to-noise ratio (CR-7)

A sensor document may state, per band, `snr` at `reference_radiance_w_m2_sr_nm` (`noise`, type
`signal_to_noise`) instead of an aperture. No electrons, optics, exposure or detector values are
then used; the noise is added to the band-mean radiance `L` (after the blur):

```
v(L) = v_ref (s + (1 − s) L / L_ref),     v_ref = (L_ref / SNR_ref)²
L'   = k Poisson(L / k) + N(0, s v_ref),  k = (1 − s) v_ref / L_ref
DN   = clip(rint(q r L' + o), 1, 2^bits − 1)        (0: no data; the largest code: saturated)
```

`s` is `fixed_share`, the part of the variance at the reference that does not depend on the signal
(read and dark noise); the rest is shot noise. `E[L'] = L`, `Var L' = v(L)`. `q` is DN per unit of
reflectance, `o` the offset and `r` the reflectance per unit radiance, `π / (E cos θs)` with the
run's own solar irradiance `E` (`π / E` for a product that leaves the sun angle out). The digital
numbers are a data **product's**, not a converter's counts: `detector.bit_depth` (12 for MSI and
OLI) stays the instrument's, `noise.digital_numbers.bit_depth` (16) is the product's.
Rounding adds `1/12 DN²`. A band with coarser pixels (`native_gsd_m`) is drawn once per pixel of
its own. There is no fixed pattern, no striping and no correlation between bands.

**The split of Sentinel-2.** One ratio per band is published, but the dark noise is too: about
0.5 count in VNIR and 0.7 to 1 in SWIR (Gascon et al. 2017, Remote Sensing 9, 584, section
4.1.1; 0.85 used). With `A` the counts per unit radiance (`PHYSICAL_GAINS` of a product's
metadata), the share at the reference is `s = (d / (A L_ref / SNR))²`:

| Bands | b02–b04 | b05, b06 | b07 | b08 | b8a | b11 | b12 |
|---|---|---|---|---|---|---|---|
| S2A | 0.05 | 0.10 | 0.13 | 0.03 | 0.08 | 0.89 | 0.60 |
| S2B | 0.05 | 0.10 | 0.13 | 0.03 | 0.08 | 0.88 | 0.60 |
| S2C (S2A's gains) | 0.05–0.06 | 0.12, 0.15 | 0.19 | 0.03 | 0.11 | 1 | 0.74 |

SWIR 0.7 to 1 count spans about 0.6 to 1 in b11 and 0.4 to 0.8 in b12 (S2A, S2B). B1, B9 and
B10 (60 m) are **assumed** to have `s = 1/3`: their pixels are averaged on board, so the noise of
one detector pixel does not give theirs. The Data Quality Report's example coefficients
(`α = 0.235` DN, `β = 0.0001991`, noise `√(α²/A² + β L/A)`; that they are B1's is our reading)
give 0.35 there. A product's own coefficients are in its `MTD_DS.xml` (`<Noise_Model>`).

The ratio relative to the reference one is `x / √(s + (1 − s) x)` at `x` times the reference
radiance:

| Split | at 0.1 L_ref | at 5 L_ref |
|---|---|---|
| shot noise only (`s = 0`) | 0.316 | 2.24 |
| `s = 0.05` (blue to red) | 0.263 | 2.28 |
| `s = 1/3` | 0.158 | 2.61 |
| fixed noise only (`s = 1`) | 0.100 | 5.00 |

For Landsat 8, Morfitt et al. (2015), Remote Sensing 7(2), 2208, Table 3, give `v = a + b L` for
every band, so `s = a / (a + b L_typical)` (0.33 to 0.75); the ratios at `L_typical` are their
Table 4 (which `L / √(a + b L)` reproduces within 2.5 %, `a` and `b` being printed with two
figures). The values and their sources are in the preset files. WorldView Legion publishes no
ratio at a stated radiance, so it has none.

**The pixel the ratio belongs to.** `pixel_size_m` states the ground pixel a ratio was measured
on. A band drawn with pixels of another size has the ratio `SNR × drawn side / pixel_size_m`
(the variance of an average over `n` independent pixels is `1/n`; `s` does not change). Landsat's
pan is measured on 15 m pixels and drawn on 30 m ones, so 148 becomes 296. A preview with larger
pixels, or a 60 m band drawn on the 10 m grid, is scaled the same way; `summary.json` gives the
ratios as drawn (`digital_numbers.snr_at_reference`).

**Resampling is not modelled.** The ratios are those of the instrument. A delivered product is
resampled, which smooths the noise and correlates neighbouring pixels: for Landsat 8's cubic
convolution Morfitt et al. (equation 2) give a factor of 0.8 on the standard deviation, so ORSS's
noise is about a quarter above a Level-1 product's there. No such factor is applied for
Sentinel-2 either.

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
spectral transmission curves; per-band integration time; time-delay
integration and binning; central obscuration; spectrometer slit and dispersion; per-band full well,
read noise and gain.

## 6. Validation against a real sensor

`tests/instrument/test_real_sensor.py` builds HYPSO-1 (Grøtte et al. 2021, doi:10.1109/TGRS.2021.3080175;
parameters also at eoportal.org/satellite-missions/hypso) from a sensor document and reproduces the
paper's design SNR of about 133 at L = 0.042 W m⁻² sr⁻¹ nm⁻¹ within 1%, and the full-well SNR of
181.6. This is the mission's design-model prediction, not an on-orbit measurement. Assumptions:
500 nm, cos β folded into the transmission (0.8³ × 0.73 × 0.984 = 0.3677), an order-8
super-Gaussian band of equivalent width 3.33 nm. The package agrees with the hand calculation of the
paper's equations to 1e-6. Provenance (Grøtte et al. 2021): exposure 51.6 ms and L = 0.042 giving SNR
about 133 are in Section III-C-2, the 33,022 e⁻ well depth in Section III-B; 55.6 ms is the frame
period at 18 frames per second, not the exposure.

## 7. Spatial blur (`psf.py`, `sensor_blur.py`)

The system MTF is the pixel's footprint (`sinc(fx) sinc(fy)`; the renderer's samples fill the pixel
uniformly) times diffraction of a circular aperture, Gaussian aberrations and jitter, and the
`sinc` of motion smear along track. `optics.blur` states the last three, or the system MTF at
Nyquist. A kernel on each band's pixel image applies it to the at-sensor radiance before noise and
quantisation. A band with `native_gsd_m` is then averaged over its own pixels (aligned to the
frame's top left corner), detected once per such pixel, and repeated on the image grid. Labels and
`surface_reflectance` are not blurred. Design: [The sensor blur design](../../development/design/sensor-blur.md).

**One error remains, and its cause.** The pixel image is sampled *before* the optical blur, so
detail finer than two pixels aliases more than in a real camera, which blurs first and samples
afterwards. Against an exact reference (`python -m validation.l4.blur_aliasing`), in % of the
scene's contrast, rms / largest single pixel, over the pixels the blur changes, Gaussian optics:

| MTF of the optics at Nyquist | edge | shapes | 0.3 px lines | rendering 2x finer (shapes, not built) |
|---|---|---|---|---|
| 0.8 (sharp) | 1.7 / 3.9 | 1.0 / 7.7 | 2.4 / 4.7 | 0.8 / 3.3 |
| 0.4 | 2.4 / 3.9 | 1.4 / 8.3 | 2.4 / 5.2 | 0.3 / 2.4 |
| 0.2 | 1.8 / 3.4 | 1.1 / 6.4 | 2.0 / 4.2 | 0.1 / 1.4 |

So the error is typically 1 to 2 % of the contrast (rms), and single pixels can be off by more than
10 % (over 12 scenes of a scientific review: 99th percentile 3 to 5 %, largest 11 %). A slanted-edge
measurement cannot see this.

**A second limit: no negative taps.** Kernels have taps of at least 0 and sum 1, so a step never
leaves the range of its two sides, as in incoherent imaging. On whole pixels this cannot follow a
blur narrower than about a pixel (`K(1/4) <= (1 + K(1/2)) / 2`): the image has less MTF at middle
frequencies and more at Nyquist than stated. Sentinel-2's 10 m bands have about 0.05 more at
Nyquist than stated (0.38 for 0.32 in Sentinel-2A's red band; largest difference 0.055), Landsat 8
0.45 for 0.40, the generic spectrometer differs by 0.048, and the worst case found (smear of 1.75
pixels) by 0.077. The plan and the
provenance give the value reached beside the one stated; a warning comes above 0.06, or above the
document's `mtf_tolerance`.

**Measuring an image's MTF.** `measure_edge_mtf(image)` (`edge.py`) applies the slanted-edge method
of ISO 12233 to one straight edge and returns `EdgeMtf`, whose `.mtf(frequency_cyc_px)` is the MTF
along the edge's normal.

## References

- J. R. Janesick, *Photon Transfer* (SPIE Press, 2007).
- J. R. Schott, *Remote Sensing: The Image Chain Approach*, 2nd ed. (2007).
- EMVA Standard 1288, Release 4.0 Linear (2021), sections 2.7, 3.1, 6.5 and Annex C.4.
- W. F. Sheppard (1898), Proc. London Math. Soc. 29, 353.
- W. Hörmann (1993), "The transformed rejection method for generating Poisson random variables", Insurance: Mathematics and Economics 12, 39.
