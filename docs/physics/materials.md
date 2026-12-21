# Material packs: measured spectra, selected by identity and licence

This note documents `orss.materials` (work package WP-1.3): how a *material pack* is built from
spectral libraries, which rules decide what goes in, what is done to each spectrum, and what the
pack file contains. It is checked against the code: every Python block below is executed by
`tests/materials/test_package_api.py`, and the licence table is compared with the default
policy by the same file. Where a statement is a physical justification rather than a behaviour of
the code, it says so.

Contents:

1. [What a material pack is](#1-what-a-material-pack-is)
2. [Input and selection](#2-input-and-selection)
3. [Licence policies](#3-licence-policies)
4. [Processing each spectrum](#4-processing-each-spectrum)
5. [Classes and sampling](#5-classes-and-sampling)
6. [The pack file](#6-the-pack-file)
7. [The exclusion report](#7-the-exclusion-report)
8. [Determinism](#8-determinism)
9. [Limits](#9-limits)

In the examples, `paths` is a list of OpenSpecLib collection files (the test suite supplies two
small synthetic ones) and `out_dir` is a writable directory.

## 1. What a material pack is

A material pack is a set of measured reflectance spectra, selected by licence and quality rules,
resampled onto **one** spectral grid, grouped into **material classes**, and carrying for every
spectrum where it came from and what was done to it.

Spectra are assigned to scene objects by **material identity**, never derived from colour
(development plan, section 4.3, rules 1 and 2). Nearly all available 3D assets are RGB-textured,
and RGB does not determine near- and short-wave-infrared reflectance: materials that look the
same in red, green and blue can differ strongly at 1600 nm. So the scene says "this is asphalt" or
"this is conifer", and the renderer draws a measured asphalt or conifer spectrum from the pack.
A class holds **many** spectra, not one mean, so that generated data has realistic within-class
variability (rule 4). Textures may only modulate among a family of measured spectra.

```python
import numpy as np

from orss.core import SpectralGrid
from orss.materials import ClassRule, MaterialPack, Selection, build_pack

grid = SpectralGrid.regular(400.0, 2500.0, 50.0)
pack = build_pack(
    paths,
    grid,
    selection=Selection(categories=frozenset({"soil", "vegetation"})),
    class_rules=[ClassRule("bare_ground", categories=frozenset({"soil"}))],
)
print(len(pack), pack.classes)
```

The pack is immutable. `pack.values` is a read-only `float32` array of shape
`(n_spectra, grid.size)`, spectra sorted by id; `pack.records[i]` is the provenance of row `i`.

## 2. Input and selection

**Input.** One or more OpenSpecLib Format v1 collection files: Parquet files with one row per
spectrum (id, name, material name and category, quantity, measurement geometry, wavelength unit,
wavelength axis, values, per-row SPDX licence, optional dataset id) and a JSON footer under the
key `openspeclib` carrying the collection's citation, licence definitions and datasets. The
normative text is the OpenSpecLib specification (`docs/spec/format-v1.md` in the OpenSpecLib
project, version 1.0.0, transcribed in `src/orss/materials/_spec.py`). The reader uses `pyarrow`
only, checks every row of every file against the specification's conformance rules (whether or
not the row is later selected) and refuses a non-conformant file with a `CollectionFormatError`
naming the rule. Files are read in batches of 256 rows, so memory does not grow with the
library.

**What the reader checks, and what it does not.** The reader is a *safe consumer*, not a
validator: it checks what the pack needs, and everything it decodes, and it does not decode the
rest. It agrees with the OpenSpecLib conformance suite (120 collection fixtures, checked by
`tests/materials/test_conformance_external.py` when `ORSS_OPENSPECLIB_CONFORMANCE_DIR` points at
the suite) on 116 of them. Exactly four defects it does **not** detect, because they sit in
columns it does not read:

| Not checked | Why | Fixtures |
|---|---|---|
| Rule F13 for `values_stddev` (length, finite, non-negative, no null elements) | The column is not read. (F13 for `bandpass_fwhm` **is** checked: that column is read and exposed.) | `f13_negative_stddev`, `f13_null_element` |
| A corrupt data page in an extension column that is not read (`quality_notes`, the `sample_*` columns, `measurement_*` columns other than the three it reads, `material_subcategory`, `material_formula`, `values_stddev`) | Decoding it costs memory and time and no value reaches the pack. | `f1_corrupt_extension_page` |
| Bytes that are not UTF-8 inside an `x_` column or an unread extension column | Same: never decoded. (Invalid UTF-8 in a *column name*, in a core string column and in `extra` is refused.) | `f3_invalid_utf8_x_column` |
| The recommendations R1 to R5 | Not conformance rules. | `r*` fixtures are conformant |

Rules F1 to F12 are otherwise enforced on every row, selected or not, with these specifics: footer
JSON is parsed strictly (a member defined twice at any depth, `NaN`, `Infinity`, or nesting
deeper than the interpreter allows is rule F1; the same for each `extra`, rule F4); a licence
field's special values are case-exact (`noassertion`, `licenseref-lab` are rule F11) and its
parentheses nest at most 32 deep (the suite refuses 200; no field of v0.3.0 uses any);
`created` offsets run to 23:59; an integral float is a valid `spectra_included` (99.0 is an
integer in JSON Schema) and so a mismatch with the row count is F12; `bandpass_fwhm`
(rule F13), `material_keywords` and `measurement_processing` (no null elements, rule F2) are
checked because they are read.

**What a row exposes** beyond identity, axis and values (all `None` when the extension column is
absent or null for that row): `measurement_instrument_type`, `measurement_reference`,
`measurement_processing` (a tuple, in the order applied), `bandpass_fwhm` (float32 in
`wavelength_unit`, NaN where unknown) and `simulated` (`True` if the processing flags contain
`simulated`, spec section 5, `False` if they are stated without it, `None` if not stated). The
pack does not use them yet.

**Resource limits.** A small file can describe a huge array or string, so the reader bounds what
it decodes. Each limit is a constant in `orss.materials.collection`, checked from the Parquet
metadata when the file is opened (nothing is decoded) and again on each decoded batch from the
Arrow offsets, before any value is copied to NumPy or Python (strings are read as dictionaries,
so a dictionary entry used by many rows is not copied once per row). A file over a limit is
refused with rule `limit` and a message naming the constant. The defaults come from the
largest values in the OpenSpecLib v0.3.0 release (seven files, 47 552 spectra):

| Constant | Default | Largest in v0.3.0 | Margin | Bounds |
|---|---|---|---|---|
| `MAX_SAMPLES_PER_SPECTRUM` | 100 000 | 4 595 | 21.8 x | samples in one `wavelengths`, `values` or `bandpass_fwhm` list |
| `MAX_STRING_BYTES` | 65 536 | 2 594 (`extra`; every other field at most 609) | 25 x | UTF-8 bytes of any string field, any string-list element, any `extra` |
| `MAX_ROW_GROUP_SAMPLES` | 4 194 304 | 408 443 | 10 x | samples in one row group's sample column |
| `MAX_TEXT_CHUNK_BYTES` | 8 MiB | 101 740 | 82 x | uncompressed bytes of one non-sample column of one row group |
| `MAX_LIST_EXPANSION_BYTES` | 64 MiB | 1 138 992 | 59 x | what a string-list column can expand to (elements x bytes if dictionary-encoded) |
| `MAX_FOOTER_BYTES` | 8 MiB | 32 340 | 259 x | the `openspeclib` footer |
| `MAX_ROW_GROUP_BYTES` | 2 GiB | 6 563 290 | 327 x | `total_byte_size` of a row group (the earlier limit) |

The metadata is written by the file's producer; the batch checks bound the work after each
decoded batch whatever the metadata says, but a producer that lies in its metadata can still make
the reader decode one batch (at most 256 rows, and in practice one row group) before it is
refused. Measured peak memory of a refused read: under 7 MB for the four hostile files of
`tests/materials/test_collection_limits.py` (5 million constant wavelengths in a 5 kB file; a
one-million-sample spectrum; a 30 MB name; 64 rows sharing a 1.2 MB name), against 71 to 253 MB
for the reader before.

**Selection** (`Selection`), checked in this order; the first failure is the spectrum's reason
code (section 7):

| Criterion | Default | Meaning |
|---|---|---|
| `quantity` | `reflectance` | One of `reflectance`, `transmittance`, `emissivity`. Absorbance is a logarithm, not a fraction, and cannot be packed. |
| `geometries` | directional-hemispherical, bihemispherical, biconical, hemispherical-conical, hemispherical-directional | Allowlist of the library's `geometry` values. `unknown` is excluded unless listed. |
| `categories` | all | Allowed `material_category` values. |
| `name_patterns` | all | Glob patterns (`*`, `?`, `[...]`), case-insensitive, matched against the whole `material_name`; any match keeps the spectrum. |
| `coverage_nm` | the pack grid's span | The measured range every spectrum must cover; if given it must contain the grid's span, because a pack never extrapolates. |

After these, the licence policy (section 3) and the processing checks (section 4) apply.

**The reflectance-geometry caveat.** "Reflectance" is not one quantity (Schaepman-Strub et al.
2006). A *directional-hemispherical* (DHR, "black-sky albedo") or *bihemispherical* spectrum is an
**albedo**: the fraction of incident flux reflected into the whole hemisphere, between 0 and 1. A
*biconical*, *hemispherical-conical*, *hemispherical-directional* or *bidirectional* spectrum is
a **reflectance factor**: the ratio of the flux reflected into a narrow cone to that of an ideal
Lambertian reflector in the same geometry. For a non-Lambertian surface it differs from the
albedo, and it **can exceed 1** (for example a forward-scattering leaf near the specular
direction). Laboratory spectra are mostly biconical and field spectra hemispherical-conical, so
the default allowlist (`DEFAULT_GEOMETRIES`) admits both kinds, following the plan's rule 6:
"directional-hemispherical spectra are used as albedo; biconical and field spectra are accepted
with a recorded caveat". `bidirectional`, `directional` and `unknown` are not in the default.
The pack carries each spectrum's `geometry` and a `reflectance_kind` (`albedo`,
`reflectance_factor`, or the geometry itself for anything else), so a consumer can filter or
warn. A reflectance factor above 1 beyond the clip tolerance is excluded (section 4.3), because
the pack's values are used as an albedo in a Lambertian material.

```python
from orss.materials import ALBEDO_GEOMETRIES, build_pack

albedos_only = build_pack(paths, grid, selection=Selection(geometries=ALBEDO_GEOMETRIES))
print(albedos_only.metadata["selection"]["geometries"])
```

## 3. Licence policies

A **policy** (`LicencePolicy`) is data: a name, an allowlist of exact SPDX licence keys, an
allowlist of `LicenseRef-` identifiers each pinned to the whole definition that was reviewed, and
an `admit_any_stated` switch. It is applied to each row's `license` field, an SPDX expression.
**The row's `license` is authoritative.** A collection-level (`collection.license`) or
dataset-level (`datasets.*.license`) licence that disagrees with a row's licence is ignored: the
specification makes the per-row column the licence of the spectrum (spec section 3), so an
aggregated collection that states `NOASSERTION` at the top and `CC-BY-4.0` on a row is judged by
the row. The footer licences are still checked for syntax (rule F11) and are not otherwise used.

* `NOASSERTION` (no licence stated) is **never** admitted by any policy: with no licence all
  rights are reserved.
* A single licence is admitted if its exact text (`+` and `WITH` exception included,
  case-sensitive) is in `allowed`.
* `A AND B` is admitted if every operand is; `A OR B` if at least one is (the licensee may choose);
  the licence keys that admitted a spectrum are recorded as its `license_basis`.
* A `LicenseRef-` identifier is local to the file that defines it (SPDX 2.3, annex D), so the same
  identifier could mean different terms in another file, or in the next release of the same
  collection. It is admitted only if the file's footer defines it with exactly the definition the
  policy pins: `name`, `text` and `url` together. A pin (`LicenceRefPin`) stores the SHA-256 of
  the canonical definition (JSON with sorted keys, no insignificant whitespace, absent members
  as `null`, UTF-8; strings compared exactly, so case, trailing spaces and invisible characters
  all matter), the name, the url and the SHA-256 of the text, and the release the definition was
  read from. A definition that differs in any part, even with the same name, is excluded as
  `licence_ref_definition_mismatch`, and the message names the parts that differ. The three
  pins of the default policy were read from OpenSpecLib v0.3.0 (`usgs_splib07`, `ghisa`,
  `ecosis`); a later release that rewords a definition is excluded until someone reads the new
  wording and re-pins it.
* Case variants of `NOASSERTION` and of the `LicenseRef-` prefix (`noassertion`,
  `licenseref-lab`) are not licence identifiers: the reader refuses the file (rule F11, as the
  specification and its conformance suite require), so no policy, including `ANY_STATED`, can
  admit one.

Two policies are built in:

* `COMMERCIAL_REDISTRIBUTABLE` (**the default**): licences that permit commercial use and
  redistribution of adapted data with at most an attribution condition: no share-alike, no
  non-commercial, no no-derivatives terms.
* `ANY_STATED`: every stated licence, including non-commercial and share-alike ones; only
  `NOASSERTION` is excluded. The licences still travel with every spectrum and the user is
  responsible for complying with them. Use it for research that is not redistributed.

Contents of the default policy (read from `src/orss/materials/licence.py`):

| Identifier | Admitted by default | Why |
|---|---|---|
| `CC0-1.0` | yes | Public-domain dedication; no conditions. |
| `PDDL-1.0` | yes | Public-domain dedication for databases; no conditions. |
| `CC-BY-1.0` | yes | Attribution only. |
| `CC-BY-2.0` | yes | Attribution only. |
| `CC-BY-2.5` | yes | Attribution only. |
| `CC-BY-3.0` | yes | Attribution only. |
| `CC-BY-4.0` | yes | Attribution only. |
| `ODC-By-1.0` | yes | Attribution only (database licence). |
| `CDLA-Permissive-1.0` | yes | Permissive data licence; attribution-style conditions. |
| `CDLA-Permissive-2.0` | yes | Permissive data licence; attribution-style conditions. |
| `MIT` | yes | Permissive; attribution (notice) only. |
| `BSD-2-Clause` | yes | Permissive; attribution (notice) only. |
| `BSD-3-Clause` | yes | Permissive; attribution (notice) only; no endorsement. |
| `Apache-2.0` | yes | Permissive; attribution and notice only. |
| `LicenseRef-USGS-PublicDomain` | yes, if defined as "U.S. Government work, public domain" | A work of the US Government, in the public domain in the United States (the definition's text says it is not subject to copyright protection in the United States; it says nothing of other countries). The collection's definition also records the USGS's request that users who modify the data describe their modifications. Admitted only with the whole reviewed definition. |
| `LicenseRef-NASA-EOSDIS-Open` | yes, if defined as "NASA EOSDIS data: openly shared, without restriction" | Stated to be open without restriction; admitted only with the whole reviewed definition. |
| `LicenseRef-EcoSIS-CC-BY` | yes, if defined as "Creative Commons Attribution (version not stated)" | An attribution-only licence whose version is unstated; admitted only with the whole reviewed definition. |
| `CC-BY-SA-4.0` | no | Share-alike: derived data would have to be released under the same terms. |
| `CC-BY-NC-4.0` | no | Non-commercial use only. |
| `CC-BY-ND-4.0` | no | No derivatives: resampling and gap filling make adapted material. |
| `CC-BY-NC-SA-4.0` | no | Non-commercial and share-alike. |
| `ODbL-1.0` | no | Share-alike for databases. |
| `GPL-3.0-only` | no | Copyleft software licence; not a data licence the policy has reviewed. |
| `NOASSERTION` | no | No licence stated: all rights reserved. |
| any other `LicenseRef-` | no | Not reviewed; excluded as `licence_not_allowed`. |

Any identifier not in the table is not admitted by the default; add it to a copy of the policy
only after reading its terms. The table describes what the pack's own rules admit. **It is not
legal advice**; whether a licence's conditions are met by a particular use is for the user (and
their lawyer) to decide. The policy used and every excluded licence are recorded in the pack.

```python
from orss.materials import ANY_STATED

research = build_pack(paths, grid, policy=ANY_STATED)
print(research.metadata["licence_policy"]["name"], research.metadata["licences_included"])
```

## 4. Processing each spectrum

For every spectrum that passes selection and the licence policy, `orss.materials.processing`
applies these steps in this order. The defaults are those of `ProcessingOptions`.

### 4.1 Axis to nanometres

The wavelength axis is converted to nm with `orss.core` (`λ_nm = 1000 λ_µm`;
`λ_nm = 10⁷ / wavenumber_cm⁻¹`) and sorted ascending (a descending axis is reversed together
with its values). Reflectance is a dimensionless **point sample**, so its values are not rescaled
by the change of spectral variable (`docs/physics/spectral.md`, section 9).

### 4.2 Working window

Samples are looked at in a *working window*: the pack range (first to last grid wavelength)
widened by a context margin of 12.5 + 5 + `max_gap_nm` nm on each side (half a noise window, a
fill flank, the widest fill). The margin lets a mark, a noise estimate or a fill at the edge of
the pack range see its neighbours. A source that does not overlap the grid at all is excluded
as `insufficient_coverage`. Nothing is ever extrapolated: a pack value outside the measured
range is missing (NaN), see 4.6. `Selection.coverage_nm` is now optional (default `None`: no
extent requirement); if given, the first to last finite sample must cover it.

### 4.3 Scale and range

* **Scale check.** If the median of the window's measured values exceeds `scale_median_limit`
  (default **1.5**) the spectrum is excluded as `scale_suspect`: it looks like percent (0 to 100)
  or scaled-integer data, not a fraction. 1.5 is OpenSpecLib's hard upper bound for reflectance
  (its quality rule Q1). ORSS never rescales silently; the message names the likely cause.
* **Out-of-range samples** (outside `[-clip_tolerance, 1 + clip_tolerance]`, default tolerance
  **0.02**, about the absolute calibration uncertainty of laboratory and field spectrometers) are
  marked missing (`out_of_range`). If more than `max_out_of_range_fraction` (default **0.05**) of
  the finite samples in the pack range are out of range the whole spectrum is suspect (wrong
  units, sentinel values) and is excluded (`out_of_range`) instead.
* **Constant spectra.** If all finite values in the pack range are identical the spectrum is
  excluded as `constant_values`.
* **Clipping** of small excursions within the tolerance happens on the **pack values**, after
  resampling (4.5), so that averaging happens first. Clipping noisy dark samples first biases a
  mean upward: a true 0.002 with noise sd 0.005 averages to 0.00315 after clipping each sample.
  The count of clipped pack values, the largest excursion and the ranges (with sign) are recorded.

### 4.4 Missing samples and gaps

A sample is marked **missing**, with a recorded range and reason, when it is:

| Reason | Definition |
|---|---|
| `not_finite` | NaN or infinite. |
| `axis_hole` | The interval between two consecutive source wavelengths whose spacing exceeds `max_gap_nm` **and** 2.5 times the median of the (up to 10) nearest other steps (5 before and 5 after). The second condition stops a coarsely sampled instrument segment being read as a hole. A source that omits wavelengths is therefore never bridged by a straight line. |
| `out_of_range` | See 4.3. |
| `zero_run` | Three or more consecutive exact zeros (fill values); two are kept. |
| `noisy` | A 50 nm window whose noise estimate exceeds `noise_threshold` (default **0.002**), see below. |

**Noise estimator.** For each sample, the residual from the cubic through its four nearest
neighbours (two each side, Lagrange) is divided by `sqrt(1 + sum w_i^2)` so that it has the
noise's standard deviation for white noise. A robust scale `1.4826 * median|residual|` is taken
over a 50 nm window, one estimate per 25 nm segment. Only residuals whose four neighbouring
steps are all at most `noise_max_step_nm` (default **2 nm**) count, and a window needs at least
12 of them; on coarser sampling a feature cannot be told from noise and there is no estimate.
A cubic residual is used instead of a second difference because a second difference of a 10 nm
wide, 0.1 deep feature sampled at 2 nm is 5e-3 (above the threshold), the cubic residual 4e-4.
Evidence on the OpenSpecLib v0.3.0 release is in the work package report: laboratory
collections have noise 1e-5 to 1.5e-4, field spectra 4e-5 to 3e-4 in clean regions and 2e-3 to
2e-2 in water-vapour bands; kaolinite and the vegetation red edge are not flagged except for
0.27% of red-edge spectra whose measured noise really is above 0.002.

**Filling.** A run of missing samples is filled by linear interpolation in wavelength only if
(a) the distance between the bracketing valid samples is at most `max_gap_nm` (default **10 nm**:
a 20 nm fill erred by a median 0.031 on the red edge and 0.124 on kaolinite's doublet), and (b) a
curvature guard passes: with `W` the bracket width and slopes `s_l`, `s_r` fitted over about 5 nm
of valid samples on each flank, `W |s_r - s_l| / 8 <= max_fill_error` (default **0.0025**), which
is the error of a straight line across a parabola with that change of slope. A flank fit estimates
the slope at the flank centre, so for a parabola the guard value is (W + 5)/W times the analytic
error: conservative. Too few flank samples: no fill. Every fill is recorded, and fills refused by
the guard are counted. Nothing is filled beyond the first or last valid sample.

### 4.5 Resampling

Each pack value is decided on its own (`processing.resample_to_grid`); there is no switch for
the whole spectrum. Let `f` be the **piecewise-linear interpolant** of the source's valid
samples, `λ_j` a pack wavelength and `[a_j, b_j]` its **full bin**: edges at the midpoints to
its neighbours, `a_j = (λ_{j-1} + λ_j) / 2`, `b_j = (λ_j + λ_{j+1}) / 2`; the first and last
points get a bin symmetric about the point, using the adjacent step (`a_0 = λ_0 - (λ_1 - λ_0) / 2`,
and likewise at the end). These are *not* the half bins `orss.core.rebin` uses at the ends of a
grid (`spectral.md` section 4). For each point, in this order:

1. **Bin mean.** If the whole bin is measured and at least two source samples `a_j <= λ_i <= b_j`
   lie in it, the value is the mean of `f` over the bin, exactly:
   `F_j = (1 / (b_j - a_j)) ∫ f dλ` (trapezoids between the samples plus the two partial
   intervals at the bin edges). *Measured* means: the bin lies inside the source axis
   (`a_j >= λ_first`, `b_j <= λ_last`, so at a grid end the source must reach the outer edge of
   the end bin) and no missing sample (NaN, including the margin samples of an axis hole) belongs
   to an interval of `f` that overlaps the bin by a positive length. An interval touching the
   bin at a single point does not count; an interval that only partly overlaps it does, so a
   missing sample just outside a bin edge removes the bin mean when the interval that contains
   the edge depends on it.
2. **Point value.** Otherwise, if `λ_j` lies within measured data (inside the source axis and the
   one or two valid samples that bracket it are not missing), the value is the linear
   interpolation at `λ_j`; a grid wavelength that coincides with a sample takes that sample
   alone, so a missing neighbour does not affect it. Nothing is extrapolated.
3. **Missing.** Otherwise NaN.

Why this rule. A grid sample stands for the average over its bin when the source resolves
the bin (several samples inside it); averaging then avoids aliasing a narrow line into the wrong
value and reduces white noise. Where the source is as coarse as the grid or coarser, the bin
holds at most one sample and averaging would only smear it: the point value is the right
answer. Deciding per point matters because real axes mix both (USGS Beckman spectra step from
1.6 nm to 32 nm, so a global rule classed the whole spectrum by its one coarse step and gave
members of one class different definitions). The two-sample condition also makes a source that
sits on the pack grid come back unchanged (one sample per bin: rule 2 at its own wavelength).
The full end bins remove a bias of the old end values: a half bin averages the function
`Δ/4` inside the grid (1.25 nm at a 5 nm step, 2.5 nm at 10 nm, 12.5 nm at 50 nm), and with a
smooth slope `s` the first and last values were off by `s Δ/4`: on real spectra a median 1 to 2 %
and a 95th percentile up to 9 % at a 10 nm step, and about 35 % noisier end values.

Consequences. (a) A value next to a missing run can now be a point value where the bin average
would have needed the missing sample (the old bin average was NaN there): the grid wavelength is
measured, so the value is. The record's measured ranges are computed from the bin edges as
before (section 4.6), so such a point counts as measured over its whole bin. (b) A source that
stops exactly at the grid end, or whose first valid sample lies even 1e-5 nm after it, has no
full end bin, and a point value only if the end wavelength lies inside measured data: a spectrum
whose first valid sample is 400.00001 nm has NaN at 400 nm on a grid starting at 400 nm (10 of
the 1 123 USGS spectra at a 10 nm step). (c) The noise of a bin mean is that of the mean of
the piecewise-linear interpolant, not `1/sqrt(n)` of the `n` samples inside: 0.427 σ for a 1 nm source on a
5 nm grid (weights `[1/8, 7/8, 1, 1, 1, 7/8, 1/8] / 5`), tested in `test_resampling.py`.

**Record.** `SpectrumRecord.resampling` is `"bin_mean"` if every finite pack value came from rule 1,
`"point_value"` if every one came from rule 2, and `"mixed"` otherwise. `step_ratio` keeps its
column but now holds the **bin-mean share**: the fraction (0 to 1) of the finite pack values that
are bin means (it was the grid-step to source-step ratio before the rule became per point).
The number of values from each rule follows from the share and the number of finite values; the
ranges of rule-2 values are not in the record (`processing.point_value_ranges_nm` computes them;
a new record field is needed to store them). The option `rebin_min_step_ratio` no longer exists:
the per-point rule has no threshold. Packs written earlier carry it in their `processing`
metadata; reading them ignores it. The result is stored as `float32`. Missing values pass
through as missing: a pack value depending on a missing sample under rule 1 is not a bin mean, and each hole in the axis is bounded by two
NaN margin samples 1e-6 nm inside it so both rules give NaN across it.

### 4.6 Coverage floor and the record

The **measured fraction** is the share of the pack range, weighted by nanometres (grid bin
widths), that has a finite pack value. A spectrum is kept if it is at least `min_measured_fraction`
(default **0.6**); otherwise it is excluded as `insufficient_coverage` with the fraction and the
floor in the message. `required_ranges_nm` (default empty) lists `(low, high)` ranges that must
lie fully inside one measured range. There is no longer a `keep_wide_gaps` option: wide gaps are
always kept as missing, subject to the floor. A spectrum with fewer than `min_source_samples`
(default **10**) valid source samples in the pack range is excluded as `too_few_samples`.

Each spectrum records: the measured ranges on the pack grid, the measured fraction, every missing
range with its reason, every filled range, clipping (count, largest excursion, ranges, sign),
the noise estimate (median and maximum over windows, or none) and the largest source step in
the pack range.

```python
from orss.materials import ProcessingOptions

options = ProcessingOptions(min_measured_fraction=0.8, required_ranges_nm=((450.0, 600.0),))
partial = build_pack(paths, grid, processing=options)
print(partial.is_render_ready, len(partial.render_ready()))
```

## 5. Classes and sampling

Each spectrum gets a **class**. By default it is its `material_category`
(`mineral`, `soil`, `vegetation`, `water`, ...). Ordered `ClassRule`s override that: a rule has a
class name and either or both of `categories` and `name_patterns`; a spectrum takes the class of
the **first** rule that matches (all of its criteria), and a spectrum no rule matches keeps its
category. A class holds many spectra, and **no class is empty**: classes are derived from the
spectra, so a rule that matches nothing creates no class (asking for it raises
`UnknownMaterialClassError`). The class rules are recorded in the pack.

```python
rng = np.random.default_rng(42)
spectrum = pack.sample("vegetation", rng)
print(spectrum.record.spectrum_id, spectrum.record.license, spectrum.values.shape)
```

`pack.sample(class_name, rng)` draws one spectrum of the class uniformly: it returns
`members[rng.integers(len(members))]` over the class's ids in sorted order, with the caller's
`numpy.random.Generator`. The same generator state gives the same spectrum; no global random state
is used, and passing anything but a `Generator` raises `TypeError`. `pack.members(class_name)` lists
the ids, `pack.classes` the class names, `pack.get(spectrum_id)` one spectrum.

## 6. The pack file

`pack.save(path)` writes **one Parquet file** (atomically: a temporary sibling, then a rename; it
refuses to replace a file unless `overwrite=True`), readable with any Parquet reader.
`MaterialPack.load(path)` reads it back and treats it as untrusted input (the end of this section
lists what it checks).

**Columns**, one row per spectrum, sorted by `spectrum_id`:

| Column | Arrow type | Content |
|---|---|---|
| `spectrum_id`, `class_name`, `collection_id`, `original_id`, `name`, `material_name`, `material_category`, `quantity`, `geometry`, `reflectance_kind`, `license`, `citation`, `source_file`, `source_wavelength_unit`, `resampling` | `string` | From the source row and the build (`citation` is the dataset's if it has one, else the collection's; `source_file` is the file's base name). |
| `dataset_id` | `string`, nullable | The row's dataset, or null. |
| `license_basis` | `list<string>` | The licence keys that admitted the spectrum. |
| `source_min_nm`, `source_max_nm`, `step_ratio`, `clip_max_excursion` | `double` | Source axis extent, step ratio of section 4.5, largest clipped excursion. |
| `source_samples`, `clipped_samples` | `int64` | Number of source samples; number of pack values clipped. |
| `source_max_step_nm`, `measured_fraction` | `double` | Largest source step in the pack range; measured fraction (4.6). |
| `noise_sigma_median`, `noise_sigma_max` | `double`, nullable | Noise estimate of 4.4, or null. |
| `measured_low_nm`, `measured_high_nm`, `filled_low_nm`, `filled_high_nm`, `missing_low_nm`, `missing_high_nm`, `clip_first_nm`, `clip_last_nm` | `list<double>` | Measured, filled, missing and clipped ranges as parallel lists. |
| `missing_reason` | `list<string>` | The reason of each missing range. |
| `clip_sign` | `list<int64>` | +1 or -1 per clipped range. |
| `has_missing` | `bool` | True if the values contain NaN: **check it (or `measured_ranges_nm`) before using a sampled spectrum**. |
| `values` | `fixed_size_list<float>[grid size]` | The spectrum on the pack grid, `float32`. |

Rows are written in groups of 250 with zstd compression.

**Footer.** The file's key-value metadata has one key, `orss_material_pack`, whose value is UTF-8
JSON (canonical: sorted keys, no spaces) with:

| Key | Content |
|---|---|
| `pack_format_version` | `"1.1.0"`; another value is refused on load. |
| `software` | `{"name": "orss", "version": ...}`. |
| `created` | The RFC 3339 time given to `build_pack(created=...)`, or null. |
| `grid_wavelength_nm` | The pack grid, nm (float64). |
| `selection`, `required_coverage_nm` | The selection and the coverage actually required. |
| `licence_policy` | The policy: name, allowed keys, pinned references, `admit_any_stated`, description. |
| `processing` | The `ProcessingOptions`. |
| `class_rules` | The ordered class rules. |
| `sources` | For each input file, in collection-id order: `file_name`, `sha256` of the file's bytes, `collection_id`, `format_version`, `num_rows`, and the complete OpenSpecLib `footer` (title, citation, licence definitions, datasets). |
| `licence_definitions` | Per collection, its `license_refs` definitions. |
| `citations` | Per collection, the collection citation and each dataset's citation (null if none). |
| `licences_included` | Licence to number of spectra in the pack. |
| `exclusions` | The exclusion report (section 7). |
| `content_sha256` | SHA-256 over the footer without this key, the records, the grid as little-endian float64 and the values as little-endian float32. |

```python
import json

import pyarrow.parquet as pq

path = pack.save(out_dir / "materials.parquet")
table = pq.read_table(path)
footer = json.loads(table.schema.metadata[b"orss_material_pack"])
print(table.num_rows, footer["pack_format_version"], footer["content_sha256"][:12])
assert MaterialPack.load(path) == pack
```

**Render-ready view.** The renderer needs a material table with no NaN and values in [0, 1]
(ADR 0001, decision 5: one NaN knot makes every band NaN; reflectance must lie in [0, 1]).
`pack.render_ready()` returns a pack without the spectra that contain NaN, adding them to the
exclusion report as `unfilled_gap`; it returns the pack itself if there is nothing to remove. Every
pack, render-ready or not, has values in [0, 1] wherever they are not NaN: the constructor refuses
anything else, and so does `load`.

**What `load` refuses**, each with `MaterialPackFormatError` naming the file: a file that is
missing, truncated or not Parquet; a missing, non-JSON or non-object footer; another
`pack_format_version`; a missing or mistyped column; a `values` column of the wrong length, type
or with nulls; values outside [0, 1] or NaN not declared by `has_missing`; duplicate or unsorted
ids; an exclusion report whose totals disagree with its entries; and any change to the content
(checksum mismatch). Class membership is derived from the `class_name` column, so it cannot
refer to a missing spectrum.

## 7. The exclusion report

`pack.exclusions` is an `ExclusionReport`: every spectrum left out, sorted by id, each an
`Exclusion(spectrum_id, collection_id, reason, license, detail)` with the first check it failed
and a sentence with the numbers behind the decision. `report.totals` counts by reason,
`report.excluded_licences` counts spectra refused by the licence policy per licence,
`report.by_reason(code)` lists one reason. Accepted spectra plus excluded spectra equal the number
of input rows. The report is plain data: `report.to_dict()` is JSON-compatible and
`ExclusionReport.from_dict` reads it back (checking that the totals agree with the entries).

Reason codes, in the order the checks run:

| Code | Meaning |
|---|---|
| `quantity_not_selected` | The row's quantity is not the selected one. |
| `geometry_not_allowed` | Its measurement geometry is not in the allowlist. |
| `category_not_selected` | Its `material_category` is not in the selected categories. |
| `name_not_selected` | Its `material_name` matches none of the name patterns. |
| `licence_noassertion` | No licence is stated. |
| `licence_not_allowed` | The licence is not admitted by the policy. |
| `licence_ref_definition_mismatch` | A `LicenseRef-` whose definition in the file (name, text or url) is not the reviewed one. |
| `unsupported_wavelength_unit` | A unit other than `nm`, `um`, `cm-1`; only possible in a file of a newer minor format version. |
| `insufficient_coverage` | Measured fraction below `min_measured_fraction`, a required range not measured, no overlap with the grid, or every value NaN. |
| `constant_values` | All finite values in the pack range are identical. |
| `too_few_samples` | Fewer than `min_source_samples` valid source samples in the pack range. |
| `scale_suspect` | Median above `scale_median_limit`: percent or scaled integers. |
| `out_of_range` | More than `max_out_of_range_fraction` of the samples beyond the clip tolerance. |
| `gap_too_wide` | No longer produced (retired by WP-1.3e; wide gaps are kept as missing). |
| `axis_unusable` | The source axis cannot form a grid (for example two wavelengths one floating-point step apart). |
| `unfilled_gap` | Left out of the render-ready view because it has NaN (the message lists the missing ranges and reasons). |

```python
report = pack.exclusions
print(report.totals)
for entry in report.by_reason("licence_not_allowed"):
    print(entry.spectrum_id, entry.license, entry.detail)
```

## 8. Determinism

* **Content.** Building twice from the same inputs, options and grid gives identical content:
  `pack == other` and equal `content_sha256`. Arrays are compared bit for bit, NaN included.
* **Input order.** The order of the input files does not matter: files are processed in
  collection-id order and spectra are sorted by id (plain string order, so `s10` sorts before
  `s2`). The order of rows within a file does not change any spectrum, value, class or
  exclusion; it does change the file, hence the SHA-256 recorded for it in `sources`, and so the
  pack's `content_sha256`.
* **Where order or names legitimately matter.** Class rules are ordered (first match wins). The
  base name of a source file is recorded, so a renamed file gives a different pack; its
  directory is not recorded. Ids carry their collection id, so an id clash across files can only
  mean the same collection was given twice; that raises `DuplicateCollectionError` (in either
  order), and nothing is merged or overwritten. A repeated id inside one file is refused by the
  reader.
* **Nothing machine-specific.** No time stamp, host name or absolute path is stored unless you
  supply `created`.
* **Bytes.** The saved Parquet file is byte-identical for equal content in the same environment
  (asserted by a test, on the machine and library versions the tests run with). Only
  `content_sha256`, which is over the values and metadata and not over Parquet encoding, is
  promised across pyarrow versions and platforms.
* **Randomness.** Only `sample` is random, and only through the caller's `Generator`.
* **Read-only.** Arrays returned by the pack are read-only; the pack and its records are
  immutable, and `pack.metadata` returns a fresh copy.

## 9. Limits

* **No angular behaviour.** A pack holds one spectral value per wavelength: a Lambertian
  reflectance. There is no BRDF, no specular or retro-reflective lobe; no open measured spectral
  BRDF database covers the SWIR. Angular models are a later work package.
* **No mixing.** Spectra are not mixed, unmixed or averaged; a pack holds the measured spectra,
  not intimate or areal mixtures. Sub-pixel mixing happens in the renderer.
* **No transmittance or emissivity use yet.** A pack can hold one non-reflectance quantity
  (`Selection(quantity="transmittance")`), but nothing in ORSS consumes one yet; a pack holds a
  single quantity.
* **Point samples.** Source spectral resolution (bandpass) and measurement uncertainty are not
  read or propagated; values are treated as point samples at the source wavelengths, joined by
  straight lines. A pack value is a bin mean where the source resolves the bin and a point value
  elsewhere (section 4.5): the two are different definitions of the same grid sample, told
  apart per spectrum only by `resampling` and the bin-mean share in `step_ratio`.
* **Gap filling is linear**, only for gaps up to 10 nm that pass the curvature guard; no
  spectral-library-based or physics-based reconstruction.
* **The noise screen is blind on coarse sampling.** Where source steps exceed `noise_max_step_nm`
  noise cannot be told from features, so no window is flagged there.
* **The noise threshold is a population statistic**: a few percent of genuinely noisy laboratory
  windows (low-signal detector noise) are flagged, and 0.27% of vegetation red-edge spectra.
* **Licence handling is mechanical.** It matches identifiers against an allowlist; it does not
  read licence texts (see section 3).
* **Coverage is a floor, not all or nothing.** Partly measured spectra (at least 60% of the pack
  range by default) are kept with NaN where they are not measured; the render-ready view still
  leaves them out until a per-run view replaces it.
