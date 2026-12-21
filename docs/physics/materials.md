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
5. [Classes, the per-run view and sampling](#5-classes-the-per-run-view-and-sampling)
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
pack uses `measurement_instrument_type`, `simulated` and `bandpass_fwhm` (section 5.2); the other
two are not copied.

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
| `geometries` | directional-hemispherical, bihemispherical, biconical, hemispherical-conical, hemispherical-directional | Allowlist of the library's `geometry` values. `unknown` (and `bidirectional`, `directional`) is excluded unless listed. |
| `include_simulated` | `False` | A spectrum whose source row is flagged `simulated` (a modelled or synthetic spectrum, not a measurement) is excluded as `simulated_excluded`; `True` keeps it. A row that states no processing is not flagged. |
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

### 2.x Building from JSON: the build request

A service that builds packs from JSON (HTTP, MCP, the web app) passes a `BuildRequest` instead of
Python objects: `build_pack(paths, grid, request={...})` takes the model, a mapping or a JSON
string. It holds the selection, the processing options, the class rules and the licence policy
**by name** (`commercial_redistributable` or `any_stated`), a `schema_version` and an optional
`created`; unknown fields are refused. The dataclasses (`Selection`, `ProcessingOptions`,
`ClassRule`) stay the internal form and the one place where a value is checked in depth; the model
checks types, vocabularies and obvious bounds, and its JSON Schema
(`build_request_json_schema()`, draft 2020-12, in the style of `orss schema export`; wiring it into
that command is the services layer's) carries the descriptions, enums and defaults. An invalid
request raises `InvalidBuildRequestError` whose `issues` start with the field path and say what is
valid.

```python
from orss.errors import InvalidBuildRequestError

built = build_pack(
    paths,
    grid,
    request={
        "selection": {"categories": ["soil", "vegetation"]},
        "class_rules": [{"class_name": "ground", "categories": ["soil"]}],
        "licence_policy": "commercial_redistributable",
    },
)
print(len(built), built.classes)
try:
    build_pack(paths, grid, request={"selection": {"geometries": ["biconical", "wide"]}})
except InvalidBuildRequestError as error:
    print(error.issues[0])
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
The record also stores the number of values from each rule (`bin_mean_count`, `point_value_count`;
they add up to the number of finite values, and `step_ratio` is their ratio) and the ranges of the
rule-2 values (`point_value_ranges_nm`, from `processing.point_value_ranges_nm`: bin edge to bin
edge, as the measured ranges are), since pack format 2.1.0 (section 6.3). The option `rebin_min_step_ratio` no longer exists:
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

## 5. Classes, the per-run view and sampling

### 5.1 Classes

Each spectrum gets a **class**. By default it is its `material_category`
(`mineral`, `soil`, `vegetation`, `water`, ...). Ordered `ClassRule`s override that: a rule has a
class name and either or both of `categories` and `name_patterns`; a spectrum takes the class of
the **first** rule that matches (all of its criteria), and a spectrum no rule matches keeps its
category. A class holds many spectra, and **no class is empty**: classes are derived from the
spectra, so a rule that matches nothing creates no class (asking for it raises
`UnknownMaterialClassError`). The class rules are recorded in the pack.

```python
rng = np.random.default_rng(42)
spectrum = pack.sample_uniform("vegetation", rng)
print(spectrum.record.spectrum_id, spectrum.record.license, spectrum.values.shape)
```

`pack.sample_uniform(class_name, rng)` draws one spectrum of the class uniformly over **all** its spectra,
partly measured ones included: it returns `members[rng.integers(len(members))]` over the class's
ids in sorted order, with the caller's `numpy.random.Generator`. The same generator state gives
the same spectrum; no global random state is used, and passing anything but a `Generator` raises
`TypeError`. It is a convenience for inspecting a pack. **A renderer draws from a per-run view
(5.3), by the sampling rule of 5.4**, so that it never gets a spectrum that is unusable for its run
and no dataset dominates. `pack.members(class_name)` lists the ids, `pack.classes` the class
names, `pack.get(spectrum_id)` one spectrum, and `pack.metadata["class_dataset_shares"]` the number
and share of each class's spectra that come from each dataset (derived from the records, not
stored).

### 5.2 Reflectance tier and measurement scale

A pack value is used as a **Lambertian reflectance** by the renderer. How good that is depends on
how the spectrum was measured, so every record carries two labels derived by rule from the source
row (`orss.materials.tiers`).

**Reflectance tier** (`reflectance_tier`), from the measurement geometry, with the expected error
of using the spectrum as a Lambertian reflectance (`orss.materials.TIERS`, `tier_info`):

| Tier | Geometry | Measured how | Expected error as a Lambertian reflectance |
|---|---|---|---|
| A | `directional_hemispherical`, `bihemispherical` | albedo-like: integrating sphere, or bihemispherical | a few percent (taken as 3% in `nominal_fraction`) |
| B | `biconical` | laboratory biconical: contact probe, leaf clip, lamp | about +14% for leaves against an integrating sphere, less for powders |
| C | `hemispherical_conical` | field, sun and sky illumination, conical view | up to about 14% against other illumination conditions; tens of percent off nadir or at low sun |
| D | `hemispherical_directional` | image-derived: airborne or spaceborne pixel | as C, plus residual atmosphere, mixed pixels and a 10 to 15 nm bandpass; not quantified |
| `unknown` | `bidirectional`, `directional`, `unknown` | not in A to D | not known |

Sources: G. Schaepman-Strub, M. E. Schaepman, T. H. Painter, S. Dangel and J. V. Martonchik,
"Reflectance quantities in optical remote sensing: definitions and case studies", *Remote Sensing
of Environment* 103 (2006) 27-42 (the quantities and the dependence on illumination and view
geometry); A. Hovi et al., *Remote Sensing* 10 (2018) 25 (the laboratory-versus-field difference
for leaves). The numbers are those of the WP-1.3 scientific review; they are typical sizes of the
error, not corrections, and the pack does not change a value because of its tier.

**Measurement scale** (`scale`): `sample` (a laboratory leaf, powder or material sample),
`canopy` (a field or image measurement of a surface at plot or pixel scale) or `unknown`. The
rule, by `measurement_scale(geometry, instrument_type)`, the first match:

1. instrument type `imaging_spectrometer`: `canopy` (a pixel of an image);
2. a laboratory instrument (`laboratory_spectrometer`, `ftir`): `sample`, except with a field or
   image geometry (`hemispherical_conical`, `hemispherical_directional`), which contradicts it:
   `unknown`;
3. geometry `hemispherical_directional`: `canopy`;
4. geometry `hemispherical_conical`: `canopy`;
5. geometry `directional_hemispherical`, `bihemispherical` or `biconical`: `sample`;
6. anything else: `unknown`.

The rule refuses to guess: where neither the geometry nor the instrument type says, the scale is
`unknown`. It uses no collection or dataset identity, because nothing in the data says that a
collection is of one scale. **Known limits.** A leaf measured outdoors in sunlight with a field
spectrometer is `hemispherical_conical` and so `canopy`, although it may be a leaf; the label says
how the measurement was made. A `biconical` spectrum of a canopy made with a lens is `sample`. A
pack read from format 2.0 has scale `unknown` throughout, since it did not record the instrument.

The record also holds `measurement_instrument_type` and `simulated` as the source states them
(`None` where it does not) and `bandpass_fwhm_nm`, the median of the source's `bandpass_fwhm` over
the pack range, in nm (converted from the source's unit: `um` times 1000; `cm-1` by
`dlambda = 1e7 dv / v^2`; zero and NaN widths do not count), or `None`.

### 5.3 The per-run view

A pack keeps partly measured spectra on **its** grid. A run has **its own** spectral grid and a
sensor that needs only some wavelengths. `pack.for_run(grid, needed, leave_out_nm=(), fill=None,
progress=None)` returns a `RunView` of the spectra that can be used for that run.

```python
from orss.materials import OPAQUE_WATER_VAPOUR_NM

run_grid = SpectralGrid.regular(400.0, 2500.0, 100.0)
view = pack.for_run(
    run_grid,
    [(450.0, 900.0), (1500.0, 1700.0)],
    leave_out_nm=OPAQUE_WATER_VAPOUR_NM,
)
print(len(view), view.classes, view.skipped_by_class)
print(view.composition["vegetation"])
```

*Arguments.* `needed` is a list of `(low_nm, high_nm)` ranges, or a `BandSet`, whose needed
ranges are each band's `support_nm` (the response's full support: for a Gaussian the truncation at
6 sigma, not the FWHM, which is far narrower). `leave_out_nm` lists ranges to leave out of the
need. The standard ones, `OPAQUE_WATER_VAPOUR_NM`, are **1340 to 1460 nm and 1790 to
1960 nm**: the water-vapour absorption bands near 1.38 and 1.88 micrometres, where the atmosphere
is nearly opaque, so almost no surface-reflected light reaches a sensor and a surface spectrum
there is neither measured reliably nor visible in the data (B.-C. Gao et al., *Remote Sensing of
Environment* 113 (2009) S17-S24, on these two bands). The limits are the conventional "bad band"
windows of hyperspectral products, a convention and not a measured property: give your own for a
different atmosphere. The needed ranges are merged and the left-out ranges subtracted
(`view.requested_ranges_nm`, `view.left_out_ranges_nm`, `view.needed_ranges_nm`); a needed range
outside the pack's grid or the run grid, nothing left to need, or a range (or what a left-out range
leaves of it) narrower than 1e-6 nm raises `InvalidRunRequestError` (it names what to change; if
every number is below 50 it says the values look like micrometres and gives the nanometre
version).

*What is kept.* A spectrum is kept if it is measured over **every needed wavelength**, tested on
both grids: every pack grid point and every run grid point whose bin (the grid's bin edges: the
midpoints between neighbours, the ends at the ends) overlaps a needed range by more than 1e-6 nm
has a finite value. A bin that merely touches the edge of a needed range by a rounding error does
not count, but one that overlaps it by half a step does: so a left-out range's edge nodes must be
measured if their bin reaches into a needed range. The others are skipped and counted:
`view.skipped` lists each with the reason (`unmeasured_in_needed_range`) and the needed ranges it
fails; `view.skipped_by_class` counts per class; `view.composition` gives, per class, its datasets
before (the pack) and after (the view) and the number skipped. A class with nothing usable is not
in `view.classes`, and asking for it says every spectrum of it was skipped.

*The values.* They are on `grid`. If `grid` equals the pack grid they are the pack's values,
identical bit for bit (NaN included). Otherwise each value is made from the pack grid by the
package's per-point rule (`processing.resample_to_grid`, section 4.5): the mean of the
piecewise-linear interpolant over the run bin where the pack resolves it (at least two pack points
in the bin, all measured), else the linear interpolation at the run wavelength, never extrapolated.
Averages and interpolations of values in [0, 1] stay in [0, 1]; the view clips the few-ulp
rounding of the bin means.

**The guarantee.** Inside the needed ranges (needed minus left out), every value of every
spectrum in the view is finite and in [0, 1]. This is checked by a property test over random
patterns of missing values and random ranges.

**Outside the needed ranges** a value may be NaN, and the view says so
(`view.has_missing_outside_needed`, `view.is_finite_everywhere`). *Decision.* The renderer needs a
finite reflectance at every transfer wavelength (ADR-0001: one NaN knot makes every band NaN), so
a view that is NaN somewhere cannot go to the renderer as it is. The view does not fill by
default: a filled value is not a measurement, and it should never appear without being asked for.
`fill="linear"` (`FillPolicy.LINEAR`, the recommended fill) and `fill="nearest"`
(`FillPolicy.NEAREST`) are the explicit, opt-in ways:

* **linear**: inside a gap between two measured values of the spectrum, the straight line in
  wavelength between the nearest measured value on each side, `v0 + (v1 - v0) (w - w0) / (w1 - w0)`;
  beyond the first or last measured value, that value held (never extrapolated with a slope).
  A convex combination of measured values, so it stays in [0, 1].
* **nearest**: the nearest measured value everywhere (the lower wavelength on a tie): a step
  across a gap, a constant beyond the ends.

*Why linear is recommended.* The nearest value is a step, and a step is wrong where a spectrum
slopes through an unmeasured gap. The review of WP-1.3b measured it on laboratory vegetation
spectra that are measured except inside the opaque water bands: the median absolute error of the
nearest-value fill against the true values was 0.19 at 1400 nm and 0.096 at 1875 nm; the straight
line between the measured edges gave 0.054 and 0.013. (The measurement is the reviewer's; the test
`tests/materials/test_view_spectra.py::test_linear_fill_is_the_straight_line_between_the_measured_edges`
checks the rule itself against the closed form.) Neither fill is a measurement: both are recorded.

Every range it filled is recorded per spectrum in `view.filled_ranges_nm` (bin edge to bin edge),
what was measured before the fill in `view.measured_ranges_nm`, and the policy in `view.fill`; a
spectrum that needs no fill has none. The values inside the needed ranges are never changed by the
fill. A caller that fills should treat the filled wavelengths as unconstrained: they lie outside
what the sensor needs, or in the ranges that were left out because the atmosphere hides them.

*Memory.* `for_run` tests the pack grid in blocks without copying the values, resamples only the
spectra that pass that test, in blocks of about four million values, and hands the one float32
result array to the view without a copy. On the real 24,654-spectrum pack (5 nm grid, needed
450 to 2400 nm minus the opaque water bands, 8,883 spectra kept) the peak resident memory above the
loaded pack (279 MiB) went, for run grids of 5, 2.5 and 1 nm, from +227, +487 and +1,123 MiB to +146,
+208 and +299 MiB. `progress(stage, done, total)` is called after each block (stages
`checking the pack grid` and `resampling to the run grid`, counts of spectra).

**A view spectrum is not a pack spectrum.** What the view hands out (`view.get(id)`, iteration,
`view.sample`, `sampler.draw`) is a `ViewSpectrum`: `record` (the pack's `SpectrumRecord`, which
describes the spectrum on the **pack** grid), `values` (the run grid), and the run-grid facts
computed from those values: `has_missing` (always `numpy.isnan(values).any()`),
`measured_ranges_nm` (the runs of finite run-grid values before any fill) and `filled_ranges_nm`.
Use these, not the record's `has_missing` and `measured_ranges_nm`, which differ whenever the run
grid or the fill changes the answer (on the real pack, 3,414 spectra with NaN on the run grid had
a pack record that said `has_missing=False`, and with a fill 15,869 spectra without NaN said
True). A property test checks the invariant on every spectrum of random views.

The view also records the content hash of the pack it was made from (`view.pack_sha256`) and
whether the grids were equal (`view.same_grid`). It is immutable.

### 5.4 Sampling

A pack class is not balanced. In OpenSpecLib v0.3.0 one EcoSIS dataset holds 85% of the vegetation
spectra and one marine-litter dataset 86% of the man-made ones (measured: section 5.5). Drawing
uniformly over spectra returns that dataset almost always, so the generated scenes would be
"vegetation as seen by one study". Sampling is therefore by a rule on a **per-run view**, so that a
draw is never a spectrum unusable for the run.

*The rule* (`SamplingOptions.mode`, default `hierarchical`). Uniform over the **datasets** of
the class (a dataset is a collection and a dataset id, or the collection's spectra with no dataset
id), then uniform over the **material names** within the dataset, then uniform over the **spectra**
of that name. For `D` datasets, `M_d` material names in dataset `d` and `N_dm` spectra of name `m`
in it, one spectrum has probability `1 / (D M_d N_dm)`. The two lower levels matter as much as the
top: one material name can be thousands of repeats of one sample. Alternatives: `uniform` (`1/N`:
the pack's own make-up) and `weighted` (the caller's `{spectrum_id: weight}`, covering every spectrum
the draw can return; weight 0 excludes).

*Scales are never mixed by default.* A leaf spectrum and a canopy spectrum are not interchangeable
(5.2). A class whose usable spectra have more than one `scale` **raises `MixedScaleError`** (naming
the scales and counts) when sampled, unless the caller chooses `SamplingOptions(scale="sample")`
(only that scale is drawn, and the probabilities are over it), or accepts the mix with
`SamplingOptions(mixed_scales=True)` (one pile). A class with a single scale needs no choice.

*Options per class and per draw.* The class that needs the choice is not the same for every class
(vegetation holds leaf and canopy spectra, soil only samples), so the options are chosen at three
levels, the most specific winning: `sampler.draw(class_name, n, options=...)` for one draw,
`view.sampler(seed, options_by_class={"vegetation": SamplingOptions(scale="canopy")})` for a class,
`view.sampler(seed, options)` for the rest. The probabilities of a class under one set of options
are computed once and kept in the sampler. `SamplingOptions` is immutable and hashable: its
`weights` are copied into a read-only mapping when it is made (changing your dict afterwards
changes nothing), may be Python or NumPy numbers, must each be finite and >= 0, and must sum to a
finite number greater than 0: weights of 1e308 each overflow when added and are refused instead of
being normalised to zero. A bad `seed` (not a non-negative integer or a `SeedSequence`), an `options`
that is a dict (use `SamplingOptions.from_dict`) or an `options_by_class` that is not a mapping
raise `SamplingError`.

*Independence of classes.* `view.sampler(seed)` returns a `ClassSampler` whose draws of each class
come from a generator of its own: `numpy.random.default_rng` of a `SeedSequence` with the seed's
entropy and a spawn key extended by four 32-bit words of the SHA-256 of the class name
(`class_generator`). Drawing class A, in any amount and order, never changes the draws of class B;
the same seed and class name give the same stream everywhere. The draws of one class continue its
stream, so keep the sampler for a run. `view.sample(class_name, rng)` draws one spectrum with a
generator the caller owns; draws of several classes from one generator share its stream and are
order dependent, so use the sampler where that matters. All randomness comes from a `Generator`;
no global state is read or changed. (`MaterialPack.sample_uniform(class_name, rng)` is the
uniform draw over the **whole pack**: it ignores the scale, can return a spectrum with NaN, and is
for inspection; a renderer uses the view's sampler.)

```python
from orss.materials import SamplingOptions

sampler = view.sampler(
    np.random.SeedSequence(2026),
    options_by_class={"vegetation": SamplingOptions(mode="uniform")},
)
drawn = sampler.draw("vegetation", 3)
print([d.record.spectrum_id for d in drawn])
print(view.probabilities("vegetation"))
```

### 5.5 Measured on the OpenSpecLib v0.3.0 release

Default pack (`SpectralGrid.regular(400, 2500, 5)`, default selection, policy and processing,
`ORSS_OPENSPECLIB_DIR` pointing at the release): 24,654 spectra, built in 12 s. Reproduced with
margins by `tests/materials/test_run_view_external.py`.

**Spectra per class, by tier and scale** (tiers A to D; `sample` or `canopy`; every spectrum has
a known scale here because every kept spectrum has a geometry in A to D):

| Class | Spectra | A | B | C | D | sample | canopy |
|---|---:|---:|---:|---:|---:|---:|---:|
| vegetation | 14,618 | 1,974 | 1,920 | 1,525 | 9,199 | 3,894 | 10,724 |
| man_made | 5,988 | 0 | 2,094 | 449 | 3,445 | 2,094 | 3,894 |
| mixture | 1,738 | 2 | 60 | 1,676 | 0 | 62 | 1,676 |
| mineral | 709 | 0 | 709 | 0 | 0 | 709 | 0 |
| npv | 653 | 0 | 646 | 7 | 0 | 646 | 7 |
| water | 579 | 0 | 7 | 1 | 571 | 7 | 572 |
| soil | 189 | 1 | 2 | 59 | 127 | 3 | 186 |
| organic_compound | 157 | 0 | 157 | 0 | 0 | 157 | 0 |
| snow_ice | 10 | 0 | 10 | 0 | 0 | 10 | 0 |
| other | 7 | 0 | 7 | 0 | 0 | 7 | 0 |
| rock | 6 | 2 | 3 | 1 | 0 | 5 | 1 |
| **all** | **24,654** | **1,979** | **5,615** | **3,718** | **13,342** | **7,594** | **17,060** |

Vegetation, man-made, mixture, soil and water all hold both scales, so sampling them without
choosing a scale raises `MixedScaleError` (5.4). In the pack, 17,206 spectra state their processing
without `simulated` and 7,448 state none; the release flags no spectrum `simulated`, so excluding
them by default changes nothing here (no `simulated_excluded` entry in the exclusion report).

**Usable spectra per class for a run** (`pack.for_run`; needed ranges are each band's full
support, the response down to 2^-9, from `SensorSpec.band_table()`; "opaque" is 1340 to 1460 and
1790 to 1960 nm). Sentinel-2A (13 bands, 428.9 to 2320.8 nm; run grid = pack grid; band 10's
support, 1354 to 1393 nm, is inside the opaque range). Generic 10 nm hyperspectral (211 bands,
run grid 400 to 2500 nm at 10 nm; the first and last band's support reaches 385 and 2515 nm, outside
the pack's grid, so the supports are cut to 400 to 2500 nm here, which `for_run` does not do for you):

| Class | Pack | S2A, opaque needed | S2A, opaque left out | Generic, opaque needed | Generic, opaque left out |
|---|---:|---:|---:|---:|---:|
| vegetation | 14,618 | 5,252 | 6,507 | 2,000 | 2,062 |
| man_made | 5,988 | 747 | 775 | 628 | 631 |
| mixture | 1,738 | 1,707 | 1,716 | 40 | 40 |
| mineral | 709 | 594 | 597 | 574 | 575 |
| npv | 653 | 650 | 650 | 4 | 4 |
| water | 579 | 4 | 4 | 3 | 3 |
| soil | 189 | 62 | 62 | 23 | 23 |
| organic_compound | 157 | 140 | 140 | 130 | 130 |
| snow_ice | 10 | 10 | 10 | 3 | 3 |
| other | 7 | 7 | 7 | 7 | 7 |
| rock | 6 | 3 | 3 | 2 | 2 |
| **all** | **24,654** | **9,176** | **10,471** | **3,414** | **3,480** |

Most of what is lost is image-derived spectra (tier D) that are not measured in some of the
sensor's bands. Of the 14,183 spectra the Sentinel-2A view (opaque ranges left out) skips, 12,098
are tier D: all 5,102 DLR urban and 6,996 of GHISA's, which do not measure the blue bands (429 to
535 nm: 12,500 spectra fail there; 7,143 also fail 932 to 958 nm and 6,630 fail 2084 to 2321 nm).
All 571 water spectra of DLR are skipped, which is why water falls to 4. Leaving out the opaque
ranges recovers 1,295 Sentinel-2A spectra (1,255 of them vegetation) and 66 for the generic sensor.

**Dataset shares per class** (share of the largest dataset; uniform sampling is the pack's
make-up, hierarchical gives every dataset `1/D`). Pack, Sentinel-2A view with the opaque ranges
left out:

| Class | Pack: datasets | uniform, largest | hierarchical | S2A view: datasets | uniform, largest | hierarchical |
|---|---:|---:|---:|---:|---:|---:|
| vegetation | 9 | 0.478 (GHISA CONUS) | 0.111 | 7 | 0.308 (EcoSIS dd94f09c) | 0.143 |
| man_made | 15 | 0.575 (DLR urban) | 0.067 | 9 | 0.729 (MADLIB ds02) | 0.111 |
| mixture | 2 | 0.963 (EcoSIS c7b6affd) | 0.500 | 2 | 0.976 | 0.500 |
| npv | 5 | 0.985 (EcoSIS 85ca4a2e) | 0.200 | 3 | 0.989 | 0.333 |
| soil | 5 | 0.672 (DLR urban) | 0.200 | 4 | 0.419 | 0.250 |
| water | 4 | 0.986 (DLR urban) | 0.250 | 2 | 0.750 | 0.500 |

(The shares quoted in the work package, 85% of vegetation from one EcoSIS dataset and 86% of
man-made from one marine-litter dataset, were measured on the earlier pack before partly measured
spectra were kept; the DLR and GHISA image spectra now dilute them in the pack and the Sentinel-2A
view, where the marine-litter dataset, MADLIB ds02, still holds 73% of the man-made spectra.) A
class with one dataset (mineral, organic_compound, snow_ice) cannot be balanced by this rule, and
the rule's second level then does the work: material names.

## 6. The pack file

`pack.save(path)` writes **one Parquet file**, atomically (section 6.7), readable with any Parquet
reader. `MaterialPack.load(path)` reads it back, refusing a file that is oversized (6.5), malformed,
corrupted or not self-consistent (6.6). It does **not** make the file trustworthy: see 6.4 and the `expected_sha256` argument of 6.6.

### 6.1 Layout

One file, two kinds of row group, no sidecar files:

1. **Spectrum row groups** (250 spectra each, zstd, page checksums on), one row per spectrum,
   sorted by `spectrum_id`:

| Column | Arrow type | Content |
|---|---|---|
| `spectrum_id`, `class_name`, `collection_id`, `original_id`, `name`, `material_name`, `material_category`, `quantity`, `geometry`, `reflectance_kind`, `license`, `citation`, `source_file`, `source_wavelength_unit`, `resampling`, `reflectance_tier`, `scale` | `string` | From the source row and the build (`citation` is the dataset's if it has one, else the collection's; `source_file` is the file's base name); the tier and scale of section 5.2. |
| `dataset_id`, `measurement_instrument_type` | `string`, nullable | The row's dataset and instrument type, or null. |
| `license_basis` | `list<string>` | The licence keys that admitted the spectrum. |
| `source_min_nm`, `source_max_nm`, `step_ratio`, `clip_max_excursion` | `double` | Source axis extent, the share of finite pack values that are bin means (`step_ratio`, section 4.5), largest clipped excursion. |
| `source_samples`, `clipped_samples`, `bin_mean_count`, `point_value_count` | `int64` | Number of source samples; number of pack values clipped; number of finite pack values made by each resampling rule (4.5). |
| `source_max_step_nm`, `measured_fraction` | `double` | Largest source step in the pack range; measured fraction (4.6). |
| `noise_sigma_median`, `noise_sigma_max`, `bandpass_fwhm_nm` | `double`, nullable | Noise estimate of 4.4, or null; median source bandpass in nm over the pack range, or null. |
| `measured_low_nm`, `measured_high_nm`, `filled_low_nm`, `filled_high_nm`, `missing_low_nm`, `missing_high_nm`, `clip_first_nm`, `clip_last_nm` | `list<double>` | Measured, filled, missing and clipped ranges as parallel lists. |
| `missing_reason` | `list<string>` | The reason of each missing range. |
| `clip_sign` | `list<int64>` | +1 or -1 per clipped range. |
| `point_value_low_nm`, `point_value_high_nm` | `list<double>` | The ranges of the rule-2 (point) values, bin edge to bin edge. |
| `has_missing` | `bool` | True if the values contain NaN: **check it (or `measured_ranges_nm`) before using a sampled spectrum**. |
| `simulated` | `bool`, nullable | The source row's `simulated` flag: true, false, or null if it states no processing. |
| `point_ranges_recorded` | `bool` | False only for a spectrum read from a format 2.0 pack, whose point-value ranges were never recorded (the lists are then empty and the record's `point_value_ranges_nm` is `None`). |
| `values` | `list<float>` | The spectrum on the pack grid, `float32`, exactly the grid's length. |
| `section_name`, `section_data` | `string`, `binary` | Null in these rows. |

2. **Two section row groups**, one row each, after the spectra: `section_name` is `sources`, then
   `exclusions`; `section_data` holds that table as canonical JSON (sorted keys, no spaces),
   compressed by Parquet's zstd; every spectrum column is null. `sources` is a list with, for each
   input file in collection-id order, `file_name`, `sha256` of the file's bytes, `collection_id`,
   `format_version`, `num_rows` and the complete OpenSpecLib `footer` (title, citation, licence
   definitions, datasets). `exclusions` is the exclusion report of section 7.

A reader that only wants spectra reads the first row groups (`pq.ParquetFile(path).read_row_group(i)`
for `i < num_row_groups - 2`) or filters on `section_name IS NULL`: a plain `read_table` also returns
the two section rows, whose `spectrum_id` is null. An empty pack has no spectrum row group.

The Arrow schema is not stored in the file (it repeated the footer), and column statistics are not
written; both would be bytes `load` could not check. A real pack of 24,652 spectra on a 5 nm grid
went from 36.0 MB (11.8 MB of it footer) to 24.6 MB (0.3 MB footer, of which 5 KB is the key-value
entry; the 4.9 MB exclusion report is 78 KB as a section).

**Footer.** The file's one key-value entry, `orss_material_pack`, is UTF-8 JSON (canonical) with:

| Key | Content |
|---|---|
| `pack_format_version` | `"2.1.0"`; see 6.3. |
| `software` | `{"name": "orss", "version": ...}`. |
| `created` | The RFC 3339 time given to `build_pack(created=...)`, or null. |
| `grid_wavelength_nm` | The pack grid, nm (float64). Stored here only. |
| `selection`, `required_coverage_nm` | The selection and the coverage actually required. |
| `licence_policy` | The policy: name, allowed keys, pinned references, `admit_any_stated`, description. |
| `processing` | The `ProcessingOptions`. |
| `class_rules` | The ordered class rules. |
| `licences_included` | Licence to number of spectra in the pack. |
| `content_sha256` | The content hash (6.4). |

Each piece of metadata is stored once. `pack.metadata` returns all of the above plus `sources`,
`exclusions`, and two views **derived from the sources' footers** (not stored): `licence_definitions`
(per collection, its `license_refs`) and `citations` (per collection, the collection citation and
each dataset's).

```python
import json

import pyarrow.parquet as pq

path = pack.save(out_dir / "materials.parquet")
footer = json.loads(pq.read_metadata(path).metadata[b"orss_material_pack"])
print(
    pq.read_metadata(path).num_rows - 2,
    footer["pack_format_version"],
    footer["content_sha256"][:12],
)
assert MaterialPack.load(path) == pack
```

**Render-ready view.** The renderer needs a material table with no NaN and values in [0, 1]
(ADR 0001, decision 5: one NaN knot makes every band NaN; reflectance must lie in [0, 1]).
`pack.render_ready()` returns a pack without the spectra that contain NaN, adding them to the
exclusion report as `unfilled_gap` and recounting `licences_included`; it returns the pack itself if
there is nothing to remove. It asks for a spectrum measured over the whole **pack** range; a run
asks only for what its sensor needs, on its own grid, with `pack.for_run` (5.3), which is what a
renderer should use. Every pack, render-ready or not, has values in [0, 1] wherever they are
not NaN: the constructor refuses anything else, and so does `load`.

### 6.2 What `load` produces

`MaterialPack(grid, values, records, metadata)` is as strict as `load`: it sets the format
version itself (a different `pack_format_version` in `metadata` is refused), requires the `sources`
and `exclusions` sections, refuses unknown or missing footer keys (naming them), non-JSON metadata
and text a file cannot store (a lone surrogate), ignores the derived keys, and re-runs the licence
and accounting checks of 6.6 step 4. So every way of making a pack (`build_pack`, `load`,
`render_ready`, the constructor, an upgraded 2.0 file) produces one that `save` writes and `load`
reads back; `tests/materials/test_pack_integrity.py` round-trips each. `pack.format_version` is the
format version of the file the pack was read from ("2.0.0" for an upgraded file), and
`pack.metadata["pack_format_version"]` is the version a `save` writes.

`values` is read row group by row group into one float32 array; the metadata columns stay Arrow
arrays (strings as dictionaries); the `SpectrumRecord` objects of `pack.records` are made, 1,024 at a
time, when first used. Loading the 24,652-spectrum pack above takes 0.8 s and 260 MB peak (it took
5.9 s and 1.15 GB when every column was turned into Python objects first).

### 6.3 Format version

The version is `MAJOR.MINOR.PATCH` (digits, no leading zeros). A reader of version `R` accepts a
file of version `F` when `F.major == R.major` and `F.minor <= R.minor` (any patch). A file with
**another major**, or the same major with a **greater minor**, is refused with `PackVersionError`
whose message names both versions; so is a string that is not `MAJOR.MINOR.PATCH`. A minor
version only *adds* fields a reader of that minor understands (an older reader of the same major
would ignore them, which is why it refuses them); a major version changes or removes something.
A patch changes no field.

| Version | Added or changed |
|---|---|
| 1.0.0 | First format: one row per spectrum, everything else in one footer JSON, an Arrow schema copy. |
| 1.1.0 | Partly measured spectra: `measured_*`, `missing_*`, `filled_*`, `clip_*`, `noise_sigma_*`, `has_missing`, NaN in `values`. |
| 2.0.0 | **Major.** Sources and exclusion report moved to section row groups; `licence_definitions` and `citations` derived, no longer stored; no Arrow schema copy, no statistics; page checksums; `values` as a plain list; new content hash encoding (6.4); limits (6.5); consistency checks on load (6.6). A 1.x file is refused: rebuild it. |
| 2.1.0 | **Minor** (WP-1.3h; no format change in WP-1.3j: the record fields `missing_ranges` and `clip_ranges` are named `missing_ranges_nm` and `clip_ranges_nm` in the API, and the columns `missing_low_nm`, `clip_first_nm` and so on already carried the unit). Added record columns: `reflectance_tier`, `scale`, `measurement_instrument_type`, `simulated`, `bandpass_fwhm_nm`, `bin_mean_count`, `point_value_count`, `point_value_low_nm`, `point_value_high_nm`, `point_ranges_recorded` (10 of the 48 record columns); no footer key. The selection records `include_simulated`. |

A change that adds a field in a later release is a new minor (2.2.0), with its row added here.

**Reading an older minor version.** A file of format 2.0.x is read: its recorded hash is checked
with the 2.0 encoding (the 38 record columns it had), then the new columns are filled from what
the file holds (`orss.materials.pack._upgrade`): the tier from the geometry; `bin_mean_count`
from the bin-mean share (`step_ratio`) and the number of finite values, `point_value_count` the
rest; the scale `unknown` (the instrument type was not recorded, and the rule refuses to guess);
no instrument type, `simulated` flag or bandpass; and `point_ranges_recorded` false. The pack in
memory has the **current** content hash, which differs from the file's, and reports the file's
true version as `pack.format_version` ("2.0.0"); saving it writes format 2.1.0. A file of a greater
minor than this reader's is refused.

**The column rule.** A file is read with the columns of the version it declares and no others: a
file declaring 2.0.x must have exactly the 38 record columns of 6.1 without the ten of 2.1.0, and
one that carries a 2.1-only column (`scale`, `simulated`, ...) is refused with a message naming the
columns, as is a 2.1 file missing one. Re-encoding a pack as "2.0.0" with a recomputed hash
therefore does not make it load as a 2.0 pack with the scales silently dropped.

### 6.4 The content hash

`content_sha256` is an **unkeyed SHA-256**. It protects against accidental corruption (a bad disk, a
truncated copy, a flipped bit) and identifies a pack's content for provenance: equal content, equal
hash. It is **not tamper protection**: anyone who edits a pack can recompute it, and the result loads.
What `load` does beyond it is in 6.6. What protects against a *relabelled* pack is **provenance**:
`load(path, expected_sha256=...)` with a hash the caller obtained from a trusted source (6.6 step 5).

The hash covers everything the API returns. It is SHA-256 of these parts in order, each framed as
`u32 little-endian length of the label | label (UTF-8) | u64 little-endian length of the payload |
payload`:

1. `domain`: the bytes `orss-material-pack-content/2`.
2. `footer`: canonical JSON (sorted keys, `,` and `:` separators, UTF-8, no NaN) of the footer
   object without `content_sha256`.
3. `sources`, `exclusions`: canonical JSON of each section (`null` if the pack has none).
4. `grid`: the grid as little-endian float64.
5. Each record column in the file order of 6.1 (the 48 columns before `values`; the 38 of format 2.0
   for a file of that version), as logical content,
   independent of encoding and row groups. For a column `c`:
   * string: part `c.lengths` (int64 little-endian per row, UTF-8 byte length) then `c.bytes` (the
     UTF-8 bytes concatenated);
   * `double`, `int64`: part `c`, little-endian, one per row; `bool`: one byte per row;
   * nullable (`dataset_id`, `measurement_instrument_type`, `noise_sigma_median`, `noise_sigma_max`,
     `bandpass_fwhm_nm`, `simulated`): first part `c.valid` (one byte per
     row, 1 for a value), then the parts above with a null counted as the empty string, 0 or false;
   * list: part `c.row_lengths` (int64 per row), then the flattened items as a column named `c.item`.
6. `values`: all spectra, row after row, as little-endian float32 (NaN bits as they are).

`tests/materials/packfile.py` re-implements this encoding with `struct` and `hashlib` and a test
records the hash of a fixed pack as a literal.

### 6.5 Limits

`MaterialPack.load(path, *, policy=None, limits=DEFAULT_PACK_LIMITS)`. A file over a bound is refused
with `PackLimitError` (a `MaterialPackFormatError`) whose `limit` names the field of `PackLimits`.
What is checked, and from what, **before** any data page is decoded:

* the footer length word and the footer's size (`max_footer_bytes`);
* from the footer's Thrift bytes, read by a small reader of our own (`_parquet_footer.py`: pyarrow 26
  aborts the whole process when it builds the metadata object of a column chunk from a footer
  whose size fields were flipped, and `load` must not), for **every column chunk** of every row
  group, the `num_values` and the uncompressed size, which are what bound what decoding would
  allocate (the compressed or encoded `total_byte_size` does not: run-length and dictionary pages
  make a 25-million-value list a few kilobytes on disk):
  * a scalar column has one slot per row;
  * `values` has exactly rows x grid points slots (`max_value_bytes`); another count is refused as
    a length that differs from the grid;
  * every other list column has at most rows x `max_list_length` items (`max_list_length`);
  * a text column's uncompressed size is at most slots x (`max_string_bytes` + 16) + 64 KiB;
  * the numeric record columns' slots, at 8 bytes each, are summed against `max_record_bytes`;
  * a section row group has one slot per column and `section_data` at most `max_section_bytes`
    plus 4,096 bytes of framing uncompressed.

Strings are read as dictionaries, so a repeated long string is measured, not expanded. The exact
lengths of strings and lists and the decoded metadata total are checked after each row group is
read and before it is expanded. The limits apply under both presets; a refused bomb costs a few
megabytes (WP-1.3j measured, peak resident memory above the interpreter: a 25-million-float `values`
cell 425 MiB before, 0.4 MiB after; a 12.5-million-item list column 285 MiB before, 0.4 MiB after;
`tests/materials/test_pack_bombs.py`, in a subprocess).

| `PackLimits` field | Default | Tight preset | What it bounds | Origin of the default |
|---|---|---|---|---|
| `max_grid_points` | 10,000 | 2,500 | wavelengths on the grid | 2,151 at 1 nm over 350 to 2500 nm (the OpenSpecLib extent); 0.25 nm over that span is 8,601 |
| `max_rows` | 100,000 | 5,000 | spectra | the largest pack built has 26,755; the whole v0.3.0 release has 47,552 rows, so no pack of it can have more; 2 times the release |
| `max_value_bytes` | 1 GiB | 64 MiB | rows x grid points x 4 | the largest pack built (the release under `ANY_STATED`, 400 to 2500 nm at 1 nm) has 26,755 x 2,101 x 4 = 225 MB of values; 4.5 times |
| `max_footer_bytes` | 4 MiB | 1 MiB | the Parquet footer | the largest real footer is 0.34 MB (327,372 bytes of Parquet metadata, 15,410 of key-value JSON); row-group metadata grows by about 12 bytes per spectrum, so 100,000 spectra need 1.2 MB; 12 times |
| `max_section_bytes` | 64 MiB | 8 MiB | each section, uncompressed | the real exclusion report is 4.9 MB for 22,900 entries; 12 MB if every release row were excluded |
| `max_record_bytes` | 256 MiB | 16 MiB | all decoded metadata columns | the largest pack's decode to about 22 MiB; 11 times |
| `max_string_bytes` | 16 KiB | 2 KiB | one string value | the longest real string is a 481-byte citation |
| `max_list_length` | 5,000 | 256 | one range or basis list | at most grid/2 runs; the longest real list has 88 items |

`DEFAULT_PACK_LIMITS` is for packs you built. For a file from a source you do not control pass
`limits=TIGHT_PACK_LIMITS` (or your own `PackLimits`); the tight preset loads packs of up to 5,000
spectra on up to 2,500 points. A refused file costs a few megabytes of memory
(`tests/materials/test_pack_limits.py` measures peak resident memory in a subprocess).

One residual risk, which the footer check does not remove: the page header inside a Parquet file carries its own uncompressed size, which
Arrow trusts; a file that lies in a page header can make Arrow allocate up to that one page's
claimed size (below 2 GiB) before it fails. `load` checks the footer's sizes, not the page headers.

### 6.6 What `load` verifies, and what it does not

In this order; each failure is a `MaterialPackFormatError` (or a subclass) naming the file. A path with no file is a `PackNotFoundError` (also a `FileNotFoundError`, not a format error). `load` takes an optional `progress(stage, done, total)` callback for long loads.

1. **Limits** (6.5).
2. **Structure.** A Parquet file with exactly the columns and types of 6.1 in that order, the one
   footer key and no other key-value entry; JSON footer with exactly the keys above (an unknown key
   is refused, and so is a key given twice anywhere in the footer JSON: the last would win silently
   and the hash would not change); format version (6.3); a valid grid (finite, strictly increasing,
   at most `max_grid_points`: the 100 nm to 1 mm extent is checked by `build_pack`, not by `load`);
   Parquet page checksums (written and verified: pyarrow 26 supports both); every `values` list of
   the grid's length with no nulls; values in [0, 1] or NaN, and NaN exactly where `has_missing`;
   no nulls in non-nullable columns; finite numbers; parallel range lists of equal length; sorted,
   unique ids; section row groups where and what they should be, with null spectrum columns; both
   sections canonical JSON; an exclusion report whose totals agree with its entries.
3. **Content hash.** The recorded `content_sha256` equals the one computed over everything the API
   returns (6.4). This is what refuses a changed citation, exclusion report, value or footer key
   when the writer did not recompute the hash.
4. **Internal consistency that does not trust the hash**, so a forged file with a recomputed hash
   still has to be self-consistent:
   * for every spectrum, the recorded `licence_policy` (rebuilt from the file, with its pinned
     `LicenseRef-` definitions) is run on the spectrum's `license` against the licence definitions
     stored in `sources`. A spectrum the policy does not admit, or whose `license_basis` differs
     from the policy's answer, makes the load fail with `PackLicenceError` naming the spectrum;
   * a recorded policy named like a built-in policy (`commercial_redistributable`, `any_stated`)
     may not admit anything the built-in does not (so false entries are refused); a narrower one
     loads;
   * `licences_included` equals the count of the spectra's licences;
   * every spectrum's `citation` is the one the stored sources give for its collection and dataset,
     and its `source_file` is the file the sources record for its collection;
   * no id is both in the pack and in the exclusion report, and for each collection spectra plus
     exclusions equal the `num_rows` of its source (so adding or removing spectra or report
     entries is caught).
5. **Your policy, and where the file came from.**
   * `load(path, policy=p)` additionally requires every spectrum's licence to be admitted by `p`,
     run against the licence definitions stored **in the same file** (`PackLicenceError`, spectrum
     named). It checks that the file's claims are consistent with `p`; it does **not** protect
     against a file whose claims were changed: a pack relabelled through the public API (the
     records changed to `CC-BY-4.0`, the recorded policy and counts changed with them, saved) is
     self-consistent and loads under `policy=COMMERCIAL_REDISTRIBUTABLE`.
   * `load(path, expected_sha256=h)` compares the file's recorded content hash with `h` (64
     lower-case hex digits) **before any data is read** and raises `PackIntegrityError` (with
     `expected` and `found`) if they differ. Take `h` from a trusted source (a release note, a
     signed manifest, your own build record). This is what refuses the relabelled pack. (Step 3
     has shown that the recorded hash matches the content, so a file that passes both is the pack
     you expected.)

```python
import dataclasses

from orss.errors import PackIntegrityError
from orss.materials import COMMERCIAL_REDISTRIBUTABLE

research = build_pack(paths, grid, policy=ANY_STATED)  # includes a CC-BY-NC-4.0 spectrum
trusted_sha256 = research.content_sha256  # as published by whoever built it
records = [
    dataclasses.replace(r, license="CC-BY-4.0", license_basis=("CC-BY-4.0",))
    for r in research.records
]
metadata = research.metadata
metadata["licence_policy"] = COMMERCIAL_REDISTRIBUTABLE.to_dict()
metadata["licences_included"] = {"CC-BY-4.0": len(records)}
forged = MaterialPack(research.grid, research.values, records, metadata)
forged_path = forged.save(out_dir / "relabelled.parquet")
# The policy check alone is satisfied: the file's claims are consistent with it.
MaterialPack.load(forged_path, policy=COMMERCIAL_REDISTRIBUTABLE)
# The hash from a trusted source is not.
try:
    MaterialPack.load(forged_path, expected_sha256=trusted_sha256)
except PackIntegrityError as error:
    print(error.expected[:12], error.found[:12])
else:
    raise AssertionError("the relabelled pack must be refused")
```

What `load` does **not** verify: that the file was written by anyone you trust (a forger can write
a self-consistent pack with a recomputed hash, including different values, relabelled licences
or a custom-named policy that admits what it likes: `policy=` does not help, check where the file
came from and pass `expected_sha256`); that the recorded
sources (names, SHA-256, licence texts) are those of real files, since no collection file is read;
that a spectrum's values are the source's after processing; the truth of the free-text `description`
and `detail` fields. Parquet-level fields no reader of this format uses (for example the footer's
`created_by`, encoding lists and byte counts) are not checked: a bit flipped there loads to a pack
identical in every output.

### 6.7 Saving

`pack.save(path, overwrite=False)` builds the file in a hidden temporary sibling
(`.<name>.<random>.tmp`, created exclusively), flushes and syncs it, then gives it its final name:
without `overwrite` by a hard link (which fails if the name exists, so of several processes saving
to one name exactly one wins, and a file created meanwhile is never replaced), with `overwrite=True`
by an atomic rename. The temporary file is removed on any failure, including `KeyboardInterrupt`;
an existing target is untouched. A missing directory, a directory or a symbolic link as the target,
permissions or a full disk raise `PackWriteError` (with the `OSError` as `__cause__`); an existing
file raises `PackExistsError`. On a file system without hard links the no-overwrite commit falls
back to a check and a rename, which is not atomic against another creator of the same name.

## 7. The exclusion report

`pack.exclusions` is an `ExclusionReport`: every spectrum left out, sorted by id, each an
`Exclusion(spectrum_id, collection_id, reason, license, detail)` with the first check it failed
and a sentence with the numbers behind the decision. `report.totals` counts by reason,
`report.excluded_licences` counts spectra refused by the licence policy per licence,
`report.by_reason(code)` lists one reason. Accepted spectra plus excluded spectra equal the number
of input rows. The report is plain data: `report.to_dict()` is JSON-compatible and
`ExclusionReport.from_dict` reads it back (checking that the totals agree with the entries). In a
pack file it is the `exclusions` section (6.1): compressed, outside the footer, covered by the
content hash, and checked on load against the sources' row counts (6.6).

Reason codes, in the order the checks run:

| Code | Meaning |
|---|---|
| `quantity_not_selected` | The row's quantity is not the selected one. |
| `geometry_not_allowed` | Its measurement geometry is not in the allowlist. |
| `simulated_excluded` | Its source row is flagged `simulated` and `include_simulated` is False. |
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
* **A pack file is not authenticated.** `load` checks that a file is intact and self-consistent
  (6.6), not who wrote it; the content hash is unkeyed (6.4). Anything that must not be served
  is excluded by passing `policy=` to `load`, not by trusting the file.
* **Licence handling is mechanical.** It matches identifiers against an allowlist; it does not
  read licence texts (see section 3).
* **Coverage is a floor, not all or nothing.** Partly measured spectra (at least 60% of the pack
  range by default) are kept with NaN where they are not measured; the per-run view (5.3) keeps
  those measured over what the run needs.
* **The tier is a label, not a correction.** A pack value is a Lambertian reflectance whatever its
  tier; the expected error of 5.2 is a typical size from the literature, not a property of the
  spectrum. The scale rule can mislabel a leaf measured outdoors as `canopy` (5.2).
* **Sampling balances datasets, not truth.** The hierarchical rule gives every dataset the same
  weight; a small or poor dataset is then over-represented relative to its size. The caller's
  weights (5.4) are the tool for any other judgement.
* **A needed range outside the pack grid cannot be met.** `for_run` refuses it rather than
  cutting it; a sensor whose band supports reach beyond the pack's grid needs a pack on a wider
  grid, or an explicit range that is cut by the caller.
