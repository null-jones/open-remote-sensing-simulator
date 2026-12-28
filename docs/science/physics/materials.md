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
naming the rule. Files are read one row group at a time, in batches of at most 256 rows that
never span two row groups, so memory is bounded by one row group's limits (below), not by the
library or the file.

**What the reader checks, and what it does not.** The reader is a *safe consumer*, not a
validator: it checks what the pack needs, and everything it decodes, and it does not decode the
rest. It agrees with the OpenSpecLib conformance suite (120 collection fixtures, checked by
`tests/materials/test_conformance_external.py` when `ORSS_OPENSPECLIB_CONFORMANCE_DIR` points at
the suite) on 116 of them. Exactly four defects it does **not** detect, because they sit in
columns it does not read:

| Not checked | Why | Fixtures |
|---|---|---|
| Rule F13 for `values_stddev` (length, finite, non-negative, no null elements) | The column is not read. (F13 for `bandpass_fwhm` **is** checked: that column is read and exposed.) | `f13_negative_stddev`, `f13_null_element` |
| A corrupt data page in an extension column that is not read (`quality_notes`, the `sample_*` columns other than `sample_description`, `measurement_*` columns other than the eight it reads (WP-1.3k added `measurement_laboratory`, `measurement_venue`, `measurement_foreoptic` and `measurement_instrument`), `material_formula`, `values_stddev`) | Decoding it costs memory and time and no value reaches the pack. | `f1_corrupt_extension_page` |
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
| `MAX_PARQUET_FOOTER_BYTES` | 24 MiB | 645 694 (EcoSIS) | 39 x | the Parquet footer, from its length word in the last 8 bytes, before pyarrow parses it |
| `MAX_ROWS_PER_FILE` | 250 000 | 23 761 (EcoSIS) | 10.5 x | rows in one file, from the metadata |

The metadata is written by the file's producer; the batch checks bound the work after each
decoded batch whatever the metadata says, but a producer that lies in its metadata can still make
the reader decode one batch (at most 256 rows of one row group) before it is refused: the bound
on peak memory is one row group's limits, because batches no longer span row groups (measured
before: a batch of 256 rows over several row groups reached 1.06 GB from a 13 MB file although
every group passed its limit). The Parquet footer is checked from its length word before it is
parsed (a 30 MB footer used to cost 559 MB before refusal), and the row count from the metadata
(300 000 one-sample rows used to cost 24 s and 401 MB, because every row is checked whether or
not it is selected). Measured peak memory of a refused read: under 7 MB for the four hostile files of
`tests/materials/test_collection_limits.py` (5 million constant wavelengths in a 5 kB file; a
one-million-sample spectrum; a 30 MB name; 64 rows sharing a 1.2 MB name), against 71 to 253 MB
for the reader before.

**Selection** (`Selection`), checked in this order; the first failure is the spectrum's reason
code (section 7):

| Criterion | Default | Meaning |
|---|---|---|
| `quantity` | `reflectance` | One of `reflectance`, `transmittance`, `emissivity`. Absorbance is a logarithm, not a fraction, and cannot be packed. |
| `geometries` | directional-hemispherical, bihemispherical, biconical, hemispherical-conical, hemispherical-directional | Allowlist of the library's `geometry` values. `unknown` (and `bidirectional`, `directional`) is excluded unless listed, except for a laboratory measurement of unknown geometry (next row). |
| `assume_laboratory_geometry` | `True` | Owner decision of 2026-12-21 (WP-1.3k). A spectrum whose geometry is `unknown` is admitted, as a **reflectance factor**, if it is a laboratory measurement and is not simulated; its record says `geometry_assumed` (the spectrum's `geometry` stays `unknown`, its `reflectance_kind` is `reflectance_factor`, its tier `B` and its scale `sample`, all assumed). See "Unknown geometry" below. No effect if `unknown` is in `geometries`. |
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

**Unknown geometry (WP-1.3k).** OpenSpecLib records `unknown` for 3,852 spectra of v0.3.0 (the
format's rule is that a geometry is stated only when the source documents the setup). The default
used to exclude all of them. A laboratory spectrum of unknown geometry is a reflectance factor in
all but name (a lamp, a probe or a bench instrument, a conical view), so the default now admits
**measured laboratory** spectra of unknown geometry with `geometry_assumed = True`
(`Selection.assume_laboratory_geometry`), and a run can leave them out
(`pack.for_run(..., include_geometry_assumed=False)`; they are counted in `view.skipped` with the
reason `geometry_assumed_excluded`). What identifies a laboratory measurement
(`orss.materials.is_laboratory_measurement`, using no collection identity). A spectrum whose
`measurement_instrument` starts with `AVIRIS` (an airborne imager; v0.3.0 has one typed
`field_spectrometer`) is never one, under any rule. Otherwise, by the first matching rule:

1. `measurement_venue` is `outdoor`, `outdoors`, `field`, `airborne`, `spaceborne` or
   `greenhouse`: not laboratory.
2. `measurement_venue` is `laboratory` or `indoors`: laboratory.
3. `measurement_instrument_type` is `imaging_spectrometer`: not laboratory.
4. `measurement_instrument_type` is `laboratory_spectrometer` or `ftir`: laboratory.
5. Otherwise laboratory if `measurement_laboratory` names a laboratory, **except** a
   `field_spectrometer` spectrum with no data in both water-vapour bands
   (`orss.materials.lacks_water_bands`).

Rule 5 needs the exception because a laboratory also names itself for its field work: USGS
writes "USGS Spectroscopy Lab" on its rangeland, marsh, leafy spurge and oiled-shore plots as
well. Sunlight does not reach the ground in the water-vapour bands, so a spectrum measured under
the sky has nothing usable there and a lamp-lit one has. Among the USGS ASD spectra of **stated**
geometry this signature marks 32 of 33 natural-light spectra and 1 of 733 laboratory ones. The
test: in **both** 1360 to 1410 nm and 1820 to 1930 nm (inclusive), more than 30% of the source
samples are missing (NaN). A band that holds no sample (the spectrum does not reach it, or its
axis has none there) cannot be judged and counts as not missing, so **a spectrum is never refused
for its range**. It applies to `field_spectrometer` spectra under rule 5 only, not to other
instruments and not where a venue decides.

A spectrum flagged `simulated` is not a measurement and is never admitted this way. In v0.3.0
3,852 spectra are of unknown geometry; 583 enter the default pack (539 USGS, of which 268 are
typed `field_spectrometer`; 40 ECOSTRESS; 4 MADLIB, whose venue is `indoors`). The band test and
the AVIRIS rule keep out 150 USGS spectra that an earlier form of rule 5 admitted. The rest stay
out: simulated spectra (1,999 EcoSIS and 32 USGS), field spectra (GHISA 357 and 600 airborne or
image EcoSIS pixels), transmittance, and spectra the ordinary coverage and range rules refuse. The flag is the
caveat: the geometry is **assumed**, not documented, and the real source (for example some USGS
vegetation measured as a plant sample) may differ from a laboratory reflectance factor.

```python
from orss.materials import ALBEDO_GEOMETRIES, build_pack

albedos_only = build_pack(paths, grid, selection=Selection(geometries=ALBEDO_GEOMETRIES))
print(albedos_only.metadata["selection"]["geometries"])
```

### Building from JSON: the build request

A service that builds packs from JSON (HTTP, MCP, the web app) passes a `BuildRequest` instead of
Python objects: `build_pack(paths, grid, request={...})` takes the model, a mapping or a JSON
string. It holds the selection, the processing options, the class rules and the licence policy
**by name** (`commercial_redistributable` or `any_stated`), a `schema_version` and an optional
`created`; unknown fields are refused. The dataclasses (`Selection`, `ProcessingOptions`,
`ClassRule`) stay the internal form and the one place where a value is checked in depth; the model
checks types, vocabularies and obvious bounds, and its JSON Schema
(`build_request_json_schema()`, draft 2020-12; `orss schema export` writes it as
`schemas/material_pack_build_request.schema.json` with the spec schemas) carries the descriptions, enums and defaults. An invalid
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
| `LicenseRef-ECOSTRESS-Terms` | yes, if defined as "ECOSTRESS Spectral Library terms of use (NASA JPL)" | The ECOSTRESS library's own terms of use (owner decision of 2026-12-21, WP-1.3k): distributed free of charge, no standard licence attached, the provider's terms apply and ask for a citation. Admitted only with the whole reviewed definition; every pack that holds such spectra records the required citations (3.1). |
| `MPL-2.0` | yes | The licence of SLUM (owner decision of 2026-12-21, WP-1.3k). Commercial use and redistribution are allowed; the licence is file-level copyleft (3.1), so the spectra stay under it and every pack that holds them records a notice saying so. |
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

**Attributions and notices (3.1, WP-1.3k).** Some admitted licences oblige whoever holds the
spectra to carry a citation or a notice. `orss.materials.ATTRIBUTION_RULES` lists them
(`AttributionRule`), keyed by the SPDX leaf identifier of the licence that admitted the spectrum
(compared ignoring case, as SPDX does, so `mpl-2.0` and `MPL-2.0+` are also covered; of `A OR B` the first admitted operand counts, of `A AND B` every
one). `required_attributions` derives, from the pack's records and sources, one entry per such
licence: `licence`, `licence_url`, `collections`, `spectra` (the number in the pack),
`citations` (the collection's own citation from OpenSpecLib's footer, then the rule's fixed
ones), `source_urls` and `notice`. The list is the footer key `attributions` (pack format 2.2.0),
is empty if no such spectrum is in the pack, and is **checked on load**: a footer whose
`attributions` differs from the derived list is refused, so a pack cannot drop the citation by
editing the footer. `render_ready` recomputes it for the spectra it keeps.

* ECOSTRESS terms: the footer citation of v0.3.0 names Meerdink et al. 2019, Remote Sensing of
  Environment 230, 111196 only; the owner's instruction adds Baldridge et al. 2009, Remote Sensing
  of Environment 113, 711-715 (the ASTER library, `BALDRIDGE_2009`), so both are listed. Both
  references, including their DOIs, were checked against Crossref.
* MPL-2.0: the notice says the spectra remain under the Mozilla Public License 2.0, gives
  the licence URL and the source location. MPL-2.0 is **file-level** copyleft: a pack file that
  contains SLUM spectra is itself a file containing MPL-covered material, so it must be
  distributed under MPL-2.0 with the notice kept; other files, such as other packs, are not
  affected. This is a consequence for distributing the default pack, for the owner to confirm.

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
by the change of spectral variable (`docs/science/physics/spectral.md`, section 9).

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
  One limit serves both places that test it (`processing.clip_limit`: `clip_tolerance` times
  `1 + 1e-9`): `prepare` marks a sample out of range beyond it, and the pack-row check treats a
  value up to it (plus the float32 rounding of the pack) as a value to clip. Before WP-1.3i the
  pack-row check used `clip_tolerance + 1e-12`, so a sample between the two limits ended in an
  internal error.
* **Constant spectra.** If all finite values in the pack range are identical the spectrum is
  excluded as `constant_values`. A spectrum flagged `simulated` is exempt from this screen and
  from the provider-bridge screen: both detect artefacts of measurement files, and an ideal flat
  panel is constant and straight by construction.
* **Clipping** of small excursions within the tolerance happens on the **pack values**, after
  resampling (4.5), so that averaging happens first. Clipping noisy dark samples first biases a
  mean upward: a true 0.002 with noise sd 0.005 averages to 0.00315 after clipping each sample.
  The count of clipped pack values, the largest excursion and the ranges (with sign) are recorded.

### 4.4 Missing samples and gaps

A sample is marked **missing**, with a recorded range and reason, when it is:

| Reason | Definition |
|---|---|
| `not_finite` | NaN or infinite. |
| `axis_hole` | An interval between two consecutive source wavelengths whose spacing exceeds `max_gap_nm` **and** 2.5 times a reference step. The second condition stops a coarsely sampled instrument segment being read as a hole. For a run of consecutive wide steps that has samples on both sides, the reference is the larger of the medians of the (up to 5) steps just before the run and just after it, so the wide steps of the run itself never count (six or more wide steps in a row used to escape: their own median was wide: an absorption at 1000 nm read 0.35 against a true 0.10). A run that touches the first or last sample keeps the local median of the 10 nearest other steps (5 before, 5 after): the instrument's own coarse tail (ECOSTRESS: 86 steps of 20 nm from 800 nm; DLR: 17.8 nm above about 2300 nm) is sampling, not a hole. A source that omits wavelengths is therefore never bridged by a straight line. |
| `out_of_range` | See 4.3. |
| `zero_run` | Three or more consecutive exact zeros (fill values). Two are also a run when the spectrum's other values are far from zero: the median of its non-zero finite values in the pack range exceeds `zero_pair_min_median` (default **0.1**; `0` = pairs always count, a very large value = never). In a dark spectrum (median below 0.1) real values can be 0 twice in a row. |
| `noisy` | A window whose noise estimate exceeds `noise_threshold` (default **0.002**) **and** `noise_relative_threshold` (default **0.01**) times the window's median reflectance; fine screen and coarse screen, below. |
| `opaque_atmosphere` | Sunlit spectra only: the water-vapour bands, below. |
| `interpolated_by_provider` | A run of samples on one straight line, below. |
| `spike` | An isolated sample far from its neighbours' local fit, below. |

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

**Relative threshold (WP-1.3i item 1d).** A window is noisy only if its estimate is above both
`noise_threshold` (0.002) and `noise_relative_threshold` (0.01) times the median reflectance in
the window: a fixed 0.002 is 0.3 % of a reflectance of 0.6, which laboratory spectrometers
routinely show in their blue and detector edges. On the release (windows flagged by the fine
screen, laboratory geometries) the relative condition removed 64 % of the USGS windows (1,786 to
639; spectra 289 to 149), 37 % of the ECOSTRESS windows (1,036 to 650), 13 % of the EcoSIS
laboratory windows (4,453 to 3,894) and 21 % of the MADLIB windows (387 to 306).

**Coarse and resampled data (item 1c).** The fine screen has no estimate where the source steps
exceed `noise_max_step_nm` (2 nm), and sees nothing in data that a provider interpolated to 1 nm
from a coarser native step (its cubic residual of a linear interpolant is tiny). The coarse screen
(`estimate_coarse_noise`, option `coarse_noise_lag_nm`, default **10 nm**, 0 turns it off) uses
second differences at a lag `L`: `d_i = y_i - (y(x_i - L) + y(x_i + L)) / 2`, the two neighbours
read from the piecewise-linear interpolant. For independent noise of standard deviation `s`,
`d_i` has standard deviation `sqrt(3/2) s` at every lag; for a smooth feature it grows as `L^2`.
Per window of 150 nm (one per 25 nm segment) it takes the robust scale `sigma_L = 1.4826
median|d_i| / sqrt(3/2)` and the ratios `ratio_up = sigma_2L / sigma_L` and, where the data have
steps of at most `L/2`, `ratio_down = sigma_L / sigma_(L/2)`; noise has both near 1, a feature
near 4. A window is noisy if `sigma_L` exceeds 6 times `noise_threshold` (0.012) and 3 times
`noise_relative_threshold` times its median reflectance (3 %), and both ratios are below 1.5.
Where `ratio_down` does not exist (10 nm data at a 10 nm lag) `ratio_up` must be below **1.25**:
at 1.5 a real 10 nm dickite doublet (USGS, BECKb, 2160 to 2200 nm: `ratio_up` 1.36) was flagged,
found by the release test. The factors 6 and 3 and the ratio were chosen on a grid over the
release: the first trial (0.004, 1 %, ratio below 2) flagged 32 % of USGS spectra (8.6 % before)
and 18.6 % of MADLIB (6.4 %). Where the fine screen has no estimate the coarse `sigma_L` is the
recorded `noise_sigma_*`. Validation: in the real data kaolinite, alunite, muscovite, dickite
(2150 to 2230 nm) and the vegetation red edge (670 to 760 nm) carry no `noisy`, `spike` or
`interpolated_by_provider` mark (`test_release_fixes_external.py`); synthetic doublets, a red edge
and a 10 nm wide line are flagged at 1, 5 and 10 nm sampling by none
(`test_preparation_fixes.py`).

**Water-vapour bands of sunlit spectra (item 1a).** A spectrum measured under sunlight has no
usable signal in the core water-vapour bands, whatever a noise estimate says: the values there are
atmospheric-correction residue, interpolation or smoothing of the provider (EcoSIS c7b6affd: 10 nm,
values in 1830 to 1950 nm jumping between 0.0 and 0.40; NGEE Arctic and UW-BNL: smooth but rising
to 0.38 at 1890 nm). A spectrum is *sunlit* (`processing.is_sunlit`) when the source row's
`measurement_light_source` is `sun` (case and spaces ignored); when the column is absent or null,
when its geometry is `hemispherical_conical` or `hemispherical_directional` (field and image
geometries: the sun is the only source); a stated other source (`lamp`, `laser`) is not sunlit
whatever the geometry. In a sunlit spectrum the samples inside
`sunlit_water_bands_nm` (default **1340 to 1450 nm and 1790 to 1970 nm**, ends included) are
marked `opaque_atmosphere`, and are not filled. The limits are a *convention*: the bad-band
ranges customary for airborne imaging spectrometer data (AVIRIS), after Gao, B.-C., Montes, M. J.,
Davis, C. O. and Goetz, A. F. H., "Atmospheric correction algorithms for hyperspectral remote
sensing data of land and ocean", *Remote Sensing of Environment* 113 (2009) S17-S24,
doi:10.1016/j.rse.2007.12.015. The reviewer confirmed that the paper exists but could not verify
the limits in it; they are not quoted from it. The option takes any list of `(low, high)` ranges
in nm (empty: the rule is off). Every hemispherical-conical row of the v0.3.0 release has light
source `sun`; the lamp rows of dd94f09c are untouched. Packs recorded before this version carry
the option as empty.

**Provider straight-line bridges (item 1b).** A run of samples on one straight line is a
provider's interpolation across data it did not measure (Hawaii 2000, 060d2822: lines drawn over
about 1800 to 1950 and 1350 to 1410 nm). `find_provider_bridges` finds chains of consecutive finite
samples whose chord deviates by at most `bridge_max_residual` (default **1e-6**, reflectance;
0 turns it off; Douglas-Peucker split at the sample furthest from the chord), whose anchors are
more than `max(max_gap_nm, bridge_min_width_nm)` (default 20 nm) apart, with at least 3
interior samples; the interior samples are marked `interpolated_by_provider` (the two anchors are
measured). The tolerance of the first design, 1e-4, is unusable: many sources store four decimals
and 74 % of the laboratory spectra of a sample (1,590 of 2,141) had a "straight" run; at 1e-6, 8 of
2,141 are flagged (7 EcoSIS soybean spectra at 5 nm, 1 USGS). The 20 nm minimum width excludes the
13 nm splice of ASD detectors near 1000 nm, a line in about 8 % of laboratory spectra. On the
four field datasets: 241 of 844 spectra of 060d2822, 68 of 1,722 of c7b6affd, 66 of 506 of
2074ef11, 0 of 2,384 of dd94f09c.

**Spikes (item 4b).** `find_spikes`, option `spike_sigma` (default **8**; 0 = off) and
`spike_min_amplitude` (default **0.03**): where source steps are at most `noise_max_step_nm`, a
sample is a `spike` if its cubic residual exceeds both `spike_sigma` times the robust scale of its
50 nm window (and `spike_min_amplitude`), it is the largest residual within two samples, and it
departs from both adjacent samples in the same direction (so a step edge or a splice is not a
spike). A sample already out of range is not marked twice. +0.25 on 5 % of the samples of a
spectrum passed the noise screen unmarked (the robust scale ignores them); now each is marked and
filled from its neighbours. On the release: 607 EcoSIS, 6 USGS and 1 MADLIB spectra have a spike.

**Missing-data order in `prepare`:** zero runs, noise (fine then coarse), water bands (sunlit
spectra), bridges and spikes (on finite, in-range samples), then holes and the others, then fills.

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

The **measured fraction** is the share of the *coverage span*, weighted by nanometres (grid bin
widths), that has a finite pack value. The coverage span is the pack range (first to last grid
wavelength) cut to its intersection with **400 to 2500 nm** when the pack extends beyond that
range and overlaps it (`processing.coverage_span_nm`); a pack that does not overlap 400 to 2500 nm
(thermal infrared) uses its whole range. Extending a pack to 350 nm, where almost no library
spectrum reaches, therefore does not dilute the fraction of a spectrum that is well measured
inside 400 to 2500 nm: on a 350 to 2500 nm pack all 6,988 GHISA CONUS spectra used to drop out (0.591 against the
floor 0.6, while they measure 0.605 of 400 to 2500 nm and 0.603 at 1 nm). The *measured ranges* of a record still cover the whole pack range;
only the fraction and its floor use the span. A spectrum is kept if its fraction is at least
`min_measured_fraction`, default **0.55** (was 0.6): GHISA CONUS, the largest collection of
field vegetation spectra, measures 0.605 of the span: just above 0.6, so a small change of grid
tips it under. 0.55 leaves a margin of 0.05 and still refuses a spectrum that misses nearly half
the range. Otherwise it is excluded as
`insufficient_coverage` with the fraction, the span (when cut) and the floor in the message.
`required_ranges_nm` (default empty) lists `(low, high)` ranges that must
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

### 4.7 Effect of the WP-1.3i rules on the release, and known issues

Default pack (400 to 2500 nm, 5 nm, default selection and policy) built from OpenSpecLib v0.3.0
before and after WP-1.3i: **24,654 spectra before, 24,956 after** (2 lost, 304 gained; the two lost USGS spectra measured 0.406 and 0.511 and now fall below the
floor 0.55 after the new marks removed samples).

| Collection | Before | After | Class changes |
|---|---|---|---|
| dlr_german_urban | 5,102 | 5,102 | none |
| ecosis | 7,719 | 7,719 | none |
| ghisa | 8,240 | 8,245 | vegetation +5 |
| madlib | 2,469 | 2,605 | man_made +136 |
| usgs_splib07 | 1,124 | 1,285 | mineral +38, mixture +51, organic_compound +70, man_made +2 |

The gains are spectra that the lower floor keeps (0.55) and that the coverage span (4.6) no
longer dilutes. Spectra with at least one range marked, by reason and collection, before then
after (reasons not listed were not recorded before):

| Reason | Collection: before, after |
|---|---|
| `noisy` | ecosis 1,355, 2,301; madlib 132, 137; usgs 90, 143 |
| `opaque_atmosphere` | dlr 5,102; ecosis 3,228; ghisa 1,257; madlib 555; usgs 71 (all new) |
| `interpolated_by_provider` | dlr 580; ecosis 373; madlib 50; ghisa 6; usgs 1 (all new) |
| `spike` | ecosis 607; usgs 6; madlib 1 (all new) |
| `zero_run` | ecosis 667, 815; ghisa 28, 94; madlib 24, 26; dlr 1, 1 |
| `out_of_range` | usgs 1, 11 (others unchanged) |

The extra `noisy` EcoSIS spectra (946) are the coarse screen on the datasets of the review.
Share of spectra with a noisy window, coarse screen on (off): c7b6affd 53.7 % (0 %: the fine
screen sees nothing at 10 nm), 060d2822 99.3 % (99.3 %), 2074ef11 91.3 % (87.2 %), the sunlit
part of dd94f09c 42.9 % (42.3 %), its lamp part 1.9 % (1.9 %). For the false positives of the
laboratory data see 4.4 (relative threshold: USGS laboratory windows 1,786 to 639). USGS
`out_of_range` rises from 1 to 11 spectra with the new marks; the cause was not investigated.

**Known issues of the release (not acted on).**

* EcoSIS dataset c7b6affd describes itself as processed to simulate a satellite spectrometer
  (10 nm sampling) but its spectra are not flagged `simulated`, so `include_simulated=False` does
  not exclude them. It should be reported to OpenSpecLib; ORSS does not special-case it.
* The scale rule cannot separate leaf from canopy in 2074ef11 and 060d2822 (5.2).
* Tier D spectra keep sensor noise (5.2).

## 5. Classes, the per-run view and sampling

### 5.1 Classes

Each spectrum gets a **class**. By default it is its `material_category`
(`mineral`, `soil`, `vegetation`, `water`, ...). Ordered `ClassRule`s override that: a rule has a
class name and at least one criterion; a spectrum takes the class of
the **first** rule that matches (all of its criteria), and a spectrum no rule matches keeps its
category. A criterion a spectrum has no value for (a missing subcategory, no `extra` key) does not
match. The criteria (all optional, patterns are case-insensitive `*?[]` globs on the whole value):

| Criterion | Matches against |
|---|---|
| `categories` | `material_category` (exact, as before) |
| `name_patterns` | `material_name` |
| `full_name_patterns` | `name`, the spectrum's full name, which can carry sensor, site and stage ("Corn, harvest stage (EO-1 Hyperion, ...)") |
| `subcategories` | `material_subcategory` (exact, case-insensitive) |
| `collections` | the collection id |
| `description_patterns` | `sample_description` |
| `extra` | a mapping key to patterns, on the value of that key in the row's `extra` JSON as text (strings as they are, other values as compact JSON); **every** key listed must be present and match |
| `foreoptics` | `measurement_foreoptic` (exact, case-insensitive) |
| `scales` | the measurement scale of 5.2 (`sample`, `canopy`, `unknown`) |

A rule may carry `unless`: a **list** of blocks, each with the same criteria (at least one). A
block matches a spectrum only when **all** its criteria do; **any one** block that matches takes
the spectrum out of the rule, so alternatives go in separate blocks (one block with a water state
and a partial coverage would leave out only spectra that have both, and keep the other
submerged ones). A criterion the spectrum has no value for does not match, so such a spectrum is
not left out by that block. A rule with only `unless`, and a single object in place of the list,
are refused. In JSON the same keys are accepted by `ClassRuleRequest` (the build request's schema,
exported by `orss schema export`). An `extra` key given twice is refused.

Dry HDPE that covers the field of view, from MADLib (24 spectra: 19 state no coverage, 5 state
100%):

```json
{"class_name": "dry_hdpe",
 "extra": {"polymer_type": ["HDPE"], "aqueous_state": ["Dry"]},
 "unless": [{"extra": {"aqueous_state": ["Submerged", "Floating", "Wet"]}},
            {"extra": {"pixel_coverage_percent": ["?", "??", "0.*"]}}]}
```

**Check what each rule matched.** The pack records, in `class_rule_matches`, the number of
spectra in the pack that each rule gave its class (first match wins, so a shadowed rule shows 0,
as does a pattern that matches nothing). `render_ready` keeps the build's counts. Pitfalls seen
on v0.3.0, with the counts on the default pack:

* `*weathered*` also matches "unweathered": 75 spectra, of which 72 are weathered and 3 are
  unweathered. Exclude the latter with `"unless": [{"description_patterns": ["*unweathered*"]}]`.
* `*ground*` in `full_name_patterns` takes nearly all the EcoSIS leaf litter (659 spectra in the
  pack; 643 of the 644 litter spectra in the release), intact leaves included, because the dataset
  title is "Intact- and ground-leaf litter spectra ...". In that dataset the foreoptic separates
  them (`leaf clip` 322 and `benchtop reflectance probe` 321, taken here as intact and ground;
  this is inferred from the paired design, the rows do not state it).
* SLUM has **no** new road asphalt: a rule with `subcategories: ["Road asphalt"]` and
  `*Status: New*` matches 0.

Values in v0.3.0 that these criteria can use (counts are spectra in the release):

* SLUM (`collections: ["slum"]`): `Road asphalt` 18, `Asphalt roofing` 2, `Concrete` 8, `Stone` 6;
  `sample_description` ends in `Status: New`, `Status: Weathered` or `Status: Weathered/rough`
  ("Road asphalt: Tarmac. Colour: Black. Status: Weathered. ..."), so
  `subcategories` plus `description_patterns: ["*Status: New*"]` separates new from aged asphalt
  and concrete (the new ones are the roofing shingle A007 and concrete C002).
* ECOSTRESS: `Paving Asphalt` 3, `Paving Concrete` 4, `Construction Concrete` 1, `Cement
  Cinderblock` 1, `Shingle` 3, `Roofing Shingle` 1; the description says "weathered", "soiled"
  or "approximately 30-year-old" for some.
* DLR image pixels: `Asphalt` 339, `Bitumen` 400, `Concrete` 519, soil `Mineral` 127: no age
  or state information, no description. EcoSIS: `Asphalt` 32. MADLIB: `asphalt` 1, `concrete` 1.
* Soil and sand: ECOSTRESS soil subcategories are USDA suborders (sandy ones: `Quartzipsamment`
  1, `Torripsamment` 2; `Sandstone` 28 is a rock); USGS soil has no subcategory. No field states
  dry or moist: ECOSTRESS descriptions mention "dry" 4, "wet" 20, "moist" 1 times, too few and too
  irregular for a reliable rule. **Dry against moist soil or sand cannot be separated from the
  metadata.**
* MADLIB `extra`: `aqueous_state` (Submerged 1,292, Dry 805, Floating 334, Wet 245),
  `weathering_state` (Pristine 1,024, Lab Weathered 835, Naturally Weathered 808), `setting`
  (Indoors 2,058, Outdoors 622), `polymer_type`, `object_type`, `water_type`.
* GHISA `extra`: `crop`, `crop_class`, `growth_stage` (Critical 1,926, Emerge_VEarly 1,297,
  Mature_Senesc 1,237, Early_Mid 1,227, Late 1,075, Harvest 226), `sensor_product`.
 A class holds many spectra, and **no class is empty**: classes are derived from the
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

A spectrum of **assumed geometry** (`geometry_assumed`, section 2) is a laboratory spectrum whose
geometry the source does not state: it gets tier **B** (a laboratory reflectance factor, as a
`biconical` one), scale `sample` and `reflectance_kind` `reflectance_factor`. The assumption
is the flag's meaning; the tier says how good the spectrum is as a Lambertian reflectance **if**
the assumption holds. A spectrum of unknown geometry that is admitted because `unknown` is listed
in `geometries` is not flagged and keeps tier `unknown`.

A pack value is used as a **Lambertian reflectance** by the renderer. How good that is depends on
how the spectrum was measured, so every record carries two labels derived by rule from the source
row (`orss.materials.tiers`).

**Reflectance tier** (`reflectance_tier`), from the measurement geometry, with the expected error
of using the spectrum as a Lambertian reflectance (`orss.materials.TIERS`, `tier_info`):

| Tier | Geometry | Measured how | Expected error as a Lambertian reflectance |
|---|---|---|---|
| A | `directional_hemispherical`, `bihemispherical` | albedo-like: integrating sphere, or bihemispherical | the albedo quantities differ among themselves by a few percent (taken as 3% in `nominal_fraction`); this is **not** the error of using an albedo as a Lambertian reflectance, which is the surface's anisotropy and can be tens of percent |
| B | `biconical` | laboratory biconical: contact probe, leaf clip, lamp | about +14% for leaves against an integrating sphere (conditions below), less for powders (not covered by the source) |
| C | `hemispherical_conical` | field, sun and sky illumination, conical view | up to about 14% is the effect of diffuse illumination at one view angle (below); larger errors off nadir or at low sun are expected from anisotropy but **unsourced** |
| D | `hemispherical_directional` | image-derived: airborne or spaceborne pixel | as C, plus residual atmosphere, mixed pixels, a 10 to 15 nm bandpass and the sensor noise of the image (Hyperion SWIR about 0.007); not quantified |
| `unknown` | `bidirectional`, `directional`, `unknown` | not in A to D | not known |

Sources: G. Schaepman-Strub, M. E. Schaepman, T. H. Painter, S. Dangel and J. V. Martonchik,
"Reflectance quantities in optical remote sensing: definitions and case studies", *Remote Sensing
of Environment* 103 (2006) 27-42 (the quantities and the dependence on illumination and view
geometry); A. Hovi et al., *Remote Sensing* 10 (2018) 25 (the laboratory-versus-field difference
for leaves). What the numbers are (corrected in WP-1.3i against the papers, after the review read
them):

* Schaepman-Strub et al. 2006: "up to 14%" is the difference between the
  hemispherical-directional and the bidirectional reflectance factor at **one MISR view angle**:
  the effect of diffuse illumination on one quantity. The difference between bihemispherical and
  directional-hemispherical reflectance (albedos) is **at most 2.7%** (5.1% in one case). The
  paper does not give the error of using an albedo as a Lambertian reflectance, which is the
  surface's anisotropy and can be tens of percent. No source was found for "tens of percent off
  nadir or at low sun" in tier C; the statement is kept only as an expectation and marked
  unsourced.
* Hovi et al. 2018: the leaf-clip reflectance averaged **14% above** that of a single
  integrating sphere, over **400 to 1500 nm**, for **two broadleaf species**; the range of the
  difference was **-29% to +41%**. It holds for those conditions; it is not a property of every
  leaf, nor of powders or minerals.

The numbers are typical sizes of a quoted difference, not corrections or bounds, and the pack does
not change a value because of its tier. **Tier D carries sensor noise**: image-derived spectra
keep the noise of the sensor (Hyperion SWIR about 0.007), which the noise screen cannot see at
10 nm sampling (4.4: it would need about 0.012 in 150 nm windows) and which is therefore in the
pack value.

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

**The scale rule cannot separate leaf from canopy where the metadata do not.** Two EcoSIS
datasets, 2074ef11 (NGEE Arctic SVC) and 060d2822 (Hawaii 2000), mix leaf and canopy spectra
under one geometry and instrument type: up to about 1,300 spectra are labelled `canopy` by the
rule whether they are leaves or canopies. One USGS leaf spectrum is labelled `canopy`. Where the
data do not say, the label is what the geometry gives, not what was measured. **Choosing the
scale for a use.** A flat patch whose ground sampling distance is a metre or coarser is a mixture
of leaves, stems, shadow and soil and needs `canopy` scale spectra; leaf-resolved 3D vegetation
(each leaf a surface) needs `sample` scale spectra. A pack mixes both unless the request selects
a scale.

The record also holds `measurement_instrument_type` and `simulated` as the source states them
(`None` where it does not) and `bandpass_fwhm_nm`, the median of the source's `bandpass_fwhm` over
the pack range, in nm (converted from the source's unit: `um` times 1000; `cm-1` by
`dlambda = 1e7 dv / v^2`; zero and NaN widths do not count), or `None`.

### 5.3 The per-run view

A pack keeps partly measured spectra on **its** grid. A run has **its own** spectral grid and a
sensor that needs only some wavelengths. `pack.for_run(grid, needed, leave_out_nm=(), fill=None,
progress=None, include_geometry_assumed=True)` returns a `RunView` of the spectra that can be used
for that run. With `include_geometry_assumed=False` the spectra flagged `geometry_assumed` are
left out and listed in `view.skipped` with the reason `geometry_assumed_excluded` (checked before
the spectral ranges).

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

**A run grid past the pack.** A run's transfer grid can end a few nm past the pack although no
band does. `hold_beyond_pack=True` gives those points the spectrum's value at the pack's end
before the run grid is checked, and lists them in `filled_ranges_nm`; a needed range is never cut
short for them. A band that itself reaches past the pack reads that held value: the run records
it (`gap_fills`, method `end_value_held`), refuses it under `strict_spectra`, and refuses a
sensor whose every band lies beyond the pack.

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

**Since WP-1.3k the default pack is larger: 27,518 spectra** (24,956 after WP-1.3i; the tables
below were measured before WP-1.3k and are kept for the unchanged part). The 2,562 spectra added:
ECOSTRESS terms 1,905 (known geometry) plus 40 (unknown geometry, laboratory, flagged), SLUM
(MPL-2.0) 74, USGS laboratory of unknown geometry 539 (flagged), MADLIB 4 (flagged). The licences
alone give 26,935 (+1,979).
Reproduced by `tests/materials/test_pack_policy_external.py`.

Default pack before WP-1.3k (`SpectralGrid.regular(400, 2500, 5)`, default selection, policy and processing,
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
| `pack_format_version` | `"2.2.0"`; see 6.3. |
| `software` | `{"name": "orss", "version": ...}`. |
| `created` | The RFC 3339 time given to `build_pack(created=...)`, or null. |
| `grid_wavelength_nm` | The pack grid, nm (float64). Stored here only. |
| `selection`, `required_coverage_nm` | The selection and the coverage actually required. |
| `licence_policy` | The policy: name, allowed keys, pinned references, `admit_any_stated`, description. |
| `processing` | The `ProcessingOptions`. |
| `class_rules` | The ordered class rules. |
| `class_rule_matches` | (2.2.0) Per class rule, the spectra it gave their class at build time (null: not recorded, a pack upgraded from 2.1). |
| `licences_included` | Licence to number of spectra in the pack. |
| `attributions` | (2.2.0) The citations and notices the pack's licences require (3.1); derived from the records and checked on load. |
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
| 2.1.0 | **Minor** (WP-1.3h). Added record columns: `reflectance_tier`, `scale`, `measurement_instrument_type`, `simulated`, `bandpass_fwhm_nm`, `bin_mean_count`, `point_value_count`, `point_value_low_nm`, `point_value_high_nm`, `point_ranges_recorded` (10 of the 48 record columns); no footer key. The selection records `include_simulated`. |
| 2.1.1 | **Patch** (WP-1.11). No change to the file: the record fields `missing_ranges_nm` and `clip_ranges_nm` are renamed `missing_ranges_nm` and `clip_ranges_nm` in the API (the unit is in the name); the columns `missing_low_nm`, `missing_high_nm`, `missing_reason`, `clip_first_nm`, `clip_last_nm` and `clip_sign` are the same as in 2.1.0. A 2.1.0 file is read as it is (any patch of 2.1 is); a reader of 2.1.0 reads a 2.1.1 file. The old field names are not kept as aliases. |

| 2.2.0 | **Minor** (WP-1.3k). Added record column `geometry_assumed` (bool, not null, last; 49 record columns) and footer keys `attributions` and `class_rule_matches`; the selection records `assume_laboratory_geometry`. Additive, so a minor: a 2.1.x reader would not understand either and refuses the file. |

A change that adds a field in a later release is a new minor (2.3.0), with its row added here.

**Upgrading a 2.1.x file.** `geometry_assumed` is false for every spectrum (a 2.1 pack never
admitted unknown geometry unless it was listed, and then it was not an assumption), and
`attributions` is derived from the records and sources (so a 2.1 pack built with `ANY_STATED` that
holds ECOSTRESS or SLUM spectra gains them). The selection of an older pack is read with
`assume_laboratory_geometry` false, which is what it did. A 2.1 file with a `geometry_assumed`
column or a 2.2 footer key is refused, as is a 2.2 file missing one. `class_rule_matches` of an
upgraded pack is one null per rule.

**Reading an older minor version.** A file of format 2.0.x is read: its recorded hash is checked
with the 2.0 encoding (the 38 record columns it had), then the new columns are filled from what
the file holds (`orss.materials.pack._upgrade`): the tier from the geometry; `bin_mean_count`
from the bin-mean share (`step_ratio`) and the number of finite values, `point_value_count` the
rest; the scale `unknown` (the instrument type was not recorded, and the rule refuses to guess);
no instrument type, `simulated` flag or bandpass; and `point_ranges_recorded` false. The pack in
memory has the **current** content hash, which differs from the file's, and reports the file's
true version as `pack.format_version` ("2.0.0"); saving it writes format 2.1.1. A file of a greater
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
   * `licences_included` equals the count of the spectra's licences, `attributions` equals the
     list derived from them (3.1), and `class_rule_matches` has one count (or null) per rule, no
     more in all than the spectra the build saw;
   * where the selection records `geometries`: a spectrum of `unknown` geometry that is not
     flagged needs `unknown` listed; a flagged one needs `assume_laboratory_geometry` on,
     `unknown` not listed, `simulated` not true and no imaging spectrometer;
   * every spectrum's `citation` is the one the stored sources give for its collection and dataset,
     and its `source_file` is the file the sources record for its collection;
   * no id is both in the pack and in the exclusion report, and for each collection spectra plus
     exclusions equal the `num_rows` of its source (so adding or removing spectra or report
     entries is caught). In a report with `not_examined`, a collection may hold fewer, and what
     all collections are short of together must equal that count.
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

### 6.6 The default pack as data files

The spectra ORSS passes on (data release `data-v1`, `scripts/build_data_release.py`) are the
starter pack cut by source into files that can each be left out: `spectra.parquet` (USGS,
EcoSIS, MADLib and the grey panels), `spectra_slum.parquet` (MPL-2.0 is a file-level licence),
`spectra_ecostress.parquet`, and `leaves.parquet`. Each has a notice beside it. Each part is
built from its own collections only, so it holds only their sources and attributions.

`ORSS_MATERIAL_PACK` (or `--pack`) may name the folder. `load_pack_folder` reads the files that
are there and `merge_packs` makes one pack of them: spectra sorted by id, sources by
collection, class-rule counts and unexamined rows summed. With all three files the result is
equal to the starter pack, content hash included. With a file missing, ORSS starts, and a scene
that needs a class only that file holds is told which file is missing and which classes go with
it (without `spectra_ecostress.parquet`: `vegetation.bark`, `soil.dry.sandy`,
`soil.dry.sandy_loam` and `soil.dry.loam`).

## 7. The exclusion report

`pack.exclusions` is an `ExclusionReport`: every spectrum left out, sorted by id, each an
`Exclusion(spectrum_id, collection_id, reason, license, detail)` with the first check it failed
and a sentence with the numbers behind the decision. `report.totals` counts by reason,
`report.excluded_licences` counts spectra refused by the licence policy per licence,
`report.by_reason(code)` lists one reason. Accepted spectra plus excluded spectra equal the number
of input rows, except in a pack built from a list of ids
(`build_pack(..., spectrum_ids=...)`, as the starter packs are). Such a build examines the listed
spectra only, and `report.not_examined` counts the other rows: no reason is given for them,
because none was looked for. A listed spectrum that is left out has its entry and reason.
`examine_all=True` is the audit: every row is examined, as before, and each row outside the list
gets the first check it failed, or `name_not_selected`. The kept spectra are the same to the bit
either way. `class_rule_matches` counts the spectra examined, so it is smaller without the audit.
Both make the pack's content, and so its `content_sha256`, differ from that of a pack built by
an earlier ORSS from the same files (this changed once, with the listed build). The report
carries `not_examined` only when it is not 0; a pack without it is unchanged, and no format
version was raised for it. The report is plain data: `report.to_dict()` is JSON-compatible and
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
* **The fine noise screen is blind on coarse sampling**; the coarse screen (4.4) sees noise of
  at least about 0.012 in 150 nm windows at a 10 nm lag and cannot see smaller noise, nor noise
  in image-derived (tier D) spectra smaller than the screen's thresholds: a Hyperion SWIR spectrum
  carries a sensor noise of about 0.007 that stays in the pack value.
* **Water bands, bridges and the band limits are conventions.** The bands of 4.4 are the
  customary bad-band ranges, not verified in the cited paper; only sunlit spectra get them. A
  laboratory spectrum with a real water-vapour band is untouched. Provider bridges are found only
  when the values are exactly on a line (1e-6).
* **The noise threshold is a population statistic**: a few percent of genuinely noisy laboratory
  windows (low-signal detector noise) are flagged, and 0.27% of vegetation red-edge spectra.
* **A pack file is not authenticated.** `load` checks that a file is intact and self-consistent
  (6.6), not who wrote it; the content hash is unkeyed (6.4). Anything that must not be served
  is excluded by passing `policy=` to `load`, not by trusting the file.
* **Licence handling is mechanical.** It matches identifiers against an allowlist; it does not
  read licence texts (see section 3).
* **Coverage is a floor, not all or nothing.** Partly measured spectra (at least 55% of the pack
  range, or of its part inside 400 to 2500 nm, by default) are kept with NaN where they are not measured; the per-run view (5.3) keeps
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

## 10. Taxonomy, class rules and the starter pack

The taxonomy (`src/orss/materials/catalog/taxonomy.yaml`), class rules (`class_rules.yaml`) and
starter pack (`starter_pack.yaml`) are versioned data in the package. Material classes hold
sample-scale spectra; canopy, field and image-pixel spectra go to `surface.*`. Water, glass and
bare metals are physical models: a reflectance spectrum must not be used as their diffuse albedo,
no shipped rule binds one, and `build_pack` refuses a rule that names such a class.

`starter_pack(folder)` builds the reflectance pack from the OpenSpecLib v0.3.0 files (a folder
argument or `ORSS_OPENSPECLIB_DIR`); `starter_transmittance_pack(folder)` builds the
transmittance of the starter leaves; `scripts/starter_contact_sheet.py` draws every class.

**Leaves.** Every starter leaf is a reflectance and transmittance pair of the same leaf, measured
with an integrating sphere (CABO 2018-2019, EcoSIS, CC BY);
`load_starter_definition().leaf_pairs()` maps one id to the other. A pair must have `R + T <= 1`
and `R(860 nm) <= 0.55`. The data stop at 2400 nm: values from 2405 to 2500 nm are missing (NaN),
neither held flat nor extrapolated. A run that needs them must ask `for_run` for a `fill`, which
records what it filled. The needle pairs probably read low (`R + T` about 0.57 to 0.75 at 860 nm,
against 0.83 to 0.94 for broadleaf and grass); thin needles are hard to mount in a sphere.

**Coverage.** Material spectra are measured from 400 to 2500 nm outside 1340-1460 and
1790-1960 nm. `sand.*`, `snow.*` and `polymer.black_plastic` are only required to 2400 nm (melting
snow and three black plastics end at 2420 to 2455 nm, the DEL2 sands at 2495 nm), so a run that
needs their last wavelengths has them estimated (`gap-filling.md`), or leaves them out with
`strict_spectra`; leaves to 2400 nm; `surface.*` field
spectra to 2400 nm outside 755-770, 925-950, 1340-1460 and 1785-1975 nm. In mSnw03 and mSnw04
the values from 2450 nm up are set missing (`missing_above_nm`): they rise from 0.0035 to 0.0096
and from 0.0032 to 0.0132, and the source blanks that range in mSnw05 to 14. Grey panels are
synthetic.

**Tests.** Each spectrum passes its class's test in `orss.materials.plausibility`. These catch
wrong things and states, not every wrong class; `starter_pack.yaml` records which other classes
each test also accepts, and why. The thresholds were chosen knowing the data.

Limits, none of which the data can settle:

* Glossy classes (painted metal, PVC, HDPE, black plastic, white GRP, black iron) hold
  reflectance factors: SLUM spectra are biconical, USGS spectra have no recorded geometry and are
  taken as laboratory measurements. Whether the specular lobe was excluded is not recorded; their
  level is an approximate body colour.
* Black plastic values are read as the body reflection alone (1 to 7 %). A smooth surface adds a
  mirror reflection of about 4 % (Fresnel, refractive index near 1.5). A material's
  [`coat`](../../guides/specs.md#coated-paint) can add it (`in_spectrum: false` for such a
  spectrum); the recipes leave black trim matt. Metallic flakes are not modelled.
* USGS spectra of unstated geometry are admitted as assumed laboratory reflectance factors.
* Some ECOSTRESS soils read near zero between 400 and 450 nm. That is instrument error, not the
  soil; the starter pack and the class rules leave out samples below 0.02 there.
* The USGS timber, sand, black plastic and glass-fibre spectra record little more than the sample
  name. That the DEL2 sample without "wet" in its name is dry is read from its partner's name,
  and nothing says either is beach sand. The water content of `sand.wet` is not stated.
* `sand.dry` holds two unlike materials, a beige natural sand that still shows water (band depth
  at 1940 nm 0.28; R550 0.22) and a pale quartz sand (depth 0.07; R550 0.44). Do not average them.
* `timber.*` is softwood from one laboratory, and the weathered class is cedar shake only. Fresh
  cedar is far darker than pine (R550 0.11 against 0.32 to 0.33): do not average `timber.new`;
  each spectrum's species is an attribute.
* `polymer.grp_white` is one fibreglass roofing sheet, not a gelcoat.
* PETE black rises from 0.0354 near 2450 nm to 0.0395 at 2500 nm (12 %), unexplained.
* `metal.black_iron` is one SLUM sample that its source calls iron (not cast iron), black and
  weathered; its level near 0.05 is not that of bare metal, so it is probably coated (an
  inference). It carries a false bump of 3.4 % (0.002) at 975 nm and a ripple of about 0.9 %
  past 2400 nm. It is the only such spectrum and is not smoothed, so every pixel of this class
  shows the same false feature in a noise-free or high-SNR cube.
* `snow.aged` (five samples, "melting snow") and `snow.slush` (mSnw09, 12, 14) are one
  laboratory series of the USGS library (Kokaly et al. 2017, USGS Data Series 1035,
  https://doi.org/10.3133/ds1035). Neither is clean snow. Visible reflectance falls from 0.83 to
  0.51 as it melts, well below clean deep snow (above 0.9, Warren 1982), and R400/R560 falls
  from 0.98 to 0.89: thin wet samples over a dark support, impurities or a coloured container are
  possible causes. The series' sample description, which would settle this, was not read (the
  USGS metadata pages refused the request).
* There is no black rubber: the one tyre stops at 2349 nm.
* The ground classes are field spectra from one campaign each (lawn and pasture: Hawaii grasses,
  not a mown lawn; dry grassland: three USGS canopies of one site).
