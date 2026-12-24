# Building the gas absorption table (WP-1.9b)

`mise run build-gas-table` makes `data/hitran/gas_table.npz` (format `orss.gas-table` version 1)
from HITRAN. In an installed ORSS, without a checkout, `orss data get gas-table --build` does the same
(it also fetches the ozone file, and puts the table in the data folder). Either needs a free HITRAN account: put the API key from your profile page in
`~/.config/orss/hitran_api_key` and `chmod 600` it (or set `HITRAN_API_KEY`). The key is read
only when a request is made, sent only to `https://hitran.org`, and never written.

**HITRAN's terms on redistribution are unknown. Do not commit or upload the line lists or the
collision files, nor a table you built.** `data/` is ignored by git. The ORSS project publishes
one table, in data release `data-v1` with its notice (the owner's decision of 2026-12-23):
`scripts/build_data_release.py` puts the notice of `src/orss/services/notices/` into its
`source_terms` and leaves every array as built.

**Citations.** For data downloaded now, HITRAN's citation page names HITRAN2024 (Gordon et al.,
JQSRT 353, 109807, 2026, doi:10.1016/j.jqsrt.2026.109807); the previous edition is HITRAN2020
(doi:10.1016/j.jqsrt.2021.107949). The O2 collision files are of HITRAN2024 (Terragni et al.,
JQSRT 347, 109631, 2025, doi:10.1016/j.jqsrt.2025.109631; Karman et al., Icarus 328, 160,
2019, doi:10.1016/j.icarus.2019.02.034). The server does not state the edition of a download.

## Steps

1. **Download**, once: H2O, CO2, N2O, CO, CH4, O2 lines, 3928 to 25060 cm-1, one request per
   molecule (a folder downloaded for a narrower range is extended by the missing part only, and
   a molecule with no lines in it, HTTP 404, does not stop the run), and the CIA files `O2-air_2024.cia` and `O2-O2_2024.cia`. `manifest.json` records
   date, ranges, row counts and SHA-256. A failed request stops the run and is not retried.
2. **Line by line** (SASKTRAN2 Voigt; ozone from its own file, below), 0.01 cm-1, on 13 pressures (0.3 to 1100 hPa), 6
   temperatures (170 to 340 K) and, for H2O, 3 vapour mole fractions (0, 0.03, 0.08).
3. **Reduce** each 1 nm cell (399.5 to 2529.5 nm; `--max-wavelength-nm` changes the end and with it
   the requested range, which reaches one 25 cm-1 wing beyond it) to representative points with `fit_cell`,
   trained on 12 atmospheres (surface pressure, water, temperature, CO2, CH4, N2O, CO and, when
   built, O3 varied separately) and paths through the whole column, below 1.5 km, below and above 8 km and
   two-way combinations.
4. **Judge** against line-by-line cross-sections computed at every layer's own state for 3
   atmospheres not used in the fit, on other air masses: `accuracy.txt`.

The run is resumable (chunks are kept under `data/hitran/build/`) and uses at most 3 processes.

## Conventions

* Vacuum wavelengths.
* Lines are cut 25 cm-1 from their centre and keep their whole profile inside the cut
  (`water_line_wings = "cut_25cm"` in the table). No continuum is loaded. MT_CKD (Mlawer et al.
  2012, doi:10.1098/rsta.2011.0295) is made to be added to lines less their value at 25 cm-1;
  subtracting that without the continuum would leave water bands too clear (vertical depth short
  by 0.018 at 940 nm and 0.039 at 1130 nm for 5 cm of water, as the review measured). When a
  continuum is loaded, build with `water_line_wings="cut_25cm_minus_pedestal"`. No line mixing.
* O2 collision-induced absorption `k = A(nu,T) n1 n2` (Karman et al. 2019,
  doi:10.1016/j.icarus.2019.02.034) is folded into the O2 cross-section as `A n_air`, which is
  proportional to pressure. Below 723 nm only the O2-O2 file reaches, so `A x_O2 n_air`.
* Cells are weighted uniformly in wavelength.

## Ozone

Ozone is not built from lines but from the measured cross-sections of Serdyuchenko, Gorshelev,
Weber and Burrows (doi:10.5281/zenodo.5793207, CC BY 4.0, 12.5 MB, SHA-256
`b5001c30...db51fdb`; Gorshelev et al. 2014, doi:10.5194/amt-7-609-2014; Serdyuchenko et al.
2014, doi:10.5194/amt-7-625-2014). Put `SerdyuchenkoGorshelev5digits_latest.dat` in
`data/ozone/` (beside `data/hitran/`, ignored by git) and build: without it the table lists O3 as
`absent`. ORSS does not download it. The table's `provenance` cites it and `source_terms` carries
the licence's attribution.

* Vacuum wavelengths, as the file gives them and as the line positions are.
* Temperature: linear between the measured 10 K steps, held outside 193 to 293 K. No pressure
  dependence.
* The value at a wavelength is the mean of the file's 0.01 nm samples within 0.5 nm; only then is
  a negative result set to zero (none below 1025 nm). Clipping single samples would bias the mean
  upwards where they are noise around zero.
* Zero from 1025 nm: a 1 nm mean is first negative, at one of the temperatures, at 1026 nm. The
  optical depth dropped is below 3e-5 for 300 Dobson units.

Checks: the Chappuis band against the He-Ne laser values of Anderson and Mauersberger 1992
(doi:10.1029/92GL00780) within 3 %; 300 DU give a column of 8.06e18 cm-2 and a vertical optical
depth of 0.0415 at 603 nm.

## What the table does not hold

In order of effect:

| Missing | Effect | Source and terms needed |
|---|---|---|
| 1. H2O continuum | Windows and water-band wings too clear, more in moist air | AER MT_CKD (github.com/AER-RC/MT_CKD_H2O): "scientific and research purposes only"; user-fetched only |
| 2. NO2 | 380-500 nm: about 1 % two-way at 400 nm for a clean column, 10 % polluted ([the atmosphere notes](atmosphere.md), "Near ultraviolet") | Cross-sections (Vandaele et al. 1998); terms to be confirmed |
| N2 CIA, O2-N2 CIA below 723 nm, line mixing | Small | HITRAN CIA files; HAPI2 line-mixing data |

## Limits of the method

* The fit tolerance is **absolute**, so deep bands have larger relative errors. Near 1120 nm with
  5 cm of water at air mass 2.5 (T = 0.009) a 10 nm band is 6 % off (absolute 0.0006); at air
  mass 1 the same case is 1.1 % off.
* Every training atmosphere uses **one water-vapour profile shape** (2 km scale height), scaled.
  The 12 training and 3 held-out atmospheres of the build are not the profiles a run uses; for
  the accuracy with the AFGL shapes of a run see
  [The gas absorption notes](gas-absorption.md). Other shapes (dry layers, elevated moisture) are not
  measured.

## Range

The table runs from 399.5 to 2529.5 nm. The long end is what the lines allow: they start at
3928 cm-1 and are cut 25 cm-1 from their centres, so no absorption is missing at or above
3953 cm-1 (2529.5 nm). `generic_vnir_swir_10nm` reaches 2515 nm. The previous table, which ended at
2500.5 nm, held its end cell beyond that: two-way transmittance in the 10 nm band at 2500 nm was
0.18 against 0.108 line by line, and 0.24 against 0.084 at 2505 nm. The new table is within
0.3 % of line by line from 2440 to 2505 nm, and equals the old one in the cells both have.

The lines requested end at 25060 cm-1 (399 nm). Runs take 384.5 to 399.5 nm as clear apart
from ozone, so the preset's 400 nm band draws no warning ([the atmosphere notes](atmosphere.md),
"Near ultraviolet").

## Open

**CO2 near 2000 nm disagrees with ASTM G173-03.** Mean of the standard's samples from 1995 to
2020 nm, Rayleigh and aerosol divided out: 0.356; ours 0.299. It is local: from 1940 to 2095 nm
the means agree (ours 0.533, G173 0.542), and most single samples there agree within 0.03; those
at 2000 to 2015 nm are 0.04 to 0.10 apart, in the strongest part of the CO2 band. It is not the
reduction to points (the figures above are line by line). Not tested: whether SMARTS's band model
is at fault in a saturated band, or our line shape (no line mixing, Lorentz wings to 25 cm-1).
No second independent reference was available here.

## Checks

SASKTRAN2 against HAPI's Voigt routine on the same lines, in 10 cm-1 windows of all six gases
at 1013, 100 and 5 hPa: mean cross-sections agree within 0.02 %, and the largest pointwise
difference is 0.5 % of the window's peak (CH4 at 100 hPa). Sampling at 0.01 instead of
0.002 cm-1 changes a 50 cm-1 mean transmittance by less than 0.0001.

`tests/atmosphere/gas_build/test_real_table.py` (external) compares `cross_sections`, the form
the build stores, with HAPI for H2O (vapour mole fraction 0.03) and O2 at 1013 and 200 hPa
(median difference below 0.1 %; a 1.3 % pressure error makes it 1.2 %), and the built table with
band values from ASTM G173-03 and 6S.

## Accuracy reached (rebuild to 2529.5 nm, 2026-12-22)

Band-mean transmittance against line-by-line, 3 held-out atmospheres, 6 paths each. Relative
errors; where T < 0.05 the absolute error is used. "Window" is T >= 0.9.

| Band width | Window: max, share within 0.5 % | Absorption: max, share within 2 % | Max absolute |
|---|---|---|---|
| 1 nm | 1.49 %, 99.4 % | 12.1 %, 96.3 % | 0.029 |
| 3 nm | 0.65 %, 99.9 % | 5.9 %, 99.0 % | 0.017 |
| 10 nm | 0.28 %, 100 % | 2.8 %, 99.9 % | 0.008 |
| 30 nm | 0.13 %, 100 % | 1.2 %, 100 % | 0.003 |

The large relative errors are in deep water bands: the 3 nm worst is at 1345 nm, where T is 0.058
and the absolute error 0.0035. The table has 2130 cells and 9635 points (at most 11 in a cell),
18.8 MB; the build takes 20 to 30 minutes with 2 processes. Every cell meets the fit's 0.004
target.

**Not checked:** path radiance and the diffuse and coupling products against line-by-line solver
runs. The points are fitted to transmittance only.
