# Building the gas absorption table (WP-1.9b)

`mise run build-gas-table` makes `data/hitran/gas_table.npz` (format `orss.gas-table` version 1)
from HITRAN. It needs a free HITRAN account: put the API key from your profile page in
`~/.config/orss/hitran_api_key` and `chmod 600` it (or set `HITRAN_API_KEY`). The key is read
only when a request is made, sent only to `https://hitran.org`, and never written.

**HITRAN's terms on redistribution are unknown. Do not commit or upload the line lists, the
collision files or the table.** `data/` is ignored by git.

## Steps

1. **Download**, once: H2O, CO2, N2O, CO, CH4, O2 lines, 3965 to 25060 cm-1, one request per
   molecule, and the CIA files `O2-air_2024.cia` and `O2-O2_2024.cia`. `manifest.json` records
   date, ranges, row counts and SHA-256. A failed request stops the run and is not retried.
2. **Line by line** (SASKTRAN2 Voigt), 0.01 cm-1, on 13 pressures (0.3 to 1100 hPa), 6
   temperatures (170 to 340 K) and, for H2O, 3 vapour mole fractions (0, 0.03, 0.08).
3. **Reduce** each 1 nm cell (399.5 to 2500.5 nm) to representative points with `fit_cell`,
   trained on 12 atmospheres (surface pressure, water, temperature, CO2, CH4, N2O and CO varied
   separately) and paths through the whole column, below 1.5 km, below and above 8 km and
   two-way combinations.
4. **Judge** against line-by-line cross-sections computed at every layer's own state for 3
   atmospheres not used in the fit, on other air masses: `accuracy.txt`.

The run is resumable (chunks are kept under `data/hitran/build/`) and uses at most 3 processes.

## Conventions

* Vacuum wavelengths.
* Lines are cut 25 cm-1 from their centre. For H2O the wing value at 25 cm-1 is subtracted
  (Mlawer et al. 2012, doi:10.1098/rsta.2011.0295), so that the MT_CKD continuum could be added
  later without counting anything twice. No line mixing.
* O2 collision-induced absorption `k = A(nu,T) n1 n2` (Karman et al. 2019,
  doi:10.1016/j.icarus.2019.02.034) is folded into the O2 cross-section as `A n_air`, which is
  proportional to pressure. Below 723 nm only the O2-O2 file reaches, so `A x_O2 n_air`.
* Cells are weighted uniformly in wavelength.

## What the table does not hold

| Missing | Effect | Source and terms needed |
|---|---|---|
| O3 Chappuis (450-750 nm, about 0.04 optical depth at 600 nm for 300 DU), Huggins, Wulf | Visible transmittance too high by a few per cent | Absorption cross-sections, not lines: Serdyuchenko et al. 2014 (doi:10.5194/amt-7-625-2014; IUP Bremen; terms to be confirmed) or HITRAN's cross-section files (HITRAN account; redistribution terms unknown) |
| H2O continuum | Windows too clear, more in moist air | AER MT_CKD (github.com/AER-RC/MT_CKD_H2O): "scientific and research purposes only"; user-fetched only |
| NO2 | Small, 400-500 nm, polluted air | Cross-sections (Vandaele et al. 1998); terms to be confirmed |
| N2 CIA, O2-N2 CIA below 723 nm, line mixing | Small | HITRAN CIA files; HAPI2 line-mixing data |

## Checks

SASKTRAN2 against HAPI's Voigt routine on the same lines, in 10 cm-1 windows of all six gases
at 1013, 100 and 5 hPa: mean cross-sections agree within 0.02 %, and the largest pointwise
difference is 0.5 % of the window's peak (CH4 at 100 hPa). Sampling at 0.01 instead of
0.002 cm-1 changes a 50 cm-1 mean transmittance by less than 0.0001.

## Accuracy reached (build of 2026-12-21)

Band-mean transmittance against line-by-line, 3 held-out atmospheres, 6 paths each. Relative
errors; where T < 0.05 the absolute error is used. "Window" is T >= 0.9.

| Band width | Window: max, share within 0.5 % | Absorption: max, share within 2 % | Max absolute |
|---|---|---|---|
| 1 nm | 1.62 %, 99.3 % | 21.9 %, 97.3 % | 0.029 |
| 3 nm | 0.63 %, 99.9 % | 7.0 %, 98.9 % | 0.017 |
| 10 nm | 0.43 %, 100 % | 2.8 %, 99.9 % | 0.007 |
| 30 nm | 0.13 %, 100 % | 1.6 %, 100 % | 0.003 |

The largest 3 nm errors are in the H2O 940, 1130 and 1400 nm bands. The table has 2101 cells and
10281 points (at most 16 in a cell), 19.6 MB; the build takes about 20 minutes with 2
processes. 6 cells miss the fit's 0.004 target (worst 0.018). `fit_cell` can stall (more points
stop lowering the error), so the build retries with other candidate counts.

**Not checked:** path radiance and the diffuse and coupling products against line-by-line solver
runs. The points are fitted to transmittance only.
