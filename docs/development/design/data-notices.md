# Data in ORSS: sources, notices and letters

Belongs to [data-setup.md](data-setup.md). Written 2026-12-23 by developers, not lawyers.

## Sources, read 2026-12-23

- **F1** HITRAN: [home](https://hitran.org/), [FAQ](https://hitran.org/faq/) (the database is free of charge), [citation policy](https://hitran.org/citepolicy/) (cite the edition's article, now HITRAN2024; citing original sources is encouraged), registration, about, cross-section, CIA and supplementary pages: no licence, nothing on redistribution or derived products. **Not read:** the full HITRAN2020 and HITRAN2024 articles.
- **Precedents, confirmed by reading:** [Met Office SOCRATES](https://github.com/MetOffice/socrates), BSD-3-Clause, whose spectral files' own contents list names HITRAN92. [RRTMGP data](https://github.com/earth-system-radiation/rrtmgp-data), BSD-3-Clause, whose [article](https://pmc.ncbi.nlm.nih.gov/articles/PMC6900118) names AER line file 3.6, largely HITRAN 2012. [Correlated-k tables from HITRAN2020](https://doi.org/10.5281/zenodo.24169377), CC BY 4.0, 2026-11-12. **Not confirmed:** ECMWF ecRad, Apache-2.0, ships gas tables, but we did not find their line source stated. We saw no mention of a permission from HITRAN in any of them: they show practice, not a right.
- **No cleaner source found:** the CC BY tables have no O2, CH4 or N2O and a resolving power of 500; RRTMGP is too coarse for bands of 1 to 20 nm; [ExoMol](https://www.exomol.com/data/licence/) is CC BY-SA 4.0; [GEISA](https://geisa.aeris-data.fr/mentions-legales/) reserves its rights; the [AER line file](https://doi.org/10.5281/zenodo.18881607) is for research only and not for commercial products; NASA's OCO tables are, as far as we know, limited to the bands that mission uses.
- **F2** [LASP LISIRD, HSRS](https://lasp.colorado.edu/lisird/data/tsis1_hsrs_p1nm), tab Acknowledgments: "These data are shared under the Creative Commons - Attribution 4.0 International license." The page draws itself with scripts, so a plain fetch shows nothing.
- **F3** [ECOSTRESS library](https://speclib.jpl.nasa.gov/), its documents and download pages. [SLUM](https://doi.org/10.5281/zenodo.4263842): MPL-2.0. [MPL 2.0](https://www.mozilla.org/en-US/MPL/2.0/), sections 1.7 and 3: other material may have other terms if it is in separate files. Hence the separate pack file.
- **F4** Manifests and attributions of the asset library at `a561b3c`.
- **F5** [PyPI limits](https://docs.pypi.org/project-management/storage-limits/), [GitHub releases](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases).
- **F6** `attribution_text` in `src/orss/services/run/credits.py`; `AssemblyProvenance` in `src/orss/render/assembly.py`.

## Fewer digits

Cross-sections rounded to 12 bits of the 23, largest relative change 0.012 %, file 13.9 MB instead of 18.8, no change of format. The transmittances of the build's 18 held-out scenarios (3 atmospheres, 6 paths) were computed again from the rounded and the full table: today's table changes by at most 0.00002. Against line-by-line it was judged on the build before ozone, the only one whose reference is kept (its stored result was reproduced to 1e-8): the largest errors and the shares within target, at 1, 3 and 10 nm, moved by 0.01 percentage points at most.

## The gas table's notice

This text goes into the table's `source_terms` and into `gas_table.NOTICE.txt` beside it. From there it is taken into `THIRD-PARTY-NOTICES.txt`, the Studio's About, Licences, the README's data section and [gas-table-build.md](../../science/physics/gas-table-build.md). A run that used the table carries the short form below in its provenance and `ATTRIBUTION.md`.

```text
ORSS gas absorption table, data-v1

What it is. Absorption cross-sections of H2O, CO2, CH4, N2O, CO, O2 and O3 at 9,635 selected
wavelengths between 399.5 and 2529.5 nm, on 13 pressures and 6 temperatures. ORSS calculated
them. This file is not the HITRAN database, holds no HITRAN line list or collision file, and is
not a substitute for either: get those from https://hitran.org.

Made from
1. Line parameters of H2O, CO2, N2O, CO, CH4 and O2 from HITRANonline, downloaded 2026-12-21
   and 2026-12-22. The server does not state the edition of a download; on 2026-12-23 the site
   named HITRAN2024 as its current edition.
   I. E. Gordon, L. S. Rothman, R. J. Hargreaves, et al., The HITRAN2024 molecular
   spectroscopic database, J. Quant. Spectrosc. Radiat. Transfer 353, 109807 (2026),
   https://doi.org/10.1016/j.jqsrt.2026.109807
   Previous edition: I. E. Gordon et al., The HITRAN2020 molecular spectroscopic database,
   J. Quant. Spectrosc. Radiat. Transfer 277, 107949 (2022),
   https://doi.org/10.1016/j.jqsrt.2021.107949
2. Collision-induced absorption of O2, files O2-O2_2024.cia and O2-air_2024.cia from
   HITRANonline, downloaded 2026-12-21.
   J. Terragni et al., Collision induced absorption in HITRAN2024, J. Quant. Spectrosc. Radiat.
   Transfer 347, 109631 (2025), https://doi.org/10.1016/j.jqsrt.2025.109631
   T. Karman, I. E. Gordon, A. van der Avoird, et al., Update of the HITRAN collision-induced
   absorption section, Icarus 328, 160-175 (2019), https://doi.org/10.1016/j.icarus.2019.02.034
3. Ozone cross-sections: A. Serdyuchenko, V. Gorshelev, M. Weber, J. P. Burrows,
   Serdyuchenko-Gorshelev UV/VIS/NIR ozone absorption cross-section, version 1.0,
   https://doi.org/10.5281/zenodo.5793207, licensed under CC BY 4.0
   (https://creativecommons.org/licenses/by/4.0/).

Changes. Lines: Voigt profiles calculated with SASKTRAN2, cut 25 cm-1 from the centre, sampled
every 0.01 cm-1, then reduced to a few weighted wavelengths in each 1 nm cell. Collision-induced
absorption: added to the O2 cross-sections, in proportion to pressure. Ozone: averaged over 1 nm,
interpolated in temperature between 193 and 293 K, held outside, set to zero from 1025 nm.
Not included: water-vapour continuum, NO2, line mixing, N2 collision-induced absorption, O2-N2
collision-induced absorption below 723 nm.

Terms. HITRAN's web pages, read on 2026-12-23, state no terms for redistribution or for products
calculated from the database. The ORSS project publishes this calculated table with this credit.
The ozone part stays under CC BY 4.0. HITRAN, its authors and the authors of the ozone data have
not reviewed or endorsed this table or ORSS. Errors in it are ours. If you publish results made
with it, cite HITRAN and the ozone data as above.

Make it yourself. docs/science/physics/gas-table-build.md, `mise run build-gas-table`, with your
own HITRAN account.
```

**Short form:** *Gas absorption: table calculated by ORSS (data-v1, SHA-256 …) from HITRAN line parameters (Gordon et al. 2026, doi:10.1016/j.jqsrt.2026.109807) and collision-induced absorption (Terragni et al. 2025, doi:10.1016/j.jqsrt.2025.109631; Karman et al. 2019, doi:10.1016/j.icarus.2019.02.034), downloaded December 2026; ozone from Serdyuchenko et al., doi:10.5281/zenodo.5793207, CC BY 4.0, averaged. Not endorsed by HITRAN.*

**The edition is a correction.** The table and the code cite the HITRAN2020 article only. HITRAN's citation page names HITRAN2024 for the data served now, and both CIA files carry 2024 in their names. That the lines are HITRAN2024 is our inference from the dates; the letter asks. `datasets.py` adds the 2020 article to dataset cards and cuts the text at "HITRAN's terms", so it has to change with the notice.

## The other notices

**Sun** (`solar.NOTICE.txt`). *TSIS-1 Hybrid Solar Reference Spectrum, version 2, 0.1 nm resolution, file of 2022-11-30, unchanged. O. M. Coddington, E. C. Richard, D. Harber, P. Pilewskie, T. N. Woods, M. Snow, K. Chance, X. Liu and K. Sun, Earth and Space Science 10 (3), e2022EA002637 (2023), https://doi.org/10.1029/2022EA002637. Publisher: Laboratory for Atmospheric and Space Physics (LASP), University of Colorado; obtained through LISIRD, https://lasp.colorado.edu/lisird/. Licence: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/.* Dataset cards cite the article on version 1 (2021); the file is version 2. LASP also suggests an acknowledgement for publications: About, Licences should link to it.

**Spectra** (`spectra.NOTICE.txt`). For all: resampled to 400 to 2500 nm in 5 nm steps, single gaps filled or marked as missing, as each record says.

| Source | Spectra | Licence | The notice must have |
|---|---|---|---|
| ECOSTRESS | 53 | The library's own terms | Both citations (Meerdink et al. 2019; Baldridge et al. 2009) and the credit line the site prints: from the ECOSTRESS Spectral Library, by courtesy of the Jet Propulsion Laboratory |
| USGS splib07 | 46 | US public domain | Kokaly et al. 2017, and that we changed the data |
| SLUM, own file | 43 | MPL-2.0 | In the file: that it is under MPL-2.0, where the licence is, that the original is at https://doi.org/10.5281/zenodo.4263842; Kotthaus et al. 2013 and 2014 |
| EcoSIS, CABO leaves | 39, and 39 transmittances | CC BY, version not stated | Kothari et al. 2022, link, changes |
| EcoSIS, Hawaii 2000 | 28 | ODC-By 1.0 | Dennison and Gardner 2018, doi:10.21232/C2HT0K, link to the licence |
| MADLib | 2 | CC BY 4.0 | de Vries and Garaba 2023, link, changes |
| ORSS grey panels | 4 | CC0 | That they are not measurements |

The pack today carries whole notices for ECOSTRESS and SLUM only; the others are cited record by record. The notice file has to name all of them.

**Models.** The `ATTRIBUTION.md` in each archive, as the library writes it.

## Letter to HITRAN

To the person named for general enquiries on the [contact page](https://hitran.org/contact/).

> Subject: A table calculated from HITRAN in an open-source simulator
>
> Dear HITRAN team,
>
> ORSS, the Open Remote Sensing Simulator, is a free, open-source simulator of optical imagery (Apache-2.0, https://github.com/null-jones/open-remote-sensing-simulator). To show gas absorption bands we calculated a table from your data: absorption cross-sections of six gases at about 9,600 selected wavelengths from 400 to 2530 nm, for 13 pressures and 6 temperatures, 19 MB. We used your line parameters and the O2 collision-induced absorption files, downloaded in December 2026.
>
> We include this table in the application, with a notice that cites HITRAN, says what we changed and says that you have not endorsed it. We do not pass on line lists or collision files; anyone who wants those is sent to hitran.org.
>
> We found no terms for calculated products on your site, so we would be grateful for three short answers:
>
> 1. Is it all right that we publish this table, and that others use it, also commercially?
> 2. Which edition should we cite for data downloaded on 21 and 22 December 2026: HITRAN2024?
> 3. Is there a wording or a link you would like us to use?
>
> The table is a separate file. If you object, we will remove it from our releases.
>
> Thank you for HITRAN. The notice is attached.

## Letter to the ECOSTRESS library (contact named on speclib.jpl.nasa.gov)

> Subject: 53 ECOSTRESS spectra in an open-source simulator
>
> Dear ECOSTRESS spectral library team,
>
> ORSS is a free, open-source simulator of optical imagery (https://github.com/null-jones/open-remote-sensing-simulator). We would like to include 53 of your reflectance spectra in the application, resampled to 5 nm between 400 and 2500 nm. Each keeps its original name. We cite Meerdink et al. 2019 and Baldridge et al. 2009 and print your credit line, in the application and with every image made from the spectra. Your whole library is also available, with the same credit, in OpenSpecLib (https://github.com/null-jones/openspeclib).
>
> Your site asks for a citation but does not say whether the spectra may be passed on. May we do so in this form, also to users who work commercially? Is there a wording you prefer? If you object, we will take them out.
