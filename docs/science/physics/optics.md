# Optics of glass and bare metal

`orss.render.fresnel` and `orss.render.optical_constants` (WP-1.15a, [ADR-0004](../../development/adr/0004-glossy-surfaces.md)). How the renderer uses them: [rendering](rendering.md#glass-and-bare-metal).

## Interface and pane

`m = n + ik` relative to air, `c` the cosine of incidence, `g = sqrt(m² − 1 + c²)`:

    r_s = (c − g)/(c + g)     r_p = (m²c − g)/(m²c + g)     R = (|r_s|² + |r_p|²)/2

A pane adds the reflections between its faces without interference, for each polarisation and then averaged, with `t = exp(−4πkd/(λ cos θt))`:

    R = r + r(1−r)²t²/(1 − r²t²)     T = (1−r)²t/(1 − r²t²)

`r` is taken from `n` alone, so `k ≤ 0.01`. Panes must be thick against the coherence length. Head-on, clear 4 mm glass with `n` = 1.52 and no absorption reflects 0.082.

Not modelled: polarisation of the incoming light, coatings, thin-film colours.

## Angle nodes

24 cosines `(i/23)^2.5`, read linearly in the cosine. For every table of the package, at every 5 nm it has from 250 to 3000 nm and every angle, the largest error against exact Fresnel is 0.0040 (stainless steel at 2500 nm, 88°); aluminium 0.0035, iron 0.0031, chromium 0.0029, the glass panes 0.0021. It is not a bound for every index: `m = 10 + 30i` gives 0.007.

## Refractive indices and licences

| Data | Where | Source | Terms |
|---|---|---|---|
| Real index of clear soda-lime glass, 0.31–4.6 µm: `n = 1.5130 − 0.003169λ² + 0.003962λ⁻²`, λ in µm | `SODA_LIME_GLASS` | M. Rubin, Solar Energy Materials 12, 275–288 (1985) | A published formula, cited |

**Tables of the package** (approved by the owner, 2026-12-22): unchanged copies of ten entries of the [refractiveindex.info database](https://refractiveindex.info/about) (M. N. Polyanskiy, Sci. Data 11, 94, 2024; CC0 1.0), in `src/orss/render/optical_data/` with their commit and checksums. `named_constants(name)` reads them.

| Name | Material | Source | Range, nm |
|---|---|---|---|
| `glass_clear`, `glass_low_iron` | Soda-lime glass | Rubin 1985 (dispersion formula and `k` table) | 310–4600 |
| `glass_green`, `glass_grey` | Tinted soda-lime glass | Rubin 1985 | 320–4600 |
| `aluminium` | Aluminium | Rakić 1995 | 0.12–200 000 |
| `chromium` | Chromium | Rakić et al. 1998 | 248–61 992 |
| `iron` | Iron | Querry 1985 | 210–55 556 |
| `stainless_steel` | Austenitic stainless steel | Karlsson and Ribbing 1982 | 200–2500 |
| `water` | Liquid water; `k` far too high below 700 nm ([the water notes](water.md)) | Segelstein 1981 | 34–10¹⁰ |

Limits. The metals are **clean and smooth**: their reflectance is that of a fresh surface. Stainless steel was read from a figure and ends at 2500 nm. Iron stands in for bare steel. Weathered metal and rusted steel are not metals optically and are not covered; measured library spectra serve them. Zinc is not included (ADR-0004 section 5). Outside a table's range `n` and `k` are NaN, never extrapolated: a run that needs such a wavelength is refused (green glass below 320 nm, stainless steel above 2500 nm).

The built-in `SODA_LIME_GLASS` (real index only, `k = 0`) remains for tests of the reflecting surface; it overstates transmittance, most near 1000 nm.

The reader takes `tabulated nk`, `tabulated n`, `tabulated k` and `formula 5` blocks, so other entries of the database can be read from a file.
