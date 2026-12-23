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

24 cosines `(i/23)^2.5`, read linearly in the cosine. The largest error against exact Fresnel is below 0.004 for indices typical of glass, aluminium, stainless steel, zinc, iron and chromium. It is not a bound for every index: `m = 10 + 30i` gives 0.007.

## Refractive indices and licences

| Data | Where | Source | Terms |
|---|---|---|---|
| Real index of clear soda-lime glass, 0.31–4.6 µm: `n = 1.5130 − 0.003169λ² + 0.003962λ⁻²`, λ in µm | `SODA_LIME_GLASS` | M. Rubin, Solar Energy Materials 12, 275–288 (1985) | A published formula, cited |

**No tables are in the repository.** The built-in glass has `k = 0`, so it overstates transmittance, most near 1000 nm, where 4 mm of real clear glass absorbs roughly a fifth. Its reflectance from the front face is unaffected.

The reader takes files of the [refractiveindex.info database](https://refractiveindex.info/about) (M. N. Polyanskiy, Sci. Data 11, 94, 2024), released under CC0 1.0: `tabulated nk`, `tabulated n`, `tabulated k` and `formula 5` blocks. Committing any of its tables waits for the owner's approval; each then gets a row here.
