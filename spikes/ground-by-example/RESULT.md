# WP-1.13r: ground cover by example

**Recommendation: adopt the format (tiled exemplar, tilt transfer, procedural broad terms) and ship exemplars grown by our own program (D), not cut from photographs.** It removes the swirls, the two-tone patches and the airbrushed edges. It does **not** meet the bar "cannot be told from a photograph". NumPy prototype, Lambertian light, no ORSS render.

## What was tried

| | Method | Outcome |
|---|---|---|
| today, p6 | warped noise into a ramp | swirls, smooth bands |
| A | histogram-preserving tiling (Heitz and Neyret 2018; Burley 2019), photo-derived exemplar at all scales | dropped: hexagon-sized colour patches, repeated flower clumps |
| B | procedural only | not built as a candidate of its own: its broad terms are in C and D, its tufts are D's generator |
| C | procedural broad terms, grain below 4 to 5 m from a photo-derived exemplar | good |
| D (added) | as C, exemplar grown offline on a torus from tufts, stems and flecks | close to C by eye |

**Fields.** `t = log(red/NIR)` places a point between lush and bare; `n = log NIR` carries grey light and shade. Both are high-passed and made Gaussian. Tiling: triangle lattice, three hexagons per point, hashed centres, random half turns, variance-preserving blend. Broad terms: five-octave cloud, mowing passes, wheel tracks. **Tilt transfer:** `w_k ∝ a_k exp(β c_k z)`, z standard normal, `a_k` solved once by quadrature so that E[w_k] is the share asked for.

Photographs: 8 cm, Nieuwegein, De Bilt, Stichtse Vecht; fitted and judged on disjoint regions. *Luchtfoto: Beeldmateriaal Nederland / PDOK, CC BY 4.0.* Nothing derived from their pixels is in this repository.

## The six points

1. **Looks.** I sorted two versions of the 24-patch sheet without error, though I know the generator and had seen a version between them. An outside sort by the reviewer, who had not seen the generator: of 24 patches (9 photographs) they took 6 for photographs, 4 rightly; 2 were C, none D; 5 photographs were missed. Today's recipe was named at once. A ridge classifier on patch statistics separates every candidate from the photographs (accuracy 1.00), but also two photographed regions from each other on lawn and meadow (.99 to 1.00), so it is saturated. A graded distance says more (8 cm; photograph against photograph in brackets):

   | | today | p6 | A | C | D |
   |---|---|---|---|---|---|
   | lawn (0.70) | 3.20 | 3.50 | 1.78 | 1.65 | 1.75 (unlit 1.74) |
   | meadow (1.32) | 2.31 | 2.01 | 2.38 | 2.04 | 2.27 |
   | verge (0.19, both halves from one region) | 3.93 | 4.00 | 3.84 | 3.64 | 3.96 |

   **A clear gain on the lawn only.** On meadow and verge the case for C and D rests on the eye.
2. **Repetition and seams** (200 m at 0.25 m): none seen. Largest autocorrelation beyond 6 m: C .025 to .038, D .024 to .027, shuffled noise .017 to .018. The gradient where three hexagons meet is 0 to 13 % above mid-hexagon.
3. **Averages.** Mean shares miss the request by at most .004 (C) and .001 (D) at condition 0.1, 0.5 and 1. Prefiltering: a pyramid of the exemplar and tabulated fade factors of the broad terms give the mean μ and lost variance σ² of z; one table (161 μ × 25 σ) holds E[w]. Rms error of a share against 32 × 32 samples: at 1 m .005 lawn, .012 meadow and verge; at 3 and 10 m .008 to .011 lawn, .020 to .024 the others. One plain sample: .021 to .060. Bias at most .007, but .019 for C's verge at 10 m.
4. **Cost.** Per lookup, lawn / meadow / verge: today 0.56 / 2.52 / 1.98 µs, p6 0.94 / 3.11 / 2.91, D in plain NumPy 1.16 / 1.05 / 1.03 (the lawn gets dearer), timed on a busy machine. Rust, **estimated** from counts (13 to 16 noise octaves at a measured 9.8 ns, 13 hashes, 3 centre reads, about 6 cache lines, one table read): 0.2 to 0.35 µs. Memory: 273 kB with pyramid and 16 kB of centres per kind; 0.9 MB for three kinds, 1.7 MB with two variants each.
5. **Labels.** Classes, shares and abundances are the same `w_k`, positive, summing to 1 within 4e-16. A grey factor (1 to 99 %: 0.73 to 1.33) scales reflectance only.
6. **Same seed, same result.** Two processes, a shuffled order and seven parts are bit-identical, on **one machine only**. The generator uses exp, sin and FFT, so ship its baked 8-bit file (rounding moves a share by .0005 rms).

The meadow and verge distances and all of points 2 and 3 were measured **before the last change** (a sixth spectrum, new shares) and not rerun. The tiling did not change; package 4 must measure the share errors again.

## What still looks wrong, and what stays baked in

- Dry parts are greyer and pinker than the photographs' golden tan, and red/green follows red/NIR too tightly: a matter of spectra, not pattern. Shares and order of the six stops are my choice, tuned by eye and against the fitting regions.
- D's lawn has a slightly regular, dimpled grain; wheel tracks are too short and even; C's verge repeats bright dots.
- **Light.** C keeps the shade between tufts at the photograph's sun height, and red/NIR is free of it only to first order. **D as judged on the sheets is also lit from a fixed direction.** Half turns cancel the sun's sign on average, not its axis. The unlit variant looks about as good (one patch per kind) and scores the same on the lawn. Only that, or a stored height field lit by the real sun, may ship.

## Licence and shipping

- **C** would ship about 0.3 MB per kind of 8-bit fields derived from the photographs. CC BY 4.0 then asks for the credit above, a link to the licence, a note that the material was changed, and no added restrictions (in `NOTICE` and the docs). **The owner decides.**
- **D** ships 205 kB per kind (160 kB compressed) grown by our code, steered by about 40 numbers per kind measured on the photographs. No pixel is shipped; I would still credit the source. This is the best answer without photographs: close to C, short of a photograph.
- Two web searches found no patent on this method, only US11403802 and US10776982 on other synthesis methods. **Not a clearance.** I could not open the two papers; the equations come from prior knowledge and summaries.

## Plan (one package each; order 1 to 5, then 6 and 7)

1. **Refusal tests**, from p6's `validation/grass_grain.py`: per octave the orientation, the correlation of `t` with `n`, and skew, within the photographs' own spread; no two-tone red/NIR. *Accept:* today's recipe and p6 **fail** on swirls, D passes.
2. **Format:** optional `pattern` block on the ramp in `spec/surfaces.py` (exemplar, radius, direction, contrast, broad terms), `Added(..., neutral=None)`, a `LAYER_WORK` entry. *Accept:* pinned hashes unchanged without it; errors name the path.
3. **Exemplars:** generator under `tools/`, baked files with SHA-256, height apart from cover. *Accept:* below 2 MB; mean slope of `n` within 5 standard errors of zero in both directions; every number's origin recorded.
4. **Python evaluation.** *Accept:* weights sum to 1 within 1e-12; mean shares within .005 at five conditions; independent of order and chunk; autocorrelation beyond 6 m below .05 over 200 m; seam gradient below 1.2 times mid-hexagon.
5. **Recipes:** `open_ground` for three kinds, longer frayed tracks, golden dry-grass spectra. *Accept:* real renders at 0.1, 0.25, 0.5 and 1 m sorted by someone who did not build it, score recorded. **Stop here if they do no worse at sorting than with today's recipe.**
6. **Prefiltering.** *Accept:* rms share error at most .015 at 1 m and .03 at 3 and 10 m, bias at most .01.
7. **Rust evaluation.** *Accept:* within 1e-12 of Python on macOS and Linux; at most 0.5 µs per lookup on an idle machine.

**`wp/1.13p6-grass-close`:** do not merge its recipe or its amplitude format change; move `validation/grass_grain.py` and its tests into package 1. Its fit used `lawn_1`, which lies in the municipality of Utrecht (outside the sealed square): refit without it.
