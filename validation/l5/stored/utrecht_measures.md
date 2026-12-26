# How the synthetic Utrecht is compared (WP-2.16d), written before the image is opened

The limits B1 to B7 are those of `docs/development/design/sentinel2-comparison.md`. This file
says what the design left open, each with its reason. Written and tested on made-up pictures
only: no pixel of the Sentinel-2 image was read. A later change is marked "after seeing the
image". The code is `validation/l5/utrecht.py` and the `utrecht_*.py` beside it.

## Both pictures

| Choice | What | Reason |
|---|---|---|
| Real picture | top-of-atmosphere reflectance `(DN + offset) / quantification` of the product's ten band files; 20 m bands repeated over 2 x 2 pixels of 10 m | the synthetic picture repeats its 20 m pixels the same way |
| Which pixels | the 252 x 252 pixels less 4 on every side (244 x 244) | the shift is at most 3 pixels, and the synthetic picture has nothing beyond its edge |
| No data | DN 0 is NaN and left out of every statistic; in the power spectrum it is filled with the fitted plane | simplest; the count is reported |
| Registration | one shift of the synthetic picture, at most 3 pixels on each axis, that gives the largest mean Pearson correlation of B04 and B08; applied by a phase ramp on the mirrored picture. The real picture is never resampled. Reported; flagged above 15 m or at the limit | **differs from the design**, which says phase correlation and a second render. Phase correlation whitens the spectrum and so weighs the noise; a phase ramp shifts without blurring and needs no render |

## Classes (B2, B3): one set of masks for all three pictures

| Choice | What | Reason |
|---|---|---|
| Source | the abundance of the **second** synthetic picture's run, for the first picture, the second and the real one. Walls and roofs differ a little between the two versions; the masks follow the second | the first run's tiles were not kept, and nothing is rendered again for it. Same place, map and choices, so the pixels mean the same. Never the real picture |
| Fixed before | the shares' SHA-256 in `utrecht_masks.json`, committed before the image is opened; the comparison refuses other shares | |
| Moved with | the shift of the headline (second) picture, linear between pixels, the same for both | the masks lie on the simulated grid |
| Pure | share at least 0.9 in the pixel and in its eight neighbours | "one pixel away from any border" |
| grass, water | the covers of `synthetic.cover_of` (dry grass is grass) | the same grouping as the committed land-cover shares |
| woods (the design's "trees") | the cover "trees" (bark, leaves) and litter. After the review, before the opening | a wood's floor is about half litter: with leaves alone no pixel reached 0.9 |
| asphalt | "asphalt" in the name, and aggregate, crack, grime, oil and road paint (not car paint). After the review, before the opening | worn asphalt is 60 parts asphalt and 40 aggregate, with cracks, stains and markings |
| Classes judged | the verdict of B2 and B3 says "n of 5 classes judged" in the results, the table and figure 5. After the review, before the opening | a pass over few classes says little |
| roofs | the cover "buildings" | walls are hardly seen from above |
| Too few | a class with under 50 pure pixels is reported, not judged; B2 and B3 pass if every judged class passes, and are "not computed" if none is | a class that is absent is no evidence |
| Water, B3 | angle reported, no limit | the design gives limits for plants and built surfaces |

## The measures

| | Choice | Reason |
|---|---|---|
| B1 | `abs(synthetic - real) <= max(0.15 real, 0.015)` in each of the ten bands; all must pass | as written |
| B2 | medians over the pure pixels; the range is the real 5th to 95th percentile of the same pixels | |
| B4 | standard deviations over all compared pixels, in B04, B08 and B11; all three must pass | as written |
| B5 | bands B04 and B08 (10 m; a 20 m band has nothing at 40 m). The picture less its least-squares plane, Hann window, `abs(FFT)^2`, mean in 12 annuli of equal width in log frequency from 1/800 to 1/40 cycle/m, straight line through log power against log frequency; both bands within 0.3 | a plane removes what no window can; equal annuli in the logarithm stop the many short wavelengths from setting the slope alone |
| B6 | Pearson's r in B04, B08 and NDVI `(B08 - B04) / (B08 + B04)` of the reflectances. The values it must beat are r after **every** circular shift of 200 m or more (20 pixels, wrapping round); it must be at least 0.5 and above their 99th percentile, in all three | nothing is drawn at random, so nothing depends on a seed |
| B7, edges | sides of map ways tagged `landuse` farmland, meadow or grass (not relations), pieces turning under 2 degrees joined; at least 100 m, 10 pixels inside the picture, at least 4 degrees off the grid's axes, one of any pair on the same line; at most the 200 longest | the map only; an edge along the grid cannot be sampled between pixels |
| B7, fit | pixels within 4 of the line, 1 pixel off each end; a step blurred by a Gaussian and integrated over the square pixel, with offset (at most 2 pixels, for map error) and width free; MTF at Nyquist = `exp(-pi^2 sigma^2 / 2) * sinc(0.5)` | a parametric fit works with few pixels and takes the map's small error up in the offset |
| B7, edges follow | the map's end points move by the registration shift, as picture and masks do. After the review, before the opening | else a shift near 15 m loses or blurs edges |
| B7, usable | step at least 5 times the residual and at least 0.01; offset under 1.9, sigma under 2.9 pixels; in B04 or B08, and in the synthetic **and** the real picture | the same rule for both, and the same edges compared |
| B7, judged | medians over all usable edge and band pairs; difference within 0.10; under 5 distinct edges: "not computed". Usable edges are also counted in each picture alone (after the review, before the opening). The results give the count and lengths of the map's edges and their MTF values, no coordinates | the map is ODbL |

## Not computed

A third outcome, neither passed nor failed, and shown as such in the table of limits. It is
decided by these rules alone:

| | Not computed when |
|---|---|
| B1 | over 10 % of the compared pixels lack data in one of the ten bands, or a difference is not finite |
| B2 | no class has 50 pure pixels with data |
| B3 | no class that has a limit (grass, woods, asphalt, roofs) has 50 pure pixels with data |
| B4 | over 10 % lack data in B04, B08 or B11, or a ratio is not finite (a real picture of one value) |
| B5 | over 10 % lack data in B04 or B08, or a slope is not finite |
| B6 | over 10 % lack data in B04 or B08, or a correlation is not finite (a picture of one value) |
| B7 | fewer than 5 distinct edges are usable in both pictures |

## Verdicts withheld

After the review, before the opening. If the shift is above 15 m or at the limit of the search,
the design stops the study: B1 to B7 of every picture read "withheld", with the reason; the
numbers are still in the results.

## B7 is blunt

After the review, before the opening. In the reviewer's trial (the first synthetic picture
against itself blurred, on the map's edges) a true difference of 0.137 in MTF read as 0.101.
On ideal edges the fit finds an added blur of 0.35 pixel (0.1225 in sigma squared) as 0.116 to
0.122, whether the scene or the finished picture is blurred; on the map's edges the median edge
gains about 0.05. The likely cause, not proven: within 4 pixels of a mapped edge there is more
than one clean step, and that structure does not widen with the blur as an edge does. So **a
pass of B7 near the limit is not proof**: a true difference up to about 0.15 may pass.

## The guard

After the review, before the opening. The sealed product is known by its resolved path, its band
file names and the tile ID in `MTD_TL.xml`. It is opened only with `--unseal` and with these
committed and unchanged: `utrecht_synthetic.json`, `utrecht_synthetic_2.json`,
`utrecht_choices.md`, this file, `utrecht_masks.json` and the code (`utrecht*.py`, `crops.py`,
`jp2.py`, `metadata.py`, `synthetic.py`). The masks' file stores the SHA-256 of both synthetic
pictures, each held to its committed band means; both are required and checked.

## The reader on another product

Before the opening the whole path was tried on the Gobabeb product (not sealed) with a made-up
picture, masks and map (`--window`, `--epsg`): formats only, no number of it means anything.
After the opening only faults of reading are mended, each written down here.

## Uncertainties

Standard deviations of 500 bootstrap draws, generators from
`SeedSequence([20250612, 2164, k])`: `k` = 1 draws the 36 blocks of 6 x 6 (B1 to B4, B6, band
ratios), 2 the spectra of 3 x 3 parts of the picture (B5), 3 the edges (B7). The shift's is the
standard deviation of the shifts of 3 x 3 parts, divided by 3. The 99th percentile of B6, the
histograms and the difference percentiles carry none. An uncertainty never changes a verdict.
These are the spread over the area, not the error of the simulation or of the satellite.

## Shown without a limit

Histograms (0 to 0.6 in 60 bins), the ratios B08/B04, B11/B08 and B03/B04, the two power
spectra (no variogram: it says the same), percentiles of the differences, and a map of the
differences (mean of the ten bands) with the three squares of 100 m that differ most.

## Two synthetic pictures

Each gets its own shift and is judged by the same limits through the same masks. The headline is
the second (`utrecht_choices.md`).

## Pure pixels, counted before the opening

From the second picture's masks, before any shift: grass 3,098, woods 324, water 227, roofs 37,
asphalt 9. So **roofs and asphalt will not be judged** (50 are needed): B2 is judged on at most
three of five classes, B3 on two (grass and woods). The rule was not loosened for them, although
roofs are the first thing the design expects to fail. Their medians are shown with their pixel
counts and without a verdict, and a pass of B2 or B3 says nothing about roofs or asphalt.

## After the opening

The real image was opened on 2026-12-24 at 23:32 (UTC-6), after commit 6f63a0cc, by one run of the
command above; `utrecht_results.json` is its output, unchanged. No measure, limit, mask or picture
was changed afterwards.

**Changed after seeing the image, display only** (2026-12-26): the true-colour figure (1) is
linear between fixed limits per colour (red 0.035 to 0.20, green 0.06 to 0.20, blue 0.085 to
0.20) in place of the one stretch of the real picture, which ran much of the synthetic half to
white; figure 5 has a water panel; figures 5 and 7 have plainer labels. No number changed.

## Hashes of the replayed commits

`utrecht_results.json` and the texts above name commits of the branch the work was done on. It was
replayed onto `main` for publication, in the same order. Every file that the results name is the
same in both commits of its pair.

| In the results | On `main` | What |
|---|---|---|
| `eb4d2c4d` | `44a27309` | the measures, after their review |
| `b1092245` | `99d13a34` | the code of the second picture |
| `2407aeb7` | `8fc0424a` | the numbers of the second picture |
| `6f63a0cc` | `8a9d9eec` | the masks, the last commit before the image was opened |
