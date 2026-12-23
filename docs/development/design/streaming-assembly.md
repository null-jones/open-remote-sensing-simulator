# Large pictures without a scratch file for the whole image (WP-1.17): plan

Status: proposal, 2026-12-22, against main 3e5207f. Steps 1 to 6 are built.

**What changed while building steps 2 to 4** (against main 1092a831; sections below are as
proposed):

- **Which runs stream**: only those above 8 GB of scratch *and* with stated `surroundings`, no
  blur, and `radiance` among the outputs (the picture is read back from it). The plan's "or
  `surroundings` is given" would have changed the bytes of small runs.
- **Blocks** are a tile's rows by 256 columns, the detector's column group, not full-width strips.
- **Per-pixel views** (WP-1.14d): the view assembler and the view layers work block by block
  (`pixel_geometry` takes the columns too). No change to the design.
- **Keyed noise groups** (WP-1.10h): the noise estimate is made per block from the tile's groups.
- **Still held for every pixel**: the accumulator's two masks, which pixels are in shadow and
  the 8-bit picture, 8 bytes in all.
- **The plan's memory** counts the blocks in work, the pixels' 8 bytes and the chunks a block
  leaves unfinished: a row of them for each layer whose chunk side does not divide the block's
  rows (for every layer of a blurred run, whose rows are written in runs of any length).
- **Reading back** (picture, noise figures, glints, first-pass error) follows the chunks, so
  each is decoded once a pass.
- **Peak memory, measured** (step 4; 2048 columns, 3 bands, 8 samples, macOS footprint):
  1.85 GB at 1024 rows, 2.0 GB at 4096 rows. A block is assembled a few rows at a time, as a
  strip is; a whole block at once peaked near 3.7 GB.
- **Step 5**: the environment must exist before the first block, because the view assembler and
  the noise factors are made from it. The first pass returns a named set of means (ADR-0007).
  It covers the frame only, and `surroundings` is no longer needed to stream.

**The frozen first pass, checked before building** (384 x 384 pixels, run at 16 samples; largest
`|dL/L|` over every third pixel each way and 3 bands against today's assembly; one first pass
each; scenes: a dark ground with a bright slab and an elevation file ending inside the frame, so
that 38 % of the pixels are missing; glass on 150 patches of 0.6 m and on 12 of 4 m, sun
overhead):

| First pass | missing pixels | small glass | large glass |
|---|---|---|---|
| 48 px x 16 (37 k samples) | 3.9e-5 | 6.6e-3 | 4.0e-3 |
| 112 px x 16 (201 k) | 3.0e-6 | 2.9e-3 | 1.2e-3 |
| full frame x 4 (590 k) | 1.3e-5 | 1.5e-4 | 2.0e-5 |

Missing pixels do no harm (and a run refuses a frame that reaches past its elevation file, so
they are rare). Glass does: `K_dir` is clipped at 1/pi pixel by pixel, and a coarse pixel that
holds some glass is clipped more than the fine pixels it stands for, so less is removed. So a
scene with glass or metal gets its **first pass at full size and 4 samples** (small glass
against a 64-sample run: 1.7e-4), every other scene the reduced pass of section 3. The bound
of section 3 was never below what was observed; on those scenes it was 3 to 4 times that, but
this is not a margin to count on (below).

**The reported bound** is the larger of the differences at `K_iso = 0` and `K_iso = k`, where
`k` is the largest isotropic-sky transfer of any pixel (at least 1), taken wavelength by
wavelength before the band mean, at the corners and centre of a frame with per-pixel views. It
is in `summary.json` (`surroundings_first_pass`) and the provenance, as a share of the band's
mean radiance and of a dark pixel (the 1st percentile of the band, from a regular sample of at
most 65 536 pixels), and becomes a warning above 1e-3 of the dark pixel: relative to its own
value a dark pixel, such as dark water, may be that far off, more than the picture's average.
The margin of the bound is nearly zero for a pixel with `K_iso = k`: over 6 frames with
per-pixel views the largest observed over bound was 1.0000, and in real runs it was 0.50 to
0.998. The worst pixel's relative error was more than 5 times the bound's share of the band mean.

It bounds the radiance before the noise. **Digital numbers are not bounded by it.** The Poisson
sampler takes a number of random values that depends on its mean, so a tiny change of radiance
gives a new noise pattern for the rest of that row's column group: the same statistics, not the
same numbers. In the cases measured, up to 45 % of the digital numbers differed, by up to 46.
The run's record says so (`digital_numbers`).

**Step 6.** View layers and glint counts came with steps 4 and 5. A blurred run keeps **rows of
tiles of band and photon radiance at the full traced width**, not tiles of a column group: each
traced tile is assembled as it arrives, and frame rows are blurred, detected and written once
every traced row they are made from is there. `apply_blur` is a direct sum, so radiance,
digital numbers and noise layers are those of the whole image bit for bit. A blur's weights are
positive and sum to one, so the first pass's bound holds after it.

**Peak memory with several hundred nodes** (2048 x 1024, 5 bands 450 to 2200 nm, 363 nodes, 4
samples, image-mean surroundings, macOS footprint): 2.6 GB, and 2.5 GB with a blur; `orss check`
said at most 3.8 and 3.2 GB.

**The live picture** is the same code for both paths. Its refinement and the number of pictures
follow the clock (`live.py`: `due` and the publishing intervals); with the clock injected, the
last picture's pixels are the same at any clock and on either path. A byte comparison failed
once because the PNG holds its version number.

## 1. Today

`_render` (`services/run/pipeline.py:612-660`) writes memory-mapped `.npy` files that all grow
with the pixels: `transfer.npy` (float32, rows x cols x 10 x transfer nodes), `surface.npy`
(nodes), `noise_transfer.npy` (4 groups x 10 x 2 wavelengths) and the truth layers. `_assemble`
(`:719-780`) reads them back in full-width strips into band cubes (also scratch), `_write` copies
the cubes into Zarr, and only then is scratch removed (`:352`).

Measured (scratch directory listed just before removal; car park, all truth layers and noise),
equal to `RunEstimate.scratch_bytes` to the byte: 5 bands, 95 nodes, 320 x 240: **4628 B/pixel**
(transfer 3800); 421 bands, 425 nodes, 64 x 64: **24140 B/pixel** (transfer 17000, surface 1700,
each of three band cubes 1684). Scaled:

| Case | Pixels | Scratch | of it transfer |
|---|---|---|---|
| Car park demo as shipped, 1280 x 960, 5 bands | 1.2 M | 5.7 GB | 4.7 GB |
| Airborne spectrometer as shipped, 640 x 640, 421 bands | 0.41 M | 9.9 GB | 7.0 GB |
| 2 x 2 km at 0.3 m, 5 bands | 44 M | 206 GB | 169 GB |
| 2 x 2 km at 0.3 m, 421 bands | 44 M | 1073 GB | 756 GB |

**Streaming removes the scratch, not the product.** The 421-band radiance layer at 44 M pixels
is 75 GB raw, above `ReadLimits.max_layer_bytes` = 32 GiB (`io/limits.py:60`). The limit is
checked only in `write_zarr` (`io/zarr_io.py:467`), so today such a run renders for hours and
is then refused. With all layers that product is about 140 GB compressed (**extrapolated**: nothing near this
size was run). Step 1 (branch wp/1.17a-refuse-early) refuses such a run when it is planned.

## 2. What assembly needs from the whole image

Only the mean transfer `<K>` per channel and node (10 spectra, exact fixed-point sums over
valid pixels), used in the adjacency terms and the coupled sky `dL_sky`. The other accumulations
(glint clip statistics, saturation counts, terrain edge shares) are only reported. A run with
`surroundings` in its document needs **nothing** from the image (`_environment`, `:688`), and
can be assembled tile by tile today, with no approximation. The detector does not need
full-width strips: `simulate_dn_block` takes `column_start`, a multiple of 256.

## 3. Proposal: a frozen first pass

For image-mean runs, render the frame first at reduced size (`renderer.variant`, all transfer
nodes, own seed tag `SeedSequence([seed, TAG])`), take its `<K>` as the environment, freeze it,
then trace, assemble, write and drop each tile. The first pass covers the frame only, as
today's mean does (a margin would change the physics; separate decision). Budget:
`min(4 M, max(0.2 M, 2 % of the run's camera samples))` samples at no more than 16 per pixel.

**Bound.** The environment enters radiance through non-negative terms linear in `<K>`, and
through `dL_sky = s <L_surf> / (1 - s <K_iso>)`. If every channel of `<K>` is within a
relative `e`, then to first order `|dL/L| <= e g A/L`, with `A/L` the adjacency share of the
pixel's radiance and `g = 1/(1 - s <K_iso>)`.

**Measured** (421 bands 400-2500 nm with gas tables, 192 x 144, ground about 110 x 146 m;
reference: today's assembly at 64 samples; four independent first passes each; largest
`|dL/L|` over about 1700 pixels and all bands with radiance above 1 % of the median):

| First pass (samples) | dark ground | bright (snow-like) ground |
|---|---|---|
| 64 px x 4 (12 k) | 3.2e-3 | 2.5e-3 |
| 64 px x 16 (49 k) | 5.9e-4 | 7.7e-4 |
| 192 px x 4 (111 k) | 5.4e-4 | 4.7e-4 |
| 128 px x 16 (197 k) | 1.5e-4 | 2.8e-4 |

`A/L` reached 0.41 (in water-vapour bands), `g` 1.02 (dark) and 1.11 (bright). The bound holds
with a margin of 2 to 10. At the 4 M budget, 1/sqrt(N) scaling gives about 6e-5
(**extrapolated**; the largest first pass measured had 197 k samples). The pixel noise of a run is around 1e-2.

**The common offset is reported, exactly.** The full-size tiles still feed an
`EnvironmentAccumulator`, so at the end the true `<K>` is known. Assemble two probe pixels
(`K = 0`, and `K_iso = 1`) under both environments: the difference per band bounds what every
pixel with `K_iso <= 1` got wrong. Summary and provenance state it, per band and as a fraction
of the band's mean radiance; above 1e-3 it becomes a warning. This is a measurement of the
error, not an estimate of the noise, and needs no replicates.

**Which runs.** Stream when today's scratch would exceed 8 GB (computed from the documents,
never from the machine) or `surroundings` is given. All other runs keep today's code: same
bytes, same time. Above the threshold the first pass adds at most about 2 % of samples.

**Risks, not measured.** (a) Glint branch: the clip of `K_dir` at 1/pi acts per pixel, so
larger first-pass pixels clip less; the report will show it; if large, make the first pass
full-size pixels at 4 samples (about 6 % extra). (b) NaN pixels (sky, terrain edge) are
excluded per pixel, the same kind of bias. (c) My scenes were small and uniform next to a
town.

## 4. Alternatives

- **Render twice** (mean only, then again with output): no approximation, no disk, about twice
  the render time (1.6 h more for 44 M pixels at 64 samples). The fallback if (a) or (b) bite.
- **Correct the written products at the end** (radiance is linear before noise): the constant
  part is removable, but the `K_iso` part is per pixel and on bright ground it is most of the
  error (5.6e-4 of 7.7e-4). It rewrites the whole product, and DN would have to be redone from
  photon radiance. Not worth it at 1e-4.
- **Running mean, tile by tile**: depends on tile order and is badly wrong for a town with a
  park on one side. Rejected.
- **Keep histories or band-space transfer**: still grows with pixels. Transfer in bands is 40
  bytes per pixel and band, no gain for a spectrometer (nodes about equal to bands).

## 5. Everything else

- **Live picture**: reuses the first pass's `<K>` (its own coarse mean today), so it matches
  the final colours. The pictures still do not feed the products.
- **Cancel**: checks as today, in both passes. The store grows inside staging, which is removed.
  Disk fills during the run, so `check_resources` checks the product size at the start.
- **Truth layers**: written from the tile. Surface reflectance is band-averaged and the noise
  layer computed per tile, so `surface.npy` and `noise_transfer.npy` go away.
- **Sensor blur** (wp/1.7d): `apply_blur` is a local convolution, so hold the last tile row
  plus the margin of *sharp* band radiance and photons in memory, emit pixels whose
  neighbourhood is complete, starting on multiples of the band's block. Margin tiles are not in
  `<K>`, as on that branch.
- **View layers** (wp/1.14c): need only a strip's heights; compute when a tile row completes.
- **DN**: output blocks start on 256 columns (times the blur block). Band values wait for their
  block: at most one tile row, 1.4 GB at 44 M pixels and 421 bands.
- **Determinism**: first-pass sums are exact, tiles are seeded by position, blocks and chunks
  are fixed by the run. Same bytes for any worker count and tile order. A random tile order
  (the test hook) holds more in memory.
- **Small runs**: untouched.

**Whole-image reads that remain**: quicklook, three bands as float64 plus two copies
(`pipeline.py:919-921`, `colour.py:53`; about 3 GB at 44 M pixels); noise summary
(`pipeline.py:814`, `accuracy.py:257`); saturation count on the glint branch (row by row,
fine); `products._relative_noise` (`services/products.py:568`) and `_label_plane` (`:704`);
`factory/chip.py:85` loads every layer (chips are small). Chunked or bounded already:
`write_zarr` (16 MiB blocks, chunk by chunk), ENVI export, `render_quicklook`,
`region_spectrum`, the live canvas. Also check: `job_picture`'s 100 MiB cap on the PNG.

## 6. Steps, each landing alone (after glint, terrain, blur and view layers)

| Step | Acceptance a test can check |
|---|---|
| 1. Refuse an unreadable product at planning (built; the 32 GiB limit stays, it protects readers) | The 44 M x 421 run is refused before the atmosphere is computed, naming the limit |
| 2. Incremental Zarr writer in `orss.io` | Same file bytes as `write_zarr` for any block order; reader accepts; memory bounded by open chunks; nothing at the target if aborted |
| 3. Quicklook and noise summary by rows | Same PNG and summary; added peak memory does not grow with rows |
| 4. Tile-wise assembly for runs with `surroundings` | Radiance within 1e-6 relative of the old path, DN equal where radiance is; same bytes for 1 and 2 workers and reversed order; no scratch file grows with pixels |
| 5. Frozen first pass and its report | `abs(dL/L) < 1e-3` against the old path on the dark and bright scenes; reported bound >= observed; runs under the threshold give identical bytes and are within 3 % in time |
| 6. Blur halo, view layers, glint, live picture | Each layer equal to the old path within 1e-6 relative (noise from the same seeds) |
| 7. 4000 x 4000 acceptance (by hand, `slow`) | Peak disk <= final product + 1 GB; peak memory <= the estimate and <= 6 GB (5 bands); 1 sample per pixel is enough |
| 8. Later, only if wanted: raise the 32 GiB layer limit | A product with a layer above 32 GiB is written, read, pictured and summarised with peak memory that does not grow with its rows |

**Raising the 32 GiB limit** first needs every reader of a product to read in windows: the
quicklook's three bands, the noise summary, `products._relative_noise` and `_label_plane`,
`factory.chip` (all in section 5), the `job_picture` cap, and `read_zarr` with `mmap=False`,
which fills a whole layer in memory. Only then may `ReadLimits.max_layer_bytes` grow; the
planning refusal of step 1 reads the same value. Untrusted input keeps a tight limit.
