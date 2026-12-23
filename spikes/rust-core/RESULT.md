# Spike: where a run's time and memory go, and what Rust would give (WP-1.16a)

## Verdict

**Move the layered ground to Rust first, then the per-sample loop. Do not move ray hits for speed.**
The decision is in [ADR-0006](../../docs/development/adr/0006-rust-rendering-core.md).

- Embree takes 1 to 15 % of the CPU time. The rest is NumPy around it.
- On worn ground the layered surfaces take the most: 36 % (car park) and 46 % (lawn).
- One real case, the lawn's 12 layers and 16 materials, in Rust: **1.4 µs a point instead of 5.2**
  in large batches (3.8 times), the same result to 3.3e-16, and 3.9 times faster in wall time on
  4 threads than on 1.
- Triangles written out for every instance are the first limit a complex scene meets. Python can
  lift it without Rust (WP-1.18).

Apple M2 (4 fast and 4 slow cores, 24 GB), macOS, Python 3.12.16, NumPy 2.5.5, rustc 1.100.1. Other
work ran at the same time (load average 10 to 34), so figures are **CPU time** unless a column says
wall. CPU time also varies here, because a busy M2 moves work to its slow cores: repeats of the Rust
program differed by up to 2.5 times in wall time. Each figure is one run, or the least of three
where `growth.py` and `ground_compare.py` repeat.

```bash
spikes/rust-core/run_all.sh WORK            # everything; or one of: stages memory growth
spikes/rust-core/run_all.sh WORK ground     #   instances ground, or: parts layers
```

The scripts read private parts of the renderer at this commit; they are not kept up to date.

## 1. CPU time by stage

128 × 128 pixels, 64 samples, 5 bands (95 transfer wavelengths), 9 sky bases, one tile at a time,
atmosphere tables already cached. Terrain runs through `Renderer` alone: 101 wavelengths, no
documents, files or instrument.

| CPU s | Car park demo | Worn car park | Lawn | Terrain |
|---|---|---|---|---|
| Layered surfaces | 0 | **9.73** | **9.31** | 0 |
| Geometry build | 0.03 | 5.60 | 0.40 | 1.72 |
| Split of the camera hit | 0 | 1.78 | 1.67 | 0 |
| Sampling | 1.65 | 1.74 | 1.88 | 1.70 |
| Noise estimate | 1.27 | 1.73 | 1.69 | 0.67 |
| Path histories | 0.83 | 1.28 | 2.04 | 0.82 |
| Truth layers | 0.12 | 1.08 | 0.59 | 0.13 |
| Ray hits (Embree) | 0.34 | 1.01 | 0.24 | 1.16 |
| Hit points and normals | 0.44 | 0.46 | 0.33 | 0.74 |
| Tracer, the rest | 0.68 | 0.75 | 0.75 | 0.72 |
| Spectra on histories | 0.14 | 0.37 | 0.23 | 0.09 |
| Assembly and instrument | 0.64 | 0.68 | 0.63 | 0.17 |
| Files, atmosphere, documents | 0.39 | 0.61 | 0.45 | – |
| **Total** | **6.53** | **26.84** | **20.23** | **7.98** |
| Rays, millions | 4.76 | 4.90 | 4.56 | 4.21 |
| Layered points, millions | 0 | 1.37 | 1.20 | 0 |
| Peak resident memory, MB | 1318 | 2621 | 2016 | 1233 |

| Scene | Triangles: unique / written out | Instances | Layers on the ground |
|---|---|---|---|
| Car park demo | – / 2 438 | 209 | 0 |
| Worn car park (library vehicles and trees) | 1 307 616 / 4 413 142 | 82 | 28 |
| Lawn | few | 5 | 12 |
| Terrain | 2.0 M | 0 | 0 |

## 2. Peak memory by stage

NumPy's arrays only (`tracemalloc`; Embree's own memory is not seen): the most held above what was
there when the stage began, **with the stages it calls**, so the rows do not add up. MB, same size.

| | Car park demo | Worn car park | Lawn | Terrain |
|---|---|---|---|---|
| Atmosphere tables | 321 | 714 | 694 | – |
| Geometry build | 0.4 | 448 | 16 | 42 |
| Tracer, with all it calls | 220 | 386 | 693 | 206 |
| Path histories | 124 | 204 | 261 | 109 |
| Spectra on histories | 192 | 192 | 192 | 204 |
| Assembly and instrument | 190 | 190 | 190 | 190 |
| Layered surfaces | 0 | 113 | 66 | 0 |
| Truth layers | 23 | 99 | 145 | 23 |
| Split of the camera hit | 0 | 90 | 61 | 0 |
| Hit points and normals | 89 | 55 | 46 | 109 |

## 3. Growth

**Samples and pixels** (worn car park):

| Pixels, samples | Total | Layered | Rest of the loop | Geometry | Assembly |
|---|---|---|---|---|---|
| 128², 16 | 14.5 | 4.75 | 2.69 | 5.79 | 0.66 |
| 128², 64 | 26.8 | 9.73 | 10.2 | 5.60 | 0.68 |
| 128², 128 | 55.2 | 27.2 | 20.9 | 5.78 | 0.64 |
| 256², 16 | 31.3 | 10.3 | 11.5 | 5.61 | 3.07 |

The loop grows with pixels × samples. The layered time does not follow the points exactly: about 3 s
is a first use (below), and the run with 128 samples cost 9.9 µs a point against 7.1 with 64; I did
not find out why, and it is one run.

**Bands** (lawn, 128², 16 samples), from 5 bands (95 wavelengths) to 299 bands (303): assembly and
instrument 0.73 → 2.69 s, spectra on histories 0.18 → 0.56 s, files 0.29 → 0.50 s; the tracer does
not change. That is about 164 µs a pixel for assembly at 299 bands.

**Layers** (µs a point, 262 144 points, shapes already built): worn car park with 0, 7, 14, 21, 28
layers: 0.22, 2.5, 3.7, 4.4, 4.7. Lawn with 0, 3, 6, 9, 12: 1.9, 3.8, 3.9, 4.3, 4.8. Not linear: a
hidden layer costs nothing. Dearest alone: vehicle tracks and mowing (0.3 to 0.9), noise covers with
warps (0.45), cracks (0.4).

**Batch size** (µs a point, 16 / 256 / 4 096 / 262 144 points): worn 853 / 129 / 13 / 5.1; lawn
539 / 44 / 6.4 / 4.8. In a real small run this matters less than it looks: at 64 × 64 × 16, batches
up to 256 points took 0.34 s of 3.87 s of layered time. **The first use costs more**: the same run
again in one process took 0.87 s. In a first call, calibration tables that depend only on parameters
took about 2.8 s (`_offsets` 1.5 s, `_quantile_table` 1.3 s; under a profiler).

**Triangles, written out** (Embree): about 1.05 µs of CPU and 260 to 270 bytes each. A ray takes
0.08 µs with 0.6 M triangles and 0.30 µs with 11.4 M.

**Objects**: a document with 5 000 boxes is 892 KB; reading, checking, compiling and packing take
0.73 s. Materials were not varied by themselves: 10 to 274 table rows occur in the scenes above.

**Threads**: every NumPy and Embree call tried lets other Python threads run. Even so, two threads
gave the layered ground little here: 6.6 µs a point of wall time with one, 5.0 to 6.2 with two.

## 4. Instances stored once

One library tree of 600 669 triangles; 262 144 camera rays / as many from the ground upwards.

| Method | Trees | Build, CPU s | Memory growth, MB | CPU µs a ray |
|---|---|---|---|---|
| Written out (today) | 12 | 7.6 | 924 | 0.48 / 0.54 |
| `embreex` with boxes above it (probe) | 12 | 0.8 | 127 | 0.43 / 1.5 |
| Mitsuba instances | 12 | 0.45 | 82 | 0.03 / 0.02 |
| `embreex` with boxes | 200 | 3.6 | 131 | 0.77 / 2.6 |
| Mitsuba | 200 | 0.75 | 85 | 0.03 / 0.03 |
| Mitsuba | 2 000 (1.2 G triangles) | 20 | 139 | 0.05 / 0.03 |

At 12 trees both differ from the written-out scene in at most 1 ray of 262 144 in hit or miss and at
most 1 by more than 1 mm. At 200 trees the two agree in the number of hits. 2 000 trees with
the boxes did not finish in 55 s. **Mitsuba works on the Metal GPU here**: its CPU time leaves out the
GPU's work, which was not measured.

## 5. The lawn's ground in Rust

`ground/` (about 820 lines, no dependencies, no `unsafe`) works out the material weights of the
lawn: noise covers, worn paths, random spots, joints, masks, the mixture of four grasses. Python
passes parameters, calibration tables, line segments and the spots of each tile; every value at a
point is worked out again. 262 144 points; least of three.

| µs a point | Python | Rust |
|---|---|---|
| One thread, CPU | 5.1 to 5.2 (batch of 262 144), 7 to 8 (4 096), 50 (256) | 1.4 to 1.6, whatever the batch |
| One thread, wall | 6.6 to 7.0 | 1.3 to 1.35 |
| Two threads (Python), four (Rust), wall | 5.0 to 6.2 | 0.35 |

- **Same bytes** with 1 and 4 threads.
- **Against Python:** the largest difference is 3.3e-16; 37 % of the points are equal in every bit.
  Seven of the eight materials that come from layers are equal in every bit at every point, so
  noise, paths, spots and masks agree exactly. The differences are in the base mixture and in the one
  material that four layers share. I infer two causes: another formula for the normal quantile
  (AS 241 instead of SciPy's Cephes) with another `exp`, and adding layers from the top instead of
  from the bottom.
- **Not included:** drawing the random spots of a tile and the calibration tables (Python keeps both
  too, so the comparison is fair), cracks, patches and clusters, and crossing from Python to Rust.
- In the real run Python needs 7.7 µs a point on this lawn, so the gain there may be nearer 5 times.
  That is an estimate, not a measurement.
- Link-time optimisation showed no gain that stood out from the noise.
