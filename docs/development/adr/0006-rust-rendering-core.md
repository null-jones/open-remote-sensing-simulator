# ADR-0006: A Rust rendering core

| | |
|---|---|
| Status | Accepted, 2026-12-22 (WP-1.16a); the owner approved Rust and the packages below the same day |
| Affects | tracer, layered surfaces, path histories, truth layers, build and packaging, CI |
| Evidence | [spikes/rust-core/RESULT.md](../../../spikes/rust-core/RESULT.md); figures are CPU time on an Apple M2 unless marked. **Guess** marks what was not measured |

## Decision in short

1. Rust takes over what happens **for every sample**: first the layered surfaces, then the tracer's loop with its path histories, truth and noise estimate.
2. Ray hits stay with Embree, reached from Python. A native intersector is a later step with a condition.
3. Documents, services, atmosphere, assembly, instrument and files stay in Python.
4. The Python tracer stays as the reference, and is what runs where the Rust package is missing.
5. No GPU is promised. The data layout keeps one possible.

**Not worth it:** ray hits in Rust for speed (Embree is 1 to 15 % of the time), and Rust for documents or assembly today. Two limits of very complex scenes are not Python's fault and Rust does not lift them: the scratch cube of two-pass assembly, and scene documents that list every object.

## Context

CPU seconds, 128 × 128 pixels, 64 samples, 5 bands:

| | Car park demo | Worn car park | Lawn | Terrain |
|---|---|---|---|---|
| Layered surfaces | 0 | 9.7 | 9.3 | 0 |
| Rest of the per-sample loop | 5.1 | 9.2 | 9.2 | 4.9 |
| Embree | 0.3 | 1.0 | 0.2 | 1.2 |
| Geometry build | 0.0 | 5.6 | 0.4 | 1.7 |
| Everything else | 1.0 | 1.3 | 1.1 | 0.2 |
| **Total** | **6.5** | **26.8** | **20.2** | **8.0** |

An experiment in Rust on the lawn's real ground (12 layers, 16 materials) took 1.4 µs a point against Python's 5.2, agreed to 3.3e-16, gave the same bytes on 1 and 4 threads, and ran 3.9 times faster on 4 threads.

### What each step can bring

The bound assumes the moved part costs nothing (Amdahl). "Expected" uses the measured gain for layered surfaces (for the car park, the same ratio as the lawn: guess), a **guess of 4 times** for the loop, and no gain for Embree.

| Total against today | Demo | Worn car park | Lawn | Terrain |
|---|---|---|---|---|
| 1. Layered surfaces: expected (bound) | 1.0 (1.0) | 1.4 (1.6) | 1.6 (1.9) | 1.0 (1.0) |
| 2. And the loop: expected (bound) | 2.4 (6.1) | 2.2 (3.9) | 3.6 (13.5) | 1.8 (4.1) |
| 3. And meshes stored once (WP-1.18, Python): expected (bound) | 2.4 (6.3) | 3.3 (21) | 3.6 (19) | 1.8 (33) |

In row 3 the worn car park's geometry build falls from 5.6 to 1.7 s, in proportion to its unique triangles (guess). The bound there takes the whole build as free.

This is work saved. Threads add to it: today's estimate assumes that layered ground uses 2 cores' worth of 8; the experiment used 3.9 of 4. A guess for wall time on this Mac is 7 to 9 times on layered scenes, less on plain ones.

### What breaks first

| Limit today | Value | Cause | Remedy |
|---|---|---|---|
| Triangles, instances written out | 20 M: about 33 library trees of 600 000 | our use of `embreex` | WP-1.18, now, in Python |
| Objects in a scene | 5 000; 4 MiB of YAML holds about 23 000 | document design | a placement table (positions in a file) in the scene contract; not Rust |
| Scratch cube of assembly | pixels × 10 × wavelengths × 4 bytes: 170 GB for 44 M pixels at 96 wavelengths, 750 GB at 421 | two passes: the image mean is needed first | WP-1.17; not Rust |
| Time on layered ground | refused above 30 s a million points | NumPy | step 1; the ceiling stays, with a new value |
| Mesh files | 64 MiB each, 256 MiB a scene | safety | stays; raise when a scene needs it |
| Spectra in a table | 65 535 (16-bit symbols) | layout | stays |
| Memory for a run | refused above 80 % of the machine's | safety | stays |

## Target scenes

"Very complex" means these. The counts are my assumptions from the sizes in the asset library (at the finest level: most trees 113 000 to 600 000 triangles, vehicles 6 000 to 111 000, ships 39 000 to 376 000).

| | Town, 2 × 2 km | Forest, 1 × 1 km | Harbour, 1.5 × 1 km |
|---|---|---|---|
| Pixels at 0.3 m | 44 M | 11 M | 17 M |
| Unique triangles | 7 M | 5 M | 6 M |
| Instances | 25 000 | 40 000 | 15 000 |
| Triangles if written out | about 5 G | about 20 G | about 0.5 G |
| Materials / layers on one surface | 500 / 30 | 100 / 15 | 300 / 30 |
| Bands | 5 to 8, or 300 to 421 | the same | the same |
| **Target, 16 samples, 5 bands** | **30 min, 8 GB** | **20 min, 8 GB** | **15 min, 8 GB** |

Why the town could take 30 minutes: the worn car park costs 0.39 ms a pixel at 16 samples without the geometry build, so 44 M pixels are 4.8 CPU hours today. Divided by 3.3 that is 1.4 hours, or about 17 minutes on the equivalent of 5 fast cores (guess). The rest is margin. A forest has more bounces and the least certain target.

At 299 bands assembly alone costs about 164 µs a pixel, or 2 CPU hours for the town: more than the whole Rust tracer would. See decision 6.

## Decisions

### 1. Ray hits: Embree through Python; a native intersector only on a condition

The Rust loop works in batches. It gives Python an array of rays, Python asks the intersector it already has, and Rust carries on with the hits. No new native library, the same hits as the reference (so differences between tracers are never about triangles), instancing from WP-1.18, and Python has control between bounces.

**So instancing in Rust comes after the loop, not with it.** WP-1.18 removes the reason to hurry.

**Condition for going native:** after the loop is in Rust, ray hits take more than a quarter of the CPU time on the worn car park or a target scene, **and** a prototype is at least 1.5 times faster than Embree on the grove's rays (amended, below). Then compare on hostile and real meshes:

| Candidate | For | Against |
|---|---|---|
| **Own two-level tree** (favourite) | safe Rust, any number of levels, float32 per mesh with double transforms, nothing to bundle, layout can go to a GPU | watertightness and speed are ours to prove; perhaps half Embree's speed (guess) |
| Embree 4 by its C interface | proven, robust mode, fast build, instance arrays; Apache-2.0; the draft of WP-1.18 already calls it from Python | `unsafe` bindings; bundles about 12 MB of C++ libraries (with TBB) or needs a C++ build |
| `obvhs` 0.4.0 | MIT or Apache-2.0, fast build | its documentation shows no instancing or watertight test; brings about ten more crates |
| `embree4-rs` | exists | early version, licence field "non-standard", needs Embree anyway |

**Amendment (study of 2026-12-22): a native intersector is not expected to beat Embree on
foliage.** The grove of 300 library trees (WP-1.18) spends its ray time traversing leaves, 1.2 to
1.6 µs a bounce or shadow ray against about 0.2 on the worn car park, so the share alone says
nothing about what a tree of our own would gain. All 15.6 million grove rays, replayed on one
thread of a busy Apple M1 Max; Embree alone takes about 21 CPU s, and x86 was not measured:

| Change | CPU s saved on the grove | Same hits |
|---|---|---|
| Build quality HIGH (shared trees, top scene, both) | none beyond noise (±0.4) | yes |
| One ray a call instead of packets of 16; rays sorted by octant and cell | 0.5; sorting none | yes |
| COMPACT scenes | −12 (55 % slower), 37 % less Embree memory | equal distances, 424 rays another triangle |
| Robust mode off (with and without HIGH) | about 1 to 2 | no: 1.17 million distances differ, 9 hits, 24 occlusions |

So nothing changes and robust mode stays. **COMPACT is a memory option** if a very large scene
needs one. Calling Embree from Python is 6 to 9 % of the time in ray hits on that route.

### 2. Boundary with Python: PyO3, two packages

- **Two crates.** `core` is plain Rust with `forbid(unsafe_code)` and no Python in it. `python` is thin: checks and copies.
- **Two Python packages in this repository.** `orss` stays pure Python; `orss-core` holds the compiled module, built by maturin, one wheel a platform for Python 3.12 and later (`abi3-py312`). It is an optional extra of `orss`, with an exact version match checked at import.
- **Without a wheel** (another platform, or no toolchain) `orss` runs the Python tracer and says so once, and provenance records which core made an image. Nobody needs Rust to use or develop the Python part.
- **Into Rust, copied once a run:** material rows and symbols, layered surfaces as field records and tables, sky bases as tables, camera rays or camera, settings. **Each batch:** rays out, hits in. **Out:** the compressed histories, truth sums and noise groups of a tile, as arrays.
- **Ownership:** arrays are copied through Python's buffer interface. PyO3's borrowed views of a buffer are deprecated as unsound, and copying costs little beside tracing. This needs no `rust-numpy`, which saves its own dependencies.
- **Errors** are Rust enums that become exceptions of `orss.errors`; a panic becomes a `RenderError` and never ends the process. **Cancelling, progress, live picture:** as today, by Python between batches and tiles. No callbacks.
- **Threads** stay Python's tile pool; Rust releases the interpreter lock. No thread pool in the core.

Rejected: a C interface with `ctypes` (every signature by hand, unsafe on both sides); a separate process (copies everything, harder to cancel); one package (every install would need a wheel or a compiler).

### 3. GPU: possible later, not promised

What the layout must respect so that an NVIDIA backend (OptiX, or Vulkan ray queries) stays possible:

- flat arrays joined by integer index, no pointers, no trait objects inside the loop;
- triangles in float32, relative to an origin of each mesh; exactly the levels mesh and instance;
- fields as tagged records of fixed size plus tables; no recursion, and no allocation for a ray;
- integer hashes for noise; random numbers addressable by (pixel, sample, dimension) when the switch is made (decision 4).

**Not promised:** equal bytes with the CPU, a speed, a date, or double precision. On this Mac there is no short way: the documentation of `wgpu` 31 lists ray queries and 64-bit floats for Vulkan only, not for Metal. Layered ground, our largest cost, uses doubles today.

**Mitsuba uses the Metal GPU on this Mac**, and LLVM on the CPU elsewhere. Our validation figures against it are float32 results of one GPU, driver and version. They stay good statistical evidence, but they must be recorded with the variant, never compared byte by byte, and measured again (not looked up) on another platform. CPU times of Mitsuba leave out the GPU's work. The equality proof below rests on Embree and the Python tracer, not on Mitsuba.

### 4. Determinism and random numbers

- **Same bytes for any number of threads on one platform**, as today: a tile's result depends only on the seed and the tile. Sums are made in a fixed order.
- **macOS arm64 and Linux x86-64:** Rust does not fuse multiply and add unless told to, so `+ − × ÷`, square root and floor are equal. `sin`, `cos`, `exp`, `ln`, `atan2` come from the system and may differ in the last bit. With the pure-Rust `libm` crate they would be the same code on both. That should give equal bytes, but it is **not tested**, so tests must not rely on it until CI shows it. Its speed is unknown.
- **Random numbers:** the same as Python's until the switch. Python makes the generators and nets as now and passes the state; Rust continues the same PCG64 stream in the same order. Tracers can then be compared path by path, a far stronger test than comparing means.
- **After the switch** the numbers may change once, to a hash of (pixel, sample, dimension), if a GPU or speed asks for it. That changes every image and needs the statistical proof again.

### 5. Precision

Double precision for positions, distances from boxes and layered fields; float32 for triangles and rays, as Embree has today. The scene keeps its local frame (ADR-0003), so no map coordinate reaches the core. Float32 steps are 0.12 mm at 2 km and 1 mm at 10 km from the origin: enough for 0.3 m pixels, and the ray offset already grows with distance.

### 6. Data layout; assembly stays in Python for now

Every material, layer, map and curve is a row in a table and refers to others by index. A layered surface is a list of tagged records, evaluated one point at a time from the top down, stopping where nothing below shows. Detail maps and textures are blocks of texels in one array with a small record each. A layer kind that Rust does not know makes that whole surface go to Python, so the two sides need not advance together.

**Path histories leave the core as they are today**: no spectrum enters it, which keeps ADR-0001's division. Expanding them is 1 to 2 % of a run at 5 bands.

**Assembly must stream by tiles.** 44 M pixels × 421 wavelengths are never held as a whole, on disk or in memory: after WP-1.17 a tile is traced, assembled, reduced to bands and written, then dropped. The band cube itself is 75 GB at 421 bands in float32, so files are written in chunks too. With a spectrometer, assembly will be the largest stage once the loop is in Rust. **Reopen this decision** when it takes more than a third of a target run.

**Amendment (WP-1.16c1 experiment): layers may be evaluated a block at a time.** "One point at
a time" was a choice of implementation, not a requirement. When the tracer's loop calls layers
from Rust, evaluate each layer over a block of 256 to 1,024 points (structure of arrays), top
down, with the list of points that still need it. The same list passes down into masks, amounts
and products.

Measured in a throwaway prototype on the worn scenes' largest surfaces, at 5,000 points a call,
CPU µs a point, one thread of a busy Apple M1 Max (compare within a row only). "Today" is
Python with the Rust noise.

| Layers | Today | Rust, a point at a time | Rust, blocks | Against today | Largest difference |
|---|---|---|---|---|---|
| Car park, 8 noise layers | 0.99–1.04 | 0.93–1.03 | 0.60–0.62 | 1.6–1.7× | 3e-16 |
| Lawn, 6 noise layers | 0.48–0.50 | 0.16–0.17 | 0.10–0.14 | 3.5–4.8× | 0 |
| Car park and lawn, 9 path layers, each alone | 0.05–0.66 | not measured | 0.01–0.15 | 3.4–6× | 0 |
| Car park, 3 worn marking layers | 0.06–0.09 | not measured | 0.005–0.013 | 5–17× | 0 |
| 3 unworn marking layers | 0.02 | not measured | 0.012–0.023 | 0.8–1.7× | 0 |

- The car park's noise layers are bound by the noise itself (0.52 of 0.90 µs when measured
  apart), which already runs in Rust today. No layout removes it; only a faster noise kernel
  would.
- A block at a time beats a point at a time where most of the work is per layer (lists and
  masks) and costs nothing elsewhere.
- Not measured: footprints, patches, cracks, spots, scatter, masks other than as point calls,
  and whole surfaces. These are over half of the worn car park's time.

WP-1.16c1 paused on branch `wp/1.16c1-layers` (point at a time) because the gain over today was
too small to pay for two implementations now.

### 7. Safety

- `forbid(unsafe_code)` in `core`; in `python` only what PyO3's macros generate.
- Input is checked twice: Python checks documents as today; Rust checks every index, count and finite number at the boundary and returns an error. Hostile files are never parsed in Rust.
- Memory is estimated before a run as today; the core has a byte budget and returns an error instead of growing past it. Its hostile-input tests run in `mise run check`.
- Overflow checks stay on in release builds; the integer hashes use wrapping arithmetic by name.

### 8. What has to be downloaded

The toolchain is here (rustc 1.100.1, about 500 MB with rustfmt and clippy, MIT or Apache-2.0). For the next step, with versions and sizes from crates.io and PyPI on 2026-12-22:

| Name, version | Bytes | Licence | In the wheel |
|---|---|---|---|
| pyo3 0.30.1 | 1 345 706 | MIT or Apache-2.0 | yes |
| pyo3-ffi 0.30.1 | 93 717 | MIT or Apache-2.0 | yes |
| libc 0.2.192 | 866 801 | MIT or Apache-2.0 | yes |
| once_cell 1.21.4 | 35 010 | MIT or Apache-2.0 | yes |
| pyo3-build-config 0.30.1 | 42 996 | MIT or Apache-2.0 | build only |
| pyo3-macros 0.30.1 | 9 055 | MIT or Apache-2.0 | build only |
| pyo3-macros-backend 0.30.1 | 97 593 | MIT or Apache-2.0 | build only |
| target-lexicon 0.13.6 | 27 375 | Apache-2.0 with LLVM exception | build only |
| proc-macro2 1.0.107 | 59 588 | MIT or Apache-2.0 | build only |
| quote 1.0.47 | 31 622 | MIT or Apache-2.0 | build only |
| syn 3.0.10 | 314 214 | MIT or Apache-2.0 | build only |
| unicode-ident 1.0.27 | 48 807 | (MIT or Apache-2.0) and Unicode-3.0 | build only |
| heck 0.5.0 | 11 517 | MIT or Apache-2.0 | build only |
| **13 crates** | **2 984 001** | | |
| libm 0.2.16 (for decision 4) | 164 243 | MIT | yes |
| maturin 1.17.0, a wheel from PyPI | 21 357 305 (macOS), 11 519 271 (Linux) | MIT or Apache-2.0 | build tool |

Resolved on 2026-12-22, `Cargo.lock` holds these versions and one more, `portable-atomic` 1.15.0 (Apache-2.0 or MIT), which pyo3 uses only on processors without 64-bit atomics; it is not compiled on ours. Not needed: `rust-numpy`, `rayon`, any crate for ray hits. Nothing here is GPL or LGPL.

**Pinning with mise** (proposal, not tried):

```toml
[settings]
rust.rustup_home = "<main checkout>/data/toolchains/rustup"
rust.cargo_home = "<main checkout>/data/toolchains/cargo"

[tools]
rust = { version = "1.100.1", profile = "minimal", components = "rustfmt,clippy" }
```

By its documentation mise installs Rust through rustup and takes these homes from its settings, so nothing goes to `~/.cargo` or `~/.rustup`. The path must be the main checkout's, not each worktree's, or every worktree gets its own 500 MB; how to write that is for WP-1.16b. Today's copy is named `stable`: the numbered pin downloads the same version once more, after which `stable` can go. No `rust-toolchain.toml` beside it: one pin, one place.

## The loop: WP-1.16d

Planned on 2026-12-22, before the files it changes had stopped moving.

**Measured bounds.** CPU seconds (exclusive, one busy Apple M1 Max) of the stages that move, so
the most a port could save if it cost nothing:

| Part | Car park demo 128² | Worn car park | Studio 320×240 | Grove of 300 trees (WP-1.18) |
|---|---|---|---|---|
| Whole run | 7.8 | 21.5, warm cache | 72.9, cold cache | 45.6 |
| Camera rays, nets, sun and sky sampling | 1.84 | 1.8 | 8.1 | 3.8 |
| Hit data | 0.58 | 0.50 | 2.1 | 2.9 |
| Throughput, BSDF, spawn | 0.89 | 0.75 | 3.4 | 2.3 |
| Path histories | 0.98 | 1.25 | 6.1 | 2.0 |
| Noise groups | 1.27 | 1.6 | 7.2 | 2.7 |
| Truth sums | 0.12 | 1.15 | 3.6 | 0.17 |
| Sum | 5.7 | 7.1 | 30.5 | 13.9 |
| Embree calls, stay | 0.61 | 1.0 | 3.7 | 20.5 |

The worn car park's stages are from a run with a cold atmosphere cache; they do not depend on it.
The worn car park and the Studio example are layered and gain nothing before d2. For d1's stop
rule, the demo's loop (the sum and Embree, 6.3 s) has to fall to 2.5 s.

**Order.** Random streams, nets, camera rays, sun and sky sampling; hit data of instanced meshes
and the flat ground; Lambertian and leaf throughput, light records, spawn; path histories in the
layout assembly reads today; noise groups and truth sums. Each has its own equality test before
the next. The loop moves as a whole: porting single parts gains little.

**Boundary.** No Embree in the loop: the core returns a batch of rays, Python calls the
intersector it uses today, and the core goes on with the hits. So Embree's calls and buffers stay
in `embree_c.py` (`max_isa=avx2` on x86, room for a `RayHit16` behind `rtcOccluded16`, packets
owned by each call), and the core needs no `unsafe`. Layer fractions and picks (d2) are handed
back in the same way, as material and position, until layers are in Rust.

**Detail maps moved from d3 to d2** (2026-12-23), because the worn car park, on which d2 is to be
proved, carries texture maps and would otherwise stay in the Python tracer whole.

**Measured after d2** (2026-12-23, `Renderer.trace_tile`, CPU time, seven alternating pairs, load
15 to 24): the lawn 2.1 times faster and the worn car park 1.7 times. Embree takes 4 % and 15 % of
the loop's time there, below the quarter that would call for a native intersector (WP-1.16e); the
fractions and picks asked of Python take 55 % and 63 %, which is what c1 removes.

**Other features.** Gloss and glint (d3) are ported; glint adds up to two occlusion batches a
bounce. Detail maps (d2) are textures passed once as tables. The random streams of WP-1.10h make
every number a hash of (key, pixel, sample, bounce, purpose), which the core computes itself; the
sky importance table is built in Python and passed in.

**Equality.** Random numbers, nets, symbols and path keys: the same bytes. Path values: not the
same bytes between the cores; the "Paths" row of the table below holds, float64 quantities within
1e-12. To be tested first: whether NumPy's float32 `cos`, `sin` and `arctan2` differ from Rust's
in the last bit (expected, not measured). One core on one machine gives the same bytes on 1, 4
and 8 threads.

**Needed on main first:** WP-1.16b; WP-1.10h (without its streams the numbers cannot be matched);
WP-1.18 (the Embree calls and geometry arrays); WP-1.14d (camera and view geometry); WP-1.15c and
WP-1.13h (they change the tracer's vertex, so porting before them means porting twice). The
histories interface should be agreed with WP-1.17.

## Proof of equality

| Level | Test | Tolerance and reason |
|---|---|---|
| Fields | every layer kind and every scene of the gallery, 10⁵ points, Rust against Python | 1e-12 absolute; the experiment had 3.3e-16 |
| Paths | same seed: hits, material rows, weights and history keys of each path | histories equal in at least 99.9 % of paths, their weights to 1e-5 relative (float32) plus 1e-7 absolute, because the rounding of a cosine is absolute and at grazing angles it is most of the weight. Rounding can turn a comparison, after which a path goes its own way; every other difference is a fault |
| Images | paired seeds, 16 independent pairs from `SeedSequence`, for every pixel block and wavelength | \|z\| < 5 for the mean of the differences, and at most 0.1 % of the image mean |
| Truth | abundance, shadow, instance, noise estimate | as paths |
| Physics | the L1 validation, closed forms and Mitsuba comparisons, run with either core | as today |
| Threads | 1, 4 and 8 | the same bytes |

The 99.9 % is a guess that the first test will replace. The Python tracer stays in the tree and in the tests after the switch.

**New physics goes into Python first**, is proven there, and is then ported against the tests above. A feature that Rust lacks makes the run use the Python tracer, by an explicit list of what the core supports, never silently.

## Running work

| Work | Advice |
|---|---|
| WP-1.18 instancing, WP-1.17 assembly in one pass, disk cache for the calibration tables | go on; they are worth most now and Rust uses all three |
| WP-1.13h detail maps, WP-1.15c glint, WP-1.13j natural ground, WP-2.9b5 terrain scenes | finish and merge in Python; they become reference and test scenes |
| WP-1.14 view layers, WP-2.10b builder | not affected |
| WP-1.10h shadow noise | finish if it changes the estimator; do not start work that only makes NumPy faster |
| New work on the speed of the Python tracer | stop, except small measures that bring at least a fifth of a run |
| New kinds of layer | agree with WP-1.16c on the record; Python fallback until ported |

## Steps

The table with acceptance is in [WORK_PACKAGES.md](../WORK_PACKAGES.md#rust-rendering-core-wp-116). In short:

| Step | Useful alone because | Stop if |
|---|---|---|
| b. Skeleton, with the noise as first content | the build, the wheels and the boundary are proven on something real | wheels for both platforms need more than PyO3 and maturin, or the check on Linux gets more than 5 minutes longer |
| c. Layered surfaces | speeds up today's Python tracer, previews and the 3D view at once | the worn car park's layered time falls by less than 3 times |
| d. The loop, in three parts | each part moves scenes over whole: plain, layered, glossy | after the first part the demo's loop is less than 2.5 times faster: then keep c and stop |
| e. Native ray hits | only under the condition of decision 1 | the condition is not met |
| f. Switch | – | any validation fails |

**Greatest gain soonest:** step c on worn ground. **Python gives much at once elsewhere:** WP-1.18 lifts the first limit of complex scenes, and the table cache saves about 3 s in every new process on worn ground. Neither replaces the loop.

## Risks

- **Two tracers cost twice** for every new feature until the switch, and somewhat more after it. This is the real price.
- The guess of 4 times for the loop may be wrong. Step d's first part finds out early.
- Wall-clock gains are estimated from one small experiment on a busy machine.
- Batches of rays through Python may limit threads once the loop is fast. That is one way the condition for step e is met.
- Wheels for Linux that run on older systems need a manylinux build; for CI and this project's own use a plain build is enough.

## Sources

Read on 2026-12-22. Versions, sizes and licences: the [crates.io](https://crates.io/crates/pyo3) and [PyPI](https://pypi.org/project/maturin/) pages of each package. [PyO3 buffers](https://docs.rs/pyo3/0.30.1/pyo3/buffer/struct.PyBuffer.html); [wgpu features](https://docs.rs/wgpu/31.0.1/wgpu/struct.Features.html); [Embree instances](https://man.archlinux.org/man/RTC_GEOMETRY_TYPE_INSTANCE.3embree4.en); [obvhs](https://github.com/DGriffin91/obvhs); [Rust in mise](https://mise.jdx.dev/lang/rust.html).

WP-1.16h (2026-12-23): the core reports a limit of memory passed and the renderer splits the tile, instead of handing it to the Python tracer. The limit is a constant and the count the same on every machine, so the promises above hold as they did.
