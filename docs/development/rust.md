# The Rust core

`rust/` holds the compiled part of the rendering core ([ADR-0006](adr/0006-rust-rendering-core.md)).
It is optional: without it `orss` runs its Python version, which stays the reference. Today it
holds the noise (the fractal sum, `uniform_noise` and the domain warps) and the tracing loop of
scenes without terrain, gloss, glass or metal.

| Folder | Crate or package | What it is |
|---|---|---|
| `rust/core` | `orss-kernel` | Plain Rust: `forbid(unsafe_code)`, no Python, no threads, no dependencies |
| `rust/python` | `orss-core` (module `orss_core`) | The boundary: checks, copies, releases the interpreter lock, turns errors and panics into exceptions. Built by maturin, `abi3-py312` |

`orss` stays pure Python. `orss-core` is its extra `orss[core]`, always at exactly the same
version; a package of another version is not used.

## Which core runs

| `ORSS_CORE` | Behaviour |
|---|---|
| unset or `auto` | Rust where `orss-core` is installed (the noise, and the tracing loop for every scene it can do), else Python, which `orss doctor` says (a source checkout also says it once for a workspace) |
| `python` | Python |
| `rust` | Rust, or an error that says why not |

A run records the choice in its provenance (`extra.core`). It is not part of the input hash.

**An outdated core.** The crate and `orss.rust_core` each state `INTERFACE_VERSION`; a core that
states another one, or none, is not used: `auto` warns and takes the Python path, `rust` is an
error, `orss doctor` says it. The advice is `python scripts/rust.py build`, or, without a source
checkout, to download the current version. Raise the number in both places with every change of
a function's name, arguments, rows or dictionary keys: `tests/test_rust_core_interface.py`
compares a digest of the boundary crate's sources with the one recorded for the number. A change
of meaning that keeps every name and shape is not seen by it, nor is a dtype that PyO3 infers
from a struct of `rust/core`: raise the number then too.

## The tracing loop (WP-1.16d and f)

The loop is the default (since WP-1.16f): `auto` takes it where the core is installed, as `rust`
does. To take it out of the default again, change one line, `LOOP_CHOICES` in
`src/orss/render/rust_loop.py`, to `("rust",)`. Rays are still
answered by the Python intersector, in batches. A renderer chooses once, for all its tiles, and
records it in the product's provenance (`extra.renderer.tracer`: `loop` and
`not_in_the_rust_loop`; a dataset chip's record has `run.loop`). The input hash does not name
the loop: the same documents hash the same whichever traced them. A scene that needs any of the
following is traced by the Python tracer whole (`UNSUPPORTED_FEATURES`):

- terrain
- gloss
- glass or bare metal
- water
- a sky basis other than the isotropic and tabulated ones
- more than 65,536 samples per pixel

Layered surfaces are traced by the loop, but their area fractions and picks are asked of Python
(`rust_loop.answer_layers`, one call a bounce of a batch) until WP-1.16c. It answers the picks
65,536 at a time, and an answer whose fractions do not add up to 1 at every hit is refused.

Under `auto` this is silent on the terminal (the provenance names the reason); under
`ORSS_CORE=rust` the run says it in one line.

Every recipe (as it stands and with each other value of each of its choices and switches) and
every example scene, compiled without an asset library or material pack. The table is written
from the list in `tests/render/rust_scenes.py` (`python -m tests.render.rust_scenes --write`).
`tests/render/test_rust_scenes.py` fails when a scene leaves the loop without being on that list,
when a listed reason no longer holds, when the table is stale, and when the two loops differ on a
scene it says is traced. The example `car_park` places published models: it is compiled only
where `ORSS_EXAMPLE_MODELS` names a folder that holds them (`assets/`), so not in CI. A library's
models can bring glass or gloss that these scenes lack.

<!-- rust-scenes: begin (python -m tests.render.rust_scenes --write) -->
| Scene | In the Rust loop | Kept out by |
|---|---|---|
| `car_park` | yes |  |
| `car_park spectra=illustrative` | yes |  |
| `car_park spectra=measured` | yes |  |
| `car_park maps=False` | yes |  |
| `car_park glossy=True` | no | glass or bare metal |
| `car_park car_paint=coated` | no | gloss |
| `car_park standard=us` | yes |  |
| `car_park standard=nl` | yes |  |
| `car_park layout=any` | yes |  |
| `car_park layout=blocks` | yes |  |
| `car_park layout=angled` | yes |  |
| `car_park layout=l_shape` | yes |  |
| `car_park layout=ring` | yes |  |
| `car_park layout=strip` | yes |  |
| `car_park layout=roadside` | yes |  |
| `car_park layout=large` | yes |  |
| `car_park glazing=False` | yes |  |
| `car_park ball_trees=False` | yes |  |
| `container_terminal` | yes |  |
| `container_terminal spectra=illustrative` | yes |  |
| `container_terminal spectra=measured` | yes |  |
| `container_terminal maps=False` | yes |  |
| `container_terminal glossy=True` | yes |  |
| `container_terminal car_paint=coated` | no | gloss |
| `container_terminal ship=False` | yes |  |
| `container_terminal layout=varied` | yes |  |
| `lawn` | yes |  |
| `lawn spectra=illustrative` | yes |  |
| `lawn spectra=measured` | yes |  |
| `lawn maps=False` | yes |  |
| `lawn glossy=True` | yes |  |
| `lawn car_paint=coated` | yes |  |
| `lawn season=spring` | yes |  |
| `lawn season=drought` | yes |  |
| `lawn season=autumn` | yes |  |
| `pool` | no | water |
| `pool water=clear_sea` | no | water |
| `pool water=coastal` | no | water |
| `pool water=river_mouth` | no | water |
| `pool water=green_lake` | no | water |
| `pool water=cyanobacteria_bloom` | no | water |
| `pool water=bog_lake` | no | water |
| `example car_park` | yes |  |
| `example car_park_demo` | yes |  |
| `example car_park_worn` | yes |  |
| `example flat_site` | yes |  |
| `example geolocated_field` | yes |  |
| `example lawn_worn` | yes |  |
| `example orchard` | yes |  |
| `example pool` | no | water |
| `example vehicles` | yes |  |
<!-- rust-scenes: end -->

The two loops draw the same random numbers and, on macOS arm64, the same rays: `rust/core/src/trig.rs`
reproduces NumPy's `float32` sine and cosine, which differ from the C library's in the last bit for
about one value in eight. Where another platform's NumPy differs, the promise is that of ADR-0006:
histories equal for at least 99.9 % of paths, weights within 1e-5 relative plus 1e-7 absolute, and
images within noise (`tests/render/test_rust_loop.py`).

The loop counts what a tile reserves, and what taking it back will copy, against a total budget
(at least 4 GiB), and the merged table of its histories against the limit of WP-1.16h. Past either
it reports the limit passed, and the renderer traces the block as four quarters. A tile for whose
layers Python has no memory is an error: the machine's memory never changes the bytes.

The core's own copy of the geometry and the texture images is held for the whole run and is not
part of a tile: `rust_loop.scene_copy_bytes` gives its size.

Between two answers Python counts the table as it may be after the next one in the budget all
tiles share, and waits there; the core itself never waits.

## The switch of WP-1.16f: what was compared

### Whole runs

CPU seconds and peak memory of `orss run`, both loops under `ORSS_CORE=python` and `rust`, and
`auto` as it was before the switch (Rust noise, Python loop): 128 x 128 pixels, 64 samples, 5 bands, with an
asset library and the material pack; Apple M2, 2026-12-28, one run each on a busy shared computer,
so compare the columns of a row, not the seconds with other tables.

| Scene | python | auto | rust | Peak memory, python / auto before / rust (GB) |
|---|---|---|---|---|
| Car park recipe, worn, 60 bays (ramps) | 69 | 34 | 27 | 3.0 / 2.8 / 2.8 |
| The same, `layout=ring` (ramps) | 39 | 29 | 22 | 2.6 / 2.6 / 3.0 |
| Lawn recipe (ramps) | 28 | 26 | 17 | 2.5 / 2.5 / 2.3 |
| `car_park_demo` | 16 | 18 | 11 | 1.5 / 1.5 / 1.2 |
| `lawn_worn` | 24 | 22 | 14 | 1.8 / 1.8 / 1.4 |
| `car_park_worn` | 25 | 22 | 16 | 1.6 / 1.5 / 1.2 |
| `vehicles` | 11 | 11 | 8 | 1.3 / 1.3 / 1.2 |
| `orchard` | 19 | 17 | 12 | 1.5 / 1.5 / 1.3 |

The two loops' products of these eight runs: radiance within 1.7e-7 relative, every label, share
and height equal, the two noise layers within 4e-5 relative (4.5e-8 absolute).

### Validation

| Suite | Seeds | Python | Rust | Differences |
|---|---|---|---|---|
| L1 report (`python -m validation.report`, 27 tests) | 3 (20261223, 11, 12) | 27 pass | 27 pass | none: every number of the three pairs of reports is equal |
| `validation/surface_contrast.py --render` (500 x 500, two car-park conditions) | 3 | | | radiance within 2.4e-7 relative at every pixel; means and contrasts equal to the printed digits |

In the L1 report the loop traces 9 of the 27 tests (those under an even sky alone). The other 18
have sky shapes of the validation's own, which only the Python tracer takes. The comparisons with
real photographs and images (L5) stay as computed.



### A large scene: time and memory

A ring car park (1.7 M triangles, 105 instances), 128 x 128, 64 samples, 5 bands, one run on a
busy machine:

| Loop | CPU seconds | Peak footprint | Planned |
|---|---|---|---|
| Python | 78 | 2.5 GB | 6.6 GB |
| Rust | 24 | 2.9 GB | 6.3 GB |

The Rust peak is higher by 0.4 GB: the core's own copy of the geometry and texture images,
counted at 0.4 GB (`scene_copy_bytes`), held beside Python's. The memory plan counts it and stays
well above the peak. The target scenes of ADR-0006 (town, forest, harbour: 11 to 44 million
pixels) do not exist as documents yet, so **their targets are not shown**.

### Still open

1. **Linux.** `check (ubuntu)` must pass with the core required (`ORSS_REQUIRE_RUST=1`): see
   below. Timings and memory were measured on macOS arm64 only.
2. **What the loop leaves to Python**: water (WP-8.17), gloss, glass and bare metal and terrain
   (WP-1.16d3), and other sky bases.
3. **Speed beyond the loop.** A small run is then mostly atmosphere, geometry and layered
   surfaces (WP-1.16c), which the loop does not change.

### What shows on another platform that the loops agree

In `mise run check`, which CI runs on Ubuntu with the core required:

- `tests/render/test_rust_loop.py`, `test_rust_loop_layers.py`, `test_rust_loop_maps.py`: random
  numbers, rays, histories, truth and images of paired seeds, variant by variant; the same bytes
  for any number of workers and tile sizes.
- `tests/render/test_rust_scenes.py`: every recipe and example scene, both loops.
- `tests/render/test_memory.py`: both loops in the memory and splitting tests.
- `tests/render/test_l1.py`: closed forms through the default loop.

Where Linux differs from macOS, the difference to expect is in NumPy's `float32` sine and cosine
(below); the tolerances above are those of ADR-0006 and must not be loosened.

## Setting up

`mise run setup` builds and installs `orss-core` when it finds a toolchain of the pinned version
(`ORSS_RUST_VERSION` in `mise.toml`, the only pin). Without one it says so in one line and
everything else works. It never downloads Rust. It looks, in order:

1. in `data/toolchains` of the **main checkout**, which all git worktrees share, so there is one
   copy of about 500 MB (`ORSS_RUST_TOOLCHAINS` names another folder);
2. on `PATH` (your own rustup).

To install it into the shared folder, without touching `~/.cargo`, `~/.rustup` or shell files,
fetch `rustup-init` from <https://static.rust-lang.org/rustup/dist/>, compare its checksum, and
run, from the main checkout:

```bash
RUSTUP_HOME="$PWD/data/toolchains/rustup" CARGO_HOME="$PWD/data/toolchains/cargo" \
  ./rustup-init --no-modify-path --profile minimal -c rustfmt -c clippy \
  --default-toolchain <the version in mise.toml>
```

With a rustup of your own, `mise run rust-install` adds the pinned toolchain.

The shared folder's toolchain may be installed under `stable` and not under the number, and then
`cargo +<version>` would make rustup download a second copy. `RUSTUP_AUTO_INSTALL=0` stops
that; the mise tasks and `mise exec` set it, and it belongs beside `RUSTUP_HOME` when you call
cargo yourself.

On macOS a bare `cargo build` of the boundary crate does not link (an extension module needs
maturin's linker flags); build it with `mise run setup` or `mise run rust-wheel`. `cargo clippy`
and `cargo test` of `orss-kernel` work.

uv builds the wheel again only when a Rust source or manifest changed. `target/` is per worktree
(`rust/target`); downloaded crates are shared in the toolchain folder. `uv sync` without
`--extra core` or `--inexact` removes the package (`uv run` and `mise run setup` leave it).

## Testing

```bash
mise run rust-check                                   # rustfmt, clippy (warnings are errors), cargo test
mise exec -- uv run pytest --no-cov tests/test_rust_core.py tests/services/run/test_core_choice.py
mise run rust-wheel                                   # the wheel, its licence files, its tests
```

`mise run check` includes `rust-check`; without a toolchain it says that it was skipped. CI
always runs it (`ORSS_REQUIRE_RUST=1` makes a missing toolchain or package a failure). The
Linux wheel is built and tested in every CI run, the macOS arm64 wheel only when a pull request
changes `rust/`, the pin, `scripts/rust.py` or the workflow, or when asked for in a run started by
hand, because macOS minutes cost ten times as much.

## Why the two cores agree

Python works out every constant that needs a cosine, a sine or a power (the gradient table and,
for each octave, its key, turn, offset and weight) and passes them in. Both sides therefore start
from the same numbers, and the loops only add, subtract, multiply, take floors and square roots
and hash integers, which IEEE 754 and wrapping integer arithmetic fix to the bit. Rust does not
fuse a multiplication and an addition, and neither does NumPy.

These arguments are about the noise. **Its promise is 1e-12** ([running.md](../guides/running.md#the-same-bytes)). Equal bytes were observed for
`fractal_noise`, `uniform_noise` and the warps on macOS arm64; that is a measurement, not a
guarantee for other functions or platforms. Do not write a test that needs it.

Below a scale of 1e-6 m a coordinate of 1e8 m lies beyond 2^52 lattice spacings, where lattice
indices stop being exact integers, so Python answers there.

## Adding a function

1. Write and prove it in Python first.
2. Separate what depends only on parameters (in Python) from the loop over points.
3. Add the loop to `rust/core` with the same order of operations. Check lengths and finite
   numbers there and return `Error`; do not panic on bad input. No `unsafe`, no threads.
4. Add the function to `rust/python/src/lib.rs`: copy in, run inside `detached`, copy out.
5. Call it from Python through `rust_core.module()` and `rust_core.translated_errors`.
6. Test it against the Python version in `tests/test_rust_core.py`: ordinary and hostile inputs,
   1e-12, the same bytes on 1, 4 and 8 threads.

A new crate needs the owner's approval, a place in `Cargo.lock` with its checksum, and, if its
code ends up in the wheel, a row in `rust/python/THIRD-PARTY-NOTICES.md`
(`tests/test_rust_core.py` checks both).

## Licences in the wheel

The wheel carries `LICENSE` (Apache-2.0) and
[THIRD-PARTY-NOTICES.md](../../rust/python/THIRD-PARTY-NOTICES.md), which names every crate linked
into it. `mise run rust-wheel` fails on a wheel without them.

## Speed

CPU microseconds a point, boundary crossing included (`spikes/rust-core/speed.py`, Apple M2,
2026-12-22, load average 83, one run each; treat the figures as approximate):

| Function | Points | Python | Rust | Times faster |
|---|---|---|---|---|
| `uniform_noise`, 3 octaves | 256 | 1.11 | 0.20 | 5.5 |
| `uniform_noise`, 3 octaves | 4,096 | 0.22 | 0.055 | 4.0 |
| `uniform_noise`, 3 octaves | 262,144 | 0.18 | 0.040 | 4.6 |
| one warp | 256 | 0.78 | 0.10 | 7.6 |
| one warp | 4,096 | 0.19 | 0.037 | 5.1 |
| one warp | 262,144 | 0.17 | 0.033 | 5.3 |

A whole run of the worn car park (128 x 128 pixels, 64 samples, 5 bands, 1.37 million layered
points; `spikes/rust-core/measure.py`, CPU seconds, three runs each, same machine under load):

| | Python | Rust noise | Times faster |
|---|---|---|---|
| Layered surfaces | 10.3 to 10.7 | 6.7 to 6.9 | 1.55 |
| Whole run | 27.2 to 28.1 | 23.4 to 24.3 | 1.17 |

The tracing loop on the car park demo (plain, 128 x 128, 64 samples, one tile at a time; CPU
seconds of `Renderer.trace_tile`, Embree included; Apple M2, 2026-12-23, seven alternating pairs,
load average 13 to 37):

| Python | Rust loop | Times faster (median of the paired ratios) |
|---|---|---|
| 6.5 to 7.2 | 1.69 to 1.82 | 3.9 (3.7 to 4.1) |

Of the Rust loop's time, the loop in the core takes about 65 %, Embree 29 %, setting up the tile
3 %, and the hand-over between Python and the core about 1 %.

Layered scenes (WP-1.16d2; 96 x 96 pixels, 16 samples, one tile at a time; CPU seconds of
`Renderer.trace_tile`, Embree included; Apple M2, 2026-12-23, seven alternating pairs, load
average 15 to 24):

| Scene | Python | Rust loop | Times faster (median and range of the paired ratios) | Embree, share of the loop's time | Fractions and picks in Python, share |
|---|---|---|---|---|---|
| Lawn (`lawn_worn`) | 1.72 | 0.80 | 2.1 (2.0 to 2.3) | 4 % | 55 % |
| Worn car park | 2.81 | 1.62 | 1.7 (1.6 to 1.8) | 15 % | 63 % |

Most of what is left in a layered scene is the area fractions and picks, still worked out in
Python. The rest of the layered surfaces is WP-1.16c.
