# Running a simulation

This page lists what `orss run` does, which data it uses and its limits. To make a first picture from a terminal, start with [Run from the command line](command-line.md).

`orss run` turns a run document and the documents it references ([Spec documents](specs.md)) into a
spectral image, a picture and labels.

In a checkout of the repository the command is `mise exec -- uv run orss`; it is shortened to
`orss` below.

```bash
orss run examples/vehicles_uav.run.yaml                      # writes outputs/vehicles_uav/
orss run examples/orchard.run.yaml --pack starter.parquet --preview -o /tmp/look
```

## Data ORSS finds by itself

[`orss data get`](data.md) fetches what is missing. `orss serve`, `run`, `check`, `dataset` and `mcp`
all look in the same order: the variable, the checkout's `data/` (a git worktree without it looks
in the main checkout), the data folder, then what came with ORSS. Each says what it uses (`run`
and `check` in one short line; `--verbose` adds the folders), and
`orss doctor` lists the same. Python code reads only what the environment names.

In the data folder, a file you put there yourself (`solar/`, `hitran/`, `packs/`) comes before what `orss data get` fetched (`data-v1/`).

| Kind | Looked for | Choose yourself |
|---|---|---|
| Spectra | the highest `data/openspeclib/vX.Y.Z` holding every file the starter pack needs (a git worktree without one looks in the main checkout), else the `data-v1` files fetched or brought | `ORSS_OPENSPECLIB_DIR` or `ORSS_MATERIAL_PACK` |
| Models | the [published 3D models](recipes.md#published-models), on by default and fetched when asked for (`ORSS_PUBLISHED_MODELS=off`: simple shapes). Over them, a library of your own, or `../open-remote-sensing-assets/assets` beside the checkout | `ORSS_ASSET_LIBRARY` |
| Measured sun | `data/solar/hybrid_reference_spectrum_p1nm_resolution_c2022-11-30_with_unc.nc`, with the `solar` extra; also in a worktree's main checkout; else the one fetched or brought | `ORSS_SOLAR_SPECTRUM` (empty or `synthetic`: none) |
| Gas table | `data/hitran/gas_table.npz`; also in a worktree's main checkout; else the one fetched or brought | `ORSS_GAS_TABLE` |

The sun, the gas table and the models are opened beside the start. Pages answer at once, but a
job, or the car park example, waits until that is done, so that the same click gives the same
result whenever it is made. It waits at most 30 s; what has not been checked by then is not used
until `orss serve` is started again, and a line says so.

**A gas table that is found is used**, so the images have the gas absorption bands. The first run
of each atmosphere and sensor takes longer for it (about 50 s more CPU for the first preview of
the flat site); the atmosphere is then cached. The job's progress names that step. To run without
gas absorption, start with `ORSS_GAS_TABLE=` (empty). The line says why a table is no good if it
does not load or its checksum does not hold, if it has no ozone, or if it does not cover 400 to
2500 nm: get it again with `orss data get gas-table`
([building the gas table](../science/physics/gas-table-build.md)).

A variable that is set wins, and one set to nothing (`ORSS_ASSET_LIBRARY=`) means none. The
models are outside this repository, so they are used only if that folder's `pyproject.toml`
names the `orss-assets` package, the library loads, and the folder, its `assets` and its
`pyproject.toml` belong to you (or root) and nobody else can write to them.

## An installed ORSS

A wheel built with `uv build` after `mise run studio-build` holds the Web Studio, the example
documents and the presets, and depends on Embree (where Embree has wheels: not Windows or Linux
on ARM, which need the `render` extra, Mitsuba). ORSS is not on PyPI, so install the wheel from
its file. Building a wheel without the Studio fails; `ORSS_WHEEL_WITHOUT_STUDIO=1` allows one,
never for a release. No data comes in the wheel: the flat site and scenes with typed spectra
work, and [`orss data get`](data.md) fetches the spectra, the sun and the gas table into the data
folder. The download of ORSS (the release folder) brings them.

`orss studio` [opens the Studio](studio.md#open-it-with-one-command), starting ORSS if it is not
running. `orss serve` needs no `--workspace`: it uses `ORSS_WORKSPACE`, else `~/ORSS`. It looks for data
in its data folder, with the same variables winning:

| In the data folder | What |
|---|---|
| `openspeclib/vX.Y.Z/` | an OpenSpecLib release |
| `packs/reflectance.parquet`, `packs/leaves.parquet` | saved material packs |
| `data-v1/` | what `orss data get` fetched of this data release |
| `solar/`, `hitran/gas_table.npz` | the measured sun and the gas table, named as in `data/` above |
| `assets/` | a model library |

| Folder | macOS | Linux | Windows |
|---|---|---|---|
| Data | `~/Library/Application Support/ORSS` | `$XDG_DATA_HOME/orss`, else `~/.local/share/orss` | `%LOCALAPPDATA%\ORSS\data` |
| Caches | `~/Library/Caches/orss` | `$XDG_CACHE_HOME/orss`, else `~/.cache/orss` | `%LOCALAPPDATA%\ORSS\cache` |
| Workspace | `~/ORSS` | `~/ORSS` | `~/ORSS` |
| Log of `orss studio` | `~/Library/Logs/ORSS` | `$XDG_STATE_HOME/orss`, else `~/.local/state/orss` | `%LOCALAPPDATA%\ORSS\logs` |

## Material packs

Scenes with `library` or `class` spectra need a material pack, and scenes with leaves on thin
surfaces (planes and meshes) also need the leaf transmittances. Both are built from a folder
holding the OpenSpecLib v0.3.0 Parquet files (a few seconds each; `examine_all=True` also gives
every other spectrum of the release a reason in the pack's exclusion report, and takes about a
minute):

```bash
mise exec -- uv run python -c '
from orss.materials.starter import starter_pack, starter_transmittance_pack
starter_pack("data/openspeclib/v0.3.0").save("starter.parquet")
starter_transmittance_pack("data/openspeclib/v0.3.0").save("leaves.parquet")
'
export ORSS_MATERIAL_PACK=$PWD/starter.parquet ORSS_LEAF_PACK=$PWD/leaves.parquet
```

Setting `ORSS_OPENSPECLIB_DIR` to the folder instead builds them when a run needs them (some 5
CPU seconds) and keeps them in the user's cache directory, so that later runs read them in well
under a second. An entry is named by the release files' contents, the code and pack rules and the
library versions, so a changed one of these builds anew; a damaged entry is built again.
`ORSS_PACK_CACHE` names another directory or `off` (`ORSS_TABLE_CACHE=off` turns it off too), and
`ORSS_PACK_CACHE_MB` bounds its size (default 200).
One process builds it at a time (server, simulation or command line); the others wait and then
read what it saved.

### Options of `orss run`

| Option | Meaning |
|---|---|
| `--output`, `-o` | Output directory; default `outputs/<run name>` (`-preview` added for a preview) |
| `--preview` | At most 320 pixels a side over the same ground, 8 samples per pixel, a 10 nm transfer step. The atmosphere is computed as for a full run |
| `--pack` | Material pack file, or a folder of the data files of `data-v1`; default `$ORSS_MATERIAL_PACK`, else the starter pack built from `$ORSS_OPENSPECLIB_DIR` |
| `--leaf-pack` | Leaf transmittance pack; default `$ORSS_LEAF_PACK`, else built from `$ORSS_OPENSPECLIB_DIR` |
| `--overwrite` | Replace an earlier run in the output directory. Only the files that run listed in `summary.json` are removed; if the directory holds anything else (`.DS_Store` aside), the run is refused and names it |
| `--quiet`, `-q` | No progress lines |
| `--verbose`, `-v` | Also print every warning with its source, the notes in full and the time of each stage |

On a terminal, progress is one line that updates in place with the stage, the percentage and, once
rendering is under way, the time left. Elsewhere (a pipe, a log) a line is written when the stage
changes or another tenth is done. `--quiet` writes no progress.

At the end the command lists what most limits the picture, each in a line or two and the most
important first, says where the rest is, and ends with the cube, how to read a pixel of it and the
picture's path. Every warning, with the document and field it comes from, is in `summary.json`
(`warnings`, and the notes in full in `key_warnings`); `--verbose` prints them.

### The atmosphere

Runs use the multiple-scattering backend ([the atmosphere notes](../science/physics/atmosphere.md), §7).
These environment variables apply to it:

| Variable | Meaning |
|---|---|
| `ORSS_GAS_TABLE` | Gas absorption table. Without one the run works, has no gas absorption, and warns which of its bands suffer. Its checksum is in the provenance and the input hash. [Get the data](data.md) says how to have it |
| `ORSS_ATMOSPHERE_WORKERS` | Processes used to solve the gas table's points, 1 to 8; default the processors, at most 4. It does not change the result |
| `ORSS_SOLAR_SPECTRUM` | The sun: the TSIS-1 HSRS NetCDF file, a two-column text file (nm, W m-2 nm-1 at 1 AU, vacuum wavelengths), or `synthetic`. Without it, the measured sun is looked for in a checkout's `data/solar`, the data folder and what came with ORSS ([Get the data](data.md)); with none, the synthetic (black body) sun is used, with a note. NetCDF needs the `solar` extra (`uv sync --extra solar`; a download has it). The spectrum's hash is in the input hash, and its file hash in the provenance. A run that used a measured sun or a gas table credits both (see `ATTRIBUTION.md`) |
| `ORSS_TABLE_CACHE` | Atmosphere tables are kept and reused, so only the first run of a sun, view, atmosphere and band set computes them. A directory, or `off`; default the user's cache folder (`~/Library/Caches/orss` on macOS, `%LOCALAPPDATA%\ORSS\cache` on Windows, else `$XDG_CACHE_HOME` or `~/.cache/orss`) |
| `ORSS_TABLE_CACHE_MB` | Size limit of that cache, default 500; the tables unused longest are removed first |
| `ORSS_SCENE_CACHE` | A scene text is validated once per process and remembered in memory. `off` switches that off |
| `ORSS_SCENE_CACHE_MB` | Memory for what is remembered of scene texts, in MB, a whole number, default 128; 0 is off. A text takes its validated scene, its canonical text and that of its entries, and its entry marks: at 5,000 boxes about 14 MB, and 8 MB more for each further version of it |
| `ORSS_FAST_EDITS` | `off` makes every patch of a scene read and write its whole text; what is stored is the same ([projects](projects.md)) |
| `ORSS_SURFACE_CACHE` | The calibration tables of layered surfaces are kept and reused, identical to the bit, which saves a few seconds in each new process. A directory, or `off` (`ORSS_TABLE_CACHE=off` turns it off too); default the user's cache folder |
| `ORSS_SURFACE_CACHE_MB` | Size limit of that cache, default 50 |

Exit status: 0 done; 1 the documents ask for something that cannot be done (every problem is
listed with its document and field, and nothing has been rendered); 2 other failures; 130
interrupted (Ctrl-C); 143 terminated (SIGTERM).

## Time, memory and disk

Repeated 3D models are cheap. A scene of more than 5 million triangles (copies written out)
stores each repeated mesh once: 300 library trees of up to 600 000 triangles each (150 million
placed) render within 4 GB, and 5000 (2.5 billion placed) take about 1.2 GB for the scene. What
counts towards the limit of 20 million is what is stored: each different mesh once, plus one per
copy; a message that exceeds it says to use fewer different meshes, a coarser level of detail
(the library's `l0.glb`) or fewer objects. The memory figure counts large mesh files by their
size; the time figure does not look at meshes, so dense vegetation takes longer than it says.
`summary.json` says `"intersector": "embree-instanced"` for such a run.

A tile of a scene with many leaves can need gigabytes for its light paths, so a tile whose paths
pass a fixed limit is traced as smaller ones, on every machine alike. The tiles traced at once
share a budget for those paths (a sixth of the machine's memory, 2 to 4 GiB); one that would pass
it waits for another to finish. How many tiles are traced at once, how large that budget is, and
whether a run is refused, goes by the machine's total memory; what other programs use
is not looked at. A run that is split this way gives the same values.

The command first prints what to expect. On a Mac, a run that fits only if freed memory is
returned at once says "less memory, up to a third slower" and runs that way. The time is a range, measured on an eight-core machine
with Embree; treat it as rough. The memory figure is a guard, "at most about": it takes the light paths of the tiles
in flight at the most they may take, so a run can peak well below it. A run
that would need more memory than 80 % of the machine's (`ORSS_MEMORY_BUDGET_GB` overrides it) or
more disk than is free is refused before anything is loaded or rendered. Where the machine's 80 %
or the variable is too little for all tiles at once, fewer are traced at once
([if it is too large](large-images.md#if-it-is-too-large)). `orss check` reads only the headers of
glTF meshes, so a limit a few hundred MB above its figure can still be refused at the start of the
run, which names the figure that would do.

A large run is written as it is rendered. When its scratch files would pass 8 GB, and the run
writes `radiance`, tiles are assembled as they come and go straight into the product, with no
scratch files. A run that states its `surroundings` gives the same values (to
1 part in a million) and digital numbers. One that does not is lit by a first, smaller pass
over the frame (at full size for a scene with glass or metal): its radiance differs slightly from
the whole-image way (in most cases measured by parts in 10 000; by a few parts in 1000 with 1 sample a
pixel). This is not noise: pixels move together, by amounts that differ from pixel to
pixel and band to band. `summary.json` states the most it can be off
(`surroundings_first_pass`) as a share of a band's mean and of a dark pixel (the 1st percentile
of the band), and warns above 1 part in 1000 of the dark pixel. For dark water this means that
its radiance may be off by that share of its own value, which is more than the share of the
picture's average. Its digital numbers are not the same numbers as the whole-image way's: any
change of radiance, however small, draws the noise anew, with the same statistics. `summary.json`
of every run written this way has `"streamed": true`.

Such a run needs the disk the product takes and memory that grows by 8 bytes a pixel. Measured (3 bands, 8 samples, macOS peak memory footprint): 1.85 GB for
2048 x 1024 pixels and 2.0 GB for 2048 x 4096. With 5 bands from 450 to 2200 nm (363 transfer
nodes), 4 samples and no stated surroundings, 2048 x 1024 pixels peaked at 2.6 GB, and at
2.5 GB with a sensor blur.

Every other run keeps the whole image in scratch files until it is assembled.

A run whose product could not be written or read back is refused too, by `orss check` as well as
by the run, so nothing is rendered that cannot be kept: a frame of more than 2^28 pixels
(16384 x 16384), or a layer above a limit that readers apply ([Products](products.md),
section 8), the usual one being 32 GiB for one layer (pixels x bands x 4 bytes for radiance:
16384 x 16384 pixels allow 32 bands). The message names the layer and what to change: fewer
bands, a smaller frame, larger pixels, fewer `outputs`, or `noise_estimate: false`. A preview
of such a run still works, and the message says so. `orss check` also warns when there is less
disk free than the run needs.

The check over HTTP and MCP answers for each quality separately: `qualities.preview` and
`qualities.full` each hold `can_run` and, if false, the `reason` (product size, material pack,
spectra, memory or disk).

A sensor whose bands a material's library spectra are not measured in is refused by the check too,
with the class and the missing range: it resolves the scene's spectra with the same calls as the
run, against the configured pack. It never builds a pack for this (one not built yet is not
looked into), and leaf transmittances are left to the run.

## What is written

| File | Contents |
|---|---|
| `product.zarr` | Layers with wavelengths and units ([Products](products.md)): `radiance` and, as asked for in `outputs`, `dn` and `saturated`, `toa_reflectance`, `surface_reflectance`, `instance_mask`, `class_mask`, `material_id`, `abundance`, `shadow_fraction`, `height`, for a scene with [water](water.md) `water_depth` and `water_depth_below`, and the per-pixel geometry `view_zenith_deg`, `view_azimuth_deg`, `sun_zenith_deg`, `sun_azimuth_deg`, `slant_range_m`, `gsd_across_m`, `gsd_along_m` (spherical Earth; [the atmosphere notes](../science/physics/atmosphere.md)); and, unless `noise_estimate: false`, the sampling noise (below). Provenance holds the seed, versions, renderer settings, the acquisition used, the atmosphere's approximations, the spectra used with licences and attributions, and the surroundings |
| `quicklook.png` | The bands nearest 640, 550 and 460 nm (never a coastal band under 450 nm while there is another blue) as apparent reflectance, one stretch for all three from 0 to the 99th percentile (at least 0.4), gamma 2.2. No atmospheric correction. It is called "false colour" in `summary.json` when the sensor has no band near one of the three |
| `ATTRIBUTION.md` | Who made the 3D models and the library spectra, and, under "Data files", the measured sun and the gas table the run used (name, data version, SHA-256, citation, licence, changes; also in provenance as `extra.data_files`), with licences, sources and the changes made. Keep it with the picture: CC BY asks for that. Absent if there is nobody to credit. A model is credited from the `asset.yaml` and `ATTRIBUTION.md` beside its mesh; the product's provenance lists the same under `extra.assets`, and each spectrum's licence and citation under `spectra` |
| `summary.json` | Written last. `key_warnings` (the few limits that matter most), `materials` (where each spectrum comes from), `labels` (id to name for each mask; material names in abundance order; in a scene with `scatter`, the copies of a rule as ranges, `instance_ranges`: `[entry, first id, first number, count]`, id `first + k` being `<entry>-<number + k>`, and of a table only the names of the copies the image shows), `warnings`, seed and sizes |

**Label masks.** `instance_mask` is the object that the most camera samples of a pixel hit first
(0 the ground), and `class_mask` the class with the largest share of them. Where several classes
share the most (equal within 1e-6 of the pixel, which is rounding), `class_mask` takes the class
of the pixel's `instance_mask` if it is one of them, and otherwise the first in the class table.
So a pixel half covered by a car is a car in both masks. They can still differ where another
class has a strictly larger share than the object's, for example a pixel shared by two ground
classes and one vehicle, or a layer with a class of its own (dirt, markings).

**Blur.** A sensor with `optics.blur` or a band with `native_gsd_m` ([Spec documents](specs.md)) renders a
margin beyond the frame, blurs radiance (and so `dn`, `toa_reflectance` and the sampling noise),
averages coarser bands over their own pixels and leaves the labels and `surface_reflectance` as
they are; `provenance.extra.blur` records what was applied. The blur is applied to whole pixels, so single
pixels on sharp edges are typically off by 1 to 2 % of the local contrast and can be off by more than
10 %. A sensor that states no blur gives an
image sharper than any camera's, and the run says so.

A material whose reflectance is a number or a table typed into a document is marked
**illustrative**: nothing says it was measured. `library` and `class` spectra come from the
material pack.

The output appears only when the run is complete: it is assembled in a hidden directory beside it
and renamed. An interrupted or failed run leaves the directory as it was, and the hidden
directory is removed: by the run, by a small watcher process if the run is killed, or by the next
run into the same place. A finished run is never removed: if it cannot be put in place (on
Windows, a viewer holding the earlier output open), it is kept in a hidden directory
(`.<name>.finished-<token>`) that the error names. A run killed while it replaces an earlier one
can leave that one as `.<name>.old-<token>`; the next run into the same place puts it back and
says so. The same documents, seed and pack give identical files.

### The same bytes

Identical files are promised for **the same machine and the same core** (the same seed,
documents, pack and versions). ORSS can compute with its Python version or with the Rust core
([the Rust core](../development/rust.md)); provenance records which (`extra.core`), and which of the two traced the
picture (`extra.renderer.tracer`). Their radiance agrees to about one part in a million, but equal
bytes between them are not promised, and the provenance alone already differs.

## Reading the products

**`surface_reflectance` is the albedo of the materials** each pixel sees. It is not the apparent
reflectance of the image: shadow, shading, slopes and light from neighbours are not in it. Use it
as the truth about materials, and `toa_reflectance` or `radiance` for what the sensor sees. It is
the mean over the same camera samples as `radiance` and `abundance`, with layers, mixtures and
scale maps as those samples saw them (for gloss, the diffuse part; for a leaf, its reflectance).

**View angle over the frame.** A narrow frame (`span (1 + 3 tan z) <= 1`, `span` the largest angle
in degrees between a pixel's view and the centre's, `z` the centre's view zenith) takes the
atmosphere at the centre's view for every pixel. A wider one takes it at **each pixel's own view**:
tables at control points at most 1 degree apart, interpolated from a lattice of views, and blended
between them. Such a run solves the lattice once instead of the centre view, and writes the number
of control points and views into the provenance (`view_geometry`). What is still taken at the
centre's view for the whole frame: the sampling-noise layers, the surroundings' own light, and
the live picture.

A wide frame falls back to one view, and says so in its warnings, when the atmosphere backend
computes one view at a time, the aerosol's asymmetry is above 0.85, part of the frame is seen
beyond 70 degrees, or part of the frame or its blur margin misses the Earth. Where only the blur
margin is beyond 70 degrees, the margin takes the view at 70. Where one view serves the frame the run
computes the atmosphere again for the directions of the frame's corners and edges and records the
largest error for a dark target (reflectance 0.05) near 450 nm in `summary.json`
(`view_angle_error`); above 1 % it warns.

**Leaves.** A leaf transmits light only if its spectrum is a `library` or `class` spectrum of a
leaf (`vegetation.leaf_broadleaf`, `vegetation.leaf_grass`, `vegetation.leaf_needle`), it is on a
plane or a mesh, and there is a leaf pack. A number or a table typed into a document cannot state a
transmittance, so such a surface is opaque, and foliage made that way is far too dark in the near
infrared; the run names materials worth checking. Solid shapes (box, sphere, cylinder) are
opaque by intent.

## Sampling noise

The image is computed from random light paths, so every pixel carries noise, which falls at
least as fast as one over the square root of `samples_per_pixel`, and often faster. In the car park example at 64 samples the median noise
of a pixel is 0.4 to 0.5 % in sunlight and, in full shadow (lit only by sky and surroundings), 2.3 %
at 560 nm and 4.4 % at 840 nm. It is shared between bands, so in a spectrum it looks like real
variation and **averaging bands does not remove it**.

By default a run estimates it for every pixel and writes `radiance_noise_560nm` and
`radiance_noise_840nm` (the sensor's nearest wavelengths): the standard error of the radiance as a
fraction of that radiance. It comes from the scatter of four groups of each pixel's samples and is
**no upper bound**. Over a region quote the **root mean square**, which read 1.18 to 1.89 times the
true noise in every region of its calibration (three scenes, 64 samples), never below. One pixel's
figure, or a median, can be far too low where few light paths carry the noise (0.28 to 0.39 of the
truth in the sunlit parts of a building at 840 nm); in pixels that glint it can be up to three
times too low (see below), and it reads low on a checkerboard aligned with the pixels
([the rendering notes](../science/physics/rendering.md)). When the number of samples is not a power of two the
estimate in partial shadow is coarser, about 4 times the true error; 256 samples and other counts
were not calibrated.
`summary.json` (`sampling_noise`) gives the root mean square and the median for sunlit and for
shadowed pixels (**prefer the root mean square**), and when the root mean square in shadow is above
3 % the run says how many samples would bring it down. That number is conservative, since it is
worked out from a figure that is high. With `noise_independent: true` the layers are measured
instead, and the note quotes their median.

**Shadow is noisier than sunlight**, and `shadow_splits` in the run document (default 4) buys it
down: a camera hit that gets no direct sun is followed that many times, for more rays in shadow
and no change in wholly sunlit pixels ([the rendering notes](../science/physics/rendering.md#shadow-split)). 16
halves the noise in shadow again against 4 and costs more; 1 turns it off.

The image is the same with or without the estimate; `noise_estimate: false` in the run document
only saves its layers and a little disk. Below 4 samples per pixel there is no estimate.

**Glass and metal.** For a scene with either, `summary.json` has a `glint` record: `pixels` that
glint (brighter than a white matt surface facing the sun) `of_pixels`; `saturated_pixels`, those
of them that also saturated the detector; `caustic_alpha`, the roughness that glass and metal are
traced with after a diffuse bounce (null if that is off); and `adjacency` (null when the run
document gives the surroundings), the share of the image's mean that was left out of the
surroundings' light because it was glint, at the wavelength where it is largest, with
`beyond_sum_pixels` for glints too bright to be summed. The quicklook's stretch leaves the
glinting pixels out. In those pixels the noise estimate can be up to three times too low, and a
glint that every sample missed does not show in it at all.

## As a job

The operation `render.run` runs the same simulation in the background, with progress by tile,
cancellation and a cost estimate ([Jobs](jobs.md)).

- `orss serve` offers it: `POST /api/v1/projects/<slug>/jobs` with
  `{"operation": "render.run", "run_name": "main"}` ([HTTP API](http-api.md)).
- `orss mcp` offers the tool `start_run`, which returns a job id and the estimate at once;
  `watch_job` shows progress and, when done, the picture.
- From Python:

```python
from orss.services.jobs import JobRunner
from orss.services.run.job import register_run_operation

register_run_operation()
runner = JobRunner.for_workspace(workspace)
job = runner.submit("render.run", {"preview": True}, project="yard", run_name="main")
runner.wait(job.job_id, 30.0)
```

A job takes its run by `run_name`, which pins the document revisions (a submit without one is
refused), and its packs from the environment variables. The results are the files above in the
job's output directory. Parameters: `preview` (a quick low-quality run: its product is coarse) and
`live_preview` (default true: publish pictures while a full run works, see below). The job's cost estimate is that run's own; the
`/jobs/estimate` route names no run, so it can only give an order of magnitude
(`/projects/{slug}/runs/{name}/estimate` names one, and is what the Studio asks). Library code may
register with `run_files=True` to also accept a `run_path`; never offer that to clients, since it
reads whatever file they name.

### Live preview

A full `render.run` job shows the frame while it works ([HTTP API](http-api.md#live-preview)):
first a coarse picture of the whole frame (at most 256 pixels a side, 4 samples or the run's if fewer), refined while
the first tiles are traced and replaced tile by tile with finished ones. It is made beside the run:
the products are the same bytes with it or without, it is not recorded in them, its files live in
the job's directory and are removed when the job ends, and if it fails it stops with one line in the
job's log. The extra camera samples are at most 1 % of the run's (the first pass alone may be more,
up to 10 %; a run for which it would be more than that makes no pictures). A quick run (`preview: true`) makes none: it is over in seconds, and the coarse
pass would add a good part to it. `orss run` on the command line makes none. The pictures are
without the sensor's blur (`without_blur` in the live state), so the finished one is less sharp.
They also use the atmosphere of the view at the frame's centre, so where the finished product gives
each pixel its own view (a wide frame), the edges of the live picture differ from it.

How many pictures are published, and how far the coarse one is refined beside the tiles, go by
the clock, so two runs of the same files publish different pictures while they work. The last
one, with every tile finished, has the same pixels; only the version number its PNG carries
differs. The product and `quicklook.png` do not depend on the clock at all.

## From Python

```python
from orss.services.run import run_file

report = run_file("examples/vehicles_uav.run.yaml", "outputs/vehicles", preview=True)
print("\n".join(report.lines()))
```

## Windows

ORSS runs on Windows x64 without WSL: `orss run`, `serve` and `mcp` are the same commands, and
the Python renderer makes the images (the Rust core is not built there yet). It is tried by the
test suite on a Windows runner, not yet by a person at a Windows desktop. Never tried: the Web
Studio in a browser there, Windows on ARM, a workspace on a network share, and paths longer
than 260 characters. Unless long paths are switched on in Windows, expect such a path to fail:
keep workspaces and outputs near the root of a drive. What differs:

- A job's processes are held in a job object. Cancelling ends them at once, without first asking
  them to end, and nothing a job started survives it. If the job's supervising process dies, the
  job dies with it and is reported as crashed; on macOS and Linux it finishes.
- The protection against a directory being swapped for a link while ORSS writes into it is
  weaker. The path is checked before each use, but a swap made between the check and the use is
  not caught. Only someone who can already write that directory can do it.
- `orss dataset build` runs the build in a second process. Ctrl+C reaches both, but ending the
  first process alone (from Task Manager, say) leaves the build running, and only a crash of the
  renderer is reported as such.
- Windows does not pass on a variable that is set to nothing, so `ORSS_ASSET_LIBRARY=` and its
  like do not mean "none" there: it is as if the variable were not set.
- Ctrl+C in the terminal stops `orss studio` as elsewhere. Closing the window or ending the
  process leaves its record behind, which the next start removes.
- A folder cannot be synced to disk, so after a power failure a file just renamed into place may
  be missing. A power failure is the only way to lose it.
- A file that another program has open cannot be replaced or removed at once, so ORSS tries for
  about two seconds before it gives up. Close viewers of an output before `--overwrite`.
- Data beside the checkout is used by itself only when it lies under your home directory: the
  permissions of files elsewhere are not read. Set the variable for it otherwise.

## Limits

What was compared with what, and the full list of what is not modelled:
[Can I trust the numbers?](../science/trust.md)

- The whole chain agreed with a satellite at one flat desert site on one day. Over a town it
  failed six of seven limits, and one was not computed
  ([Utrecht](../science/validation/sentinel2.md)).
- Gas absorption only with a gas table, and then without the water-vapour continuum, NO2 and line
  mixing; without a measured sun the solar spectrum is synthetic. Both are found by themselves once
  fetched ([Data ORSS finds by itself](#data-orss-finds-by-itself)).
- Bands near 1 nm wide at strong lines are not to be trusted: spectra are held per 1 nm, and at a
  line centre a 1 nm band is off by about 33 % (Ca H and K), 8 % (H-alpha), 12 % (Ca triplet) and
  37 % (O2 A). At 5 nm these are 1 % or less.
- Surfaces in a scene are Lambertian, and leaves also transmit, unless a material is glass or
  bare metal ([Spec documents](specs.md#glass-and-bare-metal)). Layered surfaces (wear, patches,
  damage) are rendered. Paint shines only with a [`coat`](specs.md#coated-paint).
- One surroundings reflectance for the whole image.
- The top of the image points north unless the run sets `acquisition.image_top_azimuth_deg`
  ([Spec documents](specs.md)).
- Uniform plates, orientation and label alignment are tested; general scenes are not compared
  with an independent renderer through the whole chain.
- The live picture is without the sensor's blur; the state says so (`without_blur`), Studio does not show it yet, and with a blur its tile grid is off by the traced margin, a few pixels.
