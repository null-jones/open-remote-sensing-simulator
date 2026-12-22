# Running a simulation

`orss run` turns a run document and the documents it references ([specs.md](specs.md)) into a
spectral image, a picture and labels.

```bash
orss run examples/vehicles_uav.run.yaml                      # writes outputs/vehicles_uav/
orss run examples/car_park_demo.run.yaml --pack starter.parquet
orss run examples/orchard.run.yaml --preview -o /tmp/look    # quick and coarse
```

| Option | Meaning |
|---|---|
| `--output`, `-o` | Output directory; default `outputs/<run name>` (`-preview` added for a preview) |
| `--preview` | At most 320 pixels a side over the same ground, 8 samples per pixel, a 10 nm transfer step. The atmosphere is computed as for a full run |
| `--pack` | Material pack file; default `$ORSS_MATERIAL_PACK`, else the starter pack built from `$ORSS_OPENSPECLIB_DIR` |
| `--overwrite` | Replace an earlier run in the output directory. A directory holding anything else is never replaced |
| `--quiet`, `-q` | No progress lines |

### The atmosphere

Runs use the multiple-scattering backend ([physics/atmosphere.md](physics/atmosphere.md), §7).
These environment variables apply to it:

| Variable | Meaning |
|---|---|
| `ORSS_GAS_TABLE` | Gas absorption table. Without one the run works, has no gas absorption, and warns which of its bands suffer. Its checksum is in the provenance and the input hash. The table is not distributed with ORSS (HITRAN terms) |
| `ORSS_ATMOSPHERE_WORKERS` | Processes used to solve the gas table's points, 1 to 8; default the processors, at most 4. It does not change the result |
| `ORSS_TABLE_CACHE` | Directory in which computed atmosphere tables are kept and reused; none by default |

Exit status: 0 done; 1 the documents ask for something that cannot be done (every problem is
listed with its document and field, and nothing has been rendered); 2 other failures; 130
interrupted.

## What is written

| File | Contents |
|---|---|
| `product.zarr` | Layers with wavelengths and units ([products.md](products.md)): `radiance` and, as asked for in `outputs`, `dn` and `saturated`, `toa_reflectance`, `surface_reflectance`, `instance_mask`, `class_mask`, `material_id`, `abundance`, `shadow_fraction`, `height`. Provenance holds the seed, versions, renderer settings, the acquisition used, the atmosphere's approximations, the spectra used with licences and attributions, and the surroundings |
| `quicklook.png` | The bands nearest 640, 550 and 460 nm as apparent reflectance, one stretch for all three from 0 to the 99th percentile (at least 0.4), gamma 2.2. No atmospheric correction. It is called "false colour" in `summary.json` when the sensor has no band near one of the three |
| `summary.json` | Written last. `key_warnings` (the few limits that matter most), `materials` (where each spectrum comes from), `labels` (id to name for each mask; material names in abundance order), `warnings`, seed and sizes |

A material whose reflectance is a number or a table typed into a document is marked
**illustrative**: nothing says it was measured. `library` and `class` spectra come from the
material pack.

The output appears only when the run is complete: it is assembled in a hidden directory beside it
and renamed. An interrupted or failed run leaves the directory as it was. The same documents,
seed and pack give identical files.

## As a job

The operation `render.run` runs the same simulation in the background, with progress by tile,
cancellation between tiles and a cost estimate ([jobs.md](jobs.md)). `orss serve` offers it. Over HTTP, submit `{"operation": "render.run", "run_name": "main"}` to
`/api/projects/<slug>/jobs` ([http-api.md](http-api.md)). The MCP server has no tool that
starts a job yet, and does not offer it.

```python
from orss.services.jobs import JobRunner
from orss.services.run.job import register_run_operation

register_run_operation()
runner = JobRunner.for_workspace(workspace)
job = runner.submit("render.run", {"preview": True}, project="yard", run_name="main")
runner.wait(job.job_id, 30.0)
```

A job takes its run by `run_name`, which pins the document revisions, and its material pack from
the environment variables. The results are the files above in the job's output directory.
Parameters: `preview`. A project job's estimate is only an order of magnitude, because the
parameters do not name the run. Library code may register with `run_files=True` to also accept a
`run_path`, which gives an estimate from the resolved run; never offer that to clients, since it
reads whatever file they name.

## From Python

```python
from orss.services.run import run_file

report = run_file("examples/vehicles_uav.run.yaml", "outputs/vehicles", preview=True)
print("\n".join(report.lines()))
```

## Limits

- No gas absorption in the atmosphere; the solar spectrum is synthetic.
- Lambertian surfaces in the documents; one surroundings reflectance for the whole image.
- No camera heading in the documents: the top of the image points north.
- A run needs disk space for its scratch files; it checks before starting.
