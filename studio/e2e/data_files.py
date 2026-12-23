"""Small files for the data journeys, written into the folder given.

The sun and the spectra are made up. With the OpenSpecLib release at hand (argument 2) the rows
the starter pack is built from are written too, as `real/<name>.parquet`, so that a journey can
simulate with spectra that build; nothing of it goes into the repository.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from orss.materials import load_starter_definition

SUN = "hybrid_reference_spectrum_p1nm_resolution_c2022-11-30_with_unc.nc"

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)

wavelength = np.arange(300.0, 2600.0, 0.5)
with h5py.File(out / SUN, "w") as file:
    file.attrs["title"] = "Made-up sun"
    for name, values, units in (
        ("Vacuum Wavelength", wavelength, "nm"),
        ("SSI", 1.6 * np.exp(-(((wavelength - 500.0) / 900.0) ** 2)), "W m-2 nm-1"),
    ):
        file.create_dataset(name, data=values).attrs["units"] = units

definition = load_starter_definition()
for i, name in enumerate(definition.collections):
    # bytes that are no spectra: enough for a journey about fetching
    (out / f"{name}.parquet").write_bytes(b"PAR1" + bytes([i]) * 1_500_000)

release = Path(sys.argv[2]) if len(sys.argv) > 2 else None
if release is not None and release.is_dir():
    real = out / "real"
    real.mkdir(exist_ok=True)
    ids = sorted(set(definition.ids()) | set(definition.leaf_pairs().values()))
    for name in definition.collections:
        source = pq.ParquetFile(release / f"{name}.parquet")
        table = source.read()
        table = table.filter(pc.is_in(table["id"], value_set=pa.array(ids)))
        footer = json.loads(source.schema_arrow.metadata[b"openspeclib"])
        if "datasets" in footer:
            used = Counter(table["dataset_id"].to_pylist())
            footer["datasets"] = {
                key: {**value, "spectra_included": used[key]}
                if "spectra_included" in value
                else value
                for key, value in footer["datasets"].items()
                if key in used
            }
        table = table.replace_schema_metadata({b"openspeclib": json.dumps(footer).encode()})
        pq.write_table(table, real / f"{name}.parquet", compression="zstd")
