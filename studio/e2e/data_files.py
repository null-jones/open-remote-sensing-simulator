"""Small made-up files for the data journeys, written into the folder given."""

import sys
from pathlib import Path

import h5py
import numpy as np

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
