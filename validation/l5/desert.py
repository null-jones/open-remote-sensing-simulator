"""Step A: ORSS's top-of-atmosphere reflectance over the Gobabeb gravel, and the dark water.

    mise exec -- uv run python -m validation.l5.desert

Runs ORSS with the measured ground, air, band responses and angles. It needs the gas table and
the measured sun, found as a run finds them, and the mast's band values, which are not in git
(``prepare.py`` makes them; :func:`derived_dir` says where). It writes the whole simulation,
including what the uncertainty table needs, to ``desert_simulation.json`` in that folder, and the
predicted range of the dark water, which uses nothing of the mast, to
``stored/dark_water_predicted.json``.

**The model.** For each band ORSS's own multiple-scattering atmosphere with gas absorption
(``DiscreteOrdinatesBackend``) gives tables on a 1 nm grid for the band's sun and view; ORSS's
own assembly (``assemble_radiance``) gives the radiance over a flat Lambertian ground of the
mast's band reflectance, with the same ground all round. The reflectance is

    rho_toa = pi <L> / (<E_sun> cos(solar zenith))

with ``<.>`` the mean over the band's measured response and ``E_sun`` the sun at the day's
distance.

**The air.** The aerosol optical depths measured by AERONET at all its wavelengths are given to
ORSS's Python interface (``AtmosphereState.aod_measured``; the atmosphere document takes them
too, ``model.aod_measured``), so the Angstrom exponent is not passed as one number: between the
measurements ``ln tau`` is linear in ``ln lambda``, and only beyond 1640 nm is the fitted
exponent used. The absorption (single-scattering albedo) and asymmetry are ORSS's desert values,
which are an assumption. Water vapour and ozone are the file's. The surface pressure is that of
the standard atmosphere at the AERONET station's elevation.

Nothing in ORSS is changed for this study.
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere import AtmosphereState, DiscreteOrdinatesBackend, SunViewGeometry
from orss.atmosphere.aerosol import angstrom_fit, measured_optical_depth
from orss.atmosphere.discrete_ordinates import standard_pressure_hpa
from orss.atmosphere.gas.table import load_gas_table
from orss.atmosphere.solar_file import load_solar_irradiance_netcdf
from orss.atmosphere.solar_irradiance import load_solar_irradiance_text
from orss.core import BandSet, SpectralGrid
from orss.core.response import SuperGaussianResponse, TabulatedResponse
from orss.render.assembly import ReflectanceBackground, assemble_radiance
from orss.render.transfer import TransferBlock
from orss.services.find_data import find_data

DATA = Path(__file__).with_name("stored")
ROOT = Path(__file__).resolve().parents[2]
#: the folder outside git of what may not be committed yet (the mast's values and all that holds
#: them); the default is ``data/sentinel2/derived`` of this checkout or of its main one
DERIVED_VARIABLE = "ORSS_L5_DERIVED"


def derived_dir() -> Path:
    """Where the files that are not committed are (see :data:`DERIVED_VARIABLE`)."""
    if named := os.environ.get(DERIVED_VARIABLE):
        return Path(named)
    local = ROOT / "data" / "sentinel2" / "derived"
    if local.is_dir() or ".claude" not in ROOT.parts:
        return local
    main_checkout = Path(*ROOT.parts[: ROOT.parts.index(".claude")])  # a worktree has no data/
    return main_checkout / "data" / "sentinel2" / "derived"


BANDS = (
    "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12",
)  # fmt: skip
#: ORSS's desert aerosol (orss.atmosphere.spec), assumed, not measured
SSA, ASYMMETRY = 0.945, 0.70
#: nominal shapes of the preset sentinel2b_msi.yaml: centre and FWHM, nm (order 8)
NOMINAL_2B = {
    "B01": (442.3, 20), "B02": (492.3, 65), "B03": (559.0, 35), "B04": (664.9, 31),
    "B05": (703.8, 14), "B06": (739.1, 14), "B07": (779.7, 20), "B08": (832.9, 115),
    "B8A": (864.0, 21), "B09": (943.2, 19), "B10": (1376.9, 29), "B11": (1610.4, 93),
    "B12": (2185.7, 181),
}  # fmt: skip
#: the standard perturbations for the uncertainty table, one side; aerosol depth absolute,
#: albedo and asymmetry about ORSS's desert values, the rest as the design says
AOD_STEP = 0.01
SSA_STEP = 0.03
G_STEP = 0.04
GAS_STEP = 0.10
PRESSURE_STEP_HPA = 10.0
GROUND_STEP = 0.03
FloatArray = NDArray[np.float64]


def read(name: str) -> Any:
    return json.loads((DATA / name).read_text("utf-8"))


@dataclass(frozen=True)
class Air:
    """What the atmosphere is given."""

    aod: tuple[tuple[float, float], ...]
    water_vapour_cm: float
    ozone_du: float
    pressure_hpa: float
    ssa: float = SSA
    asymmetry: float = ASYMMETRY

    def state(self) -> AtmosphereState:
        return AtmosphereState(
            surface_pressure_hpa=self.pressure_hpa,
            aod_550nm=float(measured_optical_depth(550.0, self.aod)),
            angstrom_exponent=angstrom_fit(self.aod),
            aerosol_single_scattering_albedo=self.ssa,
            aerosol_asymmetry=self.asymmetry,
            aod_measured=self.aod,
        )


def gobabeb_air(records: Mapping[str, Any]) -> Air:
    (row,) = records["gobabeb"]
    return Air(
        tuple((w, t) for w, t in row["aod"]),
        row["water_vapour_cm"],
        row["ozone_du"],
        standard_pressure_hpa(row["site_elevation_m"]),
    )


def cabauw_air(records: Mapping[str, Any]) -> Air:
    """The mean of the two points round 10:48 UTC; the ground is taken at sea level."""
    rows = records["cabauw"]
    wavelengths = [w for w, _ in rows[0]["aod"]]
    depths = [np.mean([dict(map(tuple, r["aod"]))[w] for r in rows]) for w in wavelengths]
    return Air(
        tuple(zip(wavelengths, map(float, depths), strict=True)),
        float(np.mean([r["water_vapour_cm"] for r in rows])),
        float(np.mean([r["ozone_du"] for r in rows])),
        standard_pressure_hpa(0.0),
    )


class Model:
    """ORSS with the gas table and the sun that a run would use."""

    def __init__(self) -> None:
        found = find_data()
        if found is None or found.gas.path is None or found.sun.path is None:
            raise SystemExit("step A needs the gas table and the measured sun (orss data get)")
        sun = Path(found.sun.path)
        loader = (
            load_solar_irradiance_netcdf
            if sun.suffix.lower() in (".nc", ".h5")
            else load_solar_irradiance_text
        )
        self.solar = loader(sun)
        self.gas = load_gas_table(found.gas.path)

    def band(
        self,
        response: Any,
        support_nm: tuple[float, float],
        scene: Mapping[str, Any],
        band: str,
        air: Air,
        *,
        ground: float,
        environment: float | Mapping[str, Any] | None = None,
        gases: bool = True,
    ) -> float:
        """The top-of-atmosphere reflectance of one band over a flat ground.

        Args:
            response: the band's spectral response.
            support_nm: where it is not zero, nm.
            scene: the stored sun and view (``stored/*_scene.json``).
            band: the band's name, for its view angles.
            air: the atmosphere.
            ground: the reflectance of the pixel.
            environment: that of its surroundings, one number or a stored spectrum
                (``wavelength_nm``, ``reflectance``); ``None`` is ``ground``.
            gases: ``False`` leaves gas absorption out.
        """
        start = math.floor(support_nm[0]) - 2.0
        grid = SpectralGrid.regular(start, math.ceil(support_nm[1]) + 2.0, 1.0)
        backend = DiscreteOrdinatesBackend(
            self.solar,
            gas_table=self.gas if gases else None,
            water_vapour_cm=air.water_vapour_cm,
            ozone_du=air.ozone_du,
        )
        view = scene["bands"][band]
        geometry = SunViewGeometry(
            solar_zenith_deg=scene["solar_zenith_deg"],
            solar_azimuth_deg=scene["solar_azimuth_deg"],
            view_zenith_deg=view["view_zenith_deg"],
            view_azimuth_deg=view["view_azimuth_deg"],
            earth_sun_distance_au=scene["earth_sun_distance_au"],
        )
        tables = backend.compute(air.state(), geometry, grid)
        nm = grid.wavelength_nm
        pixel = np.full(nm.size, ground)
        mu0 = geometry.cos_solar_zenith
        factors = [b.horizontal_irradiance_factor for b in tables.sky_bases]
        transfer = TransferBlock(
            wavelength_nm=nm,
            k_dir=(pixel * mu0 / math.pi)[None, None, :],
            k_sky=np.stack([pixel * f / math.pi for f in factors])[:, None, None, :],
        )
        around = pixel if environment is None else environment
        if isinstance(around, int | float):
            around = np.full(nm.size, float(around))
        elif isinstance(around, Mapping):
            around = np.interp(nm, around["wavelength_nm"], around["reflectance"])
        radiance = assemble_radiance(
            transfer,
            tables,
            environment=ReflectanceBackground(name="ground", wavelength_nm=nm, reflectance=around),
        ).radiance_w_m2_sr_nm[0, 0]
        means = BandSet([response], grid).apply(
            np.stack([radiance, tables.solar_irradiance_toa_w_m2_nm])
        )
        return float(math.pi * means[0, 0] / (means[1, 0] * mu0))


def measured_response(band: Mapping[str, Any]) -> tuple[TabulatedResponse, tuple[float, float]]:
    """The product's response of a band and where it is not zero."""
    values = np.clip(np.array(band["response"]), 0.0, None)
    wavelength = band["start_nm"] + np.arange(values.size)
    return (
        TabulatedResponse.from_arrays(wavelength, values),
        (float(wavelength[0]), float(wavelength[-1])),
    )


def nominal_response(band: str) -> tuple[SuperGaussianResponse, tuple[float, float]]:
    centre, fwhm = NOMINAL_2B[band]
    response = SuperGaussianResponse(centre, fwhm, order=8)
    low, high = response.support_nm
    return response, (low, high)


def ground_values(ground: Mapping[str, Any], reading: str) -> dict[str, float]:
    """The mast's reflectance per band; B12, beyond the spectrometer, takes B11's (flagged)."""
    bands = ground[reading]["bands"]
    return {b: (bands[b] if bands[b] is not None else bands["B11"])["reflectance"] for b in BANDS}


def simulate_gobabeb(model: Model, say: Any = sys.stdout.write) -> dict[str, Any]:
    scene = read("gobabeb_scene.json")
    ground = json.loads((derived_dir() / "gobabeb_ground.json").read_text("utf-8"))
    air = gobabeb_air(read("air.json"))
    values = ground_values(ground, "stated")
    pointing = ground_values(ground, "pointing")
    records = read("air.json")["gobabeb"][0]
    out: dict[str, Any] = {}
    for band in BANDS:
        response, support = measured_response(scene["bands"][band])

        def run(a: Air = air, rho: float = values[band], *, gases: bool = True,
                response: Any = response, support: tuple[float, float] = support,
                band: str = band) -> float:  # fmt: skip
            return model.band(response, support, scene, band, a, ground=rho, gases=gases)

        nominal, nominal_support = nominal_response(band)
        # one exponent from 440 to 870 nm and the depth at 500 nm, instead of all depths
        alpha = records["angstrom_440_870"]
        depth_500 = dict(air.aod)[min(dict(air.aod), key=lambda w: abs(w - 500))]
        one_law = (
            (440.0, depth_500 * (440 / 500) ** -alpha),
            (870.0, depth_500 * (870 / 500) ** -alpha),
        )
        shifted = tuple((w, t + AOD_STEP) for w, t in air.aod)
        lowered = tuple((w, max(t - AOD_STEP, 1e-3)) for w, t in air.aod)
        out[band] = {
            "simulated": run(),
            "no_gas": run(gases=False),
            "nominal_response": run(response=nominal, support=nominal_support),
            "pointing_ground": run(rho=pointing[band]),
            "one_exponent": run(replace(air, aod=one_law)),
            "perturbed": {
                "ground": [run(rho=values[band] * (1 + GROUND_STEP))],
                "aod": [run(replace(air, aod=shifted)), run(replace(air, aod=lowered))],
                "ssa": [run(replace(air, ssa=SSA + SSA_STEP)),
                        run(replace(air, ssa=SSA - SSA_STEP))],
                "asymmetry": [run(replace(air, asymmetry=ASYMMETRY + G_STEP)),
                              run(replace(air, asymmetry=ASYMMETRY - G_STEP))],
                "water": [run(replace(air, water_vapour_cm=air.water_vapour_cm * (1 + GAS_STEP))),
                          run(replace(air, water_vapour_cm=air.water_vapour_cm * (1 - GAS_STEP)))],
                "ozone": [run(replace(air, ozone_du=air.ozone_du * (1 + GAS_STEP))),
                          run(replace(air, ozone_du=air.ozone_du * (1 - GAS_STEP)))],
                "pressure": [run(replace(air, pressure_hpa=air.pressure_hpa + PRESSURE_STEP_HPA)),
                             run(replace(air, pressure_hpa=air.pressure_hpa - PRESSURE_STEP_HPA))],
            },
        }  # fmt: skip
        say(f"{band} done\n")
    return out


def simulate_dark_water(model: Model) -> dict[str, Any]:
    """A black lake at Utrecht on 2025-06-12: with black and with grass all round."""
    scene, grass = read("utrecht_scene.json"), read("grass.json")
    air = cabauw_air(read("air.json"))
    out = {}
    for band in BANDS:
        response, support = measured_response(scene["bands"][band])
        out[band] = {
            name: model.band(response, support, scene, band, air, ground=0.0, environment=around)
            for name, around in (("black_around", 0.0), ("grass_around", grass))
        }
    return out


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, separators=(",", ":"), allow_nan=False, sort_keys=True) + "\n"
    path.write_bytes(text.encode("utf-8"))
    sys.stdout.write(f"written: {path.name}\n")


def main(arguments: Sequence[str]) -> int:
    model = Model()
    water = simulate_dark_water(model)
    _write(
        DATA / "dark_water_predicted.json",
        {
            "solar": model.solar.label,
            "gas_table_sha256": model.gas.content_sha256,
            "bands": water,
        },
    )
    if "--water-only" in arguments:
        return 0
    _write(
        derived_dir() / "desert_simulation.json",
        {
            "solar": model.solar.label,
            "gas_table_sha256": model.gas.content_sha256,
            "gobabeb": simulate_gobabeb(model),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
