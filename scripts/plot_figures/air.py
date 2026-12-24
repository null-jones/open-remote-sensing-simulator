"""What the air takes from the light and what it adds."""

from __future__ import annotations

from typing import Any

from plot_figures._frame import DASHED, SMALL, Canvas, Figure, Panel, Theme, rounded

SUN_ZENITH_DEG = 30.0
PRESETS = (("clear", "midlatitude_summer_clear"), ("hazy", "midlatitude_summer_hazy"))
GASES = (("oxygen", 720, (762,)), ("water vapour", 1410, (940, 1130, 1380, 1880)))
"""Name, where it is written, and the bands it stands for, nm."""


def compute() -> dict[str, Any]:
    import numpy as np

    from orss.core import SpectralGrid
    from orss.services.atmosphere import resolve_atmosphere
    from orss.services.find_data import use_data
    from orss.services.solar import open_solar
    from orss.services.specs.acquisition import EffectiveAcquisition
    from orss.services.specs.presets import load_preset

    use_data()
    grid = SpectralGrid.regular(400.0, 2500.0, 5.0)
    above = EffectiveAcquisition(
        time_utc=None,
        solar_zenith_deg=SUN_ZENITH_DEG,
        solar_azimuth_deg=180.0,
        earth_sun_distance_au=1.0,
        place=None,
        view_zenith_deg=0.0,
        view_azimuth_deg=0.0,
        sensor_altitude_m=786_000.0,
        scene_centre_offset_m=(0.0, 0.0),
    )
    out: dict[str, Any] = {"sun_zenith_deg": SUN_ZENITH_DEG, "wavelength_nm": grid.wavelength_nm}
    for name, preset in PRESETS:
        setup = resolve_atmosphere(
            load_preset("atmosphere", preset),
            acquisition=above,
            solar_1au=open_solar().spectrum,
            grid=grid,
        )
        if setup.gas_table is None:
            raise SystemExit("air: the gas table is needed (orss data get)")
        tables = setup.compute_tables()
        sun = tables.solar_irradiance_toa_w_m2_nm
        flat = sun * np.cos(np.radians(SUN_ZENITH_DEG))
        out[name] = {
            "preset": preset,
            # down to the ground and up to the sensor without being scattered or absorbed
            "straight_through": tables.two_way_direct_w_m2_nm / sun,
            # the air's own light, as the reflectance a surface would need to look as bright
            "added_reflectance": np.pi * tables.path_radiance_w_m2_sr_nm / flat,
        }
    return rounded(out)


def draw(data: dict[str, Any], theme: Theme) -> Canvas:
    canvas = Canvas(theme, height=526)
    after = canvas.key(48, 26, "clear air", theme.series[1])
    canvas.key(after, 26, "hazy air", theme.series[0], dash=DASHED)
    nm = data["wavelength_nm"]
    ticks = (400, 1000, 1500, 2000, 2500)
    taken = Panel(canvas, 48, 104, 450, 272, (400, 2500), (0.0, 1.0))
    taken.axes(ticks, [(v / 4, f"{25 * v}%") for v in range(5)], x_labels=False)
    added = Panel(canvas, 48, 340, 450, 470, (400, 2500), (0.0, 0.16))
    added.axes(
        ticks,
        ((0.0, "0%"), (0.05, "5%"), (0.1, "10%"), (0.15, "15%")),
        x_title="wavelength, nanometres",
    )
    for name, colour, dash in (("hazy", theme.series[0], DASHED), ("clear", theme.series[1], None)):
        for panel, key in ((taken, "straight_through"), (added, "added_reflectance")):
            canvas.line(panel.points(nm, data[name][key]), colour, dash=dash)
    canvas.text(48, 62, "Light that passes straight down and up", bold=True)
    for gas, place, bands_nm in GASES:
        canvas.text(taken.x(place), 86, gas, size=SMALL, anchor="middle", muted=True)
        for band_nm in bands_nm:
            at = taken.x(band_nm)
            canvas.area([(at - 4, 92), (at + 4, 92), (at, 99)], theme.muted, opacity=1)
    added.heading("Light the air adds", "as reflectance")
    return canvas


FIGURE = Figure(
    name="air",
    page="learn/haze-and-gas.md",
    question="What does the air do to the light on its way to a satellite?",
    alt=(
        "Two charts from 400 to 2500 nanometres, each for clear and for hazy air. Above, the share "
        "of light that passes straight down and up again: about 60 percent of green light in clear "
        "air and 25 percent in hazy air, more at longer wavelengths, and almost nothing in the "
        "water vapour bands near 1400 and 1900 nanometres. Below, the light the air adds, as "
        "reflectance: about 14 percent at 400 nanometres, falling to about 1 percent at 900."
    ),
    credit="Sun: TSIS-1 HSRS (LASP), CC BY 4.0. Gases: calculated by ORSS from HITRAN.",
    compute=compute,
    draw=draw,
)
