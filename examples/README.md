# Example spec documents

Valid, tested examples of every ORSS spec document. Each file is loaded and validated by
`tests/services/specs/test_examples.py`, and each run is loaded together with everything it
references and checked across documents. See [docs/guides/specs.md](../docs/guides/specs.md) for the format.

| Run | Scene | Sensor | Atmosphere |
|---|---|---|---|
| [`flat_site_sentinel2.run.yaml`](flat_site_sentinel2.run.yaml) | [`scenes/flat_site.yaml`](scenes/flat_site.yaml) | preset `sentinel2a_msi` | preset `midlatitude_summer_clear` |
| [`vehicles_uav.run.yaml`](vehicles_uav.run.yaml) | [`scenes/vehicles.yaml`](scenes/vehicles.yaml) | [`sensors/uav_multispectral.yaml`](sensors/uav_multispectral.yaml) | [`atmospheres/hazy_urban.yaml`](atmospheres/hazy_urban.yaml) |
| [`field_spectrometer.run.yaml`](field_spectrometer.run.yaml) | [`scenes/geolocated_field.yaml`](scenes/geolocated_field.yaml) | [`sensors/airborne_spectrometer.yaml`](sensors/airborne_spectrometer.yaml) | [`atmospheres/high_altitude_site.yaml`](atmospheres/high_altitude_site.yaml) |
| [`orchard.run.yaml`](orchard.run.yaml) | [`scenes/orchard.yaml`](scenes/orchard.yaml) (trees in rows around a shed) | [`sensors/uav_multispectral.yaml`](sensors/uav_multispectral.yaml) | preset `midlatitude_summer_clear` |
| [`pool.run.yaml`](pool.run.yaml) | [`scenes/pool.yaml`](scenes/pool.yaml) (water over sand, 1, 3 and 10 m deep) | [`sensors/uav_multispectral.yaml`](sensors/uav_multispectral.yaml) | preset `midlatitude_summer_clear` |
| [`car_park.run.yaml`](car_park.run.yaml) | [`scenes/car_park.yaml`](scenes/car_park.yaml) (200 vehicles of the 3D model library in rows; fetch them once, see below) | [`sensors/uav_multispectral.yaml`](sensors/uav_multispectral.yaml) | preset `midlatitude_summer_clear` |
| [`car_park_demo.run.yaml`](car_park_demo.run.yaml) | [`scenes/car_park_demo.yaml`](scenes/car_park_demo.yaml) (the car park with measured ground, wall and roof spectra; illustrative paints; needs the starter spectra) | [`sensors/uav_multispectral.yaml`](sensors/uav_multispectral.yaml) | preset `midlatitude_summer_clear` |

What each run needs (`orss run examples/<name>.run.yaml`; see [docs/guides/running.md](../docs/guides/running.md)):

| Run | Needs |
|---|---|
| `flat_site_sentinel2`, `vehicles_uav`, `pool` | nothing |
| `car_park_demo`, `field_spectrometer`, `orchard` | the starter pack's spectra: `orss data get` fetches them ([or make a pack](../docs/guides/running.md#material-packs)) |

`car_park` also needs its 3D models once:
`orss data get models --scene examples/scenes/car_park.yaml` says what and how large, asks, and
puts them beside the scene. It needs no spectral library.

Also: [`sensors/satellite_30m.yaml`](sensors/satellite_30m.yaml) (a camera given by GSD and swath,
viewing off nadir), [`sensors/aerial_rgbn.yaml`](sensors/aerial_rgbn.yaml) (used by the
OpenStreetMap and terrain guides) and [`atmospheres/clear_continental.yaml`](atmospheres/clear_continental.yaml).

`flat_site_sentinel2.run.yaml` omits `spectral_grid`, so it is derived from the sensor's bands.
The Sentinel-2, Landsat 8 and WorldView Legion presets have no aperture, so they cannot make digital
numbers; `vehicles_uav.run.yaml`, whose sensor has one, asks for `dn`. The Dragonette, SEEING 230
and generic presets have an aperture too.

Paths in a run are relative to the run file; paths in a scene (mesh files) are relative to the
scene file. Paths may not contain `..`, so runs sit above the documents they reference.

The tabulated reflectances in these scenes are smooth illustrative curves, not measurements.
The spectral-library ids in `geolocated_field.yaml` are two soils of the starter pack.
The mesh `scenes/meshes/shed.obj` was written for these examples.
