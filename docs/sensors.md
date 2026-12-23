# Sensor presets

Use a preset from a run as `sensor: {preset: <id>}`; `orss presets` lists them. A preset is an
ordinary [sensor document](specs.md#sensor), so copy one to change it. The names say what each
preset describes. ORSS is not affiliated with or endorsed by any maker or operator.

| Id | Bands | GSD at nadir | Spectral responses | DN and noise |
|---|---|---|---|---|
| `sentinel2a_msi`, `sentinel2b_msi`, `sentinel2c_msi` | 13 | 10, 20, 60 m | flat-topped, from published centres and widths | no |
| `landsat8_oli` | 9 | 30 m | flat-topped, from published centres and widths | no |
| `generic_vnir_swir_10nm` | 211 | synthetic | Gaussian | yes, illustrative |
| `wyvern_dragonette_001` to `_005` | 23 or 31 | 5.3 m | Wyvern's published curves | yes, detector assumed |
| `worldview_legion` | 1 pan + 8 | 0.34 and 1.36 m | flat-topped, from published edges | no |
| `safran_seeing230_ident` | 1 pan + 7 | 1.03 and 2.06 m | assumed stand-ins | yes, illustrative |

The first three rows are described in [specs.md](specs.md#sensor). The rest are below. Each
preset file in `src/orss/instrument/spec/presets/` lists its sources with the date they were read,
and its description repeats what is assumed, so a run's records carry it too.

**Published** means a public page states it. **Derived** means ORSS computed it from published
figures. **Assumed** means nobody published it (or ORSS found no public figure), and the value is a
stand-in to replace when a better one is known.

## Wyvern Dragonette

One preset per satellite. Sources, all read 2026-12-22: the
[response curves](https://github.com/Nrevyw/wyvern-public-resources/tree/e79690fc187b7437b081a7621556fb8dadb2bd66/relative-spectral-responses)
(MIT, Copyright (c) 2024 Wyvern; the licence is shipped as `presets/WYVERN-LICENSE.txt`), the
[product specifications](https://guide.wyvern.space/data-product-guide/technical-specifications/product-specifications/),
the [orbit altitudes](https://guide.wyvern.space/data-product-guide/technical-specifications/dragonette-constellation/)
and the
[signal-to-noise file](https://github.com/Nrevyw/wyvern-public-resources/blob/e79690fc187b7437b081a7621556fb8dadb2bd66/signal-to-noise/snr_mean_std.csv).

| Figure | Status | Value |
|---|---|---|
| Spectral responses | published | per satellite, every 1 nm, 400 to 1000 nm, peak 1; Wyvern calls them **theoretical** |
| Band centre and width | derived | half-maximum midpoint and width of each curve |
| GSD, swath, bit depth | published | 5.3 m, 20 km, 10 bits |
| Altitude (epoch 2026-09-01) | published | 524.7, 500.2, 514.6, 533.5, 516.0 km for 001 to 005 |
| Mean SNR over all bands | published | 91, 97, 109, 165, 133 (estimated from images, at no stated radiance) |
| Aperture | assumed | 95 mm (a size that fits a 6U satellite) |
| Integration time | derived from the two assumptions below | 3.169, 2.562, 3.368, 7.999, 4.943 ms |
| Reference radiance for that SNR | assumed | 0.1 W m⁻² sr⁻¹ nm⁻¹, flat |
| QE 0.7, transmission 0.9, full well 100 000 e⁻, read noise 10 e⁻, dark 10 e⁻/s | assumed | ORSS generic values |
| Blur | assumed | MTF 0.2 at Nyquist; plausible 0.15 to 0.3 (the Sentinel-2 requirement, another instrument) |

The integration time is fitted so that the mean band SNR at the reference radiance equals the
published mean. It stands for delay-and-integrate lines and binning. Only the mean is matched:
per band the model gives 65 to 115 for 001 (Wyvern: 55 to 108), 65 to 129 for 002 (72 to 117),
73 to 144 for 003 (80 to 128), 112 to 216 for 004 (148 to 179) and 90 to 175 for 005 (125 to 147).

**The curves and the guide disagree on width.** The guide's
[band table](https://guide.wyvern.space/data-product-guide/technical-specifications/spectral-bands/)
gives 20 to 32 nm for 001 and 16 to 31 nm for the others. The curves give 12 to 24 nm for 001 and 17
to 32 nm for the others (within 2.5 nm of the guide). ORSS uses the curves. Centres agree within
1.5 nm.

**Storage.** A preset keeps the points needed for linear interpolation to reproduce every published
sample within 5e-6 of the peak (17 to 33 kB a satellite, against about 5 kB for a Sentinel-2
preset). The curves have a floor of about 1e-4 across the whole range in some satellites (about
0.4 % of the integral of a band on 003). It is kept, because a red band over vegetation collects
near-infrared light through it. Regenerate with `scripts/wyvern_presets.py`;
`ORSS_WYVERN_RSR_DIR=<dir> pytest tests/instrument/spec/test_public_presets.py` compares the presets
with the files.

## WorldView Legion

Sources, read 2026-12-22: [ESA Earth Online](https://earth.esa.int/eogateway/missions/worldview-legion)
and [NASA CSDA](https://science.nasa.gov/earth-science/csda/vendor-vantor/).

| Figure | Status | Value |
|---|---|---|
| Band edges (nm) | published | pan 450–800; 400–450, 450–510, 510–580, 585–625, 630–690, 695–715, 730–750, 770–895 |
| Response shape | assumed | order-8 super-Gaussian, half maximum at the edges; **not measured** |
| GSD at nadir | published | 0.34 m pan, 1.36 m multispectral |
| Swath, altitude | published | 10 km, 518 km (sun-synchronous and mid-inclination) |
| Bit depth | published, disputed | 11 (NASA); some resellers say 14 |
| Aperture, detector, noise, MTF | not found | no aperture, so no DN; MTF 0.2 assumed |

No open Legion response table was found.

## Safran SEEING 230 Ident

This is Safran Reosc's SEEING 230 Ident, an all-mirror (Korsch) imager for small satellites. Its
pages refuse automated reading (HTTP 403), so the figures marked published were read from **web
search excerpts** of Safran's datasheet and product pages and of a SmallSat conference paper
(2026-12-22). Check them against the documents before relying on them.

| Figure | Status | Value |
|---|---|---|
| Entrance pupil, focal length | published | 230 mm, 1550 mm (f/6.7) |
| Panchromatic pixel, GSD | published | 3.2 µm, 1.03 m at 500 km (the two agree: 1.032 m) |
| Swath | published, two figures | 9.6 km; another sheet 9 × 6 km |
| Bands | published | 7 multispectral + panchromatic, 450–900 nm, pan 500–750 nm; red-edge bands among them |
| Which seven bands, their centres and widths | **assumed** | blue, green, red, three red edge, NIR, with Sentinel-2A's B02–B07 and B8A as stand-ins |
| Response shape | assumed | order-8 super-Gaussian; **not measured** |
| Multispectral binning | published that there is; factor assumed | 2 × 2 (2.06 m) |
| Integration time | assumed | 4.67 ms (32 lines of 1.03 m at 7.06 km/s) |
| Bit depth, full well, QE, read and dark noise, transmission | assumed | 12, 200 000 e⁻, 0.7, 10 e⁻, 10 e⁻/s, 0.9 |
| MTF | assumed | 0.2 at Nyquist, plausible 0.15 to 0.3 |

The optional 0.70 m super-resolution mode is not modelled. Digital numbers and noise from this
preset say nothing about the instrument's performance.
