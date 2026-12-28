# Sensor presets

Use a preset from a run as `sensor: {preset: <id>}`; `orss presets` lists them. A preset is an
ordinary [sensor document](specs.md#sensor), so copy one to change it. The names say what each
preset describes. They are built from public information and are not official products of any maker
or operator.

| Id | Bands | GSD at nadir | Spectral responses | DN and noise |
|---|---|---|---|---|
| `sentinel2a_msi`, `sentinel2b_msi`, `sentinel2c_msi` | 13 | 10, 20, 60 m | flat-topped, from published centres and widths | yes, from measured ratios |
| `landsat8_oli` | 9 | 30 m | flat-topped, from published centres and widths | yes, measured noise model |
| `generic_vnir_swir_10nm` | 211 | synthetic | Gaussian | yes, illustrative |
| `wyvern_dragonette_001` to `_005` | 23 or 31 | 5.3 m | Wyvern's published curves | yes, detector assumed |
| `worldview_legion` | 1 pan + 8 | 0.34 and 1.36 m | flat-topped, from published edges | no |
| `safran_seeing230_ident` | 1 pan + 7 | 1.03 and 2.06 m | assumed stand-ins | yes, illustrative |

The first three rows are described in [Spec documents](specs.md#sensor). The rest are below. Each
preset file in `src/orss/instrument/spec/presets/` lists its sources with the date they were read,
and its description repeats what is assumed, so a run's records carry it too.

**Published** means a public page states it. **Derived** means ORSS computed it from published
figures. **Assumed** means nobody published it (or ORSS found no public figure), and the value is a
stand-in to replace when a better one is known.

## Noise and digital numbers of Sentinel-2 and Landsat 8

These presets have no aperture. Their noise is stated as published: a signal-to-noise ratio per
band at a reference radiance. Ask a run for `outputs: [..., dn]`; `summary.json` gives, under
`digital_numbers`, what turns a number back into radiance. Radiance and reflectance stay free of
noise.

| | Sentinel-2A, B, C | Landsat 8 |
|---|---|---|
| Ratio | measured on the sun diffuser, 2025 ([ESA's Data Quality Report](https://sentiwiki.copernicus.eu/__attachments/a_67acc35e81cca6b7f0489e5f5cf0afa94f1f0ba1d81b843ba3b3418a33887767/S2-OMPC.CS.DQR.001.09-2026-i128r0-MSI-L1C-DQR-October-2026.pdf), October 2026, Table 8) | measured in orbit ([Morfitt et al. 2015](https://doi.org/10.3390/rs70202208), Table 4) |
| Shot and fixed noise | from the published dark noise (0.03 to 0.13 in VNIR, 0.6 to 1 in SWIR); **assumed** a third for B1, B9 and B10 | measured (their Table 3) |
| Digital numbers | Level-1C: reflectance x 10000 + 1000, 16 bits | Level-1: reflectance without the sun angle = 0.00002 DN − 0.1, 16 bits |
| 0 and 65535 | no data, saturated | no data, saturated |

The instruments digitise with 12 bits; the numbers above are those of the delivered products. The
reflectance uses ORSS's own solar irradiance, so a number differs from a real product's by the
ratio of the two irradiances. No striping and no fixed pattern. How the split of shot and fixed
noise was found is in [the instrument note](../science/physics/instrument.md), section 3d.

Three things to know:

- **Pixel size.** A ratio belongs to a pixel size. Landsat's panchromatic ratio (148) is for 15 m
  pixels; the image has 30 m ones, so it is drawn with 296.
- **No resampling.** The noise is the instrument's. A delivered Level-1 product is resampled, which
  lowers its noise (Landsat 8: by a factor of 0.8, Morfitt et al. 2015, equation 2).
- **No detector saturation.** A number saturates only at 65535. The real Sentinel-2 detectors stop
  at ESA's Lmax ([S2 Mission](https://sentiwiki.copernicus.eu/web/s2-mission), W m⁻² sr⁻¹ µm⁻¹):
  B1 588, B2 615, B3 559, B4 484, B5 450, B6 413, B7 387, B8 and B8A 308, B9 233, B10 45,
  B11 70, B12 25. ORSS does not clip there.

A sensor of your own takes the same statement:

```yaml
noise:
  type: signal_to_noise
  fixed_share: 0.333              # of the noise variance at the reference radiance
  bands:
    b04: {reference_radiance_w_m2_sr_nm: 0.108, snr: 219, pixel_size_m: 10}   # one per band
  digital_numbers: {type: toa_reflectance, bit_depth: 16, dn_per_unit_reflectance: 10000, offset_dn: 1000}
# no optics.aperture_diameter_mm; "noise: none" or no noise: digital numbers need an aperture
```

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
| Aperture | assumed | 95 mm (a size that fits a 6U satellite, as 001 to 003 are; 004 and 005 are not 6U) |
| Integration time | derived from the two assumptions below | 3.169, 2.562, 3.368, 7.999, 4.943 ms |
| Reference radiance for that SNR | assumed | 0.1 W m⁻² sr⁻¹ nm⁻¹, flat |
| QE 0.7, transmission 0.9, full well 100 000 e⁻, read noise 10 e⁻, dark 10 e⁻/s | assumed | ORSS generic values |
| Blur, FWHM | published for one satellite, applied to all (read in a search excerpt) | 2.8 pixels: `parts`, `gaussian_px: 1.15` beside the pixel |

The integration time is fitted so that the mean band SNR at the reference radiance equals the
published mean. It stands for delay-and-integrate lines and binning. Only the mean is matched:
per band the model gives 65 to 115 for 001 (Wyvern: 55 to 108), 65 to 129 for 002 (72 to 117),
73 to 144 for 003 (80 to 128), 112 to 216 for 004 (148 to 179) and 90 to 175 for 005 (125 to 147).

**Blur.** NASA CSDA's
[VH-RODA 2025 slides](https://earth.esa.int/eogateway/documents/d/earth-online/08_2_vh-roda-2025-a-semple),
seen only as a search excerpt (2026-12-22), give a FWHM of 2.8 pixels for Dragonette-3 at 869 nm and
2.8 to 5.5 pixels over the Wyvern data they looked at. All five presets use 2.8, in every band. That is
a very soft picture (system MTF at Nyquist about 0.001). To change it, copy the preset (the file in
`src/orss/instrument/spec/presets/`, `GET /api/v1/presets/sensor/<id>`, or MCP `describe_preset` with
`full`) into your own sensor document, edit `optics.blur` and give the run `sensor: {path: ...}`:

```yaml
optics:
  aperture_diameter_mm: 95
  blur: {type: parts, gaussian_px: 2.3}          # softer: about 5.5 pixels FWHM
  # or: blur: {type: mtf_at_nyquist, across_track: 0.2, along_track: 0.2}   # sharper
  # or: leave blur out: the pixel footprint only
```

**Public figures that conflict.** NASA's vendor page gives a signal-to-noise ratio of 60:1 where
Wyvern's guide gives 91 to 165, and some older guides give 12 bits where the current one gives 10;
the presets follow Wyvern's current guide.

**The curves and the guide disagree on width.** The guide's
[band table](https://guide.wyvern.space/data-product-guide/technical-specifications/spectral-bands/)
gives 20 to 32 nm for 001 and 16 to 31 nm for the others. The curves give 12 to 24 nm for 001 and 17
to 32 nm for the others (within 2.5 nm of the guide). ORSS uses the curves. Centres agree within
1.5 nm.

**Storage.** A preset keeps the points needed for linear interpolation to reproduce every published
sample within 5e-6 of the peak (17 to 34 kB a satellite, against about 5 kB for a Sentinel-2
preset). The curves have a floor of about 1e-4 across the whole range in some satellites (about
0.4 % of the integral of a band on 003). It is kept, because a red band over vegetation collects
near-infrared light through it. A run's derived grid may leave out up to 0.1 % of a band's integral,
in the outermost part of this floor. Regenerate with `scripts/wyvern_presets.py`;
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
| Panchromatic MTF at Nyquist | published, **design requirement, not measured in orbit** | 9 to 10 % (geometric mean); preset 0.095 |
| Multispectral MTF at Nyquist | derived by ORSS | 0.57 (see below) |
| Aperture | published, not exact | "slightly below 1 m" (1.1 m on earlier WorldView satellites); not set, so no DN |
| Detector, noise | not used | no noise is modelled: eoPortal quotes an SNR requirement of about 120 but no radiance for it |

The MTF and aperture are from [eoPortal's archived page](https://www.eoportal.org/ftp/satellite-missions/w/WorldviewLegion_111021/WorldviewLegion.html)
and the [SmallSat paper SSC20-I-05](https://digitalcommons.usu.edu/cgi/viewcontent.cgi?article=4709&context=smallsat),
read as search excerpts (2026-12-22).

**The multispectral MTF** is not published. ORSS takes what the panchromatic requirement leaves after
its square pixel (0.095 / 0.637 = 0.149) to be a Gaussian blur of the same size on the ground, and
asks what it does at the multispectral Nyquist frequency, 4 times lower: 0.637 × 0.149^(1/16) = 0.57.
It assumes a Gaussian and ignores motion and each band's wavelength, so real images are probably
less sharp.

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
| Bands | published | blue, green, red, NIR, three red edge, and panchromatic 500–750 nm; 450–900 nm in all |
| Centres and widths of the seven | **assumed** | Sentinel-2A's B02–B07 and B8A as stand-ins |
| Response shape | assumed | order-8 super-Gaussian; **not measured** |
| Multispectral binning | published | 2 × 2 (2.06 m) |
| TDI stages | published | up to 32 per band, 96 in all (red 12) |
| Integration time | derived from an assumption | 1.75 ms: 12 lines of 1.03 m at 7.06 km/s for every band, so eight bands use 96 |
| Panchromatic MTF at Nyquist | published, as quoted in search excerpts of SSC25-VII-02, not read in the document | 0.11 across track, 0.07 along |
| Multispectral MTF at Nyquist | assumed | 0.2 |
| Bit depth, full well, QE, read and dark noise, transmission | assumed | 12, 200 000 e⁻, 0.7, 10 e⁻, 10 e⁻/s, 0.9 |

The paper states that the panchromatic MTF is required to exceed 0.05. A 230 mm aperture and a
3.2 µm pixel cannot do better than about 0.145 at 625 nm.

**Signal to noise, published beside the model.** Published (excerpts): above 20 at
15 W m⁻² sr⁻¹ µm⁻¹ and above 70 at 100, the bands not named. The model, at those flat radiances, with
the 2 × 2 binning collecting 4 times the light:

| Radiance (W m⁻² sr⁻¹ µm⁻¹) | Published | pan | blue | green | red | red edge 1, 2, 3 | NIR |
|---|---|---|---|---|---|---|---|
| 15 | > 20 | 45 | 40 | 30 | 31 | 20, 19, 25 | 28 |
| 100 | > 70 | 122 | 110 | 85 | 88 | 62, 59, 74 | 80 |

The first two red-edge bands fall short at the higher radiance. The detector is assumed, so nothing
was tuned to the published numbers, and the preset's digital numbers and noise say little about the
instrument. The optional 0.70 m super-resolution mode is not modelled.
