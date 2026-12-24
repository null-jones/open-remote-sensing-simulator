# Which sensor, pixel size and quality do I need?

**At the end:** you have picked a sensor, a pixel size and a quality for your picture, and know about how long it takes.

Start from the thing you want to see.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/learn/see-what-dark.svg">
  <img src="../images/learn/see-what-light.svg" alt="Bars show how long a painted line, a car, a lorry, a house and a small field are. Below them dots show the pixel size of five sensors on the same scale: from about a third of a metre for WorldView Legion's sharpest band to 60 metres for Sentinel-2's coarsest bands. A car is longer than the finest pixels and shorter than those of Sentinel-2.">
</picture>

Above, how long things are. Below, the side of one pixel of each ready-made satellite sensor. A sensor with two dots has bands of two pixel sizes.

<sub>Model sizes are those of the library's models. The field is a round 50 m.</sub>

## Pick a pixel size

To recognise a thing, give it several pixels along its length. With one pixel or two you can tell that something is there, but not what. This is a rule of thumb, not a test result. [Pixel size](../learn/pixels.md) shows why.

| To see | Sensor and pixel size | Minutes: Quick, Full |
|---|---|---|
| a car | `worldview_legion`: 1.36 m in colour, 0.34 m in grey | 0.9, 1.7 |
| a tree | `worldview_legion`: the same | 0.3, 1.2 |
| a field | `sentinel2a_msi`: 10 to 60 m | 1.0, 1.2 |
| a ship | `sentinel2a_msi`: 10 to 60 m | 0.6, 1.2 |
| a swimming pool | `worldview_legion`: 1.36 m | 0.2, 0.6 |

Use Full quality for any of them. For a field, Quick is often enough.

For a painted line you need pixels of about 0.1 m or less: the drone camera of the examples.

## How long does it take?

The table above says it for five things. The times were measured with `orss run`, with and without `--preview`, once each, on an Apple M2 computer (8 cores) that was also doing other work. The optional Rust core, which makes runs about 1.2 times faster, was not installed. The scenes: a car park of 24 bays, the orchard example, a lawn, a container terminal and the pool example. A ready-made sensor covers 256 × 256 pixels here. Your computer and your scene will differ. A first run also loads data.

The bands matter too. Ask which colours you need: [spectral bands](../learn/spectral-bands.md). To use a sensor, write `sensor: {preset: sentinel2a_msi}` in the run file, or choose it in the Studio. [Sensor presets](sensors.md) says what each preset assumes.

A preset camera covers a square of 256 pixels, not the whole swath of the satellite. So finer pixels mean less ground. Its file can be copied and changed.

## Quick or Full

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/learn/quick-full-dark.svg">
  <img src="../images/learn/quick-full-light.svg" alt="The same part of a simulated car park twice. The Quick picture is coarser and grainier. The Full picture is sharper and smoother. Under each is the time it took.">
</picture>

The same car park, the same corner, at the two qualities. The times are of one run each on an Apple M2 computer that was busy with other work.

<sub>3D models: Comrade1280, Daniel Zhabotinsky and Sebastian ramirez muñoz, CC BY 4.0, changed; others CC0.</sub>

[Quick](../learn/glossary.md#quick-and-full) makes a rougher picture: at most 320 pixels a side, with 8 [samples](../learn/glossary.md#samples-per-pixel) per pixel and coarser steps of colour. Full uses the sensor's own pixels and the samples of the run. For a camera of more than 320 pixels, Quick is also smaller.

Use Quick to check that the scene is right. Use Full for any number you want to keep.

## Try it

Run `orss run examples/flat_site_sentinel2.run.yaml --preview`, then without `--preview`. Compare the two pictures and the two times.

**Next:** [From sunlight to a number](../learn/sunlight-to-number.md)
