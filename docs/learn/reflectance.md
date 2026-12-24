# Reflectance spectra

**At the end:** you know why grass, asphalt, green plastic and water look different to a sensor, and where ORSS gets its spectra.

How can a sensor tell grass from something else that is green?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/learn/spectra-dark.svg">
  <img src="../images/learn/spectra-light.svg" alt="The share of light given back from 400 to 2500 nanometres by grass, old asphalt, a green plastic sheet and clear water 1 metre deep over sand. In visible light grass and the green sheet both have a small bump near 550 nanometres. Past 700 nanometres they differ: grass rises to a high shelf and dips near 1450 and 1900, the sheet has sharp dips of its own. Asphalt is low and smooth. Water over sand is bright in blue and green and falls to almost nothing past 800 nanometres.">
</picture>

The share of light given back, [wavelength](glossary.md#wavelength) by wavelength. The grey strip marks what human eyes see.

<sub>Grass, asphalt, sheet and sand: USGS Spectral Library 7, public domain. Water computed by ORSS; below 700 nm its absorption is a rough stand-in, not a measurement.</sub>

## What you are looking at

A [spectrum](glossary.md#spectrum) is one value for every colour, also for colours we cannot see. A colour is named by its wavelength. The horizontal axis goes from violet at 400 nm to the invisible infrared.

Look at the grey strip first. There, grass and the green plastic sheet both have a small bump in green light. Your eye sees two green things.

Now look to the right of the strip.

- **Grass** climbs steeply just past red light and stays high. Leaves scatter near-infrared light inside their cells, and their pigments do not absorb it. The dips further right are water inside the leaf.
- **The plastic sheet** also climbs, then drops into its own sharp dips. Its chemistry is not a leaf's.
- **Old asphalt** is dark and nearly smooth. It has no sharp features.
- **Water over sand** is bright in blue and green, because the sand shows through. Past red light the water absorbs almost everything. You would see black.

A sensor that records only red, green and blue cannot separate the sheet from grass well. A sensor that also records the infrared can.

## Where the spectra come from

ORSS uses measured spectra from [OpenSpecLib](https://github.com/null-jones/openspeclib), a collection of public spectral libraries. Each one records its source and licence. A scene can name one spectrum, or a class such as `pavement.asphalt_aged`; then ORSS draws one spectrum of the class using the run's [seed](glossary.md#seed). The same seed gives the same choice.

The water curve is different: ORSS computes it. Below 700 nm the absorption of its built-in water is a rough stand-in, not a measurement, so treat the blue and green part as an illustration ([water](../science/physics/water.md)).

Most surfaces in an ORSS scene are matt: they look the same from all sides. Glass and bare metal are the exceptions ([running](../guides/running.md#limits)). The [albedo](glossary.md#albedo) of a surface is its reflectance averaged over colours. It says how bright it is, not what it is.

## Try it

In the Studio, simulate the car park example. On the **Look** stage, choose **Reflectance** under the picture, then click the grass, the asphalt and a car. Compare the three curves.

**Next:** [Spectral bands](spectral-bands.md)
