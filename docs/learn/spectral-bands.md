# Spectral bands

**At the end:** you know what a band is and why two sensors give different numbers for one lawn.

Why do two satellites give different numbers for the same grass?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/learn/bands-dark.svg">
  <img src="../images/learn/bands-light.svg" alt="The measured reflectance of a lawn from 400 to 1000 nanometres, three times, under the bands of Sentinel-2A, WorldView Legion and Dragonette-004. The grass is dark in visible light and rises steeply near 700 nanometres. Sentinel-2A and Legion have a few bands, some wide; Dragonette has many narrow ones, which follow the steep rise. Each dot is the mean of the grass over one band.">
</picture>

One measured lawn, three times. Each hill is a [band](glossary.md#band) of a sensor. Each dot is what that band records.

<sub>Grass spectrum: P. E. Dennison and M. E. Gardner (EcoSIS), ODC-By 1.0.</sub>

## What a band is

A camera does not record a full spectrum. It records a few bands. A band collects the light of a range of wavelengths and gives one number for it.

Think of a coloured glass filter in front of the camera. It passes some colours well, some a little, and others not at all. The hill in the figure draws this: its height says how much of each colour the band counts. The result is an average of the grass over the hill, weighted by that height. In formula:

```
value = sum of (hill × grass) / sum of hill
```

A band has a centre and a width. The usual width is the [FWHM](glossary.md#fwhm): the width of the hill at half its height.

## What to see

Look at the steep rise of the grass near 700 nm.

- **Sentinel-2A** has 10 bands between 400 and 1000 nm, in the figure's top panel. Some are wide: one near 830 nm covers much of the high shelf.
- **WorldView Legion** has 8 bands there (middle panel). Its sharp colour image uses a wide [panchromatic](glossary.md#panchromatic) band too, which is left out of the drawing.
- **Dragonette-004** has 31 narrow bands (bottom panel). Its dots trace the shape of the rise.

Two sensors have different hills, so they average different parts of the same grass. Their numbers differ, and both are right. This matters when you compare images, or compute an index such as the difference of near-infrared and red.

Wide bands collect more light, so their numbers are steadier. Narrow bands show more detail and are noisier. Each camera makes that trade.

Some cameras cover only visible and near-infrared light, called [VNIR](glossary.md#vnir). Others also reach the [short-wave infrared](glossary.md#swir), where minerals and dryness show.

## Try it

In the Studio, open the **Set up** stage of the car park example. Under **Sensor**, choose **Sentinel-2A** and look at the marks under **Bands**. Then choose **Drone camera** and compare them.

**Next:** [Haze and gas](haze-and-gas.md)
