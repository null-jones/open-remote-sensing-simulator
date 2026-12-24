# From sunlight to a number

**At the end:** you know how light becomes the number in a pixel, and what radiance and reflectance are.

A picture from a satellite is a table of numbers. Where does one of them come from?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/learn/light-path-dark.svg">
  <img src="../images/learn/light-path-light.svg" alt="A drawing from top to bottom, for one red band over grass, with a number at each step. The sun gives about 1.5 watts per square metre per nanometre above the air; less reaches the ground. The grass reflects a few percent of it. On the way up the air takes some and adds light of its own. A camera on a satellite turns what arrives into electrons, and the electrons into a whole number from 0 to 1023.">
</picture>

The six steps for one red [band](glossary.md#band) over grass. All numbers were computed by ORSS for London at 10:30 UTC on 21 June in clear air.

<sub>Grass spectrum: USGS Spectral Library 7, public domain. Sun: TSIS-1 HSRS (LASP), CC BY 4.0. Camera: an example camera that is made up: 100 mm aperture, 5 ms exposure, 5 m pixels at 500 km, 10 bits.</sub>

## Follow the light

Read the drawing from the top.

1. The sun lights the Earth. Above the air, each square metre that faces the sun gets the amount shown at step 1. This is [irradiance](glossary.md#irradiance): light arriving on a surface.
2. The air lets most of it through and scatters some. Less reaches flat ground, partly because the ground is not turned straight at the sun (step 2).
3. Grass absorbs most red light and sends the rest back. The share it sends back is its [reflectance](glossary.md#reflectance). Step 3 shows it in percent. Plants use red light to grow, so this share is small. The number below it is the light that leaves the grass in one direction.
4. On the way up, the air takes some of the light again. It also adds light of its own, which never touched the grass. The sum arrives at the satellite (step 4).
5. The camera collects that light through an opening, its [aperture](glossary.md#aperture). The light frees electrons in the sensor. Step 5 counts them.
6. The camera turns the count into a whole number, the [digital number](glossary.md#digital-number). Step 6 shows it. This is what a raw image file holds.

All steps use one band, a narrow range of colours: the red band of a camera, around 665 [nanometres](glossary.md#nanometre) (nm). The camera in the drawing is made up, with round values: a 100 mm opening, a 5 ms exposure and 5 m pixels seen from 500 km. ORSS has [ready-made sensors](../guides/sensors.md), called [presets](glossary.md#preset), for real ones.

## Two words that matter

[Radiance](glossary.md#radiance) is the light that travels in one direction, towards your eye or a camera. Its unit is watts per square metre, per steradian, per nanometre. A steradian measures a cone of directions. The "per nanometre" says how much light there is in each step of colour.

Reflectance is a share, from 0 to 1. It belongs to the surface, not to the day.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/learn/radiance-reflectance-dark.svg">
  <img src="../images/learn/radiance-reflectance-light.svg" alt="Two charts from 400 to 2500 nanometres for the same grass. Above, the light reaching a satellite at 10:30 and at 17:00: the same shape, with the evening curve much lower. Below, the share of light the grass reflects: one curve, because it does not change with the time of day.">
</picture>

The same lawn in the morning and in the evening. Above, radiance at the satellite. Below, the reflectance of the grass, which is one curve.

<sub>Grass spectrum: USGS Spectral Library 7, public domain. Sun: TSIS-1 HSRS (LASP), CC BY 4.0. Gases: calculated by ORSS from HITRAN.</sub>

In the upper chart the evening curve is lower, because the sun stands lower. The lower chart does not change. That is why people compare reflectance between images, not radiance.

A sensor cannot measure the reflectance of the ground directly. It measures radiance. Dividing by the sunlight above the air gives [at-sensor reflectance](glossary.md#toa-reflectance), which still includes what the air did. For flat matt ground the steps are:

```
L = r E / π          radiance leaving the ground
a = π L_s / (E0 cos z)   at-sensor reflectance
```

`r` is the reflectance, `E` the irradiance on the ground, `L_s` the radiance at the sensor, `E0` the sunlight above the air and `z` the angle between the sun and straight up. (A little light bounces between ground and air; ORSS adds it too.)

## Try it

Simulate the car park example in the Studio. On the **Look** stage, click a grass pixel. Under the picture, switch between **Radiance** and **Reflectance** and see how the shapes differ.

**Next:** [Reflectance spectra](reflectance.md)
