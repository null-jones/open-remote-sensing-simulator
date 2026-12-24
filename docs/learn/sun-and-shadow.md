# Sun height and shadows

**At the end:** you know why the time of day changes brightness and shadows.

What does the time of day do to a picture?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/learn/sun-height-dark.svg">
  <img src="../images/learn/sun-height-light.svg" alt="The same simulated car and tree seen from above three times, on 21 June in London. At 07:00 the sun is low, the picture is darker and the shadows are long. At 09:00 the shadows are shorter. At 12:00 the picture is brightest and the shadows are small. Below, the light on flat ground rises from the morning to a peak at noon and falls again.">
</picture>

One simulated car and tree at three times of 21 June in London. All three pictures use the same brightness scale.

<sub>3D models: Daniel Zhabotinsky (car), CC BY 4.0, changed; Rob Tuytel and Rico Cilliers (tree), CC0. Sun: TSIS-1 HSRS (LASP), CC BY 4.0.</sub>

## Long and short shadows

The higher the sun, the shorter the shadow. When the sun stands 45 degrees up, a 2 m pole throws a 2 m shadow. When it stands lower, the shadow is longer.

The angle between the sun and straight up is the [solar zenith angle](glossary.md#zenith-angle). It is 90 degrees minus the height of the sun.

## Less light on the ground

A low sun also lights the ground less. The same beam is spread over a larger area, like a torch held at a slant. It also crosses more air, which takes more of it away.

The chart shows the light on flat ground over one day, for wavelengths from 375 to 2500 nanometres. It peaks near noon. It counts all the light that lands: straight from the sun, and from the blue sky. A shadow is not black, because the sky still lights it.

For the share that arrives straight from the sun, the first effect is a simple rule:

```
light on flat ground = light facing the sun × cos(z)
```

`z` is the solar zenith angle. At 60 degrees, `cos(z)` is one half.

## Why it matters

A [radiance](glossary.md#radiance) picture taken in the morning is darker than one taken at noon, though nothing on the ground changed. So compare [reflectance](glossary.md#reflectance) between pictures, not radiance. Shadows also move. A car park photographed at 07:00 has parts in shade that are lit at noon.

ORSS refuses a sun more than 70 degrees from straight up, because it treats the air as flat layers.

## Try it

In the Studio, open the **Set up** stage, then **Light**. Drag **Time of day** to the morning and simulate. Then drag it to noon and simulate again.

**Next:** [Noise](noise.md)
