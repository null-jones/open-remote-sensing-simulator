# Pixel size, mixed pixels and blur

**At the end:** you know what survives at 1, 5 and 10 m pixels, and why edges are soft.

What can you still see when the pixels get larger?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/learn/pixel-size-dark.svg">
  <img src="../images/learn/pixel-size-light.svg" alt="The same simulated car park, 40 metres wide, four times. With 0.25 metre pixels each car is clear. With 1.25 metre pixels cars are short bright and dark dashes. With 5 and 10 metre pixels only grey squares are left. A bar shows what one 10 metre pixel holds: about half paving, a quarter cars, a quarter plants and soil, and a few white lines.">
</picture>

One simulated car park, 40 m wide, in four pixel sizes. The bar shows what the marked 10 m pixel holds.

<sub>3D models: Comrade1280, Daniel Zhabotinsky and Sebastian ramirez muñoz, CC BY 4.0, changed; others CC0.</sub>

## Pixel size

A pixel is one number for a square of ground. The side of that square is the [ground sample distance](glossary.md#gsd), or GSD.

In the top left picture, 0.25 m pixels, every car is clear. At 1.25 m a car is a few dashes. At 5 and 10 m there are only grey squares. A car park needs pixels much smaller than a car to show cars.

## Mixed pixels

A large pixel holds several things at once. It is a [mixed pixel](glossary.md#mixed-pixel). The bar under the pictures shows the marked 10 m pixel: about half paving, a quarter cars, a quarter plants and soil, and a little white paint. The sensor records one blend of them all. The share of each is the [abundance](glossary.md#abundance), which ORSS stores with every pixel as a label.

## Blur

Even a sharp camera smears a little. Its lens spreads each point of light, and motion and the air can add to this. So light from one pixel reaches its neighbours.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/learn/blur-dark.svg">
  <img src="../images/learn/blur-light.svg" alt="A row of nine pixels across a white line one pixel wide, three times. Without blur only the middle pixel is white and holds all of the line's light. With the blur of Sentinel-2A and of a softer made-up camera the middle pixel is grey and its neighbours are lighter than the asphalt: the light of the line is spread over several pixels.">
</picture>

A white line one pixel wide on asphalt. Each square is a pixel; the numbers are the share of the line's light that lands there.

<sub>Sentinel-2A: MTF at Nyquist of band 4, 0.32 across the line, measured in flight (ESA Sentinel-2 L1C Data Quality Report, issue 128.0, Table 9). The softer camera is made up: MTF 0.1.</sub>

Without blur, the middle pixel gets 100 percent of the line. With the blur of Sentinel-2A it gets 79 percent, and with the softer camera 60 percent. The neighbours get the rest. So an edge looks soft, and a thin line looks fainter and wider than it is.

ORSS blurs on whole pixels, so it only comes close to a blur narrower than a pixel. Here its Sentinel-2A picture is a little sharper than the measured camera: 38 percent of the finest stripes survive, instead of 32.

Camera makers describe blur by the [MTF](glossary.md#mtf): how much of a fine stripe pattern survives. ORSS builds a small blur from the value in the sensor file ([instrument model](../science/physics/instrument.md)).

## Try it

In the Studio, open the **Set up** stage of the car park. Under **Sensor**, choose **Sentinel-2A** and simulate. Then choose **Drone camera** and simulate again. Count what you can still recognise.

**Next:** [Sun height and shadows](sun-and-shadow.md)
