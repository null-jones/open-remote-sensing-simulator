# Your first image

**At the end:** you have a simulated picture of a car park and the values of one pixel of grass.

ORSS must be open in your browser ([Install ORSS](install.md)). You need no other program.

## 1. Make the example

Press **Car park example**, the green button. **Flat site example**, beside it, is a different and simpler scene.

The page changes to **Set up**. After a short wait you see the car park in 3D. This is a quick drawing, not yet the simulation. On the right are the sun (**Light**), the **Air** and the sensor's **Bands**. A *sensor* is the camera. Here it is a drone camera.

## 2. Get the data

Above the **Simulate** button is a button **Get data and models**, with a warning mark beside it. Press the button. The button also shows the size, about 143 MB. You need this once. The data are the measured colours of the materials, the sunlight, the air and the 3D models of the cars and trees.

Wait until the note has gone and **Simulate** turns green.

<details markdown="1">
<summary>The note says something else</summary>

If you pressed **Get data** on the first page, the button says **Get models**. Press that.

If the download fails, press it again: it goes on where it stopped. **Use simple shapes** appears if the models cannot be reached; it draws cars as boxes and leaves out the trees.

</details>

## 3. Simulate

Press **Simulate**. **Quick** is chosen: it makes a small, grainy picture. The **Quick** and **Full** buttons show how long each is expected to take. Quick takes less than a minute on a recent laptop, and a few minutes on a busy or older computer.

You see the picture appear in pieces. When it says **Finished**, press **Look**.

![The Studio showing the simulated car park from above, with a chart and table of three marked pixels under it](../images/first-run-car-park.webp)

*What you see: the car park example, Quick, natural colour, simulated ([credits](../images/CREDITS.md)).*

## 4. Read the grass

Under the picture are a chart and a table. Three pixels are already chosen and marked 1, 2 and 3. Find the row marked **1**. It is the grass round the car park. Its name is the kind of grass, such as "Dry grass".

The numbers at the top, 475 to 840, are *wavelengths* in nanometres (nm), which say which colour of light. Each column is one *band*, one slice of light that the camera measures. The numbers in the row are *reflectance*: the share of the arriving light that comes back to the camera, in percent. For the grass you should see about:

<!-- first-image: written by scripts/first_image.py -->
| Band | 475 (blue) | 560 (green) | 670 (red) | 720 | 840 (infrared) |
|---|---|---|---|---|---|
| Reflectance, % | 8.38 | 12.0 | 15.8 | 17.9 | 21.1 |
<!-- /first-image -->

Dry grass sends back a little more at each longer wavelength. Now read row **3**, the leaves of a plant: about 4 at 670 and 47 at 840. Living leaves absorb red light for their growth and send back much of the infrared, which your eye cannot see. That jump is how satellites find plants.

Click any pixel in the picture to see that one instead. Press Shift and click to add another. Press **Radiance** above the chart to see the light that reaches the camera instead of the share: its unit is W m⁻² sr⁻¹ nm⁻¹, power per area, direction and nanometre.

A **≈** before a number means that the material's colour was typed into the scene, not measured. The grass has none.

## 5. Read the doubts

On the right, press the number beside **Caveats**. It lists what to keep in mind about this picture. No ORSS picture of a scene like this has been compared with a real one, so do not use the numbers as measurements.

To stop, press the ⓘ button at the top right, then **Quit ORSS**.

<details markdown="1">
<summary>The same from the command line, or with another sensor</summary>

The Studio's project is ordinary files. [Running a simulation](running.md) has the commands, [Spec documents](specs.md) the fields of a sensor and a scene.

</details>

**Next:** [The ready-made sensors](sensors.md)
