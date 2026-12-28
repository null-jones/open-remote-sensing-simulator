# Use the Studio

**At the end:** you have taken a scene through all stages of the Studio, the part of ORSS in your web browser.

![The Studio in its dark theme: the simulated car park in colour infrared, trees and patches of grass red, with the spectra of three marked pixels below](../images/studio-look.webp)

*The car park example simulated in the Studio, in colour infrared, with three pixels read ([credits](../images/CREDITS.md)).*

## Open it with one command

In the folder of ORSS ([Install ORSS](install.md) makes it):

```bash
mise exec -- uv run orss studio
```

This starts ORSS on your own computer and opens your browser. To stop it, press the ⓘ button at the top right and then **Quit ORSS**, or press Ctrl and C in the terminal.

## The stages

The first screen starts a project; each button says what it opens. Beside each project are **Rename** and **Delete**, which first says what goes and how large it is.

The bar on the left (at the bottom on a phone) has **Set up**, **Simulate**, **Look**, **Datasets** and **Documents**. A project keeps the files and pictures of one piece of work; its name, top left, opens your other projects and the examples. A tick or percentage beside a stage says how far you are, **failed** that the last run failed, **changed** that you changed something after the newest picture.

## 1. Set up

Set up is where you say what to simulate. Start with **Car park example** or **Flat site example** on the first screen. The car park needs data and 3D models: press **Get data and models** when the Studio asks. The flat site works without them.

Choose what is on the ground (**Scene**), the camera (**Sensor**; **+** lists every one), the sun (**Light**), how clear the air is (**Air**), the colours recorded (**Bands**) and, for a scene with water, **Water**. The large view is a 3D drawing, not a simulation.

A choice is saved at once; **Undo**, or Ctrl and Z (Cmd and Z on a Mac), takes it back. A minus sign in latitude or longitude means south or west.

A satellite sees a small scene as only a few pixels, and Set up says how many. **Crop to scene** simulates only the ground around it (`acquisition.image_size_px` in the run); **Whole image** goes back. If **Simulate** is off because the sun is too low or a value cannot be used, Set up says what would do.

## 2. Simulate

Choose **Quick** or **Full**, each with the time it should take, and press **Simulate**. The picture appears in pieces; **Stop** keeps nothing.

After a quick picture, **Full quality** makes the same run at full size. Earlier runs are small pictures below; removing one there keeps its files. If a run fails, the page says why and what to change ([Fix a problem](troubleshooting.md)).

## 3. Look

Press **Look**. Click a pixel to see its values; Shift and click adds another, dragging takes the average of an area.

| Control | What it does |
|---|---|
| **True colour**, **Colour infrared** | ready ways to colour the picture |
| **Reflectance**, **Radiance** | the chart shows the share of light that comes back, or the light that reaches the camera |
| **Labels** | colour the pixels by object, class or material |
| **Display** | picture, layer, bands and brightness |
| **Caveats** | what to keep in mind about this picture |
| **Compare** | two results side by side ([below](#compare-two-results)) |
| **CSV** | the chosen spectra as a [CSV file](#the-csv-file) |
| **Export** | the whole picture for other software |

**≈** before a number means the material's colour was typed into the scene, not measured. Choosing another picture keeps your pixels and zoom where both show the same ground.

### Compare two results

**Compare** puts two pictures side by side, with the spectra of both on one chart: **A** solid, **B** dashed. Zoom and picked pixels are shared where both show the same ground; if not, the Studio says why. **Same stretch** draws B with A's brightness. **Done** goes back.

### Export

**Export** saves a GeoTIFF or ENVI file with every band, and the labels and picture if you want them. The values are those of the simulation. A scene with a place on the map gives placed files. A copy stays in the project under `outputs/exports/`; nothing is written over. More in [Read the results in Python](read-results.md#with-the-download).

### The CSV file

A text file that a spreadsheet opens: one row for each wavelength, one column for each pixel or area. Reflectance is written as 0 to 1, marked `[1]` in the first line.

## Datasets

**Datasets** makes a set of training images; **New dataset** on the first screen opens it in a project of its own. Choose the scene, how many images and what varies, press **Preview** to see four, then **Make 20 images** (the button says your number). See [Make training images](training-images.md).

- A new set is 20 **Quick** images, ready in minutes. For training, make more and choose **Full** (less noise, much slower).
- **Lawns** is the share of images without vehicles in a car park set.
- A set larger than the free disk is not started: take **Use N images**, or free space.
- **Pause** keeps what is made, **Resume** goes on and **Finish with N** makes a set of the images there are. The page can be closed while `orss serve` runs.
- Press an image to see it large. A finished set gives its folder.
- **Choices** goes back to what the set was made from. **Datasets** lists your sets.
- **Disk use** (under the ⓘ button) lists runs, exports and data sets by size, to delete.

## 4. Documents

Everything you chose is kept in text files, the *documents*. **Documents** opens them in an editor. Beside a run document you see what the run will record, its layout problems (a click goes to the line) and a plan seen from above. The plan is also reachable from the keyboard: `+`, `-` and `0` zoom it.

<details markdown="1">
<summary>Files changed by hand</summary>

The documents are also files under `documents/` in the project folder. If another program changes one, the Studio shows a banner and does nothing until you decide. **Review** shows the difference:

- **Take it in** saves the file as a new version. It is not offered if the file is not valid.
- **Discard** puts the saved version back. A valid edit is saved first, so it stays in the history. An edit that cannot be a version (invalid, or only line ends) is kept as a file under `revisions/objects/`, and the Studio says so before you choose. A file never saved as a document, too large to copy or unreadable cannot be discarded: move it out of the project yourself.

</details>

<details markdown="1">
<summary>More about the first screen, the car park and the server</summary>

- The stages have addresses: `/p/<project>/view3d`, `/runs`, `/images` and `/documents`. The half-filled circle, top right, changes between light and dark.
- A scene card of your own shows the last picture made of it. **Quick** is chosen until the project has its first picture; after that your last choice stays.
- Going back to a sensor gives it everything the switch changed, field by field, except what somebody has edited since. A reload forgets this.
- The car park is written by the [car park recipe](recipes.md) as the example is made. Its cars, plants and building are [published 3D models](recipes.md#published-models). If the site cannot be reached, **Use simple shapes** beside **Try again** writes the scene with box cars and no trees. **Undo** brings the other one back.
- Where the computer has no renderer, **Simulate** and **Full quality** are off and a line says how to install one.
- `orss studio` keeps projects in `~/ORSS` (or `ORSS_WORKSPACE`, or `--workspace DIR`). It listens only on your computer, on port 8000 or another free one, and asks for an access token, which the address it opens carries once. With `--no-browser` it prints the address. After an upgrade it offers to quit the older running ORSS; its running jobs go on. If it cannot start, it says why and where its log is.
- On Linux the browser is given a file that only you can read, not the address. If a Snap or Flatpak browser cannot open it, run `orss studio --print-address`.
- `orss serve --workspace FOLDER` runs the same server without opening a browser ([Running a simulation](running.md)).

</details>

**Next:** [Make a scene of your own](make-a-scene.md)
