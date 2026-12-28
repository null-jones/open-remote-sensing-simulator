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

The first screen starts a project, with a line under each button saying what it opens. Beside each project are **Rename** and **Delete**; before deleting, the Studio says how many documents and results go and how large they are, and offers to stop runs that are going on. A new project is given a name of its own, and pressing an example again opens the one you have not used yet.

The bar on the left (at the bottom on a phone) has **Set up**, **Simulate**, **Look**, **Datasets** and **Documents**. A project keeps the files and pictures of one piece of work. The project's name, top left, opens a menu with your other projects and the examples.

A tick or a percentage beside a stage says how far you are. **failed** means the last run failed. **changed** means you changed something after the newest picture was made.

## 1. Set up

Start with **Car park example** or **Flat site example** on the first screen. The car park needs data and 3D models: press **Get data and models** when the Studio asks. Without them, the flat site works.

The large view shows the scene in 3D. It is a drawing, not a simulation.

| Control | What you choose |
|---|---|
| **Scene** cards | what is on the ground |
| **Sensor** cards | the camera. Each card shows how large its pixels are and how wide its picture is. **+** lists every sensor by name, with a search. The **Preview** picture has no air, blur or noise |
| **Light** | the time, date and place, or the two angles of the sun. Drag the sun on the dial |
| **Air** | how clear the air is |
| **Bands** | the colours the sensor records |
| **Water** | depths and the bottom, when the scene has water |

A choice is saved at once. **Undo** takes it back, and so does Ctrl and Z (Cmd and Z on a Mac). Another sensor flies at its own height, and a satellite looks straight down. A minus sign in latitude or longitude means south or west.

With a satellite, a small scene is only a few pixels. Set up says how many ("Scene ≈ 9 × 8 px"). **Crop to scene** simulates only the ground around it, at the sensor's pixel size (`acquisition.image_size_px` in the run); **Whole image** goes back.

With the sun lower than 20°, or a value a field cannot use, **Simulate** is off. For the sun a button offers the nearest time that day.

## 2. Simulate

Choose **Quick** or **Full**, each with the time it is expected to take, and press **Simulate**. It waits while your changes are saved. The picture appears in pieces. **Stop** ends the run and keeps nothing.

When a quick picture is finished, **Full quality** makes the same run at full size. Earlier runs are small pictures below, each named by what sets it apart (such as the sensor or the height of the sun); you can remove one there, and its files stay. If a run fails, the page says why and leads you to what to change ([Fix a problem](troubleshooting.md)).

## 3. Look

Press **Look**. Click a pixel to see its values. Press Shift and click to add another, or drag for the average of an area.

| Control | What it does |
|---|---|
| **True colour**, **Colour infrared** | two ready ways to colour the picture |
| **Reflectance**, **Radiance** | what the chart shows: the share of light that comes back, or the light that arrives at the camera |
| **Labels** | colour the pixels by object, class or material |
| **Display** | choose the picture, the layer, the bands and the brightness. **Reset contrast** puts it back |
| **Caveats** | what to keep in mind about this picture; codes and paths are under **Technical details** |
| **Compare** | two results side by side ([below](#compare-two-results)) |
| **CSV** | save the chosen spectra as a [CSV file](#the-csv-file) |
| **Export** | save the whole picture for other software: GeoTIFF or ENVI with every band, the labels, the picture as shown (the size is said first) |

Choose another picture and your pixels, zoom and chart stay, if both know where they are on the ground, or were taken with the same camera from the same place (height, tilt, direction and lens); otherwise the Studio says which pixels are not on it.

### Compare two results

**Compare** puts two pictures side by side (one above the other on a phone). Zoom, pan and picked pixels are the same in both where they show the same ground. Otherwise each takes its own pixels, and the Studio says why they are not linked: different ground, or a ground position it does not know (a tilted view from another place). One chart has the spectra of both: **A** as solid lines, **B** dashed. **Same stretch** draws B with A's brightness, so that they can be compared by eye; turn it off to let each be stretched by itself. **Done** goes back.

**≈** before a number means that the material's colour was typed into the scene, not measured.

### Export

**Export** writes new files and your browser saves them: one file, or a zip if there are several. The values are those of the simulation, unchanged, with each band's wavelength and width. A scene with a place on the map gives placed files; any other gives files with no position, and says how large a pixel is on the ground. A copy stays in the project folder, under `outputs/exports/`, and **Show in Finder** (Explorer, Files) opens it. Nothing is written over. Large files are written with a progress bar; **Cancel** leaves nothing behind. More in [Read the results in Python](read-results.md#with-the-download).

### The CSV file

The file is plain text that a spreadsheet opens: one row for each wavelength, one column for each pixel or area. Reflectance is written as 0 to 1, marked `[1]` in the first line: 0.35 is the 35 % on the screen.

## Datasets

**Datasets** makes a set of training images; **New dataset** on the first screen opens it in a project of its own. Choose the scene, how many images and what varies, press **Preview** to see four, then **Make 1,000 images**. **Pause** and **Resume** keep what is made. See [Make training images](training-images.md).

While a set is built, its images appear on the page, with how long is left. The page can be closed: the build goes on as long as `orss serve` runs. One set is built at a time; a second one waits and says for which.

- **Pause** keeps what is made. **Resume** goes on; **Finish with N** makes a set of the images there are.
- **Full** (the choice for a new set) has enough samples per pixel to meet the noise rule of a release in most images. **Quick** is noisier and faster, for trying; a preview is always quick.
- The image size is in pixels; beside it, the width of ground in one image.
- A finished set gives its folder's path, to copy.
- A preview says how long it still needs, and **Cancel preview** stops it.
- A build that stops says why, and the icon beside it what to do.
- Press an image to see it large, with what was drawn for it. In a finished set the labels can be laid over every image.
- A finished set says how many of its images are noisier than the release rule allows, and about how many samples per pixel would meet it. A set made at Quick says that it is for trying.
- **Choices** goes back to what the set was made from. With more than one set, **Datasets** lists them: open, duplicate, remove, or **New**.

The time is a guess (`≈`) until a preview or a build has been timed on this computer.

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
