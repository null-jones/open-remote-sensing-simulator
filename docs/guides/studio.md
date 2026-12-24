# Web Studio

The Studio is the browser interface of ORSS: projects, documents, runs and the image viewer.
`orss studio` or `orss serve` serves it with the API, on your own machine.

The build also writes the licence notices of everything it put into the pages
(`studio/dist/THIRD-PARTY-NOTICES.txt`, linked from **About**), and fails for a package
without a licence text or under a licence that is not allowed. `mise run notices` writes the
notices of a whole download (Python, its packages, the Rust crates and the Studio) to
`build/notices/` and the committed list `third_party/inventory.tsv`; `mise run notices-check`
fails if either is out of date. Both read what is installed, so run them on each platform a
download is built for.

## Start it

[Install ORSS](install.md) installs ORSS and the Studio. Then, in the checkout:

```bash
mise exec -- uv run orss serve --workspace ~/orss-workspace
```

Then open <http://127.0.0.1:8000/>. Ctrl+C stops the server. The workspace folder is created
if it is not there; it holds your projects. After a `git pull`, run `mise run setup` and
`mise run studio-build` again. If the browser says the Studio has not been built, run
`mise run studio-build` and reload. Port 8000 taken? Add `--port 8010`.

The **Car park example** needs measured spectra, which are not in the repository.
Press **Get data** in the Studio, or run `orss data get` ([data](data.md)). A copy of OpenSpecLib
in `data/openspeclib/v0.3.0/` is found by itself too.

Already have the checkout? `git pull`, then the last three commands. If the browser says the
Studio has not been built, run `mise run studio-build` and reload. Port 8000 taken? Add
`--port 8010`.

## Open it with one command

```bash
mise exec -- uv run orss studio
```

This starts ORSS on your own machine and opens the browser at it. Run it again and it opens the
ORSS that is already running. It keeps projects in `~/ORSS` (or `ORSS_WORKSPACE`, or
`--workspace DIR`), listens only on 127.0.0.1, on port 8000 if that is free and on another if
not, and always asks for an access token, which the address it opens carries in a form that
works once. Without a browser (or with `--no-browser`) it prints that address.

Except on macOS and Windows, or when `BROWSER` is set, the browser is not given the address
itself, which other users of the machine could read in its command line, but a file only you can
read that forwards to it. A browser installed as a Snap or Flatpak may not be allowed to open
that file: then run `orss studio --print-address` and open the address it prints.

After an upgrade, a start that finds the older version still running says so and offers to quit
it (its running jobs go on).

To stop it, open **About** (the ⓘ at the top) and choose **Quit ORSS**, or press Ctrl+C. With a
job still running, Quit asks whether to stop it or to let it finish; a job left running goes on
without the server. If ORSS does not start, it says why and where its log is.

## The stages

The rail on the left (at the bottom on a phone) holds **Set up**, **Simulate**, **Look** and,
at its foot, **Documents**. Set up shows the scene and its controls ([below](#set-up)), Simulate the running
picture and earlier runs, Look the images and
Documents the editor. The rail shows what the server says about the work: the line between two
stages fills when the earlier one is done, a running simulation shows its percentage (with
several, the oldest one that runs), **failed** says the last run failed, and **changed** under
Set up says the documents say something else than when the newest picture was made (a comment
alone does not count). Where the Studio cannot tell, for instance when that picture is older than
the newest hundred jobs, it says neither **changed** nor done. On a phone these words are a
shape at the icon's corner, a diamond for **changed** and **failed** and a ring for a run under
way. The addresses are `/p/<project>/view3d`, `/runs`, `/images` and `/documents`; older links
keep working.

The project's name, top left, opens its menu: earlier runs, a new project and the examples, and
the other projects, newest first. Without a project the Studio shows the list of projects. The
half-filled circle, top right, goes round three themes: from the system's (the start) to the one
the system does not show, then the other, then the system's again; its tooltip says which is on.

Where the server has no renderer, or cannot load it, **Simulate** and **Full quality** are off and
a line says so; its mark holds the command that installs it. The Studio notices an installation
when you come back to the window. **Simulate** on Set up is also off while the server cannot be
reached.

## Datasets

**Datasets**, above **Documents** in the rail, makes a training set; the start page's **New
dataset** opens it in a project of its own.

1. **Scene**: car parks, lawns or container terminals.
2. **Images** and **Varies**: how many, and the ranges each image is drawn from. A change is saved
   in the dataset document; **Undo** (or Ctrl+Z) takes it back. **Objects** says how many to
   expect, and offers a larger set when there are too few of the main class to test on.
3. **Preview**: four images of the set, with more noise, and their label layers.
4. **Make**: builds the set, and the page shows its images as they are made.

While a set is built, the line under the images says how long is left and how many are made. The
page can be closed: the build goes on as long as `orss serve` runs. One set is built at a time; a
second one waits and says for which.

- **Pause** keeps what is made. **Resume** goes on; **Finish with N** makes a set of the images
  there are.
- A build that stops says why (a full disk, failed images); the icon beside it says what to do.
- Pressing an image shows it large, with what was drawn for it. In a finished set the labels
  (objects, classes, materials, shadow) can be laid over every image.
- **Choices** goes back to what the set was made from; **Images** returns.

With more than one set, **Datasets** lists them: open, duplicate, remove, or **New**.

Without the data a set needs, one button gets it. The time is a guess (`≈`) until a preview or a
build has been timed on this computer; the information icon says which. The documents, jobs and
files are those of [the dataset guide](datasets.md), so the terminal and MCP can continue a set
begun here.

## Set up

The picture is the 3D view of the run shown. Beside it: **Light** (time, date and place, or the
sun's two angles, whichever the documents use; with a time and a place, a dial shows the sun's arc
that day, and dragging it or the arrow keys choose the time), **Air** and the sensor's **Bands**. Below it:
**Scene** and **Sensor** cards. The faint grid on the ground is the sensor's pixels (the middle
20 by 20 of a large image). On a phone each is one row that opens in place.

Choosing a card or a value saves it in the documents at once; **Undo** takes it back, and a
change made elsewhere meanwhile is never written over; Ctrl+Z (Cmd+Z) takes back the last
choice. A shipped scene or sensor is copied into the project when first chosen. Another sensor
flies at its own altitude, and a satellite looks straight down; the run's spectral grid, and raw
numbers if the sensor cannot give them, go with the old one. Going back to a sensor gives it
everything the switch changed (altitude, grid, view angles, outputs), field by field, except what
somebody has edited since. This is remembered while the page is open: a reload forgets it.

A minus typed in latitude or longitude means south or west; the letter beside the field switches
sides. **Simulate** waits for changes still being saved, and is off while the sun is down. A new,
empty project, new ones included, opens here and offers the three scenes to start from.

A scene card shows a simulated picture (your own scenes: the last one made). A sensor card,
marked *Preview*, is 48 m of ground seen from above and averaged to that sensor's pixel: no air,
blur or noise. Beside them, how many pixels a 4.5 m car takes at the chosen quality.

**Quick** or **Full**, with the time expected, then **Simulate**. Quick is chosen until the
project has its first picture; after that the last choice stays.

## First run

1. **Car park example** (a car park seen from a drone) or **Flat site example** (smaller). It
   opens in Set up.
2. **Simulate**: a quick picture, shown while it is made.
3. **Look** when it ends, then click a pixel for its spectrum.

The car park takes spectra from a material pack: an OpenSpecLib release in
`data/openspeclib/` (see above), or what `ORSS_MATERIAL_PACK` (a saved pack) or
`ORSS_OPENSPECLIB_DIR` (a release folder) names. Without a usable one the flat
site comes first, and a run that needs spectra cannot be started and offers the flat site.

The car park is written by the [car park recipe](recipes.md) as the example is made. Its
cars, plants and building are [published 3D models](recipes.md#published-models), and until they
are on this computer the Studio says **Some 3D models are not here** and offers **Get models**
with the size (with the data, **Get data**, if that is missing too). If the site cannot be reached,
**Use simple shapes** beside **Try again** writes the scene again with box cars and no trees, and
**Undo** brings the other back. With `ORSS_PUBLISHED_MODELS=off` where the server runs, and no
library of your own with vehicles, there are fewer, simple box cars and no trees, and Set up, the
run check and the scene document say so. `ORSS_ASSET_LIBRARY` adds models of your own.

## Simulate

The picture of the running simulation fills the page: a rough first pass, then the finished parts,
with the time left, the light paths per pixel and the noise where the server states them, and one
**Stop**. A stopped run keeps nothing. Beside a finished quick picture, **Full quality** simulates
the same saved run at full size, with its size and time on the button; it becomes the main button
once you have looked at the quick picture. Earlier runs are a strip of small pictures; choosing one
shows it, and a run that has ended can be removed there (its files stay). When a run fails the page
says why and leads to Set up, or to the document that names something that is not there.

## The image

A run's picture opens as its `quicklook.png`, and **True colour** is the same bands. **Gamma**
alone keeps its range; **Black**, **White** or other bands stretch between percentiles instead,
exactly as set. A range the Studio chooses itself is at least 5 % of the value and twenty times
the recorded sampling noise, so noise does not look like contrast. **Reset contrast** returns to
the start. Images are listed newest first; the run's notes are under **Caveats**.

Look picks three pixels on different materials; **≈** and hollow points mean that more than 5 %
of that pixel or area has a typed-in spectrum, not a measured one (older pictures show no mark).

## Before rendering

Open a run document (in **Documents**). Beside its text is what the saved revision will see: any layout problems
(each object named links to its line in the scene), a plan seen from above (`+`, `-` and `0`
zoom it when it has the focus), the image and pixel size, and the same as plain text. The check
runs again when any document of the project changes. Unsaved edits are not checked.

## Files changed by hand

Documents are also files under `documents/` in the project. If another program changes one, the
change has no effect until you decide, and the Studio shows a banner. **Review** shows the
difference, and:

- **Take it in** saves the file as a new revision. Not offered if the file does not validate.
- **Discard** puts the saved revision back. A valid edit is first saved as a revision, so it
  stays in the history, an edit of comments or layout alone too. An edit that cannot be a
  revision (invalid, or only line ends) is kept only as a file under `revisions/objects/`, and the dialog says so before you
  choose. A file that was never saved as a document cannot be discarded from the Studio. Neither can one
  too large to copy, or one that cannot be read: the Studio never destroys work it cannot keep,
  so move such a file out of the project yourself.
