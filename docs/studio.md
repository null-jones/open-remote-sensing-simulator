# Web Studio

The Studio is the browser interface of ORSS: projects, documents, runs and the image viewer.
`orss serve` serves it with the API, on your own machine.

## Start it

With [mise](https://mise.jdx.dev) and git installed, copy:

```bash
git clone https://github.com/null-jones/open-remote-sensing-simulator.git
cd open-remote-sensing-simulator
mise trust
mise run setup
mise run studio-setup
mise run studio-build
mise exec -- uv run orss serve --workspace ~/orss-workspace
```

Then open <http://127.0.0.1:8000/>. Ctrl+C stops the server. The workspace folder is created
if it is not there; it holds your projects.

Already have the checkout? `git pull`, then the last three commands. If the browser says the
Studio has not been built, run `mise run studio-build` and reload. Port 8000 taken? Add
`--port 8010`.

## First run

1. **Car park example** (a car park seen from a drone) or **Flat site example** (smaller).
2. **Simulate**, at the top of the run document: a preview of the saved run.
3. **Open image** when it ends, then click a pixel for its spectrum.

The car park takes spectra from a material pack. A checkout's server
[finds them by itself](running.md#data-orss-serve-finds-by-itself); otherwise set
`ORSS_MATERIAL_PACK` (a saved pack) or `ORSS_OPENSPECLIB_DIR` (an OpenSpecLib release). Without a usable one the flat
site comes first, and a run that needs spectra cannot be started and offers the flat site.

The car park is written by the [car park recipe](recipes.md) as the example is made. With the
asset library (found beside the checkout, or named by `ORSS_ASSET_LIBRARY`: its `assets`
folder) its cars and plants are real models, whose meshes are copied into the project (about
83 MB each time the example is made). Without it, or where it has no vehicles or cannot be
read, there are fewer, simple box cars and no trees, and the scene document says so.

On **Runs**, choose the run and the quality, **Preview** or **Full**.

## The image

A run's picture opens as its `quicklook.png`, and **True colour** is the same bands. **Gamma**
alone keeps its range; **Black**, **White** or other bands stretch between percentiles instead,
exactly as set. A range the Studio chooses itself is at least 5 % of the value and twenty times
the recorded sampling noise, so noise does not look like contrast. **Reset contrast** returns to
the start. Images are listed newest first; the run's notes are under **Limits of this picture**.

## Before rendering

Open a run document. Beside its text is what the saved revision will see: any layout problems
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
