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

The **Car park example** needs measured spectra, which are not in the repository.
[Get them](getting-started.md#2-get-the-spectra) into `data/openspeclib/v0.3.0/` before you start
the server. It finds them there by itself and says so.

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

To stop it, open **About** (the ⓘ at the top) and choose **Quit ORSS**, or press Ctrl+C. With a
job still running, Quit asks whether to stop it or to let it finish; a job left running goes on
without the server. If ORSS does not start, it says why and where its log is.

## The stages

The rail on the left (at the bottom on a phone) holds **Set up**, **Simulate**, **Look** and,
at its foot, **Documents**. Set up shows the 3D view, Simulate the runs, Look the images and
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

**Simulate** on Set up is off, with the reason, when the server offers no renderer or cannot be
reached.

## First run

1. **Car park example** (a car park seen from a drone) or **Flat site example** (smaller). It
   opens in Set up.
2. **Simulate**, top right: a preview of the saved run.
3. **Open image** when it ends, then click a pixel for its spectrum.

The car park takes spectra from a material pack: an OpenSpecLib release in
`data/openspeclib/` (see above), or what `ORSS_MATERIAL_PACK` (a saved pack) or
`ORSS_OPENSPECLIB_DIR` (a release folder) names. Without a usable one the flat
site comes first, and a run that needs spectra cannot be started and offers the flat site.

The car park is written by the [car park recipe](recipes.md) as the example is made. With
`ORSS_ASSET_LIBRARY` set where the server runs (the `assets` folder of the asset library) its
cars and plants are real models, whose meshes are copied into the project (about 83 MB each
time the example is made). Without it, or where it has no vehicles or cannot be read, there are
fewer, simple box cars and no trees, and Set up, the run check and the scene
document say so.

On **Simulate**, choose the run and the quality, **Preview** or **Full**.

## The image

A run's picture opens as its `quicklook.png`, and **True colour** is the same bands. **Gamma**
alone keeps its range; **Black**, **White** or other bands stretch between percentiles instead,
exactly as set. A range the Studio chooses itself is at least 5 % of the value and twenty times
the recorded sampling noise, so noise does not look like contrast. **Reset contrast** returns to
the start. Images are listed newest first; the run's notes are under **Limits of this picture**.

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
