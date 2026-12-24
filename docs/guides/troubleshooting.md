# Fix a problem

**At the end:** you know the cause of a message and the way out.

Each heading below is a message the program shows, or part of it. `orss doctor` lists what is installed and what ORSS can find.

In a terminal, run these commands in the folder of ORSS after `source .venv/bin/activate` (Windows: `.venv\Scripts\activate`).

## "mise ERROR Config file … is not trusted"

mise asks before it uses a new folder's settings. In the folder of ORSS, run `mise trust`, then the command again.

## "No renderer is installed, so no simulation can run"

The part that draws pictures is missing. In the folder of ORSS, run `mise run setup`, and start ORSS again.

## "The Web Studio has not been built"

In the folder of ORSS, run `mise run studio-build`, then reload the page. Do this after a `git pull` too, after `mise run setup`.

## "port 8000 on 127.0.0.1 is already in use"

An error at start. Another program, perhaps an older ORSS, uses the port. `orss studio` picks another one by itself. For `orss serve`, add `--port 8010`.

## A warning mark beside **Get data** or **Get spectra**

The scene uses measured spectra that are not on your computer. Press the button beside the message (**Get data and models** or **Get spectra**), or run `orss data get`.

## "3D models of this scene are not here"

Press **Get data and models** (or **Get models**), or run the command the message ends with: `orss data get models --scene scene.yaml`. If it says the models are **fetched but not beside the scene**, that command only copies them. Without a network, write a scene from a recipe again with `ORSS_PUBLISHED_MODELS=off`: it then uses simple shapes.

## "Data: no measured sun", "no gas table" or "Data not here yet"

This is a warning. The run works, with a made-up sun, or without the dark bands that water vapour and oxygen cut. For values to rely on, run `orss data get`.

## "already holds a run; pass --overwrite to replace it"

ORSS does not write over results. Add `--overwrite`, or name another folder after `-o`.

## "the atmosphere accepts zenith angles up to 70 degrees"

The sun is lower than the atmosphere can handle. Choose a time nearer midday. In the Studio, move the sun on the dial under **Light**.

## "is not a field here", "is not in the materials table"

A file has a mistake. The message names the file, the line and what is valid, such as `did you mean 'asphalt'?`. Fix that line. `orss check run.yaml` checks again without rendering.

## "the run needs about … GB of memory"

The picture is too large for your computer. Add `--preview`, or see [Make very large images](large-images.md#if-it-is-too-large).

## "ORSS Studio did not start"

The message says where its log is. Read the last lines. On Linux, if a Snap or Flatpak browser cannot open the page, run `orss studio --print-address` and copy the address into it.

## Windows

- **A file cannot be replaced.** Close the program that shows it, then run again.
- **A very long path fails.** Keep your folders near the top of a drive, or switch on long paths in Windows.
- **A setting you emptied has no effect.** Windows does not keep an empty variable.

More differences are in [Running a simulation](running.md#windows).

A job that fails in the Studio shows its log under the run. Codes for programs are in [Jobs](jobs.md#errors).

**Next:** [Every page](../README.md)
