# What ORSS brings and what it fetches (WP-2.14l design)

2026-12-23. Goal, set by the owner: no terminal and no list of sites to visit. The application brings what it may; the web app starts and shows every other download.

Marks: **F** a fact (with its source, or measured here), **R** our reading of a licence, by developers, not legal advice, **O** a decision only the owner can make. Sources F1 to F6, the notice texts and the letters are in [data-notices.md](data-notices.md).

## The answer

| Data | In the application? | Size | Why it may be |
|---|---|---|---|
| Gas absorption table | **Yes** | 18.8 MB | **O, decided 2026-12-23:** package it with a clear citation, knowing that HITRAN's pages state no terms (F1). **R:** it is a computed product, not HITRAN's data |
| Measured sun, TSIS-1 HSRS v2, 0.1 nm | **Yes** | 2.4 MB (1.2 packed) | **F2:** CC BY 4.0, stated by the publisher. Our earlier "no licence statement was found" was wrong |
| Spectra: 211 measured and 4 grey panels; 39 leaf transmittances | **Yes** | 0.45 MB | USGS, CC BY, ODC-By and CC0: clear. SLUM (43): MPL-2.0, in a file of its own (R). ECOSTRESS (53): **O**, question 1 |
| 3D models | **No, fetched when a scene needs them** | about 1.5 MB each | CC BY 4.0 or CC0 by our records (F4) |
| Ozone cross-sections, HITRAN lines and CIA files | **No, and not needed** | 12.5 and 140 MB | Already used up in the table. Only for someone who rebuilds it. The HITRAN files are never passed on |
| All of OpenSpecLib | No | 148 MB | Only for building one's own packs. "Get all spectra" stays |

The packed application grows from 122 to about **143 MB** (limit 135, to be raised to 150); unpacked it grows by 22 MB. A user who installs with pip fetches the same files, **22 MB in one download**. No account, no key, no build.

**Keep the table's digits.** Rounding to 12 bits saves 5 MB and does no harm (largest change in transmittance 0.00002, against a fit target of 0.004; [how measured](data-notices.md#fewer-digits)), but within 150 MB it is not needed.

This replaces the gas table, sun and packs rows of [ADR-0008](../adr/0008-releases.md), section 3.

## Where the files are

One release `data-v1` in the simulator's repository, not marked "latest", so the README's links keep pointing at the application. It holds the gas table, the sun, the packs, one notice beside each, and `SHA256SUMS`. Nothing of it goes into git.

- **Release folder:** the build fetches these files by the checksums in `data_catalogue.yaml` into `orss/data/`.
- **pip:** the wheel carries only the catalogue. The Studio's first-start button gets the same files into the user's data folder. The table would fit under PyPI's 100 MB (F5), but then it could not be taken out alone.
- **Models:** release `models-v1`, two archives per model: `<id>.base.zip` (manifest, attribution, L0, maps) and `<id>.l1.zip` (finer level): 206 files, under GitHub's 1000 per release (F5). **The asset repository can stay private for this.**
- **Who wins:** a setting, then a file the user put in the data folder (`solar/`, `hitran/`, `packs/`), then what ORSS fetched of this data release (`data-v1/`), then the packaged files. A table one built oneself is therefore used. A gas table that cannot be used is passed over for the next, and the start says so.
- **Updating:** the application's own files are used before older fetched ones, because each ORSS looks only in the data folder of the release it was built with (`data-v1/` now). Files fetched by an earlier ORSS stay on the disk unused; they were never chosen by the user. A file the user did choose (a variable, or one put into `solar/`, `hitran/` or `packs/`) still wins over a newer packaged one.
- **Versions:** a data release never changes; a correction is `data-v2`. Each ORSS version names exact files and sums, so an old version keeps working. Sums come from the code, never from the network.
- **Taking something out:** one file, one catalogue entry, one notice. ORSS then runs without it and says so.

## What a run records

Today a run's provenance holds the checksums of the sun and the gas table, but `ATTRIBUTION.md`, which travels with the picture, **credits neither** (F6). For every data file used, both should give name, data version, SHA-256, citation, licence and changes. Not whether it was packaged or fetched: equal data must give equal records.

## Models by need

Measured on the local library, 122 models: zipped, L0 with maps, median 1.5 MB, nine in ten under 6.4 MB, largest 29 MB; everything 587 MB, without 172 MB of previews.

1. The application carries an index (all manifests and attributions, about 0.4 MB zipped), so a recipe can choose models before they are there.
2. Simulate lists the models the scene lacks and their total size. One button gets them, smallest first; L1 only when the pixel is 0.15 m or finer.
3. "Simple shapes" stays as the choice without a download.

**Built (WP-2.14k):** 118 third-party models, 203 archives, 591 MB (asset library at `e19cc41`); the index is 0.36 MB. The four calibration targets of our own are in the asset repository only; no recipe uses them. L1 is also fetched for plants at any pixel size, because the recipes draw them with it.

All 27 models that a car park can draw from come to 81 MB (L0) or 109 MB (L1); one scene needs some of them. Six plants make up 44 of the 81 MB, so lighter trees are the next saving.

**What may be published (F4, R).** By the library's records all 122: 98 third-party under CC BY 4.0, 20 under CC0, 4 our own under CC BY 4.0. Each third-party model has an `ATTRIBUTION.md` with title, author, link, licence and changes, as CC BY asks. The model pages were not read again here.

**What blocks making the repository itself public:** the geometry of 118 models is not in it, nor in any release: **we found it only on one computer**. Its shortlists name uploaders whose work we doubt, and its history has not been audited.

## Order of work

| Package | Outcome and acceptance criteria | Needs | Review |
|---|---|---|---|
| WP-2.14n1 Data files | 1. A script makes `data-v1` from local data; the same input gives the same bytes. 2. The table's `source_terms` is the new notice; its arrays are equal to today's, bit for bit. 3. SLUM is in its own pack file, and the two files together give the same spectra and classes as today. 4. Every file has its notice; a test fails for a file or a licence without one | question 1 | A for the arrays, C |
| WP-2.14n2 In the application | 1. The build takes the files by checksum; a wrong sum stops it. 2. **A fresh folder without network simulates the car park with measured spectra, sun and gas bands.** 3. The archive is under 150 MB. 4. With one data file deleted ORSS starts and names what is missing. 5. Notices stand in `THIRD-PARTY-NOTICES.txt` and under About, Licences | n1, uploaded by the orchestrator | B |
| WP-2.14n3 Credit in every product | 1. A run with table and sun names both in provenance and `ATTRIBUTION.md`; a run without them does not. 2. Dataset cards likewise. 3. A table someone built is described from its own file, not with our notice | none | B |
| WP-2.14m First start (planned) | Also: a pip install gets everything with one button, 22 MB, with progress, cancel and resume | n1 | B, by hand |
| WP-2.14k Models by need | 1. Recipes choose from the index. 2. Only missing models are fetched, each checked against its manifest. 3. The same seed gives the same scene whether models were there or fetched. 4. Cancelling leaves no half model | question 2, m | B, security |

Fallbacks: the sun from LASP at the same checksum, and the packs built from OpenSpecLib. For the gas table, building it with one's own HITRAN account stays documented.

## WP-2.14l acceptance criteria

Tests name them as "WP-2.14l AC1" and so on. The Studio's side is WP-2.14m.

1. **One command.** `orss data get` without a name fetches everything that is missing or damaged (compared by checksum) and that ORSS can fetch: one list (what, size, source, licence or terms), one total, one question, one progress display. What is there is not fetched again. One failure does not stop the others; the summary says what is there, what failed and what to do; the exit code is not 0 if anything failed. `orss data get NAME` does the same for one.
2. **From the publisher.** The measured sun and the ozone file are fetched by the user's computer from their publishers, or from another listed address of the same checksum. Hosts are a list; no redirect leaves it. The terms are shown before.
3. **The gas table.** It comes with the application or is a ready-made file named in the catalogue. Until then, and for experts, `orss data get gas-table` fetches the ozone file, fetches the lines from HITRAN with the user's own key, builds with progress and an estimate, goes on after an interruption, checks the table and puts it where ORSS looks. A cut-off or unusable file is never recorded as good. Without a key it says how to get one and goes on with the rest. The key is read only from `HITRAN_API_KEY` or the mode-600 file, sent only to hitran.org, and never printed, logged, stored or put in an error text. `orss data remove` deletes what a build left.
4. **A job over HTTP.** The data can be listed with states and sizes, fetched (all or some, by name only), followed and cancelled, one fetch at a time, behind the same protection as other routes, with no local path in an answer. A running server, its job processes and the MCP server use new data without a restart. No MCP tool downloads.
5. **Lookup and messages.** `run`, `check`, `dataset`, `mcp` and `serve` take the data in one order: variable, checkout's `data/`, data folder, what came with ORSS; an empty variable means none, and nothing is read from the current directory. A run records and says which sun and gas table it used. What the service layer says about missing data names no command or variable, and tells switched off, missing and rejected apart; the command line and the MCP server add the remedy.
6. **Guide.** "Get the data" (`docs/guides/data.md`) gives the one command.

## Questions for the owner

| | Question | Recommendation |
|---|---|---|
| 1 | Include the 53 ECOSTRESS spectra? The site says all rights reserved, asks for a citation and a credit line, and says nothing on passing data on (F3). OpenSpecLib already publishes them | Yes, with both citations and the credit line, and send the letter. Without them four classes have no spectrum: bark and three dry soils |
| 2 | Publish the models as release files of the simulator, leaving the asset repository private? | Yes. Make a second copy of the geometry first, whatever the answer |
| 3 | Are the six military models in it? | Decided by the owner on 2026-12-23: all models may be published, so they are part of `models-v1` |
| 4 | Send the letters to HITRAN and ECOSTRESS? | Yes, both. A written answer is the only thing that replaces our reading |
