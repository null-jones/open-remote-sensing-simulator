# Datasets in the Studio (WP-2.4g, proposal)

A person makes a labelled training set without a terminal, on one page that looks and works like the rest of the Studio ([rules](README.md)). What a dataset is stands in [datasets.md](../../guides/datasets.md). Nothing here is built yet.

**Tried on 2026-12-23** against a real server (12 images of 96 x 96 pixels, real models and spectra, a busy 8-core Mac): the build went on while the server was stopped and started again; a cancel took 2.6 s; a new job kept the 4 finished images and went on with the fifth. So the long job is there. What is missing is seeing into it: while it runs, the image list is empty and every picture is 404, and after a cancel the report says 0 images although 4 are kept. The Studio itself shows a finished build as an empty card under Simulate, "No picture to show", and **Documents** does not list datasets.

## 1 The path

**First time**, on a project or from **New dataset** on the start page (which makes the project):

| Step | What the person does | What is already chosen |
|---|---|---|
| 1 | Opens **Datasets** | Car parks, drone camera, 100 images |
| 2 | Picks another scene or sensor, or nothing | every range of variation |
| 3 | **Preview**: four images with their labels, about 3 minutes | which four: one of each kind of scene, then training images in order |
| 4 | **Make 100 images**, and may close the browser | all labels, the split, the samples |

**An expert** goes from 1 to 4 at once: types a number, opens a row under **Varies** and types ranges, or opens the document under Documents, which gets datasets as a kind (seed, split, bands, held-out models). The page and the document are the same thing: each change is saved as a revision, with Undo, as in Set up. A set can be copied with **Duplicate**.

| Chosen for them | Value | Why |
|---|---|---|
| Scene | car parks, one in five a lawn (a control; 0 gives car parks only) | the kind with objects to find; lawns are images without any |
| Sensor | drone camera, 5 bands, 10 to 15 cm, 256 x 256 pixels | the one a dataset can use today |
| Images | 20; one press for 100 or 500 (was 100 until WP-2.18e) | a newcomer's first set of 100 at Full was 5.7 to 16 h. 20 is one block of the splits (14, 2, 2, 2), so every split has images, and is ready in minutes; 20 has 24 to 36 test vehicles, so the set says "Few to test on" and offers 100 |
| Quality | quick (was full until WP-2.18e) | the first result is for seeing what a set holds; Full is one press, for a release |
| Variation | the document's defaults | wide, and none is a measurement of the real world; the mark says so |
| Labels | all, always | they cost almost nothing beside the image. Which ones to take is asked at export |
| Split | 70, 10, 10 and 10 with unseen vehicle models | as built; shown as Train, Val, Test and New, the last explained behind the mark |
| Format | COCO, TIFF and PNG | what the build writes; others are an export |
| Seed | 1; for a further set the highest in the project plus 1 | with the same seed the second set would have the same images |

## 2 The screens

The page has the geometry of Set up: pictures in the middle, choices below, a panel at the right with the one main button at its foot. **Datasets** stands at the foot of the rail above Documents, because it is not a stage of the single image. Address: `/p/<project>/datasets/<name>`, then `/<image>`. The set's name stands beside the project's in the top bar and opens the list of sets.

**Empty** (no set yet). Nothing is written until the first choice or press; the figures shown come with the kind (`first`).
```
|    [ ]  [ ]      four empty frames    | Images   [20 |100| 500] [100] |
|    [ ]  [ ]                           | Varies   Cars        0–95 % v |
|---------------------------------------|          Wear   new to worn v |
| Scene               Sensor            |          Light       8–16 h v |
| [Car parks v] [..]  [Drone camera v]  | Objects  Vehicles     ≈ 1 000 |
|                     10–15 cm          | ≈ 4 h  1.2 GB (i)             |
|                                       | [ Preview ]  [Make 100 images]|
```
**Choosing.** A press on a scene or sensor changes the values at the right within 200 ms; time and disk follow in under 1 s, objects in about 2 s (a dash until then). Until there is a preview, **Preview** is the main button and **Make 100 images** the plain one. A row under **Varies** opens in place: a slider with two ends, both also typed.

**Preview.** The frames fill one by one, each showing its outline when its scene is drawn. Above them `None | Objects | Classes | Materials | Shadow`, the words Look has for its labels, over the same four images. Hover or focus on one: sun height, tilt, pixel, split. Now **Make** is the main button. If a choice changes, the four stay with the word "changed", and Preview is the main button again. They carry the word "Preview", since they have a sixth of the samples and are not part of the set.

**Plan** is not a screen of its own: it is the foot of the panel, always there. Over 24 hours or half of the free disk, **Make** opens a dialog with the two figures and **Start** or **Fewer images**.

**Data missing.** The main button is replaced by **Get data, 103 MB**, with what and under which terms behind the mark. It becomes a progress bar, then the button it replaced. The choices stay usable meanwhile.

**Running.** The images take the page, one cell each: made, being made (outlined), to come (faint), failed (its own shape). Each fades in over 200 ms, without a jump. A press opens it large.
```
| [#][#][#][#][#][#][#][#][#][#][#][#][#][#][#][#][#] |
| [#][#][#][#][#][#][!][#][#][#][O][ ][ ][ ][ ][ ][ ] |
|-----------------------------------------------------|
| 2 h 10 left  =====-----  43 of 100   420 vehicles   1 failed   [Pause] |
```
Above 400 images a cell stands for several and shows its latest; the page keeps at most 400 pictures. Builds and previews leave the strip under Simulate.

**Paused.** The same page, "Paused", with **Resume** as the main button and **Finish with 43** beside it, which makes a usable set of the first 43. Pause loses only the image being made. If the choices changed since, Resume still finishes the set as it was; **Make** starts the changed one. A computer that was switched off leads here too.

**Failed.** One line with the cause and one button that removes it: "Disk full" with **Free 3.1 GB** or the folder, "Data removed" with **Get data**, "Too many images failed" with the most frequent cause and its images, else **Resume**. Images made are never lost, and the line says how many there are.

**Finished.** Left the images, right the numbers.
```
| None |Objects| Classes ..             | 100 images  (!)1       1.2 GB |
| [#][#][#][#][#][#][#][#]              | [All| Train| Val| Test| New]  |
| [#][#][#][#][#][#][#][#]              | Class     Objects Images Area |
| [#][#][#][#][#][#][#][#]              | Vehicle     1 150     79 10 % |
| [#][#][#][#][#][#][#][#]              | Building (!)          20  3 % |
|                                       | [Export] [More] [Open folder] |
```
- A press on a class keeps the images that have it; the split does the same.
- One image fills the stage; arrow keys go through the set, `1` to `5` choose the layer. Beside it: objects, sun, air, view, noise, its files.
- **(!)1** holds the caveats: noise above the rule, a synthetic sun, failed images, failed checks. Failed checks replace the main button by the reason.
- **More** raises the number; only the new images are made.
- **Open folder** is the main button where the server runs on this computer, else **Download**.

**Several sets.** The menu at the set's name, and the page itself when no set is named: a row each with four small pictures, name, number, state (a percentage, Paused, Ready), size; **New**. Per set: Duplicate, Remove (says what it frees; asks first).

**390 px.** One column: pictures two by two (four across when finished), then Scene and Sensor as one row each, as in Set up, then the numbers; the button stays at the bottom above the rail. Shadow is the one layer left out of the row; it is in the large image. The rail holds five entries.

## 3 Honest numbers

**Time.** Today's figure is a constant from a loaded Mac: 19 s a chip plus 24 µs per pixel and sample. It gives 52 min, 4.4 h and 21 h for 20, 100 and 500 images. For the 12 images tried it says 22 s each; they took 19 to 33 s. From now on every image made, previews too, records its seconds, and the same two-part formula is fitted to this computer's last 50.
- The model of one image is a fixed part and a part that grows with pixels times samples, times a factor by kind of scene (car park 1, lawn 0.75, terminal 1.35, WP-2.18e), so one kind's timed images can stand in for another's.
- Before any: `≈ 4 h`, the caution mark's "≈" and, behind the mark, "measured on another computer".
- After a preview: a range, `3–5 h`: the central estimate over and times 1.3 until 20 images of that kind are known, then their 10th to 90th percentile.
- While running: time left from this build's images by kind of scene, the last 20 of each. Never a figure before the second image.
- Another build or simulation under way is named ("after 2 h of Car parks 2").

**Disk.** Bytes per image times what is still to make, in the cache and in the set. "Fits" is never said; if it does not fit, Make is off and the line says what is free.

**Objects.** The scenes are drawn, not rendered, and objects whose centre lies in the frame are counted. That took 3 to 5 s for 100 scenes; 40 scenes, scaled, gave the total for 300 within 10 % for three seeds. In the 12 images tried it gave 90 vehicles; the labels have 106, of which 91 are at least half inside the frame. So it leaves out the ones cut by the edge, says so behind the mark, and stays "≈". The finished set has the real counts.

**Too few.** (Settled in WP-2.4g3: each kind has one main class, `vehicle` for car parks and `container` for terminals; only it is marked "Few to test on" and offered "Use N", up to 1000. Other classes with boxes show the expected count, or "none expected".) A class with boxes is marked when the test split is expected to have fewer than **100** objects: the standard error of a rate from *n* independent objects is at most 0.5/√n, so 5 points at 100 and 11 at 20. Objects in one image are alike, so the true error is larger; the mark says that. In training, fewer than **20** images with the class is marked (chosen, no source). The line reads "Few to test on: 24" with a button **Use 100**, the smallest multiple of 20 that passes. Classes without boxes are judged by images, and only in the table: in 100 car park images a building is in the frame of 13 training images and 1 test image.

**Noise** above the rule is a caveat before the start as well, with a button that sets the samples and changes the time.

## 4 What the services lack

All in `orss.services`; HTTP, MCP and the Studio pass names. New fields are added to the present models, none is taken away. "Chip" stays the word in the API, "image" on screen.

| Route (operation id) | Shape |
|---|---|
| `GET /dataset-kinds` (`listDatasetKinds`) | `DatasetKind[]`, below |
| `GET /projects/{slug}/datasets` (`listDatasets`) | `{datasets: DatasetSummary[]}` |
| `POST /projects/{slug}/datasets` (`createDataset`) | `{kind}` or `{copy_of}`, `name?` → 201 `DatasetSummary`. The service picks free name and seed |
| `DELETE /projects/{slug}/datasets/{name}` (`deleteDataset`) | → `{freed_bytes}`; 409 `project_busy` while it is built |
| `GET /projects/{slug}/datasets/{name}/plan` (`planDataset`, there) | adds `made`, `time: {low_s, high_s, measured_here}`, `needs`, `waits_for` |
| `GET /projects/{slug}/datasets/{name}/objects` (`countDatasetObjects`) | `{drawn, classes: ClassForecast[]}`; kept per revision |
| `POST /projects/{slug}/datasets/{name}/get-data` (`fetchDatasetData`) | → 202 `JobStatus`: one job for all of `needs`, on the services of WP-2.14l and 2.14k |
| `GET /jobs/{id}/dataset` (`getDatasetReport`, there) | adds `made`, `left_s`, `classes: ClassCount[]`; true at any time, also after a cancel or a crash |
| `GET /jobs/{id}/dataset/chips` (`listDatasetChips`, there) | adds `chips: ChipSummary[]` and the filters `split`, `class`, `state`, `after` (for what is new) |
| `GET /jobs/{id}/dataset/chips/{chip}` (`getDatasetChip`) | `ChipDetail`: the draw in words and numbers, objects, noise, files with bytes |
| `GET /jobs/{id}/dataset/chips/{chip}/picture.png` (`getDatasetChipPicture`) | `?layer=none&size=128`; layers from the kind; ETag. `overlay.png` stays |
| `POST /jobs/{id}/dataset/resume` (`resumeDataset`) | `{made_only: false}` → 202 `JobStatus`: a new job on **that job's** revision; with `made_only`, the set of the first scenes that are all made, its `count` set to match |
| `POST /jobs/{id}/dataset/export` (`exportDataset`) | `{format: "coco" \| "yolo" \| "masks", layers: []}` → 202 `JobStatus` of `dataset.export` |
| `GET /jobs/{id}/file` (`downloadJobFile`) | the one file an export made, with ranges |
| `POST /jobs/{id}/dataset/open-folder` (`openDatasetFolder`) | 204; 409 `not_on_this_computer`. Only under `orss studio`; `Info.can_open_folders` says so. No path is taken or given |
| `GET`, `DELETE /projects/{slug}/datasets-cache` | `{used_bytes, unused_bytes}`; deletes only what no set or paused build uses |

```python
DatasetKind:    id "car-parks" · title · about · sensors: SensorChoice[] · controls: Control[]
                layers: Layer[] · classes: {id, title, boxes}[] · unavailable: str | None
                first: {count, time, bytes, classes: ClassForecast[]}, for the page before a set exists
SensorChoice:   id · title · gsd_m: Range · bands: int · patch: a merge patch of the document
Control:        id · title · group "scene"|"light"|"air"|"view" · type "range"|"int_range"|"share"
                path "/car_park/occupancy" · min · max · step · unit · ends ("new", "worn") | None
                about: str (behind the mark)
Layer:          id "objects" · title · type "boxes"|"classes"|"amount" · unit | None
DatasetSummary: name · title · kind · count · made · job_id · preview_job_id · changed: bool
                state "draft"|"queued"|"running"|"paused"|"failed"|"ready" · left_s · bytes
                cover: up to 4 chip ids · updated_utc
Need:           what "data"|"models" · title · bytes · licence · required: bool
ClassForecast:  id · boxes: bool · objects: {split: int} · images: {split: int}
                few: "test"|"train"|None · images_needed: int | None
ClassCount:     id · objects: {split: int} | None (no boxes) · images: {split: int} · area: fraction
                few: "test"|"train"|None
ChipSummary:    id · split · recipe · state "made"|"reused"|"failed" · objects: {class: int}
                seconds · noise_over_rule: bool · error: str | None
ChipDetail:     a ChipSummary, and draw: {title, value, unit}[] · objects_list: {class, bbox_px, inside}[]
                noise: fraction of the sensor's · files: {name, bytes}[]
```

**The page draws what the kind says.** Scene cards, sensors, sliders, layers and classes all come from `listDatasetKinds`, so the container terminal (WP-2.13k), a saved scene or place on the map (WP-2.11k, 2.10c) and water are each a new entry with its recipe, not a new screen. Water brings depth, a label with a unit: hence the layer type `amount`. A kind that cannot be used yet is not shown. More than four cards scroll.

**The job.**
- `dataset.build` writes one line per finished chip to `chips.jsonl` in its output folder, beside `dataset/`. Report, list and pictures read that and the cache, so they work in every state.
- `dataset.preview` `{dataset, images: 4}` renders at 16 samples into a folder of its own; the chip routes answer for it too. A new preview replaces the one before.
- Only one build runs at a time (`OperationSpec.one_at_a_time`), others wait in the queue. Today two builds take both job slots, and a simulation waits for hours.
- While a build runs the computer does not go to sleep by itself (macOS and Windows; the lid still counts). This has to be tried; the time left is wrong otherwise.
- Pause is the present cancel. Nothing resumes by itself after a restart of the computer.

## 5 The same through MCP

| Step on the page | Tool |
|---|---|
| Scene, sensor | `list_dataset_kinds`, `new_dataset {project, kind, sensor?, count?}` (new) |
| Varies | `patch_document`, as for any document |
| Preview | `preview_dataset` (new), then `watch_job`, which brings the pictures with boxes |
| Time, disk, objects, too few | `plan_dataset`, with `classes`, `needs` and one `next_step` |
| Get data | `get_dataset_data` (new); the model tells the size first |
| Make, resume, finish early | `start_dataset`, adding `resume_job` and `made_only` |
| Watch, pause | `watch_job`, `cancel_job` |
| Look, numbers | `get_dataset_report`, `view_dataset_chip` with `layer` |
| Export | `export_dataset` (new); returns the name and size of the file |

Every answer keeps its bounded size. Kinds, controls, classes and layers have the ids of section 4 everywhere. A set begun by a model shows on the page at once, and the other way round.

## 6 Words

Counted at 1280 px as first shown, without numbers, units and the frame (rail and top bar, 10 words). A test counts them. The rule for all pages is about 50 with the frame; hence the limit of 40.

| Screen | Visible text | Words | Limit |
|---|---|---|---|
| Choosing, preview | None, Objects, Classes, Materials, Shadow · Scene, Car parks, Lawns · Sensor, Drone camera · Images · Varies: Cars, Wear "new to worn", Light, Air "clear to hazy", View · Objects, Vehicles · Preview, Make 100 images | 30 | 40 |
| with few objects | adds: Few to test on, Use 100 | 35 | 40 |
| Data missing | Get data in place of Make 100 images | 30 | 40 |
| Running | left, of, vehicles, failed, Pause | 5 | 15 |
| Paused | Paused, of, vehicles, Resume, Finish with 43 | 6 | 15 |
| Failed | the cause (at most 6 words), of, kept, one button | 11 | 20 |
| Finished | the layers · images · All, Train, Val, Test, New · Classes, Objects, Images, Area · the classes · Export, More, Open folder | 25 | 40 |
| One image | the layers · Objects, Light, Air, View, Noise, Files · split and class names | 16 | 30 |
| Sets | names · Ready, Paused · New | 4 + names | 15 |

Behind the marks, at most 40 words each: what varies and that no range is measured; what the time rests on; how objects are counted; the rule for too few; splits, and that the layouts of car parks are familiar ones. The last is also a caveat of every finished car park set, because it changes what a test score means.

## 7 Packages

About a day each, in this order. Every criterion is a Playwright journey against a real `orss serve` with images of 64 pixels, with a screenshot. In a service package the browser opens the addresses themselves.

| Package | Acceptance | Then one can |
|---|---|---|
| **2.4g1** Kinds and sets, service | 1. The browser shows the kinds, with a valid path for every control (setting each to its ends gives a valid document). 2. Two sets of one kind get different seeds, and a list with states. 3. A copy equals its original but for name and seed | make a dataset document without writing one |
| **2.4g2** A build one can see into, service | 1. While it runs, the third image opens with its boxes at its address. 2. After a stop and start of the server, after a cancel and after a killed worker the list still has every image made. 3. Resume renders none again, also when the document has changed. 4. Finish early gives a set that passes `orss dataset check`. 5. A second build waits; a simulation does not | watch and resume a build over HTTP |
| **2.4g3** Honest plan, service | 1. After 4 images the plan says "measured here", and its range holds the time of the next 8. 2. For 12 images the forecast is within 10 %, or 2, of the labelled vehicles that are at least half inside the frame (90 against 91 when tried). 3. 20 images are marked few, and the number proposed is not. 4. Without spectra `needs` names them, and one request gets them (from a local stand-in) | know time, disk and objects before starting |
| **2.4g4** Preview, service | 1. The first picture opens before the second is made. 2. The boxes equal those of the same scene in the full set, to 1 pixel. 3. A new preview removes the last one's files | see four examples in minutes |
| **2.4g5** Studio: choose, preview, make | 1. From an empty workspace, by mouse and by keyboard alone, to a running build in four steps. 2. A slider changes the saved document and Undo takes it back; an edit made elsewhere is not written over. 3. "Few" is shown, and its button removes it. 4. Without data there is one button, and no text names a terminal. 5. The set is listed under Documents, and not under Simulate. 6. At 1440, 1024 and 390 px, within the words of section 6 | **make a training set in the Studio** |
| **2.4g6** Studio: running, paused, failed, several sets | 1. Images appear without a reload; the page closed and opened again shows the same. 2. Pause, Resume and Finish early work. 3. A full disk (faked) shows its cause and its button. 4. Three sets are told apart, copied and removed. 5. With 1000 images the page stays under 400 pictures and answers a press within 100 ms | leave a long build alone |
| **2.4g7** Studio: look and numbers | 1. Class and split filters show exactly the images the manifest says. 2. Arrow keys go through the set in every layer; the boxes lie on the vehicles. 3. The table's numbers equal `check.json`. 4. More makes only the new ones. 5. Every caveat of the report is there | judge a set |
| **2.4g8** Export, folder, space | 1. A downloaded COCO file loads, and its boxes equal the set's. 2. YOLO text files give back the same boxes within half a pixel. 3. Open folder opens that folder and cannot be made to open another. 4. Freeing space leaves every set whole | train with it |
| **2.4g9** MCP | A real model session goes from nothing to a finished set of 8 images by the steps of section 5; the set is then opened in the Studio | ask a model for a training set |
| **2.4g10** Container terminals | A terminal set is chosen, previewed and made on the page **without a change under `studio/src`** but its picture | a second real kind |

Review: g2, g3 and g8 with a robustness review, g8 also for security (paths, archives, opening folders); g5 to g7 by a usability reviewer. g5 needs WP-2.14m for the parts of its data button.

Later, each with its own design: satellites as sensors of a set (a dataset has one frame camera within 400 to 1000 nm today, so Sentinel-2 or Dragonette need a change of the dataset document and a scientific review); water; places from the map.

**Not in it:** labels drawn by hand, training a network, building on several computers, editing one image of a set.

## 8 Decisions for the owner

| | Question | Recommendation |
|---|---|---|
| 1 | 100 images as the start (a night's work), or 20 (under an hour)? | 100: with 20 the test split is too small to mean anything. The preview gives the quick success |
| 2 | Is **Datasets** a place of its own at the foot of the rail, or a fourth stage after Look? | Its own place: the three stages make one image, and a set does not come out of them |
| 3 | YOLO beside COCO in the first version? | Yes, it is small, and many detection tools read it. Others when asked for |
