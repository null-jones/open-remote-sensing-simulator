# How the Studio looks and talks

The model is [bench.html](bench.html): open it in a browser. The parts are in `studio/src/ui`; `mise exec -- pnpm dev` in `studio/` shows them all at `/ui`. Pictures: [set up](screens/setup.png), [with Sentinel-2](screens/setup-sentinel2.png), [simulating](screens/simulating.png), [looking](screens/looking.png), [one pixel's light](screens/looking-light.png), [phone](screens/phone.png).

## Rules

1. **Few words.** A screen shows pictures, names, values and units. No sentences, except a refusal and the way out of it. At most about 50 words on a screen at 1440 px; count them. If a control needs a sentence, change the control.
2. **Everything else is behind the information mark** (`Info`): why, how it was worked out, what it leaves out. It opens on hover, keyboard focus and tap, and closes with Escape. Never put anything only in a `title`. A note covers neither a picture nor what it explains: give pictures `data-ui-picture`, and use `Panel`, which marks its own subject.
3. **What changes the meaning of a number is seen without opening anything.** `≈` in the caution colour (`Value approx`) for a figure that rests on something not measured, with a word beside it saying which; hollow points in a chart. Everything else that limits a result goes in `Caveats`: a count with the worst severity, then short titles, then details. A drawing that is not a simulation carries one word, "Preview".
4. **A finished picture names the settings it was made with**: scene, sensor, time, air. They come from the run's own record, never from the controls. When the controls have moved on, "changed" stands under Set up, and the picture and its line stay as they are.
5. **One next step.** One `main` button on a screen, in the accent colour. The accent also marks what is chosen and what is done, and nothing else. When the step is refused, the button is off and one line above it says why, with a button that fixes it if there is a fix.
6. **The picture is the brightest thing.** Greys around it have no tint, and the area next to it is dark in both themes.
7. **Colour never speaks alone.** A severity has its own shape and a spoken word; pixel 1, 2 and 3 have a number and a shape. Text has a contrast of 4.5 to 1, shapes 3 to 1 (`tokens.test.ts` measures it).
8. **Numbers are exact.** Digits of equal width, the unit always there, a dash for no value, a point as the decimal mark. Every slider also takes a typed number.
9. **Motion explains what changed**, in 120 ms (a control answers) or 200 ms (something moves), and can be interrupted. Use the two tokens: they are zero for people who ask for less motion.
10. **Three widths.** 1440 px, 1024 px, and 390 px for watching a run and looking at results. Everything works by keyboard.

Say it plainly and in sentence case: "Stop", "Follow its light", "changed". No text smaller than 13 px, no capitals for emphasis, no exclamation marks.

## What each page must change

| Page today | Becomes | Changes |
|---|---|---|
| Frame (`App.tsx`) | the stage rail | Tabs become Set up, Simulate, Look; Documents at the foot of the rail. Theme becomes a small button |
| Projects | the menu at the top left | The paragraph about what a project holds goes behind a mark. The example opens in Set up, not in an editor |
| Documents | a panel behind "Documents" | The editor stays. Set up writes the same files. "Nothing is written until you save" goes; the state of the file (saved, changed) says it |
| Runs | Simulate | No operation to choose: the button in Set up starts the run. The page shows the live picture, time left, paths and noise. Log and technical detail behind a mark; earlier runs in the project menu |
| Images | Look | The line with the picture's settings on top; the mouse help behind a mark; warnings become `Caveats`; opens with a visible stretch and three pixels already picked |
| 3D view | the main picture of Set up | The warning bar becomes "Preview" and a mark. Reset, exposure and the object list go into a panel; the sensor's pixels are drawn on the ground |

Until a page is changed it keeps `styles.css`; the new parts work beside it inside an element with the class `ui`. New pages use only `studio/src/ui`.

## Words on screen

Counted at 1440 px as first shown: 207 → 45 in Set up, 96 → 27 in Simulate, 153 → 40 in Look (numbers not counted).

## Pretend in the prototype

The 3D view is 15 photographs of the real one, about an hour apart on 1 May, and cannot be turned. The sharpening is noise added to one finished run, always the UAV camera's; its noise figures come from another car park. The other sensors' pictures average that run. Air changes no picture. Other scenes, adding a sensor and the project menu are not built. "End at 2490 nm" is a proposal.

## Licences

Font: a renamed Latin subset of Source Sans 3 (© 2023 Adobe), SIL Open Font License 1.1, text in `studio/src/ui/fonts/OFL.txt`. 3D models in the pictures: Comrade1280 and Daniel Zhabotinsky (CC BY 4.0, Sketchfab); Rob Tuytel, Rico Cilliers, James Ray Cock and Jenelle van Heerden (CC0, Poly Haven).
