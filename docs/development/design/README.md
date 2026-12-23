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
| 3D view | the main picture of Set up | Its "Preview" marks and grey sky stay. Reset, exposure and the object list go into a panel; the sensor's pixels are drawn on the ground |

Until a page is changed it keeps `styles.css`; the new parts work beside it inside an element with the class `ui`. New pages use only `studio/src/ui`.

## Words on screen

Counted at 1440 px as first shown: 207 → 45 in Set up, 96 → 27 in Simulate, 153 → 40 in Look (numbers not counted).

## Pretend in the prototype

The 3D view is 15 photographs of the real one, about an hour apart on 1 May, and cannot be turned. The sharpening is noise added to one finished run, always the UAV camera's; its noise figures come from another car park. The other sensors' pictures average that run. Air changes no picture. Other scenes, adding a sensor and the project menu are not built. "End at 2490 nm" is a proposal.

## Licences

Font: a renamed Latin subset of Source Sans 3 (© 2023 Adobe), SIL Open Font License 1.1, text in `studio/src/ui/fonts/OFL.txt`.

The car park in [bench.html](bench.html) and in the pictures under `screens/` uses 3D models under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Which of the library's models appear was not recorded and cannot be told from the pictures, so every vehicle model that the car park recipe can park, and its street lamp, are credited here. All of them were changed: cut from their pack where they came in one, turned and scaled to real dimensions, simplified into levels of detail, and their colour textures replaced by measured spectra of paint, glass, rubber, plastic and metal. Further changes are listed per model.

| Model (name in the library) | Title and source | Author | Also changed |
|---|---|---|---|
| City car, five-door | [Generic passenger car pack](https://sketchfab.com/3d-models/generic-passenger-car-pack-20f9af9b8a404d5cb022ac6fe87f21f5) | Comrade1280 | — |
| Compact five-door hatchback | [Generic passenger car pack](https://sketchfab.com/3d-models/generic-passenger-car-pack-20f9af9b8a404d5cb022ac6fe87f21f5) | Comrade1280 | — |
| Five-door supermini hatchback | [Ace '11 - Low Poly model](https://sketchfab.com/3d-models/ace-11-low-poly-model-055ff8a21b8d4d279debca089e2fafcd) | Daniel Zhabotinsky | number plates and badges removed, tyre lettering painted out |
| Compact four-door saloon car | [Kiri '10 - Low poly model](https://sketchfab.com/3d-models/kiri-10-low-poly-model-7fd6e15785fa4aa9bfd6e31eb7c97ba6) | Daniel Zhabotinsky | number plates and badges removed, tyre lettering painted out |
| Four-door saloon car | [Generic passenger car pack](https://sketchfab.com/3d-models/generic-passenger-car-pack-20f9af9b8a404d5cb022ac6fe87f21f5) | Comrade1280 | — |
| Five-door estate car | [Generic passenger car pack](https://sketchfab.com/3d-models/generic-passenger-car-pack-20f9af9b8a404d5cb022ac6fe87f21f5) | Comrade1280 | — |
| Large estate car, 1980s style | [Fairheaven SW '84 - Low poly model](https://sketchfab.com/3d-models/fairheaven-sw-84-low-poly-model-aa0becb6e854422596cac6b21bf79787) | Daniel Zhabotinsky | number plates and badges removed, tyre lettering painted out |
| Compact five-door sport utility vehicle | [Urban '10 - Low poly model](https://sketchfab.com/3d-models/urban-10-low-poly-model-2866efdfa943484391ef8313768e074d) | Daniel Zhabotinsky | number plates and badges removed, tyre lettering painted out |
| Large five-door sport utility vehicle | [Generic passenger car pack](https://sketchfab.com/3d-models/generic-passenger-car-pack-20f9af9b8a404d5cb022ac6fe87f21f5) | Comrade1280 | — |
| Short-wheelbase two-door off-road vehicle | [Generic passenger car pack](https://sketchfab.com/3d-models/generic-passenger-car-pack-20f9af9b8a404d5cb022ac6fe87f21f5) | Comrade1280 | lettering painted out |
| Large multi-purpose vehicle | [Generic passenger car pack](https://sketchfab.com/3d-models/generic-passenger-car-pack-20f9af9b8a404d5cb022ac6fe87f21f5) | Comrade1280 | — |
| Full-size panel van, 1990s style | [Shvan '92 - Low poly model](https://sketchfab.com/3d-models/shvan-92-low-poly-model-09d718c9cf72401b8534d265a06a803f) | Daniel Zhabotinsky | number plates and badges removed, tyre lettering painted out |
| Large panel van | [Generic civil service vehicles pack](https://sketchfab.com/3d-models/generic-civil-service-vehicles-pack-8ff2a13f30914932a70c7950cfa58465) | Comrade1280 | decals removed |
| Extended-cab pickup | [Generic passenger car pack](https://sketchfab.com/3d-models/generic-passenger-car-pack-20f9af9b8a404d5cb022ac6fe87f21f5) | Comrade1280 | — |
| Long-bed dual-rear-wheel pickup with a load | [Lightbody '90 MD Pickup - Low poly model](https://sketchfab.com/3d-models/lightbody-90-md-pickup-low-poly-model-3b3ac59245c44872b06ad85673be9643) | Daniel Zhabotinsky | number plates and badges removed, tyre lettering painted out |
| Three-door fastback coupe, 1990s style | [Generic passenger car pack](https://sketchfab.com/3d-models/generic-passenger-car-pack-20f9af9b8a404d5cb022ac6fe87f21f5) | Comrade1280 | — |
| Mid-engined two-seat sports car | [Generic passenger car pack](https://sketchfab.com/3d-models/generic-passenger-car-pack-20f9af9b8a404d5cb022ac6fe87f21f5) | Comrade1280 | — |
| Street lamp column with two lanterns | [Medellin Street Lamp](https://sketchfab.com/3d-models/medellin-street-lamp-6cfedb57645b42b4a11d6c06411014b6) | Sebastian ramirez muñoz | — |

The lamp posts may be that last model or simple shapes; which was not recorded either.

Trees and shrubs: CC0 models by Rob Tuytel, Rico Cilliers, James Ray Cock and Jenelle van Heerden (Poly Haven).
