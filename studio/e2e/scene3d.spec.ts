// WP-2.3b: the 3D view, driven in a real browser against the real server.
import { mkdirSync, writeFileSync } from 'node:fs';
import path from 'node:path';

import type { APIRequestContext, Page } from '@playwright/test';

import { createProject, expect, nextTheme, saveExample, shot, test } from './server';

type Vec = [number, number, number];

const colour = (rgb: 'red' | 'blue' | 'green') => {
  const at = { red: [0.7, 0.03, 0.03], blue: [0.03, 0.05, 0.6], green: [0.04, 0.5, 0.05] }[rgb];
  // Flat from 580 nm (red), below 500 nm (blue) or between (green).
  const [r, g, b] = at as [number, number, number];
  return `reflectance: {type: tabulated, wavelength_nm: [380, 490, 500, 580, 590, 900], values: [${b}, ${b}, ${g}, ${g}, ${r}, ${r}]}`;
};

const box = (name: string, east: number, north: number, material: string, id: number, more = '') =>
  `  ${name}:
    geometry: {type: box, size_m: [4, 4, 2]}
    transform: {translation_m: [${east}, ${north}, 1]}
    material: ${material}
    semantic_class: ${name}
    instance_id: ${id}
${more}`;

// A level grey ground under a sun at zenith 30 in the south: a level surface in sun shows
// exactly its own colour. Red is east, blue is north, green is west; north-east is empty.
const COMPASS = `kind: scene
schema_version: 0
sun: {type: angles, solar_zenith_deg: 30, solar_azimuth_deg: 180}
ground: {material: grey}
objects:
${box('east_box', 12, 0, 'red', 1)}${box('north_box', 0, 12, 'blue', 2)}${box('west_box', -12, 0, 'green', 3)}materials:
  grey: {reflectance: 0.5}
  red: {${colour('red')}}
  blue: {${colour('blue')}}
  green: {${colour('green')}}
`;

const run = (scene: string, extra = '') => `kind: run
schema_version: 0
scene: {path: scenes/${scene}.yaml}
sensor: {path: sensors/uav.yaml}
atmosphere: {path: atmospheres/clear.yaml}
seed: 1
outputs: [radiance]
${extra}`;

async function put(
  request: APIRequestContext,
  slug: string,
  kind: string,
  name: string,
  content: string,
) {
  const url = `/api/v1/projects/${slug}/documents/${kind}/${name}`;
  const head = await request.get(`${url}/history?limit=1`);
  const base = head.ok() ? (await head.json()).revisions[0].revision_id : null;
  const response = await request.put(url, {
    data: { content, base_revision: base, author: 'test' },
  });
  expect(response.ok(), await response.text()).toBe(true);
}

async function project(request: APIRequestContext, slug: string) {
  await createProject(request, slug);
  await saveExample(request, slug, 'sensor', 'uav_multispectral', 'uav');
  await saveExample(request, slug, 'atmosphere', 'clear_continental', 'clear');
  await put(request, slug, 'scene', 'compass', COMPASS);
}

const canvas = (page: Page) => page.getByRole('application');

/** The tools and the list of objects, which are behind "Details". */
async function details(page: Page) {
  const button = page.getByRole('button', { name: 'Details', exact: true });
  if ((await button.getAttribute('aria-expanded')) === 'false') await button.click();
}

/** Wait until the picture of the current documents is drawn, with the tools open. */
async function drawn(page: Page) {
  await details(page);
  await expect(canvas(page)).toHaveAttribute('data-frames', /\d+/);
  await expect(page.locator('.view3d-progress')).toHaveCount(0);
  // Not the coarse first picture: the full one.
  await expect(canvas(page)).toHaveAttribute('data-detail', 'full');
}

/** What is behind the information button beside "Preview". */
async function about(page: Page) {
  const region = page.getByRole('region', { name: 'About this preview' });
  if (!(await region.count()))
    await page.getByRole('button', { name: 'About this preview' }).click();
  return region;
}

/** Where a point of the scene (east, north, up) is on the page, by the camera in use. */
async function at(page: Page, point: Vec) {
  return canvas(page).evaluate((element, p) => {
    const stage = (element as unknown as { orssStage: { project(p: Vec): [number, number] } })
      .orssStage;
    const [x, y] = stage.project(p as Vec);
    const rect = element.getBoundingClientRect();
    return { x, y, page: [rect.left + x, rect.top + y] as [number, number] };
  }, point);
}

/** The colour drawn at a point of the canvas, read from its own pixels. */
async function pixel(page: Page, x: number, y: number) {
  await page.waitForTimeout(150); // a frame after the last change
  return canvas(page).evaluate(
    (element, [px, py]) => {
      const source = element as HTMLCanvasElement;
      const copy = document.createElement('canvas');
      copy.width = copy.height = 1;
      const context = copy.getContext('2d')!;
      const scale = source.width / source.clientWidth;
      context.drawImage(source, px! * scale, py! * scale, 1, 1, 0, 0, 1, 1);
      return [...context.getImageData(0, 0, 1, 1).data].slice(0, 3) as Vec;
    },
    [x, y],
  );
}

const colourAt = async (page: Page, point: Vec) => {
  const found = await at(page, point);
  return pixel(page, found.x, found.y);
};

const dominant = ([r, g, b]: Vec) =>
  r > g + 40 && r > b + 40 ? 'red' : g > r + 40 && g > b + 40 ? 'green' : b > r + 40 ? 'blue' : '';

test('from above, east is right, north is up and nothing is mirrored', async ({
  page,
  request,
}) => {
  await project(request, 'top');
  await page.goto('/p/top/view3d/scene/compass');
  await drawn(page);
  await page.getByRole('button', { name: 'Top', exact: true }).click();
  const middle = await at(page, [0, 0, 0]);
  const east = await at(page, [12, 0, 2]);
  const north = await at(page, [0, 12, 2]);
  const west = await at(page, [-12, 0, 2]);
  expect(east.x).toBeGreaterThan(middle.x + 50);
  expect(Math.abs(east.y - middle.y)).toBeLessThan(2);
  expect(north.y).toBeLessThan(middle.y - 50);
  expect(Math.abs(north.x - middle.x)).toBeLessThan(2);
  expect(west.x).toBeLessThan(middle.x - 50);
  // And the pixels there are what stands there.
  expect(dominant(await pixel(page, east.x, east.y))).toBe('red');
  expect(dominant(await pixel(page, north.x, north.y))).toBe('blue');
  expect(dominant(await pixel(page, west.x, west.y))).toBe('green');
  expect(dominant(await colourAt(page, [0, -12, 0]))).toBe('');
  // The north arrow points up.
  await expect(page.locator('.view3d-north path')).toHaveAttribute(
    'transform',
    /rotate\(-?0(\.0+)?/,
  );
  await shot(page, '3d-top-dark');
});

test('a level surface in the sun shows the colour of its reflectance, and casts shadows north', async ({
  page,
  request,
}) => {
  await project(request, 'colour');
  await page.goto('/p/colour/view3d/scene/compass');
  await drawn(page);
  await page.getByRole('button', { name: 'Top', exact: true }).click();
  // One stop down, where 0.4 is white at 0, a reflectance of 0.5 is linear 0.625: sRGB 207
  // (IEC 61966-2-1); 3 units for the renderer's rounding.
  await page.getByRole('slider', { name: 'Exposure' }).fill('-1');
  await expect
    .poll(async () => Math.abs((await colourAt(page, [8, 8, 0]))[0] - 207))
    .toBeLessThan(4);
  for (const channel of await colourAt(page, [8, 8, 0]))
    expect(Math.abs(channel - 207)).toBeLessThan(4);
  // The sun is in the south: the shadow of a box lies to its north, not to its south.
  const north = await colourAt(page, [12, 2.6, 0]);
  const south = await colourAt(page, [12, -2.6, 0]);
  expect(north[0]).toBeLessThan(south[0] - 40);
  await expect(page.locator('.view3d-mark').first()).toContainText('Preview');
  await expect(await about(page)).toContainText('not a simulated image');
  await expect(await about(page)).toContainText('zenith 30.0°, azimuth 180.0°');
});

test('from the sensor, the footprint corners are the image corners', async ({ page, request }) => {
  await project(request, 'sensor');
  await put(
    request,
    'sensor',
    'run',
    'oblique',
    run('compass', 'acquisition: {view_zenith_deg: 25, view_azimuth_deg: 120}\n'),
  );
  await page.goto('/p/sensor/view3d/run/oblique');
  await drawn(page);
  await page.getByRole('button', { name: 'Sensor', exact: true }).click();
  await expect(canvas(page)).toHaveAttribute('data-view', 'sensor');
  const info = await (await request.get('/api/v1/projects/sensor/view3d?run=oblique')).json();
  const size = await canvas(page).evaluate((e) => [e.clientWidth, e.clientHeight]);
  const corners: [number, number][] = [
    [0, 0],
    [size[0]!, 0],
    [size[0]!, size[1]!],
    [0, size[1]!],
  ];
  // The canvas has the image's shape, and each corner of the footprint lands in its corner.
  expect(size[0]! / size[1]!).toBeCloseTo(info.camera.columns / info.camera.rows, 2);
  for (const [i, [east, north]] of (info.camera.footprint_m as [number, number][]).entries()) {
    const found = await at(page, [east, north, 0]);
    expect(Math.abs(found.x - corners[i]![0])).toBeLessThan(1);
    expect(Math.abs(found.y - corners[i]![1])).toBeLessThan(1);
  }
  expect(dominant(await colourAt(page, [12, 0, 2]))).toBe('red');
  await shot(page, '3d-sensor-dark');
});

test("the run's own sun is used and said", async ({ page, request }) => {
  await project(request, 'sun');
  await put(
    request,
    'sun',
    'run',
    'noon',
    run('compass', 'acquisition: {solar_zenith_deg: 5, solar_azimuth_deg: 90}\n'),
  );
  await page.goto('/p/sun/view3d/run/noon');
  await drawn(page);
  await expect(await about(page)).toContainText(/the run's own sun.*zenith 5\.0°, azimuth 90\.0°/);
});

test('clicking an object tells all about it and leads to it in the document and back', async ({
  page,
  request,
}) => {
  await project(request, 'pick');
  await page.goto('/p/pick/view3d/scene/compass');
  await drawn(page);
  await page.getByRole('button', { name: 'Top', exact: true }).click();
  const north = await at(page, [0, 12, 2]);
  await page.mouse.click(...north.page);
  const selected = page.getByRole('region', { name: 'Selected' });
  await expect(selected.getByRole('heading')).toHaveText('north_box');
  await expect(selected).toContainText('4.00 × 4.00 × 2.00 m');
  await expect(selected).toContainText('2.00 m, base at 0.00 m');
  await expect(selected).toContainText('blue');
  await shot(page, '3d-picked-dark');
  await selected.getByRole('link', { name: 'Show in document' }).click();
  await expect(page).toHaveURL(/documents\/scene\/compass\?object=north_box/);
  await expect(page.locator('.cm-activeLine')).toContainText('north_box:');
  // And back: the object the cursor is in is selected in the view.
  await page.locator('.cm-line', { hasText: 'semantic_class: west_box' }).click();
  await page.getByRole('button', { name: '3D view', exact: true }).click();
  await expect(page).toHaveURL(/view3d\/scene\/compass\?select=west_box/);
  await expect(page.getByRole('region', { name: 'Selected' }).getByRole('heading')).toHaveText(
    'west_box',
  );
});

test('failing a geometry check marks the object', async ({ page, request }) => {
  await project(request, 'marks');
  await put(
    request,
    'marks',
    'scene',
    'sunk',
    COMPASS.replace('translation_m: [0, 12, 1]', 'translation_m: [0, 12, -8]'),
  );
  await page.goto('/p/marks/view3d/scene/sunk');
  await drawn(page);
  await expect(
    page.getByRole('button', { name: /north_box.*fails a geometry check/ }),
  ).toBeVisible();
  const checks = page.getByRole('region', { name: 'Geometry checks' });
  await expect(
    checks.getByRole('button', { name: 'north_box is below the ground', exact: true }),
  ).toBeVisible();
  // The advice is behind the information mark, not on screen.
  await expect(checks).not.toContainText('translation_m');
  await checks.getByRole('button', { name: 'About: north_box is below the ground' }).click();
  await expect(checks).toContainText('translation_m');
});

test('a check line selects and frames what it names', async ({ page, request }) => {
  await project(request, 'pairs');
  // west_box pushed into east_box
  await put(
    request,
    'pairs',
    'scene',
    'met',
    COMPASS.replace('translation_m: [-12, 0, 1]', 'translation_m: [11, 0, 1]'),
  );
  await page.goto('/p/pairs/view3d/scene/met');
  await drawn(page);
  const before = await at(page, [12, 0, 1]);
  await page.getByRole('button', { name: 'east_box overlaps west_box', exact: true }).click();
  // Both come to the middle of the picture, and nearer.
  const box = (await canvas(page).boundingBox())!;
  const after = await at(page, [11.5, 0, 1]);
  expect(Math.hypot(after.x - box.width / 2, after.y - box.height / 2)).toBeLessThan(
    box.width * 0.1,
  );
  const north = await at(page, [11.5, 2, 1]);
  const south = await at(page, [11.5, 0, 1]);
  expect(Math.hypot(north.x - south.x, north.y - south.y)).toBeGreaterThan(20);
  expect(after).not.toEqual(before);
  await shot(page, '3d-check-framed-dark');
  await page.getByRole('button', { name: 'Top', exact: true }).click();
  await page.getByRole('button', { name: 'east_box overlaps west_box', exact: true }).click();
  const top = await at(page, [11.5, 0, 1]);
  expect(Math.hypot(top.x - box.width / 2, top.y - box.height / 2)).toBeLessThan(box.width * 0.1);
});

test('by class and by material colour each object by name', async ({ page, request }) => {
  await project(request, 'modes');
  await page.goto('/p/modes/view3d/scene/compass');
  await drawn(page);
  await page.getByRole('button', { name: 'Top', exact: true }).click();
  const natural = await colourAt(page, [12, 0, 2]);
  await page.getByRole('button', { name: 'By class' }).click();
  const legend = page.getByRole('region', { name: 'Legend' });
  await expect(legend).toContainText('east_box');
  const byClass = await colourAt(page, [12, 0, 2]);
  expect(byClass).not.toEqual(natural);
  await shot(page, '3d-by-class-dark');
  await page.getByRole('button', { name: 'By material' }).click();
  await expect(legend).toContainText('grey');
  await page.getByRole('button', { name: 'Natural colour' }).click();
  expect(await colourAt(page, [12, 0, 2])).toEqual(natural);
});

test('the picture follows a saved document', async ({ page, request }) => {
  await project(request, 'follow');
  await page.goto('/p/follow/view3d/scene/compass');
  await drawn(page);
  await page.getByRole('button', { name: 'Top', exact: true }).click();
  expect(dominant(await colourAt(page, [12, 12, 2]))).toBe('');
  const before = await canvas(page).getAttribute('data-revision');
  await put(
    request,
    'follow',
    'scene',
    'compass',
    COMPASS.replace('translation_m: [12, 0, 1]', 'translation_m: [12, 12, 1]'),
  );
  await expect(canvas(page)).not.toHaveAttribute('data-revision', before!);
  await expect.poll(async () => dominant(await colourAt(page, [12, 12, 2]))).toBe('red');
  await page.getByRole('button', { name: /east_box/ }).click();
  await expect(page.getByRole('region', { name: 'Selected' })).toContainText('12.00 m north');
});

test('the last simulated picture of the run stands beside it', async ({
  page,
  request,
  server,
}) => {
  await project(request, 'compare');
  await put(request, 'compare', 'run', 'first', run('compass'));
  await page.goto('/p/compare/view3d/run/first');
  await drawn(page);
  const beside = page.getByRole('region', { name: 'Last simulated picture' });
  await expect(beside).toContainText('not produced a picture yet');
  // A job of this run that writes a (synthetic) cube where jobs write theirs.
  const submitted = await request.post('/api/v1/projects/compare/jobs', {
    data: {
      operation: 'test.sleep_count',
      parameters: { steps: 1, step_interval_s: 0 },
      run_name: 'first',
      area: 'outputs',
    },
  });
  const job = (await submitted.json()) as { job_id: string };
  await expect
    .poll(async () => (await (await request.get(`/api/v1/jobs/${job.job_id}`)).json()).state)
    .toBe('succeeded');
  server.sample('compare', job.job_id, 64, 80, 8);
  await expect(beside.getByRole('img')).toBeVisible();
  await expect
    .poll(() => beside.getByRole('img').evaluate((i: HTMLImageElement) => i.naturalWidth))
    .toBeGreaterThan(0);
  await shot(page, '3d-compare-dark');
});

test('layered ground, parked cars, light theme and a narrow window', async ({ page, request }) => {
  await project(request, 'light');
  await saveExample(request, 'light', 'scene', 'car_park_worn');
  await put(request, 'light', 'run', 'park', run('car_park_worn'));
  await page.goto('/p/light/view3d/run/park');
  await drawn(page);
  await nextTheme(page);
  await expect(await about(page)).toContainText('cm per texel');
  await page.keyboard.press('Escape');
  await shot(page, '3d-park-light');
  await page.getByRole('button', { name: 'Top', exact: true }).click();
  await page.waitForTimeout(200);
  await shot(page, '3d-park-top-light');
  await nextTheme(page);
  await shot(page, '3d-park-top-dark');
  await page.getByRole('button', { name: 'Sensor', exact: true }).click();
  await page.waitForTimeout(200);
  await shot(page, '3d-park-sensor-dark');
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole('button', { name: 'Reset', exact: true }).click();
  await page.waitForTimeout(300);
  const overflow = await page.evaluate(
    () => document.querySelector('main')!.scrollWidth - document.querySelector('main')!.clientWidth,
  );
  expect(overflow).toBeLessThanOrEqual(0);
  await expect(canvas(page)).toBeVisible();
  await shot(page, '3d-narrow-dark');
  // From dark: by way of the system’s theme, which is dark here, to light.
  await nextTheme(page);
  await nextTheme(page);
  // Equal things are folded together; the group opens to its members.
  const group = page.getByRole('button', { name: /^vehicle, \d+$/ });
  await expect(group).toHaveAttribute('aria-expanded', 'false');
  await group.press('Enter');
  await page.getByRole('button', { name: /^car_001 / }).click();
  await shot(page, '3d-narrow-light');
});

test('everything works from the keyboard', async ({ page, request }) => {
  await project(request, 'keys');
  await put(request, 'keys', 'run', 'r', run('compass'));
  await page.goto('/p/keys/view3d/run/r');
  await drawn(page);
  await canvas(page).focus();
  const heading = page.getByRole('region', { name: 'Selected' }).getByRole('heading');
  await page.keyboard.press(']');
  await expect(heading).toHaveText('east_box');
  await page.keyboard.press(']');
  await expect(heading).toHaveText('north_box');
  await page.keyboard.press('[');
  await expect(heading).toHaveText('east_box');
  await page.keyboard.press('t');
  await expect(canvas(page)).toHaveAttribute('data-view', 'top');
  const zoomed = async () => (await at(page, [12, 0, 2])).x;
  const before = await zoomed();
  await page.keyboard.press('+');
  expect(await zoomed()).toBeGreaterThan(before + 10);
  await page.keyboard.press('ArrowRight');
  await expect.poll(zoomed).toBeLessThan(before + 1000);
  await page.keyboard.press('s');
  await expect(canvas(page)).toHaveAttribute('data-view', 'sensor');
  await page.keyboard.press('r');
  await expect(canvas(page)).toHaveAttribute('data-view', 'orbit');
  const start = await zoomed();
  await page.keyboard.press('ArrowLeft');
  await expect.poll(zoomed).not.toBe(start);
  await page.keyboard.press('Escape');
  await expect(heading).toHaveCount(0);
  // The list is a way round the picture: Tab reaches it, Enter selects.
  await page.getByRole('button', { name: /west_box/ }).focus();
  await page.keyboard.press('Enter');
  await expect(heading).toHaveText('west_box');
});

test('without WebGL it says so and still lists the scene', async ({ page, request }) => {
  await project(request, 'nogl');
  await page.addInitScript(() => {
    const original = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (
      this: HTMLCanvasElement,
      type: string,
      ...rest: unknown[]
    ) {
      if (type.includes('webgl')) return null;
      return original.call(this, type as '2d', ...(rest as []));
    } as typeof original;
  });
  await page.goto('/p/nogl/view3d/scene/compass');
  await expect(page.getByRole('alert')).toContainText('WebGL is not available');
  await expect(page.getByRole('button', { name: /north_box/ })).toContainText('2.00 m high');
  await shot(page, '3d-no-webgl-dark');
});

test('documents with errors and a refusal for size are explained', async ({ page, request }) => {
  await project(request, 'errors');
  await put(request, 'errors', 'run', 'later', run('compass'));
  // The scene is changed so that it no longer fits the run's sensor.
  await put(request, 'errors', 'scene', 'compass', COMPASS.replaceAll('590, 900]', '590, 700]'));
  await page.goto('/p/errors/view3d/run/later');
  await expect(page.getByRole('alert')).toContainText('documents have errors');
  await expect(page.getByRole('alert')).toContainText('never extrapolated');
  await shot(page, '3d-error-dark');
  // No scene of primitives can exceed the limits (tests/api covers the real refusal with the
  // limit lowered), so here the server's answer is put in its place.
  await page.route('**/view3d?*', (route) =>
    route.fulfill({
      status: 422,
      json: {
        code: 'view_too_large',
        message: 'the scene has 9000000 triangles; use meshes with fewer triangles',
        error_type: 'ViewTooLargeError',
        field_errors: [],
        issues: [],
        valid: [],
        details: {},
      },
    }),
  );
  await page.goto('/p/errors/view3d/scene/compass');
  await expect(page.getByRole('alert')).toContainText('too large to draw here');
  await expect(page.getByRole('alert')).toContainText('fewer triangles');
});

test('5000 scattered objects: how long it takes', async ({ page, request }) => {
  await project(request, 'many');
  await put(
    request,
    'many',
    'scene',
    'many',
    `kind: scene
schema_version: 0
sun: {type: angles, solar_zenith_deg: 40, solar_azimuth_deg: 150}
ground: {material: a}
materials: {a: {reflectance: 0.1}, p: {reflectance: 0.6}, q: {reflectance: 0.2}}
scatter:
  s:
    count: 5000
    region: {type: rectangle, size_m: [1000, 1000]}
    choices:
      - {geometry: {type: box, size_m: [4.5, 1.8, 1.5]}, material: p, semantic_class: car}
      - {geometry: {type: box, size_m: [5, 2, 2]}, material: q, semantic_class: van}
`,
  );
  const started = Date.now();
  await page.goto('/p/many/view3d/scene/many');
  await drawn(page);
  const first = Date.now() - started;
  const frame = await canvas(page).evaluate((e) =>
    (e as unknown as { orssStage: { frameTime(n: number): number } }).orssStage.frameTime(5),
  );
  const renderer = await page.evaluate(() => {
    const gl = document.createElement('canvas').getContext('webgl2')!;
    const info = gl.getExtension('WEBGL_debug_renderer_info');
    return info ? String(gl.getParameter(info.UNMASKED_RENDERER_WEBGL)) : 'unknown';
  });
  const info = await (await request.get('/api/v1/projects/many/view3d?scene=many')).json();
  console.log(
    `5000 objects: first picture ${first} ms, frame ${frame.toFixed(0)} ms, GLB ${info.glb_bytes} bytes, ${info.triangles} triangles, ${renderer}`,
  );
  await shot(page, '3d-5000-dark');
});

// A square roof 6 m across, 3 m up, its two halves in different material slots.
const ROOF = `v -3 -3 3
v 0 -3 3
v 0 3 3
v -3 3 3
v 3 -3 3
v 3 3 3
usemtl west
f 1 2 3 4
usemtl east
f 2 5 6 3
`;

test('a mesh file is drawn with its slots, and one that is missing is marked by a pin', async ({
  page,
  request,
  server,
}) => {
  await project(request, 'mesh');
  const folder = path.join(server.workspace, 'mesh/documents/scenes/meshes');
  mkdirSync(folder, { recursive: true });
  writeFileSync(path.join(folder, 'roof.obj'), ROOF);
  const mesh = (name: string, file: string, east: number, id: number, more = '') =>
    `  ${name}:
    geometry: {type: mesh, path: meshes/${file}}
    transform: {translation_m: [${east}, -12, 0]}
    material: red
    semantic_class: building
    instance_id: ${id}
${more}`;
  await put(
    request,
    'mesh',
    'scene',
    'models',
    COMPASS.replace(
      'materials:\n',
      `${mesh('roof', 'roof.obj', 0, 4, '    slots: {west: green, east: blue}\n')}${mesh(
        'shed',
        'shed.obj',
        12,
        5,
      )}materials:\n`,
    ),
  );
  await page.goto('/p/mesh/view3d/scene/models');
  await drawn(page);
  // The missing shed, far from everything drawn, is still inside the top view.
  await put(
    request,
    'mesh',
    'scene',
    'far',
    COMPASS.replace('materials:\n', `${mesh('shed', 'shed.obj', -60, 5)}materials:\n`),
  );
  await page.goto('/p/mesh/view3d/scene/far');
  await drawn(page);
  await page.getByRole('button', { name: 'Top', exact: true }).click();
  const size = (await canvas(page).boundingBox())!;
  const pin = await at(page, [-60, -12, 0]);
  expect(pin.x).toBeGreaterThan(0);
  expect(pin.x).toBeLessThan(size.width);
  await page.goto('/p/mesh/view3d/scene/models');
  await drawn(page);
  await page.getByRole('button', { name: 'Top', exact: true }).click();
  expect(dominant(await colourAt(page, [-1.5, -12, 3]))).toBe('green');
  expect(dominant(await colourAt(page, [1.5, -12, 3]))).toBe('blue');
  const listed = page.getByRole('button', { name: /^shed/ });
  await expect(listed).toContainText('building, height unknown');
  await expect(listed).toContainText('not drawn');
  await expect(await about(page)).toContainText(
    'not drawn, size unknown (a pin marks the place): 1 object (shed)',
  );
  // The pin is at its place and can be clicked; it says why and what to do.
  const info = await (await request.get('/api/v1/projects/mesh/view3d?scene=models')).json();
  expect(info.objects.find((o: { id: string }) => o.id === 'shed').drawn).toBe(false);
  await shot(page, '3d-pin-top-dark');
  // The note lies over the tools: shut it before reaching for one.
  await page.getByRole('button', { name: 'About this preview' }).click();
  await page.getByRole('button', { name: 'Reset', exact: true }).click();
  await listed.click();
  const selected = page.getByRole('region', { name: 'Selected' });
  await expect(selected).toContainText('meshes/shed.obj');
  await expect(selected).toContainText('Put a readable file');
  await expect(selected).toContainText('Heightunknown');
  await shot(page, '3d-pin-dark');
  await nextTheme(page);
  await shot(page, '3d-pin-light');
});

test('exposure brightens and resets, keeping the relation between materials', async ({
  page,
  request,
}) => {
  await project(request, 'expose');
  await page.goto('/p/expose/view3d/scene/compass');
  await drawn(page);
  await page.getByRole('button', { name: 'Top', exact: true }).click();
  // A surface of reflectance 0.5: at exposure 0, where 0.4 is white, it is past white.
  const level = async () => (await colourAt(page, [8, 8, 0]))[0];
  expect(await level()).toBeGreaterThan(252);
  const slider = page.getByRole('slider', { name: 'Exposure' });
  // Two stops down it is linear 0.5 * 2.5 / 4 = 0.3125, which is sRGB 152; one down, 207.
  await slider.fill('-2');
  await expect.poll(async () => Math.abs((await level()) - 152)).toBeLessThan(4);
  await slider.fill('-1');
  await expect.poll(async () => Math.abs((await level()) - 207)).toBeLessThan(4);
  await page.getByRole('button', { name: 'Reset exposure' }).click();
  await expect.poll(level).toBeGreaterThan(252);
  await expect(await about(page)).toContainText('reflectance 0.4 in full sun is white');
});

test('the N of the compass is upright at the tip of its arrow, however the view is turned', async ({
  page,
  request,
}) => {
  await project(request, 'north');
  await page.goto('/p/north/view3d/scene/compass');
  await drawn(page);
  // Where the N is from the middle of the compass, and where the arrow's tip is.
  const bearings = () =>
    page.locator('.view3d-north').evaluate((element) => {
      const middle = element.getBoundingClientRect();
      const [cx, cy] = [middle.x + middle.width / 2, middle.y + middle.height / 2];
      const n = element.querySelector('text')!.getBoundingClientRect();
      const arrow = element.querySelector('path')!;
      const tip = new DOMPoint(0, -7).matrixTransform(arrow.getScreenCTM()!);
      const angle = (x: number, y: number) => (Math.atan2(x - cx, cy - y) * 180) / Math.PI;
      return {
        n: angle(n.x + n.width / 2, n.y + n.height / 2),
        tip: angle(tip.x, tip.y),
        upright: element.querySelector('text')!.getAttribute('transform') === null,
      };
    });
  await page.getByRole('button', { name: 'Top', exact: true }).click();
  await expect.poll(async () => Math.abs((await bearings()).n)).toBeLessThan(3);
  await page.getByRole('button', { name: 'Reset', exact: true }).click();
  await canvas(page).focus();
  for (let i = 0; i < 8; i += 1) await page.keyboard.press('ArrowLeft');
  await expect.poll(async () => Math.abs((await bearings()).n)).toBeGreaterThan(20);
  const turned = await bearings();
  expect(Math.abs(turned.n - turned.tip)).toBeLessThan(8);
  expect(turned.upright).toBe(true);
});

test('measured materials without a pack are grey, with one mark saying how to get them', async ({
  page,
  request,
}) => {
  await project(request, 'grey');
  await put(
    request,
    'grey',
    'scene',
    'lawn',
    COMPASS.replace(
      'grey: {reflectance: 0.5}',
      'grey: {reflectance: {type: class, class: vegetation.leaf_grass}}',
    ),
  );
  await page.goto('/p/grey/view3d/scene/lawn');
  await drawn(page);
  await expect(page.locator('.view3d-mark.warning')).toContainText(['Colours missing']);
  await page.getByRole('button', { name: 'About the missing colours' }).click();
  const why = page.getByRole('region', { name: 'About the missing colours' });
  await expect(why).toContainText('placeholder greys');
  await expect(why).toContainText('vegetation.leaf_grass');
  await expect(why).not.toContainText(/ORSS_|orss /);
  await page.getByRole('button', { name: /^ground/ }).click();
  await expect(page.getByRole('region', { name: 'Selected' })).toContainText('placeholder grey');
  await shot(page, '3d-no-pack-dark');
});

test('another scene is drawn on the same canvas, the old picture staying until it is ready', async ({
  page,
  request,
}) => {
  await project(request, 'switch');
  await put(request, 'switch', 'scene', 'other', COMPASS.replace('east_box', 'other_box'));
  await page.goto('/p/switch/view3d/scene/compass');
  await drawn(page);
  await canvas(page).evaluate((element) => element.setAttribute('data-same', 'yes'));
  // Hold the next model back, to see what is shown meanwhile.
  let release = () => {};
  const held = new Promise<void>((resolve) => (release = resolve));
  await page.route('**/view3d/model.glb?scene=other*', async (route) => {
    await held;
    await route.continue();
  });
  await page.getByLabel('Scene or run shown').selectOption('scene/other');
  const progress = page.locator('.view3d-progress');
  await expect(progress).toContainText('Loading the model');
  await expect(progress).toContainText('Showing scene compass.');
  await expect(canvas(page)).toHaveAttribute('data-same', 'yes');
  release();
  await drawn(page);
  await expect(page.getByRole('button', { name: /^other_box/ })).toBeVisible();
});

test('the information button opens on hover, focus and tap, and Escape closes it', async ({
  page,
  request,
}) => {
  await project(request, 'about');
  await page.goto('/p/about/view3d/scene/compass');
  await drawn(page);
  const button = page.getByRole('button', { name: 'About this preview' });
  const region = page.getByRole('region', { name: 'About this preview' });
  // Nothing of it is on the page until asked for.
  await expect(region).toHaveCount(0);
  await expect(page.getByText('not a simulated image')).toHaveCount(0);
  await button.hover();
  await expect(region).toBeVisible();
  await page.mouse.move(5, 500);
  await expect(region).toHaveCount(0);
  await page.getByRole('button', { name: '3D', exact: true }).focus();
  await page.keyboard.press('Tab');
  await expect(button).toBeFocused();
  await expect(region).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(region).toHaveCount(0);
  await expect(button).toBeFocused();
  // A click (a tap) pins it: it stays when the pointer leaves, and a second click closes it.
  await button.click();
  await page.mouse.move(5, 500);
  await expect(region).toBeVisible();
  await shot(page, '3d-about-dark');
  await button.click();
  await page.mouse.move(5, 500);
  await expect(region).toHaveCount(0);
});

test('a first view says that the material library is being built, and then draws', async ({
  page,
  request,
}) => {
  await project(request, 'library');
  let release = () => {};
  const held = new Promise<void>((resolve) => (release = resolve));
  await page.route('**/view3d?*', async (route) => {
    await held;
    await route.continue();
  });
  // The server of these tests has no library to build, so its answer is given here.
  await page.route('**/api/v1/material-library', (route) =>
    route.fulfill({ json: { building: true } }),
  );
  await page.goto('/p/library/view3d/scene/compass');
  await expect(page.locator('.view3d-progress')).toContainText(
    'Building the material library (only the first time)',
  );
  release();
  await drawn(page);
});

test('objects shown as boxes are marked, and the button says why', async ({ page, request }) => {
  await project(request, 'boxes');
  // Millions of triangles are too slow to make here (the server's choice is tested in Python),
  // so one object of the answer is marked as it would be.
  await page.route('**/view3d?*', async (route) => {
    const response = await route.fetch();
    const json = await response.json();
    json.objects[0].simplified = true;
    await route.fulfill({ response, json });
  });
  await page.goto('/p/boxes/view3d/scene/compass');
  await drawn(page);
  await expect(page.getByText('1 as boxes')).toBeVisible();
  await page.getByRole('button', { name: 'About the boxes' }).click();
  await expect(page.getByRole('region', { name: 'About the boxes' })).toContainText(
    'The simulation uses their full shapes.',
  );
  await expect(page.getByText('shown as a box')).toBeVisible();
  await shot(page, '3d-boxes-dark');
});

test('a coarse picture comes first and sharpens without moving the camera', async ({
  page,
  request,
}) => {
  await project(request, 'sharp');
  await saveExample(request, 'sharp', 'scene', 'car_park_worn');
  let release = () => {};
  const held = new Promise<void>((resolve) => (release = resolve));
  await page.route('**/view3d?*detail=full*', async (route) => {
    await held;
    await route.continue();
  });
  await page.goto('/p/sharp/view3d/scene/car_park_worn');
  await expect(canvas(page)).toHaveAttribute('data-detail', 'first');
  await expect(page.getByText('Sharpening…')).toBeVisible();
  await canvas(page).focus();
  for (let i = 0; i < 4; i += 1) await page.keyboard.press('ArrowLeft');
  const turned = await at(page, [10, 0, 0]);
  await shot(page, '3d-first-dark');
  release();
  await expect(canvas(page)).toHaveAttribute('data-detail', 'full');
  await expect(page.getByText('Sharpening…')).toHaveCount(0);
  const after = await at(page, [10, 0, 0]);
  expect(Math.hypot(after.x - turned.x, after.y - turned.y)).toBeLessThan(1);
  await shot(page, '3d-sharp-dark');
});

test('the first view of a run has the whole scene in frame, even for a flat camera', async ({
  page,
  request,
}) => {
  await project(request, 'flat');
  await put(
    request,
    'flat',
    'run',
    'low',
    run('compass', 'acquisition: {view_zenith_deg: 70, view_azimuth_deg: 180}\n'),
  );
  await page.goto('/p/flat/view3d/run/low');
  await drawn(page);
  await expect(canvas(page)).toHaveAttribute('data-view', 'orbit');
  const box = (await canvas(page).boundingBox())!;
  const corners: Vec[] = [];
  for (const [x, y] of [
    [12, 0],
    [0, 12],
    [-12, 0],
  ])
    for (const dx of [-1, 1])
      for (const dy of [-1, 1]) for (const z of [0, 2]) corners.push([x! + dx, y! + dy, z]);
  const points = [];
  for (const corner of corners) points.push(await at(page, corner));
  for (const p of points) {
    expect(p.x).toBeGreaterThan(0);
    expect(p.x).toBeLessThan(box.width);
    expect(p.y).toBeGreaterThan(0);
    expect(p.y).toBeLessThan(box.height);
  }
  // Not lost in the distance either: the scene takes up much of the picture.
  const wide = Math.max(...points.map((p) => p.x)) - Math.min(...points.map((p) => p.x));
  expect(wide).toBeGreaterThan(box.width * 0.35);
  await shot(page, '3d-first-view-flat-run-dark');
});

// WP-2.10b-3: buildings as extruded polygons. An L with a layered roof (blue paint over its
// south arm, red elsewhere), and a yard with a green roof round an open court, among cars.
const TOWN = `kind: scene
schema_version: 0
sun: {type: angles, solar_zenith_deg: 35, solar_azimuth_deg: 140}
ground: {material: grey}
materials:
  grey: {reflectance: 0.2}
  brick: {reflectance: 0.3}
  red: {${colour('red')}}
  blue: {${colour('blue')}}
  green: {${colour('green')}}
  tiles:
    type: layered
    base: {material: red}
    layers:
    - type: markings
      material: blue
      strokes: [{type: segment, start_m: [-20, -6], end_m: [0, -6], width_m: 8}]
objects:
  ell:
    geometry:
      type: extruded_polygon
      outer_m: [[-20, -10], [0, -10], [0, -2], [-12, -2], [-12, 10], [-20, 10]]
      top_m: 6
    material: brick
    slots: {roof: tiles}
    semantic_class: building
    instance_id: 1
  yard:
    geometry:
      type: extruded_polygon
      outer_m: [[3, -12], [22, -12], [22, 9], [3, 9]]
      holes_m: [[[8, -7], [17, -7], [17, 4], [8, 4]]]
      top_m: 8
    material: brick
    slots: {roof: green}
    semantic_class: building
    instance_id: 2
scatter:
  cars:
    choices:
    - {geometry: {type: box, size_m: [4.2, 1.8, 1.5]}, material: brick, semantic_class: vehicle}
    region: {type: rectangle, size_m: [50, 34]}
    count: 14
    seed: 3
`;

test('buildings from outlines are solid, with courts, wall and roof colours, and are picked by name', async ({
  page,
  request,
}) => {
  await project(request, 'town');
  await put(request, 'town', 'scene', 'town', TOWN);
  await page.goto('/p/town/view3d/scene/town');
  await drawn(page);
  await shot(page, '3d-town-dark');
  await page.getByRole('button', { name: 'Top', exact: true }).click();
  // The roofs: the L's layered one (blue south arm, red north arm) and the yard's green.
  expect(dominant(await colourAt(page, [-6, -6, 6]))).toBe('blue');
  expect(dominant(await colourAt(page, [-16, 4, 6]))).toBe('red');
  expect(dominant(await colourAt(page, [5, -1, 8]))).toBe('green');
  // The court is open: its floor is the grey ground, not the roof.
  expect(dominant(await colourAt(page, [12.5, -1, 0]))).toBe('');
  const selected = page.getByRole('region', { name: 'Selected' });
  await page.mouse.click(...(await at(page, [5, -1, 8])).page);
  await expect(selected.getByRole('heading')).toHaveText('yard');
  await expect(selected).toContainText('19.00 × 21.00 × 8.00 m');
  await expect(selected).toContainText('extruded_polygon');
  await page.mouse.click(...(await at(page, [12.5, -1, 0])).page);
  await expect(selected.getByRole('heading')).not.toHaveText('yard');
  await page.getByRole('button', { name: /^ell / }).click();
  await expect(selected.getByRole('heading')).toHaveText('ell');
  await expect(selected).toContainText('roof: tiles');
  await expect(selected).toContainText('cm per texel');
  await shot(page, '3d-town-top-picked-dark');
});

// WP-2.3g: lawns and pavements lie on the ground, or a centimetre or two above it.
const flat = (name: string, size: Vec, north: number, up: number, material: string, id: number) =>
  `  ${name}:
    geometry: {type: plane, size_m: [${size[0]}, ${size[1]}]}
    transform: {translation_m: [${size[2]}, ${north}, ${up}]}
    material: ${material}
    semantic_class: ${name}
    instance_id: ${id}
`;

const LAWNS = `kind: scene
schema_version: 0
sun: {type: angles, solar_zenith_deg: 30, solar_azimuth_deg: 180}
ground: {material: grey}
objects:
${flat('lawn_north', [300, 34, 0], 56, 0.02, 'green', 1)}${flat('lawn_south', [300, 34, 0], -57, 0.02, 'green', 2)}${flat('walk', [300, 3, 0], 37.5, 0.03, 'blue', 3)}${flat('level', [80, 20, 0], 0, 0, 'red', 4)}materials:
  grey: {reflectance: 0.5}
  red: {${colour('red')}}
  blue: {${colour('blue')}}
  green: {${colour('green')}}
`;

/** How many of a grid of points on a flat rectangle do not show its colour, of how many. */
async function wrong(
  page: Page,
  [east, north]: [number, number],
  [width, depth]: [number, number],
  up: number,
  expected: string,
) {
  await page.waitForTimeout(150); // a frame after the last change
  const found = await canvas(page).evaluate(
    (element, [e, n, w, d, u]) => {
      const source = element as HTMLCanvasElement & {
        orssStage: { project(p: Vec): [number, number] };
      };
      const copy = document.createElement('canvas');
      copy.width = source.width;
      copy.height = source.height;
      const context = copy.getContext('2d')!;
      context.drawImage(source, 0, 0);
      const scale = source.width / source.clientWidth;
      const seen: Vec[] = [];
      // Away from the edges, where a pixel is partly something else.
      for (let i = 0; i <= 40; i += 1)
        for (let j = 0; j <= 10; j += 1) {
          const [x, y] = source.orssStage.project([
            e! + w! * 0.9 * (i / 40 - 0.5),
            n! + d! * 0.6 * (j / 10 - 0.5),
            u!,
          ]);
          if (x < 0 || y < 0 || x >= source.clientWidth || y >= source.clientHeight) continue;
          seen.push([...context.getImageData(x * scale, y * scale, 1, 1).data].slice(0, 3) as Vec);
        }
      return seen;
    },
    [east, north, width, depth, up],
  );
  return { of: found.length, wrong: found.filter((p) => dominant(p) !== expected).length };
}

test('what lies on or just above the ground is drawn over it at every distance', async ({
  page,
  request,
}) => {
  await project(request, 'lawns');
  await put(request, 'lawns', 'scene', 'lawns', LAWNS);
  await page.goto('/p/lawns/view3d/scene/lawns');
  await drawn(page);
  const zoom = (factor: number) =>
    canvas(page).evaluate(
      (e, f) => (e as unknown as { orssStage: { zoom(f: number): void } }).orssStage.zoom(f),
      factor,
    );
  const look = async (name: string) => {
    for (const [what, centre, size, up, colourName] of [
      ['the south lawn', [0, -57], [120, 34], 0.02, 'green'],
      ['the north lawn', [0, 56], [120, 34], 0.02, 'green'],
      ['the pavement', [0, 37.5], [120, 3], 0.03, 'blue'],
      ['the patch exactly on the ground', [0, 0], [80, 20], 0, 'red'],
    ] as const) {
      // From low down the pavement is a line about a pixel wide.
      if (name === 'low' && colourName === 'blue') continue;
      const got = await wrong(page, [...centre], [...size], up, colourName);
      expect(got.of, `${what}, ${name}: points in the picture`).toBeGreaterThan(50);
      expect(got.wrong, `${what}, ${name}: of ${got.of} points`).toBe(0);
    }
    await shot(page, `3d-lawns-${name}`);
  };
  await look('first');
  await zoom(0.6);
  await look('near');
  await zoom(4);
  await look('far');
  // And from low down.
  await canvas(page).evaluate((e) =>
    (e as unknown as { orssStage: { orbit(a: number, p: number): void } }).orssStage.orbit(0, 0.4),
  );
  await look('low');
  await page.getByRole('button', { name: 'Top' }).click();
  await look('top');
});

test.describe('on a phone', () => {
  test.use({ viewport: { width: 375, height: 812 }, deviceScaleFactor: 3, hasTouch: true });
  test('what lies on the ground is drawn over it', async ({ page, request }) => {
    await project(request, 'lawns-phone');
    await put(request, 'lawns-phone', 'scene', 'lawns', LAWNS);
    await page.goto('/p/lawns-phone/view3d/scene/lawns');
    await drawn(page);
    for (const factor of [1, 0.6, 4]) {
      await canvas(page).evaluate(
        (e, f) => (e as unknown as { orssStage: { zoom(f: number): void } }).orssStage.zoom(f),
        factor,
      );
      const got = await wrong(page, [0, -57], [60, 34], 0.02, 'green');
      expect(got.of, `points in the picture, zoom ${factor}`).toBeGreaterThan(20);
      expect(got.wrong, `zoom ${factor}: of ${got.of} points`).toBe(0);
    }
    await shot(page, '3d-lawns-phone');
  });
});
