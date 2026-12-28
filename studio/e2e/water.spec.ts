// WP-8.3b, water in the Studio, each point on a real `orss serve` with the OpenSpecLib release
// (which CI has not).
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import path from 'node:path';

import type { Page } from '@playwright/test';

import { served } from './simulate-helpers';
import { createProject, expect, Server, shot, test as base } from './server';

const ROOT = path.resolve(import.meta.dirname, '../..');
const RELEASE = process.env['ORSS_OPENSPECLIB_DIR'] ?? path.join(ROOT, 'data/openspeclib/v0.3.0');
const CAN_RENDER =
  spawnSync(path.join(ROOT, '.venv/bin/python'), ['-c', 'import mitsuba']).status === 0 &&
  existsSync(RELEASE);

const test = base.extend<object, { wet: Server }>({
  wet: [
    async ({}, use) => {
      const server = await served({ ORSS_OPENSPECLIB_DIR: RELEASE });
      await use(server);
      await server.stop();
      server.dispose();
    },
    { scope: 'worker', timeout: 400_000 },
  ],
  baseURL: async ({ wet }, use) => use(wet.url),
});

test.describe.configure({ mode: 'serial' });
test.skip(!CAN_RENDER, 'needs Mitsuba and the OpenSpecLib release');
test.setTimeout(600_000);
test.use({ actionTimeout: 60_000 });

type Vec = [number, number, number];
const canvas = (page: Page) => page.locator('canvas[data-detail]').first();
const drawn = (page: Page) =>
  expect(page.locator('canvas[data-detail="full"]').first()).toBeAttached({ timeout: 200_000 });
const selected = (page: Page) => page.getByRole('region', { name: 'Selected' });
const SIZES = [
  ['dark', 1280, 800],
  ['light', 1280, 800],
  ['dark', 390, 844],
  ['light', 390, 844],
] as const;

/** A screenshot in dark and light, at 1280 and at 390 px. */
async function shots(page: Page, name: string) {
  for (const [theme, width, height] of SIZES) {
    await page.setViewportSize({ width, height });
    await page.emulateMedia({ colorScheme: theme });
    await page.waitForTimeout(600);
    await shot(page, `${name}-${theme}-${width}`);
  }
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.waitForTimeout(600);
}

/** The pool over sand, taken from its card in an empty project. */
async function pool(page: Page, url: string, slug: string) {
  await createProject(page.request, slug);
  await page.goto(`${url}/p/${slug}`);
  await page.getByRole('button', { name: 'Pool over sand' }).click();
  await drawn(page);
}

/** The camera's buttons are behind "Details". */
async function fromAbove(page: Page) {
  const top = page.getByRole('button', { name: 'Top', exact: true });
  if (!(await top.isVisible())) await page.getByRole('button', { name: 'Details' }).click();
  await top.click();
}

async function onPage(page: Page, point: Vec) {
  return canvas(page).evaluate((element, p) => {
    const stage = (element as unknown as { orssStage: { project(p: Vec): [number, number] } })
      .orssStage;
    const [x, y] = stage.project(p as Vec);
    return { x, y };
  }, point);
}

const pick = async (page: Page, point: Vec) =>
  canvas(page).click({ position: await onPage(page, point) });

/** The colour drawn at a point of the scene. */
async function colourAt(page: Page, point: Vec) {
  const at = await onPage(page, point);
  return canvas(page).evaluate((element, p) => {
    const source = element as HTMLCanvasElement;
    const copy = document.createElement('canvas');
    Object.assign(copy, { width: source.width, height: source.height });
    const context = copy.getContext('2d')!;
    context.drawImage(source, 0, 0);
    const scale = source.width / source.clientWidth;
    return [...context.getImageData(p.x * scale, p.y * scale, 1, 1).data].slice(0, 3) as Vec;
  }, at);
}

test('WP-8.3b: the 3D view shows the water, darker with depth, and says it when picked', async ({
  page,
  wet,
}) => {
  await pool(page, wet.url, 'w-view');
  await page.goto(`${wet.url}/p/w-view/view3d/run/pool`);
  await drawn(page);
  await fromAbove(page);
  await page.waitForTimeout(500);
  const one = await colourAt(page, [-4, -4, 0]);
  const three = await colourAt(page, [0, -4, 0]);
  const ten = await colourAt(page, [4, -4, 0]);
  console.log(`colours at 1, 3 and 10 m: ${one} | ${three} | ${ten}`);
  await shots(page, 'w1-view-top');
  // Outside the outline is the lawn, green over blue; inside, blue is no weaker than green or
  // red, and red fades with depth: no green ground in the pool.
  const lawn = await colourAt(page, [-10, -4, 0]);
  expect(lawn[1]).toBeGreaterThan(lawn[2] + 10);
  for (const [r, g, b] of [one, three, ten]) {
    expect(b).toBeGreaterThan(g - 10);
    expect(b).toBeGreaterThan(r - 10);
  }
  expect(one[0]).toBeGreaterThan(three[0] + 5);
  expect(three[0]).toBeGreaterThan(ten[0] + 5);
  for (const [x, depth] of [
    [-4, 1],
    [0, 3],
    [4, 10],
  ] as const) {
    await pick(page, [x, -4, 0]);
    await expect(selected(page)).toContainText(`Water, ${depth} m deep`);
  }
  await shots(page, 'w2-view-picked');
  await page.getByRole('button', { name: '3D', exact: true }).click();
  await page.waitForTimeout(500);
  await pick(page, [0, -4, 0]);
  await expect(selected(page)).toContainText(/Water, (1|3|10) m deep/);
  await shots(page, 'w3-view-orbit');
});

test('WP-8.3b: the plan of the run shows the water inside its outline', async ({ page, wet }) => {
  await pool(page, wet.url, 'w-plan');
  await page.goto(`${wet.url}/p/w-plan/documents/run/pool`);
  const plan = page.getByRole('img', { name: /Plan of the scene from above/ });
  await expect(plan).toBeVisible({ timeout: 120_000 });
  await expect(plan).toHaveAccessibleName(/water, level at 0 m inside its outline, 1, 3 and 10 m/);
  await expect
    .poll(() => plan.evaluate((i: HTMLImageElement) => i.naturalWidth))
    .toBeGreaterThan(0);
  // The map is 800 px square with the pool in its middle.
  const [inside, outside] = await plan.evaluate((image: HTMLImageElement) => {
    const copy = document.createElement('canvas');
    Object.assign(copy, { width: image.naturalWidth, height: image.naturalHeight });
    const context = copy.getContext('2d')!;
    context.drawImage(image, 0, 0);
    return [
      [500, 500],
      [700, 700],
    ].map(([x, y]) => [...context.getImageData(x!, y!, 1, 1).data].slice(0, 3) as Vec);
  });
  console.log(`plan: inside ${inside}, outside ${outside}`);
  expect(inside![2]).toBeGreaterThan(inside![0] + 60);
  expect(outside![2]).toBeLessThan(outside![0]);
  await plan.scrollIntoViewIfNeeded();
  await shots(page, 'w14-plan');
  // On a phone the check is below the document: bring the plan into view there.
  await page.setViewportSize({ width: 390, height: 844 });
  await plan.scrollIntoViewIfNeeded();
  await shot(page, 'w14-plan-phone');
});

test('WP-8.3b: water with no outline is shown to the horizon', async ({ page, wet }) => {
  await pool(page, wet.url, 'w-sea');
  const url = `${wet.url}/api/v1/projects/w-sea/documents/scene/pool`;
  const stored = await (await page.request.get(url)).json();
  const patched = await page.request.patch(url, {
    data: {
      patch: { water: { outline: null } },
      patch_format: 'merge_patch',
      base_revision: stored.revision.revision_id,
      author: 'test',
    },
  });
  expect(patched.ok()).toBe(true);
  await page.goto(`${wet.url}/p/w-sea/view3d/scene/pool`);
  await drawn(page);
  await fromAbove(page);
  await page.waitForTimeout(500);
  await pick(page, [4, -4, 0]);
  await expect(selected(page)).toContainText('Water, 10 m deep');
  await shots(page, 'w4-view-sea');
});

test('WP-8.3b: the sensor cards and the sensor preview show the water', async ({ page, wet }) => {
  await pool(page, wet.url, 'w-cards');
  const thumb = page.locator('.setup-card[aria-pressed="true"] canvas').first();
  await expect(thumb).toBeVisible({ timeout: 60_000 });
  const centre = await thumb.evaluate((c: HTMLCanvasElement) => [
    ...c.getContext('2d')!.getImageData(c.width / 2, c.height / 2, 1, 1).data,
  ]);
  console.log(`centre of the sensor card: ${centre}`);
  expect(centre[2]!).toBeGreaterThan(centre[0]!);
  await shots(page, 'w5-cards');
  await page.getByRole('button', { name: 'Sensor', exact: true }).click();
  await page.waitForTimeout(800);
  await shots(page, 'w6-sensor-view');
});

test('WP-8.3b: Set up changes a depth and the bottom, and Undo takes it back', async ({
  page,
  wet,
}) => {
  await pool(page, wet.url, 'w-set');
  const scene = async () =>
    (await (await page.request.get(`${wet.url}/api/v1/projects/w-set/documents/scene/pool`)).json())
      .data as { water: { bottom: { material?: string; zones: { depth_m: number }[] } } };
  const zone = page.getByRole('textbox', { name: 'Zone 1' });
  await expect(zone).toHaveValue('1');
  await expect(page.getByRole('textbox', { name: 'Rest' })).toHaveValue('10');
  await shots(page, 'w7-setup');
  await zone.fill('2');
  await zone.press('Enter');
  await expect(page.locator('.ui-toast')).toContainText('Saved');
  expect((await scene()).water.bottom.zones[0]!.depth_m).toBe(2);
  await page.getByRole('button', { name: 'Undo' }).click();
  await expect(zone).toHaveValue('1');
  await expect.poll(async () => (await scene()).water.bottom.zones[0]!.depth_m).toBe(1);
  await page.getByRole('combobox', { name: 'Bottom' }).selectOption('deck');
  await expect.poll(async () => (await scene()).water.bottom.material).toBe('deck');
  await page.getByRole('button', { name: 'Undo' }).click();
  await expect(page.getByRole('combobox', { name: 'Bottom' })).toHaveValue('sand');
  await page.getByRole('button', { name: 'About Water' }).click();
  await expect(page.locator('.ui-popup')).toContainText('scatters it a little');
  await shot(page, 'w8-setup-about');
});

test('WP-8.5a: the Water group works with sediment and algae in the water', async ({
  page,
  wet,
}) => {
  await pool(page, wet.url, 'w-lake');
  const url = `${wet.url}/api/v1/projects/w-lake/documents/scene/pool`;
  const read = async () => (await (await page.request.get(url)).json()).data;
  const stored = await (await page.request.get(url)).json();
  const patched = await page.request.patch(url, {
    data: {
      patch: { water: { preset: 'green_lake', content: { minerals_mg_l: 12 } } },
      patch_format: 'merge_patch',
      base_revision: stored.revision.revision_id,
      author: 'test',
    },
  });
  expect(patched.ok()).toBe(true);
  await page.goto(`${wet.url}/p/w-lake`);
  const zone = page.getByRole('textbox', { name: 'Zone 1' });
  await expect(zone).toHaveValue('1');
  await page.getByRole('button', { name: 'About Water' }).click();
  await expect(page.locator('.ui-popup')).toContainText('Parts of its optics are illustrative');
  await shot(page, 'w16-setup-lake');
  await page.keyboard.press('Escape');
  await zone.fill('2');
  await zone.press('Enter');
  await expect(page.locator('.ui-toast')).toContainText('Saved');
  // Changing a depth leaves what is in the water as it was.
  const { water } = await read();
  expect(water.bottom.zones[0].depth_m).toBe(2);
  expect(water.preset).toBe('green_lake');
  expect(water.content.minerals_mg_l).toBe(12);
  await page.goto(`${wet.url}/p/w-lake/view3d/run/pool`);
  await drawn(page);
  await shots(page, 'w17-view-lake');
});

// The page's limit, as in setup.spec.ts.
test('WP-8.3b: Set up with water keeps to 49 words', async ({ page, wet }) => {
  await pool(page, wet.url, 'w-words');
  await expect(page.getByRole('radio', { name: /^Full · / })).toBeAttached({ timeout: 60_000 });
  const words = await page.evaluate(() => {
    const seen: string[] = [];
    const walk = window.document.createTreeWalker(window.document.body, NodeFilter.SHOW_TEXT);
    for (let node = walk.nextNode(); node; node = walk.nextNode()) {
      const holder = node.parentElement!;
      const box = holder.getBoundingClientRect();
      if (!holder.checkVisibility() || box.width <= 1 || box.height <= 1) continue;
      if (holder.closest('option:not(:checked), [popover]:not(:popover-open)')) continue;
      // Only on a computer without the sun and gas data, until they are fetched.
      if (holder.closest('[aria-label="Sun and gases"]')) continue;
      seen.push(...(node.textContent!.match(/\p{L}{2,}[\p{L}’_-]*/gu) ?? []));
    }
    return seen;
  });
  console.log(`words on Set up: ${words.length}: ${words.join(' ')}`);
  expect(words.length).toBeLessThanOrEqual(49);
});

test('WP-8.3b: a car park has no Water group', async ({ page, wet }) => {
  await createProject(page.request, 'w-dry');
  await page.goto(`${wet.url}/p/w-dry`);
  await page.getByRole('button', { name: 'Car park' }).click();
  await expect(page.getByRole('heading', { name: 'Air' })).toBeAttached();
  await expect(page.getByRole('heading', { name: 'Water' })).toHaveCount(0);
});

test('WP-8.3b: from the card to the finished picture, and its depths in Look', async ({
  page,
  wet,
}) => {
  await pool(page, wet.url, 'w-look');
  await page.getByRole('button', { name: 'Simulate', exact: true }).click();
  const picture = page.locator('.simulate-picture canvas');
  await expect(picture).toHaveAttribute('data-version', 'final', { timeout: 400_000 });
  await shots(page, 'w9-simulate');
  await page.locator('.simulate-bar').getByRole('link', { name: 'Look' }).click();
  await expect(page.getByTestId('stretch')).toContainText('as quicklook.png', {
    timeout: 120_000,
  });
  await shots(page, 'w10-look');
  await page.getByRole('button', { name: 'Display' }).click();
  await page.getByRole('combobox', { name: 'Layer', exact: true }).selectOption('water_depth');
  // the walls are seen as well, from the surface down, so the shallowest depth is under 1 m
  await expect(page.getByTestId('stretch')).toContainText(/ 0(\.\d+)?–10(\.0+)? m/);
  await page.keyboard.press('Escape');
  await page.waitForTimeout(1000);
  await shots(page, 'w11-look-depth');
  await page.getByRole('button', { name: 'About this picture' }).click();
  await expect(page.locator('.ui-popup')).toContainText('no data');
  await shot(page, 'w12-look-depth-about');
  await page.keyboard.press('Escape');
  // A click in the middle of the picture, which is in the pool.
  const stage = page.locator('.look-stage, .look-image').first();
  await stage.click();
  const panel = page.getByRole('region', { name: 'Picked pixel' });
  await page.getByRole('button', { name: 'Clear' }).click();
  await stage.click();
  await expect(panel).toContainText(/Depth[\s\S]*(1|3|10)\.0\s*m/);
  await expect(page.locator('.look-pins, .look-curves').first()).toBeVisible();
  await shots(page, 'w13-look-pick');
  // Back on the radiance picture the same spot says both: its depth and its spectrum.
  await page.getByRole('combobox', { name: 'Layer', exact: true }).selectOption('radiance');
  await expect(panel).toContainText(/Depth[\s\S]*(1|3|10)\.0\s*m/);
  await expect(page.getByRole('heading', { name: 'Radiance', exact: true })).toBeVisible();
  await shots(page, 'w15-look-radiance');
});

test('WP-8.9c: a floating thing is said to float when picked', async ({ page, wet }) => {
  await pool(page, wet.url, 'w-float');
  const url = `${wet.url}/api/v1/projects/w-float/documents/scene/pool`;
  const stored = await (await page.request.get(url)).json();
  const patched = await page.request.patch(url, {
    data: {
      patch: { objects: { float: { floating: true } } },
      patch_format: 'merge_patch',
      base_revision: stored.revision.revision_id,
      author: 'test',
    },
  });
  expect(patched.ok()).toBe(true);
  await page.goto(`${wet.url}/p/w-float/view3d/scene/pool`);
  await drawn(page);
  await fromAbove(page);
  await page.waitForTimeout(500);
  await pick(page, [-1, -2.5, 0.2]);
  await expect(selected(page)).toContainText('Floating');
  await selected(page).getByRole('button', { name: 'About floating' }).hover();
  await expect(page.getByText('Water stays out of its hull.')).toBeVisible();
  await shots(page, 'w20-view-floating');
});
