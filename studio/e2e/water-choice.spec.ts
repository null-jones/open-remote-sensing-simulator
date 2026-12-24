// WP-8.5b, choosing what is in the water, each point on a real `orss serve` with the
// OpenSpecLib release (which CI has not). The depths said are those under the pool's sun, 35°.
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

test.skip(!CAN_RENDER, 'needs Mitsuba and the OpenSpecLib release');
test.setTimeout(600_000);
test.use({ actionTimeout: 60_000 });

type Vec = [number, number, number];

const drawn = (page: Page) =>
  expect(page.locator('canvas[data-detail="full"]').first()).toBeAttached({ timeout: 200_000 });

/** One click; the choice shows as soon as the documents' cache has it. */
async function choose(page: Page, name: string) {
  await kind(page, name).click();
  await expect(kind(page, name)).toBeChecked();
}

async function pool(page: Page, url: string, slug: string) {
  await createProject(page.request, slug);
  await page.goto(`${url}/p/${slug}`);
  await page.getByRole('button', { name: 'Pool over sand' }).click();
  await drawn(page);
  await expect(page.getByRole('radio', { name: 'Pure water', exact: true })).toBeChecked();
}

type SceneWater = {
  preset: string;
  content: { minerals_mg_l: number } | null;
};

async function water(page: Page, url: string, slug: string) {
  const found = await page.request.get(`${url}/api/v1/projects/${slug}/documents/scene/pool`);
  return ((await found.json()) as { data: { water: SceneWater } }).data.water;
}

const kind = (page: Page, name: string) => page.getByRole('radio', { name, exact: true });
const select = (page: Page) => page.getByRole('combobox', { name: 'Kind of water' });
const seeing = (page: Page) => page.locator('.setup-seeing');
const metres = async (page: Page) =>
  Number((await seeing(page).innerText()).match(/([\d.]+)\+? m/)![1]);

test('WP-8.5b wp85b: choose Green lake; the scene has it, a reload keeps it, Undo returns', async ({
  page,
  wet,
}) => {
  await pool(page, wet.url, 'wc-choose');
  await expect(seeing(page)).toHaveText('Visibility 50+ m');
  await expect(page.locator('.setup-swatches label')).toHaveCount(7);
  await choose(page, 'Green lake');
  await expect(page.locator('.ui-toast')).toContainText('Saved');
  await expect
    .poll(async () => (await water(page, wet.url, 'wc-choose')).preset)
    .toBe('green_lake');
  await expect(seeing(page)).toHaveText('Visibility 1.5 m');
  await page.reload();
  await expect(kind(page, 'Green lake')).toBeChecked({ timeout: 60_000 });
  await expect(select(page)).toHaveValue('green_lake');
  // Undo is offered by the change that was made in this visit.
  await select(page).selectOption('river_mouth');
  await expect(seeing(page)).toHaveText('Visibility 0.52 m');
  await page.getByRole('button', { name: 'Undo' }).click();
  await expect(kind(page, 'Green lake')).toBeChecked();
  await expect
    .poll(async () => (await water(page, wet.url, 'wc-choose')).preset)
    .toBe('green_lake');
  expect((await water(page, wet.url, 'wc-choose')).content!.minerals_mg_l).toBe(8);
});

test('WP-8.5b wp85b: adjust the sediment, set back, and a wrong value is refused at the field', async ({
  page,
  wet,
}) => {
  await pool(page, wet.url, 'wc-adjust');
  await choose(page, 'Coastal');
  await expect(seeing(page)).toHaveText('Visibility 6.7 m');
  const clear = await metres(page);
  await page.getByRole('button', { name: 'Adjust', exact: true }).click();
  const sediment = page.getByRole('textbox', { name: 'Sediment' });
  await expect(sediment).toHaveValue('1.0');
  await sediment.fill('20');
  await sediment.press('Enter');
  await expect
    .poll(async () => (await water(page, wet.url, 'wc-adjust')).content?.minerals_mg_l)
    .toBe(20);
  await expect.poll(() => metres(page)).toBeLessThan(clear / 2);
  await expect(select(page).locator('option:checked')).toHaveText('Coastal, adjusted');

  await sediment.fill('5000');
  await sediment.press('Enter');
  const field = page.locator('.ui-number', { has: sediment });
  await expect(field.getByRole('alert')).toHaveText('must be between 0 and 1000; got 5000');
  await expect(sediment).toHaveAttribute('aria-invalid', 'true');
  // The whole sentence is inside the side panel.
  const side = await page
    .getByRole('complementary', { name: 'Light, air and bands' })
    .boundingBox();
  const said = await field.getByRole('alert').boundingBox();
  expect(said!.x).toBeGreaterThanOrEqual(side!.x);
  expect(said!.x + said!.width).toBeLessThanOrEqual(side!.x + side!.width);
  await expect(sediment).toHaveValue('5000.0');
  expect((await water(page, wet.url, 'wc-adjust')).content!.minerals_mg_l).toBe(20);

  await page.getByRole('button', { name: 'Set back' }).click();
  await expect(seeing(page)).toHaveText('Visibility 6.7 m');
  await expect(sediment).toHaveValue('1.0');
  await expect(select(page).locator('option:checked')).toHaveText('Coastal');
  await expect(field.getByRole('alert')).toHaveCount(0);
  await expect
    .poll(async () => (await water(page, wet.url, 'wc-adjust')).content?.minerals_mg_l)
    .toBe(1);
});

test('WP-8.5b wp85b: by keyboard, and the kinds stay in reach at 390 px', async ({ page, wet }) => {
  await pool(page, wet.url, 'wc-keys');
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await kind(page, 'Pure water').focus();
  await page.keyboard.press('ArrowRight');
  await expect(kind(page, 'Clear sea')).toBeChecked();
  await expect(kind(page, 'Clear sea')).toBeFocused();
  await page.keyboard.press('Tab');
  await expect(select(page)).toBeFocused();
  await page.keyboard.press('Tab');
  await page.keyboard.press('Enter');
  await expect(page.getByRole('textbox', { name: 'Algae' })).toBeVisible();
  await shot(page, 'wc-keyboard');
  await page.setViewportSize({ width: 390, height: 844 });
  const row = page.getByRole('button', { name: /^Water/ });
  await expect(row).toContainText('Clear sea');
  await row.click();
  await choose(page, 'Bog lake');
  await expect(row).toContainText('Bog lake');
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

const SIZES = [
  ['dark', 1280, 800],
  ['light', 1280, 800],
  ['dark', 390, 844],
  ['light', 390, 844],
] as const;

test('WP-8.5b wp85b: screenshots, closed and adjusted', async ({ page, wet }) => {
  await pool(page, wet.url, 'wc-shots');
  await choose(page, 'Coastal');
  await expect(seeing(page)).toHaveText('Visibility 6.7 m');
  for (const state of ['closed', 'adjusted']) {
    if (state === 'adjusted') {
      await page.getByRole('button', { name: 'Adjust', exact: true }).click();
      await page.getByRole('textbox', { name: 'Sediment' }).fill('5');
      await page.getByRole('textbox', { name: 'Sediment' }).press('Enter');
      await expect(select(page).locator('option:checked')).toHaveText('Coastal, adjusted');
      await page.getByRole('textbox', { name: 'Algae' }).fill('-1');
      await page.getByRole('textbox', { name: 'Algae' }).press('Enter');
      await expect(page.getByText('got -1')).toBeVisible();
    }
    for (const [theme, width, height] of SIZES) {
      await page.setViewportSize({ width, height });
      await page.emulateMedia({ colorScheme: theme });
      if (width === 390) {
        const row = page.getByRole('button', { name: /^Water/ });
        if ((await row.getAttribute('aria-expanded')) === 'false') await row.click();
        // A narrow screen mounts the section afresh.
        const adjust = page.getByRole('button', { name: 'Adjust', exact: true });
        if (state === 'adjusted' && (await adjust.getAttribute('aria-expanded')) === 'false')
          await adjust.click();
      }
      // On a phone the section scrolls in what is left below the picture.
      await (
        width === 390 && state === 'adjusted'
          ? page.getByRole('textbox', { name: 'Algae' })
          : kind(page, 'Coastal')
      ).evaluate(
        (e, block: ScrollLogicalPosition) => e.scrollIntoView({ block }),
        state === 'closed' ? 'start' : 'center',
      );
      await page.waitForTimeout(600);
      await shot(page, `wc-${state}-${theme}-${width}`);
    }
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.emulateMedia({ colorScheme: 'dark' });
  }
  await page.getByRole('button', { name: 'About Visibility' }).click();
  await expect(page.locator('.ui-popup')).toContainText('Secchi depth');
  await expect(page.locator('.ui-popup')).toContainText('illustrative');
  await shot(page, 'wc-about');
});

/** The colour drawn at a point of the scene. */
async function colourAt(page: Page, point: Vec) {
  return page
    .locator('canvas[data-detail]')
    .first()
    .evaluate((element, p) => {
      const source = element as HTMLCanvasElement;
      const stage = (element as unknown as { orssStage: { project(p: Vec): [number, number] } })
        .orssStage;
      const [x, y] = stage.project(p as Vec);
      const copy = document.createElement('canvas');
      Object.assign(copy, { width: source.width, height: source.height });
      const context = copy.getContext('2d')!;
      context.drawImage(source, 0, 0);
      const scale = source.width / source.clientWidth;
      return [...context.getImageData(x * scale, y * scale, 1, 1).data].slice(0, 3) as Vec;
    }, point);
}

/** What the 3D view draws over the 1 m and the 10 m bottom of the pool. */
async function viewed(page: Page, url: string, slug: string, name: string) {
  await page.goto(`${url}/p/${slug}`);
  await drawn(page);
  await choose(page, name);
  await expect(page.locator('.ui-toast')).toContainText('Saved');
  await page.goto(`${url}/p/${slug}/view3d/run/pool`);
  await drawn(page);
  const top = page.getByRole('button', { name: 'Top', exact: true });
  if (!(await top.isVisible())) await page.getByRole('button', { name: 'Details' }).click();
  await top.click();
  await page.waitForTimeout(800);
  await shot(page, `wc-view-${name.replaceAll(' ', '-').toLowerCase()}`);
  return [await colourAt(page, [-4, -4, 0]), await colourAt(page, [4, -4, 0])] as const;
}

const apart = (a: Vec, b: Vec) => Math.max(...a.map((v, i) => Math.abs(v - b[i]!)));

test('WP-8.5b wp85b: the 3D view takes the colour; clear water shows the bottom, muddy does not', async ({
  page,
  wet,
}) => {
  await pool(page, wet.url, 'wc-view');
  const sea = await viewed(page, wet.url, 'wc-view', 'Clear sea');
  const mud = await viewed(page, wet.url, 'wc-view', 'River mouth');
  console.log(`1 m and 10 m: clear sea ${sea.join(' | ')}; river mouth ${mud.join(' | ')}`);
  // Sand is seen at 1 m in clear water and much less at 10 m: darker with depth.
  expect(sea[0][0]).toBeGreaterThan(sea[1][0] + 30);
  // In muddy water both look alike, and brown: more red than blue.
  expect(apart(...mud)).toBeLessThan(apart(...sea) / 4);
  expect(mud[1][0]).toBeGreaterThan(mud[1][2] + 40);
});

type Listed = { products: { product_id: string; rows: number; cols: number }[] };

/** Green over blue of the radiance from the middle of the pool after a Quick simulation. */
async function simulated(page: Page, url: string, slug: string) {
  await page.getByRole('radio', { name: /^Quick/ }).check();
  await page.getByRole('button', { name: 'Simulate', exact: true }).click();
  await expect(page.locator('.simulate-picture canvas')).toHaveAttribute('data-version', 'final', {
    timeout: 400_000,
  });
  const api = `${url}/api/v1/projects/${slug}/products`;
  const { products } = (await (await page.request.get(api)).json()) as Listed;
  expect(products).toHaveLength(1);
  const { product_id, rows, cols } = products[0]!;
  const layer = `${api}/${product_id}/layers`;
  const get = async <T>(path: string) =>
    (await (await page.request.get(`${layer}/${path}`)).json()) as T;
  const [row, col] = [Math.floor(rows / 2) - 4, Math.floor(cols / 2) - 4];
  // The middle of the picture is water.
  const depth = await get<{ values: number[] }>(`water_depth/pixel?row=${row}&col=${col}`);
  expect(depth.values[0]).toBeGreaterThan(0);
  const radiance = await get<{ wavelength_nm: number[]; mean: number[] }>(
    `radiance/region?row=${row}&col=${col}&rows=8&cols=8`,
  );
  const at = (nm: number) => {
    const apart = radiance.wavelength_nm.map((w) => Math.abs(w - nm));
    return radiance.mean[apart.indexOf(Math.min(...apart))]!;
  };
  return at(550) / at(450);
}

test('WP-8.5b wp85b: a Quick simulation of green lake is greener than one of pure water', async ({
  page,
  wet,
}) => {
  await pool(page, wet.url, 'wc-pure');
  const pure = await simulated(page, wet.url, 'wc-pure');
  await pool(page, wet.url, 'wc-lake');
  await choose(page, 'Green lake');
  await expect(page.locator('.ui-toast')).toContainText('Saved');
  const lake = await simulated(page, wet.url, 'wc-lake');
  console.log(
    `radiance at 550 over 450 nm: pure ${pure.toFixed(3)}, green lake ${lake.toFixed(3)}`,
  );
  expect(lake).toBeGreaterThan(pure * 1.3);
});
