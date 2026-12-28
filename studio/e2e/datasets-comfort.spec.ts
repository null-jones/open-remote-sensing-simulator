/** WP-2.4g7: the images fill their room, a finished set gives its folder, size and quality are
 * chosen on the page, a preview can be cancelled; against a real `orss serve`. */
import { existsSync } from 'node:fs';
import path from 'node:path';

import type { Page } from '@playwright/test';

import {
  api,
  button,
  CAN_RENDER,
  go,
  line,
  LONG,
  made,
  pictures,
  setsOf,
  test,
  watch,
} from './datasets';
import { expect, shot, type Server } from './server';

test.use({ actionTimeout: 120_000 });
test.describe.configure({ timeout: LONG });
test.skip(!CAN_RENDER, 'needs the renderer, the asset library and the release');
test.afterEach(({ real }) => real.mend());
test.beforeEach(({ page }) => page.setViewportSize({ width: 1440, height: 900 }));

async function stored(page: Page, real: Server, slug: string, name = 'cars') {
  const at = `${real.url}${api}/projects/${slug}/documents/dataset/${name}`;
  return (await (await page.request.get(at)).json()).data;
}

async function patch(page: Page, real: Server, slug: string, change: unknown, name = 'cars') {
  const at = `${real.url}${api}/projects/${slug}/documents/dataset/${name}`;
  await page.request.patch(at, {
    data: { patch: change, patch_format: 'merge_patch', base_revision: null },
  });
}

const QUICK = { samples_per_pixel: { car_park: 32, lawn: 8, terminal: 8 } };

const sides = (page: Page) =>
  page.locator('.datasets-grid button').evaluateAll((all) => {
    const boxes = all.map((b) => b.getBoundingClientRect());
    const field = document.querySelector('.datasets-field')!;
    return {
      side: Math.round(boxes[0]!.width),
      square: boxes.every((b) => Math.abs(b.width - b.height) < 1),
      scrolls: field.scrollHeight > field.clientHeight + 1,
      wide: document.documentElement.scrollWidth > window.innerWidth,
    };
  });

test('1 the images fill the stage, few or many, from 1024 to 2560 px', async ({ page, real }) => {
  const problems = watch(page);
  await setsOf(page, real, 'tiles', ['cars'], 3);
  await patch(page, real, 'tiles', QUICK);
  await go(page, real, 'tiles', 'cars');
  await button(page, /^Make 3 images$/).click();
  await expect(line(page)).toContainText('Ready', { timeout: LONG });
  for (const width of [1024, 1440, 2560]) {
    await page.setViewportSize({ width, height: width === 2560 ? 1300 : 800 });
    await expect
      .poll(async () => (await sides(page)).side)
      .toBeGreaterThan(Math.min(width / 5, 511));
    expect(await sides(page)).toMatchObject({ square: true, scrolls: false, wide: false });
    // no picture is stretched beyond what was asked for
    await expect
      .poll(() =>
        page
          .locator('.datasets-grid img')
          .evaluateAll((all) =>
            all.every((i) => (i as HTMLImageElement).naturalWidth >= i.clientWidth - 1),
          ),
      )
      .toBe(true);
    await shot(page, `wp24g7-few-${width}`);
  }
  await page.setViewportSize({ width: 1440, height: 900 });
  await setsOf(page, real, 'many', ['cars'], 100);
  await patch(page, real, 'many', QUICK);
  real.fault('hold', '6');
  await go(page, real, 'many', 'cars');
  await button(page, /^Make 100 images$/).click();
  await expect(made(page)).toHaveCount(6, { timeout: LONG });
  for (const width of [1024, 2560]) {
    await page.setViewportSize({ width, height: width === 2560 ? 1300 : 800 });
    await expect.poll(async () => (await sides(page)).scrolls).toBe(false);
    expect((await sides(page)).side).toBeGreaterThanOrEqual(48);
    await shot(page, `wp24g7-many-${width}`);
  }
  await button(page, 'Pause').click();
  expect(problems).toEqual([]);
});

test('2 4 5 a finished quick set: its folder, what is in it, box colours, the way to full', async ({
  page,
  real,
  context,
}) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write'], { origin: real.url });
  const problems = watch(page);
  await setsOf(page, real, 'ready', ['cars', 'other'], 4);
  await patch(page, real, 'ready', QUICK);
  await go(page, real, 'ready', 'cars');
  await button(page, /^Make 4 images$/).click();
  await expect(line(page)).toContainText('Ready', { timeout: LONG });
  await expect(line(page)).toContainText('Quick: for trying, not for release');
  await button(page, 'Copy folder path').click();
  await expect(button(page, 'Copied')).toBeVisible();
  const folder = await page.evaluate(() => navigator.clipboard.readText());
  expect(existsSync(path.join(folder, 'dataset.json'))).toBe(true);
  await expect(page.locator('.datasets-path')).toHaveText(folder);
  await expect(page.getByText('Images, masks and COCO boxes')).toBeVisible();
  // WP-2.18a: the check is a button, not a command to type
  await button(page, 'Check').click();
  await expect(page.locator('.datasets-checked')).toContainText(
    'Checked: Complete, not for release',
    { timeout: LONG },
  );
  await shot(page, 'wp218a-dataset-checked');
  await page.getByRole('radio', { name: 'Objects' }).check({ force: true });
  await expect(page.getByRole('list', { name: 'Box colours' })).toContainText('Cut by the edge');
  await pictures(page, 'comfort-ready');
  await button(page, 'Use Full').click();
  await expect(page.getByRole('radio', { name: 'Full' })).toBeChecked();
  await expect(button(page, /^Make 4 images$/)).toBeVisible();
  await expect
    .poll(async () => (await stored(page, real, 'ready')).samples_per_pixel.car_park)
    .toBe(192);
  await go(page, real, 'ready');
  const rows = page.getByRole('list', { name: 'Datasets' });
  await expect(rows).toContainText('Ready');
  await expect(rows).toContainText('Not made');
  const [list, room] = await rows.evaluate((l) => [
    l.getBoundingClientRect().width,
    l.parentElement!.clientWidth,
  ]);
  expect(list!).toBeGreaterThan(room! - 80);
  await pictures(page, 'comfort-list');
  expect(problems).toEqual([]);
});

test('3 a new set is quick; size and quality are chosen and the figures follow', async ({
  page,
  real,
}) => {
  const problems = watch(page);
  await page.request.post(`${real.url}${api}/projects`, { data: { slug: 'new', name: 'new' } });
  await page.goto(`${real.url}/p/new/datasets?new`);
  await expect(page.getByRole('radio', { name: 'Quick' })).toBeChecked();
  await expect(page.getByRole('radio', { name: '20', exact: true })).toBeChecked();
  await expect(page.getByText(/\d+ px · \d+–\d+ m wide/)).toHaveText('256 px · 26–38 m wide');
  await page.getByRole('radio', { name: '512' }).check({ force: true });
  await expect(page).toHaveURL(/\/datasets\/car-parks$/);
  await expect(page.getByText(/\d+ px · \d+–\d+ m wide/)).toHaveText('512 px · 51–77 m wide');
  const doc = () => stored(page, real, 'new', 'car-parks');
  await expect.poll(async () => (await doc()).sensor.chip_px).toBe(512);
  expect((await doc()).samples_per_pixel.car_park).toBe(32);
  const disk = page.locator('.datasets-cost > span > span').last();
  const big = await disk.textContent();
  await page.getByRole('radio', { name: '256' }).check({ force: true });
  await expect.poll(async () => disk.textContent()).not.toBe(big);
  const time = page.locator('.datasets-cost b');
  await expect(time).not.toHaveText('–');
  const quick = await time.textContent();
  await page.getByRole('radio', { name: 'Full' }).check({ force: true });
  await expect.poll(async () => (await doc()).samples_per_pixel.car_park).toBe(192);
  await expect.poll(async () => time.textContent()).not.toBe(quick);
  await pictures(page, 'comfort-choices');
  // other numbers are neither choice
  await patch(page, real, 'new', { samples_per_pixel: { car_park: 50 } }, 'car-parks');
  await page.reload();
  await expect(page.getByRole('radio', { name: 'Quick' })).not.toBeChecked();
  await expect(page.getByRole('radio', { name: 'Full' })).not.toBeChecked();
  expect(problems).toEqual([]);
});

test('4 a preview shows the time left and can be cancelled; lawns are explained', async ({
  page,
  real,
}) => {
  await setsOf(page, real, 'pre', ['cars']);
  await patch(page, real, 'pre', { lawn: { share: 0.5 }, seed: 1 });
  real.fault('hold', '2');
  await go(page, real, 'pre', 'cars');
  await button(page, 'Preview').click();
  await expect(page.locator('.datasets-count')).toContainText(/2 of 4 · about .+ left/, {
    timeout: LONG,
  });
  await expect(page.locator('.datasets-why')).toContainText('Lawns, with no vehicles: 1 of 2');
  await pictures(page, 'comfort-preview');
  await button(page, 'Cancel preview').click();
  await expect(button(page, 'Cancelling…')).toBeDisabled();
  // the held image is let go: a worker answers a cancel between images
  real.mend();
  await expect(button(page, 'Preview')).toBeEnabled({ timeout: LONG });
  const jobs = await (await page.request.get(`${real.url}${api}/jobs`)).json();
  const mine = jobs.jobs.filter((j: { project: string }) => j.project === 'pre');
  expect(mine.map((j: { state: string }) => j.state)).toEqual(['cancelled']);
});

/** The data a set is told to lack, as the server would say it. */
const need = (what: string, title: string, bytes: number, required: boolean) => ({
  what,
  title,
  bytes,
  required,
  licence: 'CC BY 4.0',
});

test('a refused plan says why and gives the way out', async ({ page, real }) => {
  await setsOf(page, real, 'no', ['cars']);
  await patch(page, real, 'no', { held_out_assets: ['no_such_model'] });
  const refusal = await page.request.get(`${real.url}${api}/projects/no/datasets/cars/plan`);
  expect(refusal.status()).toBe(422);
  await go(page, real, 'no', 'cars');
  await expect(page.locator('.datasets-refused')).toContainText('no_such_model');
  await expect(button(page, 'Try again')).toBeVisible();
  await pictures(page, 'comfort-refused');
  await button(page, 'Open the document').click();
  await expect(page).toHaveURL(/\/documents\/dataset\/cars$/);
});

test('Get data says the size of everything the click downloads', async ({ page, real }) => {
  const needs = [
    need('data', 'Reference spectra', 5_000_000, true),
    need('data', 'Gas table', 12_000_000, false),
    need('models', '3 3D models', 40_000_000, true),
  ];
  await page.route(/\/dataset-kinds\/[\w-]+\/needs$/, (route) => route.fulfill({ json: needs }));
  await page.request.post(`${real.url}${api}/projects`, { data: { slug: 'get', name: 'get' } });
  await page.goto(`${real.url}/p/get/datasets?new`);
  await expect(button(page, /^Get /)).toHaveText(/^Get .*models · 57 MB$/);
  // models alone missing: they are counted
  needs.splice(0, 2);
  await page.reload();
  await expect(button(page, /^Get /)).toHaveText(/models · 40 MB$/);
  // only the gas table missing: nothing keeps a set from being made, and no button asks
  needs.splice(0, 1, need('data', 'Gas table', 12_000_000, false));
  await page.reload();
  await expect(button(page, 'Preview')).toBeVisible();
  await expect(button(page, /^Make/)).toBeEnabled();
  await expect(button(page, /^Get /)).toHaveCount(0);
});
