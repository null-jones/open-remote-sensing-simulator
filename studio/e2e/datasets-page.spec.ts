/** WP-2.4g5: a training set made in the Studio, against a real `orss serve` that renders. Needs
 * the renderer, the asset library (ORSS_ASSET_LIBRARY) and the OpenSpecLib release; the journey
 * without data needs none of them. */
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

import type { APIRequestContext, Page } from '@playwright/test';

import { createProject, expect, freePort, Server, shot, test as base } from './server';

const ROOT = path.resolve(import.meta.dirname, '../..');
const RELEASE = process.env['ORSS_OPENSPECLIB_DIR'] ?? path.join(ROOT, 'data/openspeclib/v0.3.0');
const LIBRARY = process.env['ORSS_ASSET_LIBRARY'] ?? '';
const CAN_RENDER =
  existsSync(RELEASE) &&
  existsSync(LIBRARY) &&
  spawnSync(path.join(ROOT, '.venv/bin/python'), ['-c', 'import mitsuba']).status === 0;
const api = '/api/v1';
const LONG = 900_000;
const WORD_LIMIT = 40;

/** A server with the real data, and caches of its own. */
const test = base.extend<object, { real: Server }>({
  real: [
    async ({}, use) => {
      const caches = mkdtempSync(path.join(tmpdir(), 'orss-e2e-caches-'));
      const server = new Server(
        await freePort(),
        {
          ORSS_ASSET_LIBRARY: LIBRARY,
          ORSS_OPENSPECLIB_DIR: RELEASE,
          ORSS_PACK_CACHE: path.join(caches, 'pack'),
          ORSS_TABLE_CACHE: path.join(caches, 'table'),
          ORSS_SCENE_CACHE: path.join(caches, 'scene'),
          ORSS_SURFACE_CACHE: path.join(caches, 'surface'),
          ORSS_VIEW_CACHE: path.join(caches, 'view'),
        },
        false,
      );
      await server.start();
      await use(server);
      await server.stop();
      server.dispose();
      rmSync(caches, { recursive: true, force: true });
    },
    { scope: 'worker', timeout: 180_000 },
  ],
});

test.use({ actionTimeout: 120_000 });

/** Every error the page writes to its console, to be none. */
function watch(page: Page) {
  const problems: string[] = [];
  page.on('console', (m) => m.type() === 'error' && problems.push(m.text()));
  page.on('pageerror', (e) => problems.push(e.message));
  return problems;
}

const get = async (request: APIRequestContext, url: string) => (await request.get(url)).json();

async function patch(request: APIRequestContext, url: string, change: object) {
  const done = await request.patch(url, {
    data: { patch: change, patch_format: 'merge_patch', base_revision: null },
  });
  expect(done.ok(), await done.text()).toBe(true);
}

/** The words of the page's own part, without numbers, units and the frame. */
const words = (page: Page) =>
  page.locator('.datasets').evaluate((root) => {
    const found: string[] = [];
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      const element = node.parentElement!;
      if (element.closest('.ui-sr, legend, [role=status].ui-sr, .datasets-caption')) continue;
      const box = element.getBoundingClientRect();
      if (!box.width || !box.height || getComputedStyle(element).visibility === 'hidden') continue;
      for (const word of (node.textContent ?? '').split(/\s+/))
        if (/^[A-Za-z]{2,}/.test(word) && !/^(MB|GB|cm|min)$/.test(word)) found.push(word);
    }
    return found;
  });

/** Tab until `name` has the focus. */
async function tabTo(
  page: Page,
  name: string | RegExp,
  role: 'button' | 'link' | 'radio' = 'button',
) {
  const wanted = page.getByRole(role, { name, exact: typeof name === 'string' });
  for (let i = 0; i < 120; i += 1) {
    if (await wanted.evaluate((e) => e === document.activeElement).catch(() => false)) return;
    await page.keyboard.press('Tab');
  }
  throw new Error(`Tab never reached ${String(name)}`);
}

const main = (page: Page) => page.locator('.datasets .ui-button[data-kind=main]');

for (const by of ['mouse', 'keyboard'] as const)
  test(`WP-2.4g5.1 by ${by} from the start page to a running build`, async ({ page, real }) => {
    test.skip(!CAN_RENDER, 'needs the renderer, the asset library and the release');
    test.setTimeout(2 * LONG);
    const problems = watch(page);
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto(`${real.url}/`);
    const press = async (name: string | RegExp) => {
      const button = page.getByRole('button', { name, exact: typeof name === 'string' });
      await expect(button).toBeEnabled({ timeout: LONG });
      if (by === 'mouse') return button.click();
      await tabTo(page, name);
      await page.keyboard.press('Enter');
    };
    await press('New dataset'); // 1: opens Datasets in a project of its own
    await expect(page).toHaveURL(/\/datasets$/);
    await expect(page.getByRole('radio', { name: 'Car parks' })).toBeChecked();
    const slug = page.url().split('/p/')[1]!.split('/')[0]!;
    if (by === 'mouse') await shot(page, 'wp24g5-empty-1440');
    // 2: a choice (nothing is written before it)
    expect(
      (await get(page.request, `${real.url}${api}/projects/${slug}/datasets`)).datasets,
    ).toHaveLength(0);
    // away from the default of 20 and back: a choice that leaves the journey's number
    if (by === 'mouse') {
      await page.getByRole('radio', { name: '100', exact: true }).click();
      // the first choice makes the set: the next one waits for its page
      await expect(page).toHaveURL(/\/datasets\/[^/]+$/);
      await expect(page.getByRole('radio', { name: '100', exact: true })).toBeChecked();
      await page.getByRole('radio', { name: '20', exact: true }).click();
    } else {
      await tabTo(page, '20', 'radio'); // the one checked is the group's stop
      await page.keyboard.press('ArrowRight');
      // the first choice makes the set: the next one waits for its page
      await expect(page).toHaveURL(/\/datasets\/[^/]+$/);
      await expect(page.getByRole('radio', { name: '100', exact: true })).toBeChecked();
      await tabTo(page, '100', 'radio');
      await page.keyboard.press('ArrowLeft');
    }
    await expect(page).toHaveURL(/\/datasets\/[^/]+$/);
    const name = page.url().split('/').at(-1)!;
    // the page's own change is in before somebody else's
    const stored = `${real.url}${api}/projects/${slug}/documents/dataset/${name}`;
    await expect.poll(async () => (await get(page.request, stored)).data.count).toBe(20);
    // small images, so that the journey ends today
    await patch(page.request, `${real.url}${api}/projects/${slug}/documents/dataset/${name}`, {
      sensor: { chip_px: 64 },
    });
    await expect(page.getByRole('button', { name: 'Make 20 images' })).toBeEnabled();
    await expect(main(page)).toHaveText('Preview');
    await press('Preview'); // 3
    await expect(page.getByRole('button', { name: /^Preview image 1:/ })).toBeVisible({
      timeout: LONG,
    });
    await expect(page.getByRole('button', { name: /^Preview image 4:/ })).toBeVisible({
      timeout: LONG,
    });
    await expect(main(page)).toHaveText('Make 20 images', { timeout: LONG });
    await page.getByRole('button', { name: /^Preview image 1:/ }).focus();
    await expect(
      page.getByRole('button', { name: /^Preview image 1: Sun \d+° high/ }),
    ).toBeVisible();
    if (by === 'mouse') {
      await page.getByRole('radio', { name: 'Objects' }).check();
      await expect(page.locator('.datasets-frame img').first()).toHaveAttribute(
        'src',
        /layer=objects/,
      );
      await page.locator('.datasets-frame').first().hover();
      await page.waitForTimeout(500);
      await shot(page, 'wp24g5-preview-1440');
      await page.setViewportSize({ width: 390, height: 844 });
      await shot(page, 'wp24g5-preview-390');
      await page.setViewportSize({ width: 1440, height: 900 });
    }
    await press('Make 20 images'); // 4
    await expect(page.getByRole('button', { name: 'Pause' })).toBeVisible({ timeout: LONG });
    await expect(page.locator('.datasets-progress')).toContainText('of 20');
    if (by === 'mouse') await shot(page, 'wp24g5-running-1440');
    await press('Pause');
    await expect(page.getByRole('button', { name: 'Resume' })).toBeVisible({ timeout: LONG });
    expect(problems).toEqual([]);
  });

test('WP-2.4g5.2 a slider changes the document, Undo takes it back, an edit elsewhere stays', async ({
  page,
  request,
}) => {
  const problems = watch(page);
  await createProject(request, 'g5b');
  await request.post(`${api}/projects/g5b/datasets`, {
    data: { kind: 'car-parks', name: 'cars' },
  });
  const url = `${api}/projects/g5b/documents/dataset/cars`;
  const car = async () => (await get(request, url)).data.car_park.occupancy;
  await page.goto('/p/g5b/datasets/cars');
  await page.getByRole('button', { name: /^Cars/ }).click();
  const to = page.getByRole('textbox', { name: 'Cars to, exact' });
  await to.fill('60');
  await to.press('Enter');
  await expect.poll(async () => (await car()).max).toBeCloseTo(0.6, 6);
  await page.getByRole('button', { name: 'Undo' }).click();
  await expect.poll(async () => (await car()).max).toBeCloseTo(0.95, 6);
  await expect(to).toHaveValue('95');
  // somebody else changes the document; this page's next change does not write over it
  await patch(request, url, { car_park: { occupancy: { min: 0.3, max: 0.5 } } });
  const from = page.getByRole('textbox', { name: 'Cars from, exact' });
  await from.fill('20');
  await from.press('Enter');
  await expect(page.getByText('Changed elsewhere: reloaded')).toBeVisible();
  expect(await car()).toEqual({ min: 0.3, max: 0.5 });
  await expect(from).toHaveValue('30');
  // the refused save is the one expected complaint of the browser
  expect(problems.filter((p) => !p.includes('409'))).toEqual([]);
});

test('WP-2.11l car parks fill the image in a new set, and can be told not to', async ({
  page,
  request,
}) => {
  const problems = watch(page);
  await createProject(request, 'g5l');
  await request.post(`${api}/projects/g5l/datasets`, {
    data: { kind: 'car-parks', name: 'cars' },
  });
  const url = `${api}/projects/g5l/documents/dataset/cars`;
  const fill = async () => (await get(request, url)).data.car_park.fill_image;
  expect(await fill()).toBe(true);
  await page.goto('/p/g5l/datasets/cars');
  await page.getByRole('button', { name: /^Fill image/ }).click();
  await expect(page.getByRole('radio', { name: 'On', exact: true })).toBeChecked();
  await shot(page, 'wp211l-fill-image-1440');
  await page.getByRole('radio', { name: 'Off', exact: true }).check();
  await expect.poll(fill).toBe(false);
  await page.getByRole('button', { name: 'Undo' }).click();
  await expect.poll(fill).toBe(true);
  expect(problems).toEqual([]);
});

test('WP-2.4g5.3 too few is said, and its button removes it', async ({ page, real }) => {
  test.skip(!CAN_RENDER, 'needs the asset library and the release');
  test.setTimeout(LONG);
  const problems = watch(page);
  await page.request.post(`${real.url}${api}/projects`, { data: { slug: 'g5c', name: 'g5c' } });
  await page.request.post(`${real.url}${api}/projects/g5c/datasets`, {
    data: { kind: 'car-parks', name: 'cars' },
  });
  await patch(page.request, `${real.url}${api}/projects/g5c/documents/dataset/cars`, {
    count: 12,
  });
  await page.goto(`${real.url}/p/g5c/datasets/cars`);
  await expect(page.getByText(/Few to test on: \d+/)).toBeVisible({ timeout: LONG });
  const use = page.getByRole('button', { name: /^Use \d+$/ });
  const needed = (await use.textContent())!.split(' ')[1]!;
  await shot(page, 'wp24g5-few');
  await use.click();
  await expect(page.getByText(/Few to test on/)).toHaveCount(0, { timeout: LONG });
  await expect(page.getByRole('button', { name: `Make ${needed} images` })).toBeVisible();
  await expect(page.getByRole('textbox', { name: 'Number of images' })).toHaveValue(needed);
  expect(problems).toEqual([]);
});

test('WP-2.4g5.4 without data there is one button, and no text names a terminal', async ({
  page,
  request,
}) => {
  const problems = watch(page);
  await createProject(request, 'g5d');
  for (const written of [false, true]) {
    if (written)
      await request.post(`${api}/projects/g5d/datasets`, {
        data: { kind: 'car-parks', name: 'cars' },
      });
    await page.goto(written ? '/p/g5d/datasets/cars' : '/p/g5d/datasets');
    await expect(page.getByRole('button', { name: /^Get data · / })).toBeVisible();
    await expect(page.locator('.datasets-next .ui-button')).toHaveCount(1);
    await page.getByRole('button', { name: 'About Data' }).click();
    for (const text of [await page.locator('body').innerText()])
      expect(text).not.toMatch(/`|\borss (data|models|studio|serve)|\b(a|the|your) terminal\b/i);
  }
  await shot(page, 'wp24g5-no-data');
  expect(problems).toEqual([]);
});

test('WP-2.4g5.5 the set is under Documents, and not under Simulate', async ({ page, real }) => {
  test.skip(!CAN_RENDER, 'needs the renderer, the asset library and the release');
  const problems = watch(page);
  const request = page.request;
  await request.post(`${real.url}${api}/projects`, { data: { slug: 'g5e', name: 'g5e' } });
  await request.post(`${real.url}${api}/projects/g5e/datasets`, {
    data: { kind: 'lawns', name: 'meadows' },
  });
  await page.goto(`${real.url}/p/g5e/documents`);
  const side = page.getByRole('complementary', { name: 'Documents' });
  await expect(side.getByRole('link', { name: 'meadows' })).toBeVisible();
  await side.getByRole('link', { name: 'meadows' }).click();
  await expect(page.locator('.cm-content')).toContainText('lawn');
  await side.getByRole('button', { name: 'New dataset' }).click();
  await expect(page).toHaveURL(/\/p\/g5e\/datasets$/);
  await expect(
    page.getByRole('navigation', { name: 'Stages' }).getByText('Datasets'),
  ).toBeVisible();
  // a job of the set is not a run
  const job = await request.post(`${real.url}${api}/projects/g5e/jobs`, {
    data: { operation: 'dataset.preview', parameters: { dataset: 'meadows' } },
  });
  expect(job.status()).toBe(202);
  await page.goto(`${real.url}/p/g5e/runs`);
  await expect(page.getByText('Nothing simulated yet.')).toBeVisible();
  await request.post(`${real.url}${api}/jobs/${(await job.json()).job_id}/cancel`);
  expect(problems).toEqual([]);
});

test('WP-2.4g5.6 every width, within the words of the design', async ({ page, real }) => {
  test.skip(!CAN_RENDER, 'needs the asset library and the release');
  test.setTimeout(LONG);
  const problems = watch(page);
  await page.request.post(`${real.url}${api}/projects`, { data: { slug: 'g5f', name: 'g5f' } });
  await page.request.post(`${real.url}${api}/projects/g5f/datasets`, {
    data: { kind: 'car-parks', name: 'cars' },
  });
  for (const [width, height] of [
    [1440, 900],
    [1024, 768],
    [900, 700],
    [390, 844],
  ] as const) {
    await page.setViewportSize({ width, height });
    await page.goto(`${real.url}/p/g5f/datasets/cars`);
    await expect(page.locator('.datasets-line b .ui-value')).not.toContainText('–', {
      timeout: LONG,
    });
    // the figures have arrived
    await expect(page.locator('.datasets-cost')).toContainText(/[MG]B/, { timeout: LONG });
    const said = await words(page);
    console.log(`words at ${width}: ${said.length}: ${said.join(' ')}`);
    expect(said.length, said.join(' ')).toBeLessThanOrEqual(WORD_LIMIT);
    // nothing reaches past the side of the window
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    );
    await expect(page.getByRole('button', { name: 'Preview', exact: true })).toBeInViewport();
    await shot(page, `wp24g5-choose-${width}`);
  }
  expect(problems).toEqual([]);
});
