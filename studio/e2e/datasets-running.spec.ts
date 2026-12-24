/** WP-2.4g6: a set seen while it is built, paused, failed and done, and the list of sets,
 * against a real `orss serve` that renders; the faults are made by e2e/faults. Needs the
 * renderer, the asset library (ORSS_ASSET_LIBRARY) and the OpenSpecLib release. */
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

import type { Page } from '@playwright/test';

import { createProject, expect, freePort, Server, shot, test as base } from './server';

const ROOT = path.resolve(import.meta.dirname, '../..');
const RELEASE = process.env['ORSS_OPENSPECLIB_DIR'] ?? path.join(ROOT, 'data/openspeclib/v0.3.0');
const LIBRARY = process.env['ORSS_ASSET_LIBRARY'] ?? '';
const CAN_RENDER =
  existsSync(RELEASE) &&
  existsSync(LIBRARY) &&
  spawnSync(path.join(ROOT, '.venv/bin/python'), ['-c', 'import mitsuba']).status === 0;
const api = '/api/v1';
const LONG = 600_000;

type Faulty = Server & {
  faults: string;
  fault: (name: string, value?: string) => void;
  mend: () => void;
};

const test = base.extend<object, { real: Faulty }>({
  real: [
    async ({}, use) => {
      const caches = mkdtempSync(path.join(tmpdir(), 'orss-e2e-caches-'));
      const flags = mkdtempSync(path.join(tmpdir(), 'orss-e2e-faults-'));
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
          PYTHONPATH: path.join(import.meta.dirname, 'faults'),
          ORSS_E2E_FAULTS: flags,
        },
        false,
      ) as Faulty;
      const names = ['disk', 'render', 'hold'];
      server.faults = flags;
      server.fault = (name, value = '') => writeFileSync(path.join(flags, name), value);
      server.mend = () => names.forEach((n) => rmSync(path.join(flags, n), { force: true }));
      await server.start();
      await use(server);
      server.mend();
      await server.stop();
      server.dispose();
      rmSync(caches, { recursive: true, force: true });
      rmSync(flags, { recursive: true, force: true });
    },
    { scope: 'worker', timeout: 180_000 },
  ],
});

test.use({ actionTimeout: 120_000 });
test.describe.configure({ timeout: LONG });
test.skip(!CAN_RENDER, 'needs the renderer, the asset library and the release');
test.afterEach(({ real }) => real.mend());

function watch(page: Page) {
  const problems: string[] = [];
  page.on('console', (m) => m.type() === 'error' && problems.push(m.text()));
  page.on('pageerror', (e) => problems.push(e.message));
  page.on('response', (r) => r.status() >= 400 && problems.push(`${r.status()} ${r.url()}`));
  return problems;
}

/** A project with small sets of these names, and the page at the first one. */
async function setsOf(page: Page, real: Server, slug: string, names: string[], count = 8) {
  const at = `${real.url}${api}/projects`;
  await page.request.post(at, { data: { slug, name: slug } });
  for (const name of names) {
    await page.request.post(`${at}/${slug}/datasets`, { data: { kind: 'car-parks', name } });
    await resize(page, real, slug, name, count);
  }
}

async function resize(page: Page, real: Server, slug: string, name: string, count: number) {
  const done = await page.request.patch(
    `${real.url}${api}/projects/${slug}/documents/dataset/${name}`,
    {
      data: {
        patch: { count, sensor: { chip_px: 64 } },
        patch_format: 'merge_patch',
        base_revision: null,
      },
    },
  );
  expect(done.ok(), await done.text()).toBe(true);
}

const go = (page: Page, real: Server, slug: string, name?: string) =>
  page.goto(`${real.url}/p/${slug}/datasets${name ? `/${name}` : ''}`);

const button = (page: Page, name: string | RegExp) =>
  page.getByRole('button', { name, exact: typeof name === 'string' });

const line = (page: Page) => page.locator('.datasets-line-of');
const made = (page: Page) => page.locator('.datasets-grid [data-state=made]');

/** The words on the page's own part, without numbers, units, names of sets and the frame. */
const words = (page: Page) =>
  page.locator('#main').evaluate((root) => {
    const found: string[] = [];
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      const element = node.parentElement!;
      if (element.closest('.ui-sr, legend, h2, .datasets-caption, .ui-toasts, dialog')) continue;
      const box = element.getBoundingClientRect();
      if (!box.width || !box.height || getComputedStyle(element).visibility === 'hidden') continue;
      for (const word of (node.textContent ?? '').split(/\s+/))
        if (/^[A-Za-z]{2,}/.test(word) && !/^(MB|GB|cm|min)$/.test(word)) found.push(word);
    }
    return found;
  });

async function within(page: Page, limit: number, state: string) {
  const said = await words(page);
  console.log(`words ${state}: ${said.length}: ${said.join(' ')}`);
  expect(said.length, said.join(' ')).toBeLessThanOrEqual(limit);
}

/** A picture of the state in both themes, wide and on a phone. */
async function pictures(page: Page, name: string, phone = true) {
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.waitForTimeout(500); // colours change over a moment
    await shot(page, `wp24g6-${name}-${scheme}`);
  }
  if (phone) {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(500);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      390,
    );
    await shot(page, `wp24g6-${name}-390`);
    await page.setViewportSize({ width: 1440, height: 900 });
  }
  await page.emulateMedia({ colorScheme: 'dark' });
}

test.beforeEach(({ page }) => page.setViewportSize({ width: 1440, height: 900 }));

test('WP-2.4g6.1-2 images appear, the page reopened shows the same, pause, resume, ready', async ({
  page,
  context,
  real,
}) => {
  const problems = watch(page);
  await setsOf(page, real, 'run', ['cars']);
  await go(page, real, 'run', 'cars');
  await expect(page.locator('.datasets-ghost')).toBeVisible();
  await pictures(page, 'before-preview', false);
  real.fault('hold', '3');
  await button(page, 'Make 8 images').click();
  await expect(made(page)).toHaveCount(3, { timeout: LONG });
  await expect(page.getByRole('button', { name: 'Image 4, being made' })).toBeVisible();
  await expect(line(page)).toContainText('3 of 8');
  await expect(line(page)).toContainText(/\d+ vehicles?/, { timeout: LONG });
  await within(page, 15, 'running');
  await pictures(page, 'running');

  // closed and opened again, the page shows the same
  const again = await context.newPage();
  await again.setViewportSize({ width: 1440, height: 900 });
  await go(again, real, 'run', 'cars');
  await expect(made(again)).toHaveCount(3, { timeout: LONG });
  await expect(line(again)).toContainText('3 of 8');
  await again.close();

  // by keyboard: the grid is one stop, arrows move in it, Enter opens an image
  await page.getByRole('button', { name: 'Image 1', exact: true }).focus();
  await page.keyboard.press('ArrowRight');
  await expect(page.getByRole('button', { name: 'Image 2', exact: true })).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(page.getByRole('dialog', { name: 'Image 2' })).toContainText('Sun zenith');
  await pictures(page, 'one-image');
  await page.keyboard.press('Escape');
  await expect(page.getByRole('button', { name: 'Image 2', exact: true })).toBeFocused();

  await button(page, 'Pause').click();
  await expect(line(page)).toContainText('Paused', { timeout: LONG });
  await expect(button(page, 'Finish with 3')).toBeVisible();
  await within(page, 15, 'paused');
  await pictures(page, 'paused');
  real.mend();
  await button(page, 'Resume').click();
  await expect(line(page)).toContainText('Ready', { timeout: LONG });
  await expect(made(page)).toHaveCount(8);
  await expect(line(page)).toContainText('8 images');
  await page.getByRole('radio', { name: 'Objects' }).click();
  await expect(made(page).first().locator('img')).toHaveAttribute('src', /layer=objects/);
  await pictures(page, 'ready');

  // the choices are a press away, and Ctrl+Z takes a change back
  await button(page, 'Choices').click();
  await button(page, /^Cars/).click();
  const to = page.getByRole('textbox', { name: 'Cars to, exact' });
  await to.fill('60');
  await to.press('Enter');
  await expect(page.getByRole('button', { name: 'Undo' })).toBeVisible();
  await button(page, /^Cars/).focus();
  await page.keyboard.press('Control+z');
  await expect(to).toHaveValue('95');
  await button(page, 'Images').click();
  await expect(line(page)).toContainText('Ready');
  expect(problems).toEqual([]);
});

test('WP-2.4g6.2 finish early keeps the images made, as a set', async ({ page, real }) => {
  const problems = watch(page);
  await setsOf(page, real, 'early', ['cars']);
  await go(page, real, 'early', 'cars');
  real.fault('hold', '2');
  await button(page, 'Make 8 images').click();
  await expect(made(page)).toHaveCount(2, { timeout: LONG });
  await button(page, 'Pause').click();
  real.mend();
  await button(page, 'Finish with 2').click();
  await expect(line(page)).toContainText('Ready', { timeout: LONG });
  await expect(line(page)).toContainText('2 images');
  await expect(made(page)).toHaveCount(2);
  expect(problems).toEqual([]);
});

test('WP-2.4g6.3 a full disk is said, and Resume goes on once there is room', async ({
  page,
  real,
}) => {
  const problems = watch(page);
  await setsOf(page, real, 'full', ['cars']);
  await go(page, real, 'full', 'cars');
  real.fault('hold', '2');
  await button(page, 'Make 8 images').click();
  await expect(made(page)).toHaveCount(2, { timeout: LONG });
  // the disk fills while the third image is made; the fourth finds no room
  real.fault('disk');
  rmSync(path.join(real.faults, 'hold'), { force: true });
  await expect(line(page)).toContainText('Disk full', { timeout: LONG });
  await expect(button(page, 'Resume')).toBeVisible();
  await within(page, 20, 'failed');
  await page.getByRole('button', { name: 'About The cause' }).click();
  await expect(page.getByRole('dialog').or(page.locator('[popover]:popover-open'))).toContainText(
    'Free some space',
  );
  await page.keyboard.press('Escape');
  await pictures(page, 'disk-full');
  real.mend();
  await button(page, 'Resume').click();
  await expect(line(page)).toContainText('Ready', { timeout: LONG });
  await expect(made(page)).toHaveCount(8);
  expect(problems).toEqual([]);
});

test('WP-2.4g6 a preview and a build that fail say why', async ({ page, real }) => {
  const problems = watch(page);
  await setsOf(page, real, 'bad', ['cars']);
  await go(page, real, 'bad', 'cars');
  real.fault('render');
  await button(page, 'Preview').click();
  await expect(page.getByRole('alert')).toContainText('The preview failed', { timeout: LONG });
  await expect(page.getByRole('alert')).toContainText('the renderer stopped');
  await expect(page.locator('.datasets .ui-button[data-kind=main]')).toHaveText('Preview');
  await pictures(page, 'preview-failed', false);
  await button(page, 'Make 8 images').click();
  await expect(line(page)).toContainText(/\d+ images? failed/, { timeout: LONG });
  await expect(button(page, 'Resume')).toBeVisible();
  await within(page, 20, 'failed');
  await page.getByRole('button', { name: 'Image 1, failed' }).click();
  await expect(page.getByRole('dialog', { name: 'Image 1' })).toContainText('the renderer stopped');
  await page.keyboard.press('Escape');
  await pictures(page, 'images-failed');
  expect(problems).toEqual([]);
});

test('WP-2.4g6 a second build waits and says for which', async ({ page, real }) => {
  const problems = watch(page);
  await setsOf(page, real, 'two', ['first', 'second']);
  real.fault('hold', '1');
  await go(page, real, 'two', 'first');
  await button(page, 'Make 8 images').click();
  await expect(made(page)).toHaveCount(1, { timeout: LONG });
  await go(page, real, 'two', 'second');
  await button(page, 'Make 8 images').click();
  await expect(line(page)).toContainText('Waiting', { timeout: LONG });
  await expect(line(page)).toContainText('after first');
  await within(page, 15, 'waiting');
  await pictures(page, 'waiting', false);
  await button(page, 'Pause').click();
  await go(page, real, 'two', 'first');
  await button(page, 'Pause').click();
  await expect(line(page)).toContainText('Paused', { timeout: LONG });
  expect(problems).toEqual([]);
});

test('WP-2.4g6.4 three sets are told apart, copied and removed', async ({ page, real }) => {
  const problems = watch(page);
  await setsOf(page, real, 'many', ['morning', 'evening', 'night'], 3);
  await go(page, real, 'many', 'morning');
  await button(page, 'Make 3 images').click();
  await expect(line(page)).toContainText('Ready', { timeout: LONG });
  await button(page, 'Sets').click();
  const rows = page.getByRole('list', { name: 'Datasets' }).getByRole('listitem');
  await expect(rows).toHaveCount(3);
  const morning = rows.filter({ hasText: 'Morning' });
  await expect(morning).toContainText('Ready');
  await expect(morning.locator('img')).toHaveCount(3);
  await within(page, 15, 'sets');
  await button(page, 'Duplicate Evening').click();
  await expect(rows).toHaveCount(4);
  await button(page, 'Remove Morning').click();
  const asked = page.getByRole('dialog', { name: 'Remove Morning?' });
  await expect(asked).toContainText('3 images');
  await expect(asked.getByRole('button', { name: 'Keep' })).toBeFocused();
  await pictures(page, 'remove', false);
  await asked.getByRole('button', { name: 'Remove' }).click();
  await expect(rows).toHaveCount(3);
  await expect(morning).toHaveCount(0);
  await pictures(page, 'sets');
  await button(page, 'New').click();
  await expect(page.locator('.datasets-ghost')).toBeVisible();
  expect(problems).toEqual([]);
});

test('WP-2.4g6.5 with 1000 images the page has under 400 pictures and answers at once', async ({
  page,
  real,
}) => {
  const problems = watch(page);
  await setsOf(page, real, 'big', ['cars'], 1000);
  // a real build, held before its first image; the thousand images are made up for the page
  const chips = Array.from({ length: 1000 }, (_, i) => ({
    id: String(i).padStart(5, '0'),
    split: 'train',
    recipe: 'car_park',
    state: 'made',
    objects: {},
  }));
  await page.route(/\/dataset\/chips\?/, (route) => {
    const after = new URL(route.request().url()).searchParams.get('after');
    const rest = chips.slice(after ? Number(after) + 1 : 0);
    const from = Number(new URL(route.request().url()).searchParams.get('cursor') ?? 0);
    return route.fulfill({
      json: {
        chip_ids: [],
        chips: rest.slice(from, from + 500),
        next_cursor: from + 500 < rest.length ? String(from + 500) : null,
      },
    });
  });
  const png = Buffer.from(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mN8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg==',
    'base64',
  );
  await page.route(/\/dataset\/chips\/\d+$/, (route) =>
    route.fulfill({ json: { ...chips[0], draw: [] } }),
  );
  await page.route(/picture\.png/, (route) =>
    route.fulfill({ body: png, contentType: 'image/png' }),
  );
  real.fault('hold', '0');
  await go(page, real, 'big', 'cars');
  await button(page, 'Make 1000 images').click();
  await expect(made(page)).toHaveCount(334, { timeout: LONG });
  expect(await page.locator('#main img').count()).toBeLessThanOrEqual(400);
  const took = await page.evaluate(
    () =>
      new Promise<number>((done) => {
        const cell = document.querySelector<HTMLButtonElement>('.datasets-grid button')!;
        const start = performance.now();
        cell.click();
        const look = () =>
          document.querySelector('dialog[open]')
            ? requestAnimationFrame(() => done(performance.now() - start))
            : requestAnimationFrame(look);
        look();
      }),
  );
  console.log(`a press with 1000 images: ${took.toFixed(0)} ms`);
  expect(took).toBeLessThan(100);
  await page.keyboard.press('Escape');
  await pictures(page, 'thousand', false);
  await button(page, 'Pause').click();
  expect(problems).toEqual([]);
});

test('WP-2.4g6 a long build is asked about first', async ({ page, real }) => {
  const problems = watch(page);
  await setsOf(page, real, 'long', ['cars'], 6000);
  await go(page, real, 'long', 'cars');
  real.fault('hold', '0');
  await button(page, 'Make 6000 images').click();
  const asked = page.getByRole('dialog', { name: 'A long build' });
  await expect(asked).toBeVisible();
  await pictures(page, 'long-build', false);
  await asked.getByRole('button', { name: 'Fewer images' }).click();
  await expect(page.getByRole('textbox', { name: 'Number of images' })).toBeFocused();
  await button(page, 'Make 6000 images').click();
  await asked.getByRole('button', { name: 'Start' }).click();
  await expect(button(page, 'Pause')).toBeVisible({ timeout: LONG });
  await button(page, 'Pause').click();
  await expect(line(page)).toContainText('Paused', { timeout: LONG });
  // pressed before the figures had come, the server's refusal is what asks
  expect(problems.filter((p) => !p.includes('422'))).toEqual([]);
});

test('WP-2.4g6 a preview times this computer and narrows the guess', async ({ page, real }) => {
  const problems = watch(page);
  await setsOf(page, real, 'time', ['cars'], 100);
  await go(page, real, 'time', 'cars');
  await button(page, 'Preview').click();
  await expect(button(page, /^Preview image 4:/)).toBeVisible({ timeout: LONG });
  await page.getByRole('button', { name: 'About Time and disk' }).click();
  await expect(page.getByText(/Timed on (preview )?images/)).toBeVisible({ timeout: LONG });
  await page.keyboard.press('Escape');
  await pictures(page, 'preview');
  expect(problems).toEqual([]);
});

test('WP-2.4g6 data missing is within the words', async ({ page, request }) => {
  await createProject(request, 'g6data');
  await request.post(`${api}/projects/g6data/datasets`, {
    data: { kind: 'car-parks', name: 'cars' },
  });
  await page.goto('/p/g6data/datasets/cars');
  await expect(button(page, /^Get data · /)).toBeVisible();
  await within(page, 40, 'data missing');
  await pictures(page, 'data-missing');
});
