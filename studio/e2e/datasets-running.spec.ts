/** WP-2.4g6: a set seen while it is built, paused, failed and done, and the list of sets,
 * against a real `orss serve` that renders; the faults are made by e2e/faults. Needs the
 * renderer, the asset library (ORSS_ASSET_LIBRARY) and the OpenSpecLib release. */
import { rmSync, writeFileSync } from 'node:fs';
import path from 'node:path';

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
  within,
} from './datasets';
import { createProject, expect } from './server';

test.use({ actionTimeout: 120_000 });
test.describe.configure({ timeout: LONG });
test.skip(!CAN_RENDER, 'needs the renderer, the asset library and the release');
test.afterEach(({ real }) => real.mend());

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
  await expect(page.getByRole('dialog', { name: 'Image 2' })).toContainText(/Sun\d+° high/);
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
  await setsOf(page, real, 'finish-early', ['cars']);
  await go(page, real, 'finish-early', 'cars');
  real.fault('hold', '2');
  await button(page, 'Make 8 images').click();
  await expect(made(page)).toHaveCount(2, { timeout: LONG });
  await button(page, 'Pause').click();
  await expect(line(page)).toContainText('Paused', { timeout: LONG });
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
}, info) => {
  const slug = `full${info.repeatEachIndex}`;
  const problems = watch(page);
  await setsOf(page, real, slug, ['cars']);
  await go(page, real, slug, 'cars');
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
  // still full: the same words, and what was made stays. The page said "Disk full" already
  // before the press, so the resumed build itself is waited for, to have tried and failed
  const answer = page.waitForResponse((r) => r.url().endsWith('/dataset/resume'));
  await button(page, 'Resume').click();
  const resumed = (await (await answer).json()).job_id;
  const tried = async () =>
    (await (await page.request.get(`${real.url}${api}/jobs/${resumed}`)).json()).state;
  await expect.poll(tried, { timeout: LONG }).toBe('failed');
  await expect(line(page)).toContainText('Disk full', { timeout: LONG });
  await expect(made(page)).toHaveCount(2);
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
  await expect(line(page)).toContainText(/after first/i);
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
  await setsOf(page, real, 'three', ['morning', 'evening', 'night'], 3);
  await go(page, real, 'three', 'morning');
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
  // Images that took a minute each: 6000 of them are over a day, however fast the ones that
  // the tests before this one made.
  const slow = { recipe: 'car_park', px: 64, spp: 64, seconds: 60, preview: false };
  writeFileSync(real.timings, `${JSON.stringify(slow)}\n`.repeat(20));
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
  rmSync(real.timings);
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
