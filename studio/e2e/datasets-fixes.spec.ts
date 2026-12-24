/** WP-2.4g6, what a review by use found: a journey for each, against a real `orss serve`. */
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
import { expect, type Server } from './server';

test.use({ actionTimeout: 120_000 });
test.describe.configure({ timeout: LONG });
test.skip(!CAN_RENDER, 'needs the renderer, the asset library and the release');
test.afterEach(({ real }) => real.mend());
test.beforeEach(({ page }) => page.setViewportSize({ width: 1440, height: 900 }));

const later = (ms: number) => new Promise((done) => setTimeout(done, ms));

async function listed(page: Page, real: Server, slug: string) {
  const found = await page.request.get(`${real.url}${api}/projects/${slug}/datasets`);
  return (await found.json()).datasets as {
    name: string;
    state: string;
    count: number;
    made: number;
    job_id: string | null;
    preview_job_id: string | null;
    changed: boolean;
  }[];
}

async function stored(page: Page, real: Server, slug: string, name = 'cars') {
  const at = `${real.url}${api}/projects/${slug}/documents/dataset/${name}`;
  return (await (await page.request.get(at)).json()).data;
}

/** Holds every request of `method` to addresses matching `url` back for `ms`. */
const slow = (page: Page, url: RegExp, method: string, ms: number) =>
  page.route(url, async (route) => {
    if (route.request().method() === method) await later(ms);
    await route.fallback();
  });

const count = (page: Page) => page.getByRole('textbox', { name: 'Number of images' });
const make = (page: Page) => button(page, /^Make \d+ images$/);
const DOCUMENT = /\/documents\/dataset\//;

test('H1 a number typed and Make at once builds that number', async ({ page, real }) => {
  await setsOf(page, real, 'h1a', ['cars'], 100);
  real.fault('hold', '0');
  await go(page, real, 'h1a', 'cars');
  await expect(make(page)).toHaveText('Make 100 images');
  await slow(page, DOCUMENT, 'PATCH', 2000);
  await count(page).fill('8');
  await make(page).click();
  await expect(button(page, 'Pause')).toBeVisible({ timeout: LONG });
  await expect(line(page)).toContainText('of 8');
  expect((await listed(page, real, 'h1a'))[0]).toMatchObject({ count: 8, changed: false });
  await button(page, 'Pause').click();
});

for (const press of ['Make', 'Preview'] as const)
  test(`H1 a slider's value and ${press} at once use that value`, async ({ page, real }) => {
    const slug = `h1${press.toLowerCase()}`;
    await setsOf(page, real, slug, ['cars']);
    real.fault('hold', '0');
    await go(page, real, slug, 'cars');
    await button(page, /^Cars/).click();
    await slow(page, DOCUMENT, 'PATCH', 1500);
    await page.getByRole('textbox', { name: 'Cars to, exact' }).fill('60');
    await (press === 'Make' ? make(page) : button(page, 'Preview')).click();
    const job = async () => {
      const [set] = await listed(page, real, slug);
      return press === 'Make' ? set!.job_id : set!.preview_job_id;
    };
    await expect.poll(job, { timeout: LONG }).toBeTruthy();
    const found = await page.request.get(`${real.url}${api}/jobs/${await job()}`);
    const pinned = (await found.json()).inputs.find((i: { kind: string }) => i.kind === 'dataset');
    const at = `${real.url}${api}/projects/${slug}/documents/dataset/cars?revision=${pinned.revision_id}`;
    const used = (await (await page.request.get(at)).json()).data;
    expect(used.car_park.occupancy.max).toBeCloseTo(0.6, 6);
    await page.request.post(`${real.url}${api}/jobs/${await job()}/cancel`);
  });

for (const press of ['Make', 'Preview'] as const)
  test(`H1 a refused save: ${press} starts nothing and says why`, async ({ page, real }) => {
    const slug = `h1no${press.toLowerCase()}`;
    await setsOf(page, real, slug, ['cars']);
    await go(page, real, slug, 'cars');
    await expect(make(page)).toBeEnabled();
    await page.route(DOCUMENT, async (route) => {
      if (route.request().method() !== 'PATCH') return route.fallback();
      await later(1000);
      await route.fulfill({
        status: 409,
        json: { code: 'revision_conflict', message: 'changed', field_errors: [] },
      });
    });
    await count(page).fill('5');
    await (press === 'Make' ? make(page) : button(page, 'Preview')).click();
    await expect(page.getByRole('alert').filter({ hasText: 'Not started' })).toBeVisible();
    await expect(page.getByText('Changed elsewhere: reloaded')).toBeVisible();
    const [set] = await listed(page, real, slug);
    expect([set!.job_id, set!.preview_job_id]).toEqual([null, null]);
  });

test('H2 M4 a set finished early can be made whole, and the images show', async ({
  page,
  real,
}) => {
  const problems = watch(page);
  await setsOf(page, real, 'h2', ['cars']);
  await go(page, real, 'h2', 'cars');
  real.fault('hold', '3');
  await make(page).click();
  await expect(made(page)).toHaveCount(3, { timeout: LONG });
  await button(page, 'Pause').click();
  await expect(line(page)).toContainText('Paused', { timeout: LONG });
  real.mend();
  await button(page, 'Finish with 3').click();
  await expect(line(page)).toContainText('Ready', { timeout: LONG });
  await expect(line(page)).toContainText('changed');
  await button(page, 'Choices').click();
  await pictures(page, 'fix-finished-early', false);
  await button(page, 'Make 8 images').click();
  // from the choices, the page goes to the images
  await expect(line(page)).toBeVisible({ timeout: LONG });
  await expect(made(page)).toHaveCount(8, { timeout: LONG });
  await expect(line(page)).toContainText('8 images');
  await expect(line(page)).not.toContainText('changed');
  expect(problems).toEqual([]);
});

test('H3 the scene of a new set can be changed without leaving it', async ({ page, real }) => {
  await setsOf(page, real, 'h3', ['cars']);
  await page.goto(`${real.url}/p/h3/datasets?new`);
  for (const scene of ['Lawns', 'Car parks', 'Container terminals', 'Car parks']) {
    await page.getByRole('radio', { name: scene }).check({ force: true });
    await expect(page.getByRole('radio', { name: scene })).toBeChecked();
    await expect(page).toHaveURL(/\/datasets\?new&kind=/);
  }
});

test('M1 an error ends with the state it was about', async ({ page, real }) => {
  await setsOf(page, real, 'm1', ['cars']);
  await go(page, real, 'm1', 'cars');
  real.fault('hold', '1');
  await make(page).click();
  await expect(made(page)).toHaveCount(1, { timeout: LONG });
  await page.route(/\/cancel$/, (route) => route.abort());
  await button(page, 'Pause').click();
  const problem = page.locator('.datasets-problem');
  await expect(problem).toContainText('cannot be reached');
  real.mend();
  await expect(line(page)).toContainText('Ready', { timeout: LONG });
  await expect(problem).toHaveCount(0);
});

test('M2 no old figure beside a new number', async ({ page, real }) => {
  await setsOf(page, real, 'm2', ['cars']);
  await go(page, real, 'm2', 'cars');
  const cost = page.locator('.datasets-cost > span');
  await expect(cost).toContainText('MB');
  await slow(page, /\/(plan|objects)$/, 'GET', 3000);
  await count(page).fill('100000');
  await count(page).press('Enter');
  await expect(cost).toHaveText('–');
  await expect(page.locator('#datasets-objects').locator('../..')).toContainText('–');
  await expect(cost).toContainText('GB', { timeout: LONG });
});

test('M5 a build that waits names the other project', async ({ page, real }) => {
  await setsOf(page, real, 'm5a', ['cars']);
  await setsOf(page, real, 'm5b', ['cars']);
  real.fault('hold', '1');
  await go(page, real, 'm5a', 'cars');
  await make(page).click();
  await expect(made(page)).toHaveCount(1, { timeout: LONG });
  await go(page, real, 'm5b', 'cars');
  await expect(page.getByText('after cars in m5a')).toBeVisible();
  await make(page).click();
  await expect(line(page)).toContainText('after cars in m5a', { timeout: LONG });
  await button(page, 'Pause').click();
  await go(page, real, 'm5a', 'cars');
  await button(page, 'Pause').click();
  await expect(line(page)).toContainText('Paused', { timeout: LONG });
});

test('M6 M7 the information of an open row, and pictures that keep their lines', async ({
  page,
  real,
}) => {
  await setsOf(page, real, 'm67', ['cars']);
  await go(page, real, 'm67', 'cars');
  for (const row of [/^Cars/, /^Wear/, /^Light/, /^Air/, /^View/]) {
    await button(page, row).click();
    await page.locator('.datasets-about button').click(); // fails if something lies over it
    await page.keyboard.press('Escape');
  }
  await button(page, /^View/).click();
  await button(page, /^Cars/).click();
  await pictures(page, 'fix-open-row', false);
  await button(page, 'Preview').click();
  const picture = page.locator('.datasets-frame img:not(.datasets-ghost)').first();
  await expect(picture).toBeVisible({ timeout: LONG });
  await expect(picture).toHaveCSS('image-rendering', 'auto');
});

test('M8 a finished set with noisy images says so and what would do', async ({ page, real }) => {
  const problems = watch(page);
  await setsOf(page, real, 'm8', ['cars']);
  const at = `${real.url}${api}/projects/m8/documents/dataset/cars`;
  await page.request.patch(at, {
    data: {
      patch: { samples_per_pixel: { car_park: 4, lawn: 4 } },
      patch_format: 'merge_patch',
      base_revision: null,
    },
  });
  await go(page, real, 'm8', 'cars');
  await make(page).click();
  await expect(line(page)).toContainText('Ready', { timeout: LONG });
  await expect(line(page)).toContainText(/\d of 8 noisy/);
  await page.getByRole('button', { name: 'About Noisy images' }).click();
  await expect(page.getByText(/samples per pixel would meet it \(now 4\)/)).toBeVisible();
  await pictures(page, 'fix-noisy');
  await button(page, 'Open the document').click();
  await expect(page).toHaveURL(/\/documents\/dataset\/cars$/);
  expect(problems).toEqual([]);
});

test('M9 the address of a set that is not there says so', async ({ page, real }) => {
  await setsOf(page, real, 'm9', ['cars']);
  await go(page, real, 'm9', 'nothing');
  await expect(page.getByRole('alert')).toContainText('There is no dataset “nothing” here.');
  await expect(page.getByRole('radio')).toHaveCount(0);
  await pictures(page, 'fix-no-such', false);
});

test('too little disk: Make is off and says how much is missing', async ({ page, real }) => {
  await setsOf(page, real, 'full', ['cars']);
  real.fault('disk');
  await go(page, real, 'full', 'cars');
  await expect(page.getByRole('alert')).toContainText('free');
  await expect(make(page)).toBeDisabled();
});

test('the sun and the vehicles said are those of the images', async ({ page, real }) => {
  await setsOf(page, real, 'truth', ['cars']);
  await go(page, real, 'truth', 'cars');
  await button(page, 'Preview').click();
  const frame = button(page, /^Preview image 1:/);
  await expect(frame).toBeVisible({ timeout: LONG });
  await frame.focus();
  await expect(button(page, /^Preview image 1: Sun \d+° high/)).toBeVisible();
  const [before] = await listed(page, real, 'truth');
  const preview = `${real.url}${api}/jobs/${before!.preview_job_id}/dataset/chips/00000`;
  const detail = await (await page.request.get(preview)).json();
  const zenith = detail.draw.find((d: { title: string }) => d.title === 'Sun zenith').value;
  await expect(frame).toHaveAttribute('aria-label', new RegExp(`Sun ${Math.round(90 - zenith)}°`));

  await make(page).click();
  await expect(line(page)).toContainText('Ready', { timeout: LONG });
  const [set] = await listed(page, real, 'truth');
  const report = await (
    await page.request.get(`${real.url}${api}/jobs/${set!.job_id}/dataset`)
  ).json();
  const vehicles = report.classes.find((c: { id: string }) => c.id === 'vehicle');
  const total = Object.values<number>(vehicles.objects).reduce((a, b) => a + b, 0);
  expect(total).not.toBe(8);
  await expect(line(page)).toContainText(`${total} vehicle`);
  // the same words for the sun on the large image
  await page.getByRole('button', { name: 'Image 1', exact: true }).click();
  await expect(page.getByRole('dialog')).toContainText(`${Math.round(90 - zenith)}° high`);
});

test('a press shows at once; a fraction is refused; the status says states only', async ({
  page,
  real,
}) => {
  await setsOf(page, real, 'low', ['cars']);
  await go(page, real, 'low', 'cars');
  const written: string[] = [];
  page.on('request', (r) => r.method() === 'PATCH' && written.push(r.url()));
  await count(page).fill('2.5');
  await count(page).press('Enter');
  await expect(page.getByText('Whole numbers only')).toBeVisible();
  await expect(count(page)).toHaveValue('8');
  expect((await stored(page, real, 'low')).count).toBe(8);
  expect(written).toEqual([]);
  real.fault('hold', '1');
  await slow(page, /\/jobs$/, 'POST', 1500);
  await make(page).click();
  await expect(button(page, 'Starting…')).toBeDisabled();
  await expect(made(page)).toHaveCount(1, { timeout: LONG });
  const status = page.locator('.datasets-build .ui-sr[role=status]');
  await expect(status).toHaveText('Making');
  await expect(line(page)).not.toHaveAttribute('role', 'status');
  await slow(page, /\/cancel$/, 'POST', 1500);
  await button(page, 'Pause').click();
  await expect(button(page, 'Pausing…')).toBeDisabled();
  await expect(status).toHaveText('Paused', { timeout: LONG });
});

test('Duplicate and Remove keep the focus in the list and say what was done', async ({
  page,
  real,
}) => {
  await setsOf(page, real, 'focus', ['one', 'two'], 3);
  await go(page, real, 'focus');
  await button(page, 'Duplicate One').click();
  const copy = page.getByRole('link', { name: /^One 2/ });
  await expect(copy).toBeFocused();
  await expect(page.locator('.ui-toasts')).toContainText('Copied as');
  await button(page, 'Remove One 2').click();
  await page.getByRole('dialog').getByRole('button', { name: 'Remove' }).click();
  await expect(page.getByRole('link', { name: /^Two/ })).toBeFocused();
  await expect(page.locator('.ui-toasts')).toContainText('Removed One 2');
});
