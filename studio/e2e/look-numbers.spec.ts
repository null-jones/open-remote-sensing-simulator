/** The numbers on Look: under their own bands, in percent, marked where they are estimates. */
import { readFileSync } from 'node:fs';

import type { Page } from '@playwright/test';

import { alignment, createProject, expect, shot, test } from './server';

const BANDS = [5, 8, 13];

test.beforeAll(async ({ playwright, server }) => {
  const request = await playwright.request.newContext({ baseURL: server.url });
  await createProject(request, 'numbers');
  for (const bands of BANDS) server.sample('numbers', `b${bands}`, 96, 128, bands);
  server.sample('numbers', 'many', 96, 128, 40);
  server.cubes('numbers');
  await request.dispose();
});

const open = (page: Page, name: string) => page.goto(`/p/numbers/images/${name}~cube.zarr`);
const rows = (page: Page) => page.locator('.look-pins tr');

for (const [width, height] of [
  [1440, 900],
  [1024, 768],
  [390, 844],
] as const) {
  test(`at ${width} px every value stands under its band, labels on`, async ({ page }) => {
    await page.setViewportSize({ width, height });
    for (const bands of BANDS) {
      await open(page, `b${bands}`);
      await expect(rows(page)).toHaveCount(3);
      await expect(page.locator('.look-table tbody td').first()).toHaveText(/\d/);
      const labels = page.getByRole('group', { name: 'Label layer' }).getByRole('radio');
      // None and every layer there is: the loop must not be empty.
      await expect(labels).toHaveCount(2);
      for (let layer = 0; layer < (await labels.count()); layer += 1) {
        await labels.nth(layer).check({ force: true });
        const found = await alignment(page);
        expect(found.columns).toBe(bands);
        expect(found.worst).toBeLessThanOrEqual(1);
        expect(found.overflow).toBeLessThanOrEqual(0);
        expect(found.cut).toBe(0);
      }
      // Scrolled to the end, and to somewhere between, only whole columns are in view still.
      for (const to of [1e6, 70]) {
        await page.locator('.look-table-scroll').evaluate((e, x) => (e.scrollLeft = x), to);
        await expect.poll(async () => (await alignment(page)).cut).toBe(0);
        expect((await alignment(page)).worst).toBeLessThanOrEqual(1);
      }
      await page.locator('.look-table-scroll').evaluate((e) => (e.scrollLeft = 0));
      await page.locator('.look-table').scrollIntoViewIfNeeded();
      await shot(page, `63-table-${width}-${bands}`);
    }
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    );
  });
}

test('a number is the service’s, as a percentage, to three digits', async ({ page, request }) => {
  await open(page, 'b5');
  await expect(rows(page)).toHaveCount(3);
  await page.getByRole('radio', { name: 'None' }).check({ force: true });
  await page.locator('.look-curves svg').waitFor();
  // The sample's curves are radiance until another layer is chosen.
  await openLayer(page, 'reflectance');
  const name = await rows(page).first().locator('.ui-sr').first().innerText();
  const [, row, col] = name.match(/row (\d+), col (\d+)/)!;
  const pixel = await (
    await request.get(
      `/api/v1/projects/numbers/products/b5~cube.zarr/layers/reflectance/pixel?row=${row}&col=${col}`,
    )
  ).json();
  const expected = pixel.values.map((v: number | null) =>
    v === null ? '–' : String(Number((v * 100).toPrecision(3))),
  );
  await expect(rows(page).first().locator('td:not(.look-col-end)')).toHaveText(expected);
  await expect(page.locator('.look-table caption')).toHaveText('%');
  // The file keeps the layer's own unit and numbers, not the percentages on screen.
  const [download] = await Promise.all([
    page.waitForEvent('download'),
    page.getByRole('button', { name: 'Export CSV' }).click(),
  ]);
  const [head, ...lines] = readFileSync(await download.path(), 'utf8')
    .trim()
    .split('\n');
  expect(head).toContain('[1]');
  expect(Number(lines[0]!.split(',')[1])).toBeCloseTo(pixel.values[0], 6);
});

async function openLayer(page: Page, layer: string) {
  await page.getByRole('button', { name: 'Display' }).click();
  await page.getByRole('combobox', { name: 'Layer', exact: true }).selectOption(layer);
}

test('too many bands for numbers leave the names, and no columns', async ({ page }) => {
  await open(page, 'many');
  await expect(rows(page)).toHaveCount(3);
  await expect(page.locator('.look-table thead')).toHaveCount(0);
  await expect(page.locator('.look-table td:not(.look-col-end)')).toHaveCount(0);
});

test('values are marked and points hollow where much was typed in', async ({ page }) => {
  // The sample records no spectra as typed in: the service's answer is stood in for.
  await page.route('**/products/b5~cube.zarr/typed?**', (route) =>
    route.fulfill({ json: { share: 0.31, materials: ['illustrative_concrete'] } }),
  );
  await open(page, 'b5');
  await expect(rows(page)).toHaveCount(3);
  // These curves are radiance: the mark stays.
  await expect(rows(page).first().locator('td').first()).toContainText('≈');
  await expect(page.locator('.chart [data-hollow]').first()).toBeVisible();
  await page.locator('.chart svg > rect').hover({ position: { x: 100, y: 30 } });
  await expect(page.locator('.tooltip')).toContainText('≈');
  await expect(page.locator('.tooltip')).toContainText('W m⁻² sr⁻¹ nm⁻¹');
  await expect(page.locator('.tooltip')).toContainText(
    await rows(page).first().locator('.look-name').innerText(),
  );
  await expect(page.getByLabel('Picked pixel', { exact: true })).toContainText('≈ Not measured');
  // An area is asked about as a whole, and marked like a pixel.
  const box = (await page.locator('.look-stage .stage').boundingBox())!;
  const asked = page.waitForRequest((r) => /\/typed\?.*rows=(?!1&)\d+/.test(r.url()));
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width / 2 + 30, box.y + box.height / 2 + 20);
  await page.mouse.up();
  await asked;
  await expect(rows(page)).toHaveCount(1);
  await expect(rows(page).first().locator('td').first()).toContainText('≈');
});

test('while the first pixels are looked for the page says so, and keeps its hands off', async ({
  page,
}) => {
  let release = () => {};
  const held = new Promise<void>((resolve) => (release = resolve));
  await page.route('**/products/b8~cube.zarr/picks', async (route) => {
    await held;
    await route.continue();
  });
  await open(page, 'b8');
  await expect(page.getByText('Finding pixels…')).toBeVisible();
  const stage = page.locator('.look-stage .stage');
  await expect(stage).toBeVisible();
  await stage.click();
  await expect(rows(page)).toHaveCount(1);
  await page.getByRole('button', { name: 'Clear' }).click();
  const answered = page.waitForResponse('**/picks');
  release();
  await answered;
  await expect(page.getByText('Click a pixel to plot its spectrum.')).toBeVisible();
  // Long enough for a late choice to have been made, if it were going to be.
  await page.waitForTimeout(300);
  await expect(rows(page)).toHaveCount(0);
});

for (const width of [1440, 1024, 390]) {
  test(`at ${width} px no word of a switch leaves its frame`, async ({ page }) => {
    await page.setViewportSize({ width, height: 844 });
    await open(page, 'labelled');
    const labels = page.getByRole('group', { name: 'Label layer' }).getByRole('radio');
    await expect(labels).toHaveCount(4);
    await page.getByRole('button', { name: 'Display' }).click();
    const faults = await page.locator('.look .ui-segmented').evaluateAll((frames) =>
      frames.flatMap((frame) => {
        const box = frame.getBoundingClientRect();
        return [...frame.querySelectorAll('span')]
          .filter((part) => {
            const r = part.getBoundingClientRect();
            const out = r.left < box.left - 0.5 || r.right > box.right + 0.5;
            return out || part.scrollWidth > part.clientWidth;
          })
          .map((part) => part.textContent);
      }),
    );
    expect(faults).toEqual([]);
    await page.getByRole('group', { name: 'Label layer' }).scrollIntoViewIfNeeded();
    await shot(page, `65-switches-${width}`);
  });
}

test('at 390 px nothing scrolls on into an empty area', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await open(page, 'b13');
  await expect(rows(page)).toHaveCount(3);
  await page.getByRole('button', { name: 'Display' }).click();
  const spare = await page.evaluate(() => {
    const look = document.querySelector('.look')!;
    let scroller: Element = look;
    while (scroller.parentElement && scroller.scrollHeight <= scroller.clientHeight + 1)
      scroller = scroller.parentElement;
    scroller.scrollTop = 1e6;
    return {
      // What can be scrolled to, past the end of the page's content.
      past: look.getBoundingClientRect().bottom,
      window: innerHeight,
      document: document.documentElement.scrollHeight,
    };
  });
  await shot(page, '64-look-390-end');
  expect(spare.past).toBeGreaterThan(spare.window - 120);
  expect(spare.document).toBeLessThanOrEqual(spare.window + 1);
});
