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
        // The columns are fitted to the frame once its size is known: measured at rest.
        await expect.poll(async () => (await alignment(page)).cut).toBe(0);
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
    v === null ? '–' : (v * 100).toPrecision(3),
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

/** A tap on the picture, at these fractions of its stage. */
async function tap(page: Page, x: number, y: number, shift = false) {
  const stage = page.locator('.stage');
  const box = (await stage.boundingBox())!;
  await stage.click({
    position: { x: box.width * x, y: box.height * y },
    modifiers: shift ? ['Shift'] : [],
  });
}

/** Eight pins: the three to start with, four added with the button and one with Shift. */
async function eightPins(page: Page) {
  await expect(rows(page)).toHaveCount(3);
  const add = page.getByRole('button', { name: 'Add a spot' });
  for (const [i, x] of [0.35, 0.42, 0.5, 0.58].entries()) {
    await add.click();
    await expect(add).toHaveAttribute('aria-pressed', 'true');
    await tap(page, x, 0.4);
    await expect(rows(page)).toHaveCount(4 + i);
    await expect(add).toHaveAttribute('aria-pressed', 'false');
  }
  await tap(page, 0.64, 0.6, true);
  await expect(rows(page)).toHaveCount(8);
}

test('a spot is added by its button, and a plain tap still moves', async ({ page }) => {
  await open(page, 'b5');
  await expect(rows(page)).toHaveCount(3);
  await page.getByRole('button', { name: 'Add a spot' }).click();
  await tap(page, 0.5, 0.5);
  await expect(rows(page)).toHaveCount(4);
  await tap(page, 0.4, 0.5);
  await expect(rows(page)).toHaveCount(1);
});

for (const scheme of ['dark', 'light'] as const) {
  test(`eight pins have one colour each on the picture, chart and table, ${scheme}`, async ({
    page,
  }) => {
    await page.emulateMedia({ colorScheme: scheme });
    await open(page, 'b5');
    await eightPins(page);
    const colors = await rows(page)
      .locator('.look-pin')
      .evaluateAll((marks) => marks.map((m) => getComputedStyle(m).backgroundColor));
    expect(new Set(colors).size).toBe(8);
    // The last pins' spectra may still be on their way.
    const strokes = () =>
      page
        .locator('.look-curves svg path')
        .evaluateAll((paths) => paths.map((p) => getComputedStyle(p).stroke));
    for (const color of colors) await expect.poll(strokes).toContain(color);
    // Each pin's number stands on a label of its colour, drawn on the canvas.
    const painted = () =>
      page.locator('.stage canvas').evaluate((canvas: HTMLCanvasElement, wanted: string[]) => {
        const data = canvas.getContext('2d')!.getImageData(0, 0, canvas.width, canvas.height).data;
        return wanted.map((color) => {
          const [r, g, b] = color.match(/\d+/g)!.map(Number);
          let n = 0;
          for (let i = 0; i < data.length; i += 4)
            if (
              Math.abs(data[i]! - r!) <= 2 &&
              Math.abs(data[i + 1]! - g!) <= 2 &&
              Math.abs(data[i + 2]! - b!) <= 2
            )
              n += 1;
          return n;
        });
      }, colors);
    // A label is at least 14 by 16 pixels, much of it around the number.
    await expect.poll(async () => Math.min(...(await painted()))).toBeGreaterThan(60);
    await shot(page, `66-pins-${scheme}`);
  });
}

for (const [width, height] of [
  [1440, 900],
  [1024, 768],
] as const) {
  test(`at ${width} px all five columns fit, and the wavelengths stay above the rows`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height });
    await open(page, 'b5');
    await eightPins(page);
    const frame = page.locator('.look-table-scroll');
    const over = await frame.evaluate((e) => [
      e.scrollWidth - e.clientWidth,
      e.scrollHeight - e.clientHeight,
    ]);
    expect(over[0]).toBeLessThanOrEqual(0);
    // Eight rows do not fit: there is something to scroll.
    expect(over[1]).toBeGreaterThan(0);
    await frame.evaluate((e) => (e.scrollTop = 1e6));
    const head = page.locator('.look-table thead th').nth(1);
    const [top, header] = [(await frame.boundingBox())!, (await head.boundingBox())!];
    expect(header.y).toBeGreaterThanOrEqual(top.y - 1);
    expect(header.y).toBeLessThan(top.y + 2 * header.height);
    // Nothing scrolls over it.
    expect(
      await head.evaluate((th) => {
        const r = th.getBoundingClientRect();
        return document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2) === th;
      }),
    ).toBe(true);
    expect((await alignment(page)).worst).toBeLessThanOrEqual(1);
    await shot(page, `67-scrolled-${width}`);
  });
}
