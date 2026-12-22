import { readFileSync } from 'node:fs';

import type { Page } from '@playwright/test';

import {
  clearStartPins,
  createProject,
  expect,
  nextTheme,
  openDisplay,
  shot,
  test,
} from './server';

test.beforeAll(async ({ playwright, server }) => {
  const request = await playwright.request.newContext({ baseURL: server.url });
  await createProject(request, 'pos');
  server.cubes('pos');
  await request.dispose();
});

const PROBE = '/p/pos/images/probe~cube.zarr';

async function open(page: Page, product = PROBE) {
  await page.goto(product);
  const stage = page.locator('.stage');
  await expect.poll(async () => Number(await stage.getAttribute('data-scale'))).toBeGreaterThan(0);
  // A product of masks alone has no spectra to pick from.
  if (!product.includes('masks')) await clearStartPins(page);
  const value = async (name: string) => Number(await stage.getAttribute(name));
  /** The screen position of a point of the image, in image pixels. */
  const at = async (row: number, col: number) => {
    const box = (await stage.boundingBox())!;
    const scale = await value('data-scale');
    return [
      box.x + (await value('data-x')) + col * scale,
      box.y + (await value('data-y')) + row * scale,
    ] as const;
  };
  return { stage, at, value };
}

async function csv(page: Page) {
  const [download] = await Promise.all([
    page.waitForEvent('download'),
    page.getByRole('button', { name: 'Export CSV' }).click(),
  ]);
  return readFileSync(await download.path(), 'utf8')
    .trim()
    .split('\n')
    .map((l) => l.split(/,(?![^"]*"(?:,|$))/));
}

async function layerSelect(page: Page) {
  const select = page.getByRole('combobox', { name: 'Layer', exact: true });
  if (!(await select.isVisible())) await openDisplay(page);
  return select;
}

const code = (band: number, row: number, col: number) => band * 100000 + row * 1000 + col;

test('a click reads the pixel under it, right up to its edges', async ({ page }) => {
  const { at } = await open(page);
  for (const [fy, fx] of [
    [0.08, 0.08],
    [0.92, 0.92],
    [0.08, 0.92],
    [0.92, 0.08],
  ] as const) {
    await page.mouse.click(...(await at(20 + fy, 30 + fx)));
    await expect(page.locator('.look-pins li')).toContainText('row 20, col 30');
    await expect(page.getByTestId('cursor')).toContainText('row 20, col 30');
  }
  const lines = await csv(page);
  expect(lines.slice(1).map((l) => Number(l[1]))).toEqual(
    [0, 1, 2, 3, 4].map((b) => code(b, 20, 30)),
  );
});

test('a change of layer reads the same places again', async ({ page }) => {
  const { at } = await open(page);
  await page.mouse.click(...(await at(12.5, 41.5)));
  await expect(page.locator('.chart g[data-curve]')).toHaveCount(1);
  expect(Number((await csv(page))[1]![1])).toBe(code(0, 12, 41));
  await (await layerSelect(page)).selectOption('reflectance');
  await expect(page.locator('.chart')).toContainText('%');
  await expect.poll(async () => Number((await csv(page))[2]![1])).toBeCloseTo(0.12441, 5);
});

test('no data is never a number, on screen or in the file', async ({ page }) => {
  const { at } = await open(page);
  await page.mouse.click(...(await at(7.5, 15.5)));
  await expect(page.getByText('There is no data here in any band')).toBeVisible();
  for (const line of (await csv(page)).slice(1)) expect(line[1]).toBe('');
  // Beside a pixel that has data, the chart reads the missing one as a dash.
  await page.keyboard.down('Shift');
  await page.mouse.click(...(await at(30.5, 30.5)));
  await page.keyboard.up('Shift');
  await page.locator('.chart svg > rect').hover({ position: { x: 200, y: 20 } });
  await expect(page.locator('.tooltip')).toContainText('row 7, col 15 —');
  await page.getByRole('button', { name: 'About this picture' }).click();
  await expect(page.locator('.nodata-key')).toContainText('no data');
  await page.keyboard.press('Escape');
  for (const theme of ['Dark', 'Light']) {
    // The journeys start dark.
    if (theme === 'Light') await nextTheme(page);
    await shot(page, `22-no-data-hatch-${theme.toLowerCase()}`);
  }
});

test('single planes and classes are read under the cursor and on click', async ({ page }) => {
  const { at } = await open(page);
  await (await layerSelect(page)).selectOption('height');
  await page.getByLabel('Label layer').selectOption('cover');
  await page.mouse.move(...(await at(22.5, 43.5)));
  await expect(page.getByTestId('cursor')).toHaveText('row 22, col 43 · 22.43 m · 2 water');
  await page.mouse.click(...(await at(22.5, 43.5)));
  await expect(page.getByLabel('Values')).toContainText('22.43 m');
  await expect(page.locator('.look-pins li')).toContainText('cover: 2 water');
  await page.mouse.move(...(await at(7.5, 15.5)));
  await expect(page.getByTestId('cursor')).toContainText('no data');
  await page.mouse.click(...(await at(7.5, 15.5)));
  await expect(page.getByLabel('Values')).toContainText('no data');
  await shot(page, '23-single-plane');
});

test('a product of masks alone is shown, with its classes', async ({ page }) => {
  const { at } = await open(page, '/p/pos/images/masks~cube.zarr');
  await expect(page.getByLabel('Legend')).toContainText('1 grass');
  await page.mouse.move(...(await at(3.5, 25.5)));
  await expect(page.getByTestId('cursor')).toContainText('1 grass');
  await page.mouse.click(...(await at(3.5, 5.5)));
  await expect(page.locator('.look-pins li')).toContainText('cover: 0 soil');
});

test('a ninth selection is refused out loud', async ({ page }) => {
  const { at } = await open(page);
  await page.keyboard.down('Shift');
  for (let i = 0; i < 9; i += 1) await page.mouse.click(...(await at(30.5, 2.5 + i * 3)));
  await page.keyboard.up('Shift');
  await expect(page.locator('.look-pins li')).toHaveCount(8);
  await expect(page.getByText('Eight is the most at once')).toBeVisible();
});

test('on an image wider than it can be sent, the picture and the pixels agree', async ({
  page,
}) => {
  const { stage, value } = await open(page, '/p/pos/images/wide~cube.zarr');
  await openDisplay(page);
  await page.getByRole('slider', { name: /Black/ }).fill('0');
  await page.getByRole('slider', { name: /White/ }).fill('100');
  await expect(page.getByTestId('stretch')).toContainText('0–1000');
  await expect(page.getByText('shown at 1/2 resolution')).toBeVisible();
  // Zoom in on column 8190, where the last step is, then bring it to the middle.
  await stage.evaluate(async (element) => {
    const frame = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const read = (name: string) => Number(element.getAttribute(name));
    const box = element.getBoundingClientRect();
    const wheel = (init: WheelEventInit) =>
      element.dispatchEvent(new WheelEvent('wheel', { bubbles: true, cancelable: true, ...init }));
    while (read('data-scale') < 30) {
      const x = box.left + read('data-x') + 8190 * read('data-scale');
      const y = box.top + read('data-y') + 4 * read('data-scale');
      wheel({ deltaY: -600, clientX: x, clientY: y });
      await frame();
    }
    wheel({
      shiftKey: true,
      deltaY: read('data-x') + 8190 * read('data-scale') - box.width / 2,
    });
    await frame();
  });
  const grey = async (col: number) => {
    const scale = await value('data-scale');
    const x = (await value('data-x')) + col * scale;
    const y = (await value('data-y')) + 4 * scale;
    return stage.evaluate(
      (element, [px, py]) => {
        const canvas = element.querySelector('canvas')!;
        const ratio = canvas.width / element.clientWidth;
        const g = canvas.getContext('2d')!;
        return g.getImageData(Math.round(px! * ratio), Math.round(py! * ratio), 1, 1).data[0]!;
      },
      [x, y],
    );
  };
  // Half a pixel inside each side of the step at column 8190.
  await expect.poll(() => grey(8189.5)).toBeLessThan(160);
  await expect.poll(() => grey(8190.5)).toBeGreaterThan(230);
});

test('a malformed address and a project removed while open', async ({ page, request, server }) => {
  await page.goto('/p/%E0%A4%A/documents');
  await expect(page.getByText('There is nothing at this address')).toBeVisible();
  await createProject(request, 'doomed');
  await page.goto('/p/doomed/runs');
  await expect(page.getByRole('heading', { name: 'Simulate' })).toBeVisible();
  server.remove('doomed');
  await expect(page.getByText('This project is not there')).toBeVisible();
});
