import { readFileSync } from 'node:fs';

import { clearStartPins, createProject, expect, openDisplay, shot, test } from './server';

const LAYER = '/api/v1/projects/img/products/demo~cube.zarr/layers/radiance';

test.beforeAll(async ({ playwright, server }) => {
  const request = await playwright.request.newContext({ baseURL: server.url });
  await createProject(request, 'img');
  await createProject(request, 'bare');
  server.sample('img');
  await request.dispose();
});

test('a project without images says what to do', async ({ page }) => {
  await page.goto('/p/bare/images');
  await expect(page.getByRole('heading', { name: 'No images yet' })).toBeVisible();
});

test('bands, contrast, spectra, area, labels and CSV', async ({ page, request }) => {
  await page.goto('/p/img/images');
  await clearStartPins(page);
  await openDisplay(page);
  const shown = page.getByTestId('shown');
  await expect(shown).toContainText(/R \d+.* nm · G .* nm · B .* nm/);
  await expect(page.getByTestId('stretch')).toContainText('W m⁻² sr⁻¹ nm⁻¹');

  const before = await page.getByTestId('stretch').textContent();
  await page.getByRole('radio', { name: 'Colour infrared' }).check();
  await expect(page.getByTestId('stretch')).not.toHaveText(before!);
  await page.getByRole('slider', { name: /White/ }).fill('90');
  // A preset that the line above the picture has no room for is here.
  await page.getByRole('combobox', { name: 'Preset' }).selectOption('swir');
  await expect(shown).toContainText(/^R 2\d{3}/);
  await page.getByRole('radio', { name: 'Single band' }).check();
  await expect(shown).toHaveText(/^\d+(\.\d+)? nm$/);
  await page.getByRole('radio', { name: 'True colour' }).check();
  await expect(shown).toContainText(/^R /);
  await page.getByRole('button', { name: 'Reset contrast' }).click();

  const box = (await page.locator('.stage').boundingBox())!;
  const at = (fx: number, fy: number) => [box.x + box.width * fx, box.y + box.height * fy] as const;
  await page.mouse.click(...at(0.55, 0.3));
  await expect(page.locator('.look-pins li')).toHaveCount(1);
  await page.keyboard.down('Shift');
  await page.mouse.click(...at(0.63, 0.6));
  await page.mouse.move(...at(0.4, 0.45));
  await page.mouse.down();
  await page.mouse.move(...at(0.47, 0.6), { steps: 6 });
  await page.mouse.up();
  await page.keyboard.up('Shift');
  await expect(page.locator('.look-pins li')).toHaveCount(3);
  await expect(page.locator('.look-pins li').nth(2)).toContainText(/area 3: rows \d+–\d+/);
  await expect(page.locator('.chart g[data-curve]')).toHaveCount(3);
  await expect(page.locator('.chart')).toContainText('nm');
  await expect(page.locator('.chart')).toContainText('W m⁻² sr⁻¹ nm⁻¹');
  await page.locator('.chart svg > rect').hover({ position: { x: 260, y: 30 } });
  await expect(page.locator('.tooltip')).toContainText('±');

  await page.getByRole('radio', { name: 'Materials' }).check();
  await expect(page.getByLabel('Legend').locator('li')).toHaveCount(7);
  await expect(page.getByLabel('Legend')).toContainText('4 water');
  await shot(page, '11-viewer-spectra-labels');

  // The exported numbers are the ones the service gives for that pixel.
  const label = (await page.locator('.look-pins li').first().innerText()).match(
    /row (\d+), col (\d+)/,
  )!;
  const pixel = await (await request.get(`${LAYER}/pixel?row=${label[1]}&col=${label[2]}`)).json();
  const [download] = await Promise.all([
    page.waitForEvent('download'),
    page.getByRole('button', { name: 'Export CSV' }).click(),
  ]);
  const lines = readFileSync(await download.path(), 'utf8')
    .trim()
    .split('\n');
  expect(lines).toHaveLength(61);
  expect(lines[0]).toContain('wavelength_nm');
  expect(lines[0]).toContain('std [W m-2 sr-1 nm-1]');
  const row = lines[10]!.split(',');
  expect(Number(row[0])).toBeCloseTo(pixel.wavelength_nm[9], 6);
  expect(Number(row[1])).toBeCloseTo(pixel.values[9], 9);
});

test('zoom and pan by wheel, drag and keyboard; read a pixel without a mouse', async ({ page }) => {
  await page.goto('/p/img/images');
  await clearStartPins(page);
  const stage = page.locator('.stage');
  const value = async (name: string) => Number(await stage.getAttribute(name));
  await expect.poll(() => value('data-scale')).toBeGreaterThan(1);
  const fitted = await value('data-scale');

  await stage.hover();
  await page.mouse.wheel(0, -600);
  await expect.poll(() => value('data-scale')).toBeGreaterThan(fitted * 1.5);
  const x = await value('data-x');
  await page.getByRole('button', { name: 'Pan' }).click();
  const box = (await stage.boundingBox())!;
  await page.mouse.move(box.x + 300, box.y + 200);
  await page.mouse.down();
  await page.mouse.move(box.x + 380, box.y + 200, { steps: 4 });
  await page.mouse.up();
  await expect.poll(() => value('data-x')).toBeCloseTo(x + 80, 0);

  await stage.focus();
  await page.keyboard.press('i');
  await page.keyboard.press('0');
  await expect.poll(() => value('data-scale')).toBeCloseTo(fitted, 6);
  await page.keyboard.press('+');
  await expect.poll(() => value('data-scale')).toBeCloseTo(fitted * 1.25, 6);
  await page.keyboard.press('ArrowRight');
  await page.keyboard.press('Shift+ArrowDown');
  await expect(page.getByTestId('cursor')).toHaveText('row 138, col 161');
  await page.keyboard.press('Enter');
  await expect(page.locator('.look-pins li')).toContainText('row 138, col 161');
  await page.keyboard.press('r');
  await page.keyboard.press('Shift+ArrowRight');
  await page.keyboard.press('Shift+ArrowDown');
  await page.keyboard.press('Shift+Enter');
  await expect(page.locator('.look-pins li').nth(1)).toContainText('rows 138–148, cols 161–171');
  await shot(page, '12-viewer-keyboard');
});
