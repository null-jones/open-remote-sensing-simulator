import { createProject, endOfLine, expect, nextTheme, saveExample, shot, test } from './server';

test('the server stops in the middle of an edit and comes back', async ({
  page,
  request,
  server,
}) => {
  await createProject(request, 'offline');
  await saveExample(request, 'offline', 'scene', 'flat_site', 'flat');
  await page.goto('/p/offline/documents/scene/flat');
  await expect(page.getByText(/Saved · revision 1/)).toBeVisible();
  await endOfLine(page, 'name: Flat calibration site');
  await page.keyboard.type(' (kept)');

  await server.stop();
  await expect(page.locator('.offline')).toContainText(
    'ORSS isn’t answering. Start orss serve again.',
  );
  await page.getByRole('button', { name: 'Save' }).click();
  await expect(page.locator('.banner.error')).toContainText('cannot be reached');
  await shot(page, '13-server-stopped');

  await server.start();
  await expect(page.locator('.offline')).toHaveCount(0);
  await page.getByRole('button', { name: 'Save' }).click();
  await expect(page.getByText(/Saved as revision 2/)).toBeVisible();
});

test('a large project stays usable, in both themes and on a tablet', async ({
  page,
  request,
  server,
}) => {
  await createProject(request, 'large', 'A large project');
  for (let i = 0; i < 80; i += 1)
    await saveExample(request, 'large', 'scene', 'flat_site', `site_${String(i).padStart(3, '0')}`);
  server.sample('large', 'big', 1536, 2048, 24);
  for (let i = 0; i < 12; i += 1) server.sample('large', `small-${i}`, 16, 16, 8);

  await page.goto('/p/large/documents/scene/site_042');
  await page.getByLabel('Filter documents').fill('04');
  await expect(page.locator('.sidebar li')).toHaveCount(11);
  await shot(page, '14-large-documents');

  let started = Date.now();
  await page.goto('/p/large/images/big~cube.zarr');
  await expect(page.getByTestId('stretch')).toBeVisible({ timeout: 60_000 });
  console.log(`large cube: full image after ${Date.now() - started} ms`);
  const frame = await page.evaluate(async () => {
    const stage = document.querySelector('.stage')!;
    const times: number[] = [];
    for (let i = 0; i < 40; i += 1) {
      const from = performance.now();
      stage.dispatchEvent(
        new WheelEvent('wheel', { deltaY: i < 20 ? -40 : 40, clientX: 700, clientY: 300 }),
      );
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      times.push((performance.now() - from) / 2);
    }
    return times.sort((a, b) => a - b)[20];
  });
  console.log(`large cube: median frame while zooming ${frame?.toFixed(1)} ms`);
  await shot(page, '15-large-image-dark');

  started = Date.now();
  await page.mouse.click(700, 250);
  await expect(page.locator('.chart g[data-curve]')).toHaveCount(1);
  console.log(`large cube: spectrum after ${Date.now() - started} ms`);

  await nextTheme(page);
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
  await shot(page, '16-viewer-light');

  for (const [width, height, name] of [
    [1280, 800, '17-viewer-1280'],
    [1024, 768, '18-viewer-tablet'],
    [768, 1024, '19-viewer-tablet-portrait'],
  ] as const) {
    await page.setViewportSize({ width, height });
    await expect(page.locator('.stage')).toBeVisible();
    // Nothing may force the page to scroll sideways.
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    );
    await shot(page, name);
  }
  await page.goto('/p/large/documents/scene/site_001');
  await expect(page.getByText(/Saved · revision 1/)).toBeVisible();
  await shot(page, '20-editor-tablet-portrait');
});
