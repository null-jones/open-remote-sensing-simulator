/** WP-2.18c: two results side by side, names, and the first page. */
import { record } from './record';
import { createProject, expect, shot, test } from './server';

test.describe.configure({ mode: 'serial' });

test.beforeAll(async ({ playwright, server }) => {
  const request = await playwright.request.newContext({ baseURL: server.url });
  await createProject(request, 'two', 'Two');
  server.sample('two', 'first', 192, 256);
  server.sample('two', 'second', 192, 256);
  server.sample('two', 'other', 96, 128);
  // the first two are of one view of one scene
  record(server.workspace, 'two', 'first');
  record(server.workspace, 'two', 'second');
  record(server.workspace, 'two', 'other', { altitude: 45 });
  await request.dispose();
});

const listed = async (page: import('@playwright/test').Page) => {
  await page.goto('/p/two/images');
  await expect(page.locator('.look-pins tr')).toHaveCount(3);
  await page.getByRole('button', { name: 'Display' }).click();
  return page
    .getByRole('combobox', { name: 'Picture' })
    .locator('option')
    .evaluateAll((all) =>
      all.map((o) => ({ id: (o as HTMLOptionElement).value, name: o.textContent! })),
    );
};

test('pixels and zoom stay when another result of the same frame is looked at', async ({
  page,
}) => {
  const all = await listed(page);
  expect(new Set(all.map((o) => o.name)).size).toBe(all.length);
  const id = (part: string) => all.find((o) => o.name.includes(part))!.id;
  await page.goto(`/p/two/images/${id('first')}`);
  const pins = page.locator('.look-pins tr');
  await expect(pins).toHaveCount(3);
  await page.getByRole('button', { name: 'Remove pixel 2', exact: false }).click();
  const picked = await pins.locator('.ui-sr').allTextContents();
  const zoom = page.locator('.look-zoom');
  await page.getByRole('button', { name: 'Zoom in' }).click();
  await page.getByRole('button', { name: 'Zoom in' }).click();
  const percent = (await zoom.textContent())!.match(/\d+ ?%/)![0];

  const choose = async (part: string) => {
    if (!(await page.getByRole('combobox', { name: 'Picture' }).isVisible()))
      await page.getByRole('button', { name: 'Display' }).click();
    await page.getByRole('combobox', { name: 'Picture' }).selectOption(id(part));
  };
  await choose('second');
  await expect(page).toHaveURL(new RegExp(id('second')));
  await expect(pins).toHaveCount(2);
  expect(await pins.locator('.ui-sr').allTextContents()).toEqual(picked);
  await expect(zoom).toContainText(percent);

  // A frame that shares nothing with these: the pixels go, and it is said.
  await choose('other');
  await expect(page.getByRole('status').filter({ hasText: 'not on this picture' })).toBeVisible();
});

test('two results are compared side by side, linked, by keyboard', async ({ page }) => {
  const all = await listed(page);
  const id = (part: string) => all.find((o) => o.name.includes(part))!.id;
  await page.goto(`/p/two/images/${id('first')}`);
  await expect(page.locator('.look-pins tr')).toHaveCount(3);
  const compare = page.getByRole('button', { name: 'Compare' });
  await compare.focus();
  await page.keyboard.press('Enter');
  await expect(page.getByRole('heading', { name: 'Compare' })).toBeVisible();
  await page.getByRole('combobox', { name: 'Picture B' }).selectOption(id('second'));
  await expect(page.getByRole('figure', { name: 'Picture B' }).locator('canvas')).toBeVisible();
  // Three pixels, a curve of each on both, one line solid and one dashed.
  await expect(page.locator('.compare .chart g[data-curve]')).toHaveCount(6);
  const dashes = await page
    .locator('.compare .chart g[data-curve] > path[stroke-width="1.75"]')
    .evaluateAll((paths) => paths.map((p) => p.getAttribute('stroke-dasharray') ?? ''));
  expect(dashes.filter((d) => d === '6 4')).toHaveLength(3);
  expect(dashes.filter((d) => d === '')).toHaveLength(3);
  await expect(page.locator('.compare-pins li')).toHaveCount(3);

  // The zoom of one is the zoom of both.
  const wide = async (side: 'A' | 'B') =>
    page
      .getByRole('figure', { name: `Picture ${side}` })
      .locator('.stage')
      .getAttribute('data-scale');
  const before = await wide('B');
  await page.getByRole('figure', { name: 'Picture A' }).locator('.stage').focus();
  await page.keyboard.press('+');
  await expect.poll(() => wide('B')).not.toBe(before);
  await expect.poll(async () => (await wide('A')) === (await wide('B'))).toBe(true);

  // The same stretch for both, until the switch is turned off.
  const same = page.getByRole('button', { name: 'Same stretch' });
  await expect(same).toHaveAttribute('aria-pressed', 'true');
  await same.focus();
  await page.keyboard.press('Enter');
  await expect(same).toHaveAttribute('aria-pressed', 'false');
  await page.keyboard.press('Enter');

  await shot(page, '80-compare-1440-dark');
  await page.emulateMedia({ colorScheme: 'light' });
  await shot(page, '80-compare-1440-light');
  await page.setViewportSize({ width: 1024, height: 768 });
  await shot(page, '80-compare-1024');
  await page.setViewportSize({ width: 390, height: 844 });
  const a = (await page.getByRole('figure', { name: 'Picture A' }).boundingBox())!;
  const b = (await page.getByRole('figure', { name: 'Picture B' }).boundingBox())!;
  expect(b.y).toBeGreaterThanOrEqual(a.y + a.height);
  await shot(page, '80-compare-390');
  // The chart is below the pictures, and can be scrolled to.
  await page.locator('.compare-pins').scrollIntoViewIfNeeded();
  await expect(page.locator('.compare .chart')).toBeInViewport();
  await shot(page, '80-compare-390-chart');
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);

  await page.setViewportSize({ width: 1440, height: 900 });
  await page.getByRole('button', { name: 'Done' }).click();
  await expect(page.locator('.look-pins tr')).toHaveCount(3);
});
