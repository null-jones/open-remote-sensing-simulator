/** WP-2.18e: what a new set is, what it takes on disk and the ways out, against a real
 * `orss serve`. */
import { api, button, CAN_RENDER, go, line, LONG, setsOf, test, watch, within } from './datasets';
import { expect, shot } from './server';

test.use({ actionTimeout: 120_000 });
test.describe.configure({ timeout: LONG });
test.skip(!CAN_RENDER, 'needs the renderer, the asset library and the release');
test.afterEach(({ real }) => real.mend());
test.beforeEach(({ page }) => page.setViewportSize({ width: 1440, height: 900 }));

const WIDTHS = [
  [1440, 900],
  [1024, 768],
  [390, 844],
] as const;

test('12 20 a new set is small and quick, says its lawns and its size', async ({ page, real }) => {
  const problems = watch(page);
  await page.request.post(`${real.url}${api}/projects`, { data: { slug: 'd1', name: 'd1' } });
  await page.goto(`${real.url}/p/d1/datasets?new`);
  await expect(page.getByRole('radio', { name: '20', exact: true })).toBeChecked();
  await expect(page.getByRole('radio', { name: 'Quick' })).toBeChecked();
  await expect(page.locator('.datasets-cost')).toContainText(/[MG]B · [\d.]+ [MG]B free/);
  await expect(button(page, /^Lawns\s*20%/)).toBeVisible();
  // the mix is the person's: a share of 0 leaves car parks only
  await button(page, /^Lawns/).click();
  const share = page.getByRole('textbox', { name: 'Lawns, exact' });
  await share.fill('40');
  await share.press('Enter');
  // the set is written and its figures are back
  await expect(button(page, /^Lawns\s*40%/)).toBeVisible({ timeout: LONG });
  await expect(page.locator('.datasets-cost')).toContainText(/free/, { timeout: LONG });
  for (const [width, height] of WIDTHS) {
    await page.setViewportSize({ width, height });
    await expect(page.locator('.datasets-cost')).toContainText(/free/);
    await within(page, 40, `at ${width}`);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    );
    await shot(page, `wp218e-new-${width}`);
  }
  await page.setViewportSize({ width: 1440, height: 900 });
  // how many of each, and which images the time is for, behind the icon
  // by keyboard: the marks beside it open under a resting pointer as the figures change
  const figures = async () => {
    await page.mouse.move(0, 0);
    await button(page, 'About Time and disk').focus();
    await page.keyboard.press('Enter');
  };
  await figures();
  await expect(page.getByText(/For all 20 images: \d+ car parks and \d+ lawns/)).toBeVisible({
    timeout: LONG,
  });
  await page.keyboard.press('Escape');
  await share.fill('0');
  await share.press('Enter');
  await figures();
  await expect(page.getByText(/For all 20 images\s*\./)).toBeVisible({ timeout: LONG });
  expect(problems).toEqual([]);
});

test('13 a set that will not fit is refused, with a way out', async ({ page, real }) => {
  const problems = watch(page);
  await setsOf(page, real, 'd2', ['cars'], 100000);
  await page.request.patch(`${real.url}${api}/projects/d2/documents/dataset/cars`, {
    data: {
      patch: { sensor: { chip_px: 1024 } },
      patch_format: 'merge_patch',
      base_revision: null,
    },
  });
  await go(page, real, 'd2', 'cars');
  await expect(page.getByRole('alert')).toContainText('Not enough free space', { timeout: LONG });
  await expect(button(page, 'Make 100000 images')).toBeDisabled();
  await within(page, 40, 'refused');
  for (const [width, height] of WIDTHS) {
    await page.setViewportSize({ width, height });
    await shot(page, `wp218e-full-${width}`);
  }
  await page.setViewportSize({ width: 1440, height: 900 });
  await button(page, 'Disk use').click();
  await expect(page.getByRole('dialog', { name: 'Disk use' })).toBeVisible();
  await page.getByRole('button', { name: 'Close' }).click();
  await button(page, /^Use \d+ images$/).click();
  await expect(page.getByRole('alert')).toHaveCount(0, { timeout: LONG });
  await expect(button(page, /^Make \d+ images$/)).toBeEnabled();
  expect(problems).toEqual([]);
});

test('13 sizes are shown and a set is deleted from the list and from Disk use', async ({
  page,
  real,
}) => {
  const problems = watch(page);
  await setsOf(page, real, 'd3', ['cars', 'more'], 2);
  for (const name of ['cars', 'more']) {
    await go(page, real, 'd3', name);
    await button(page, 'Make 2 images').click();
    await expect(line(page)).toContainText('Ready', { timeout: LONG });
    await expect(line(page)).toContainText(/\d+ MB/);
  }
  await go(page, real, 'd3');
  await expect(page.locator('.datasets-bytes').first()).toHaveText(/\d+ MB/);
  await button(page, /^Remove cars$/i).click();
  await expect(page.getByRole('dialog')).toContainText(/Deletes the set.+2 images.+\d+ MB/);
  await shot(page, 'wp218e-remove-set');
  await page.getByRole('dialog').getByRole('button', { name: 'Keep' }).click();

  await page.getByRole('button', { name: 'About ORSS' }).click();
  await button(page, 'Disk use').click();
  const dialog = page.getByRole('dialog', { name: 'Disk use' });
  const rows = dialog.getByRole('listitem');
  await expect(rows.filter({ hasText: 'Data set · d3' })).toHaveCount(2);
  for (const [width, height] of WIDTHS) {
    await page.setViewportSize({ width, height });
    await shot(page, `wp218e-disk-use-${width}`);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    );
  }
  await page.setViewportSize({ width: 1440, height: 900 });
  const first = rows.first();
  const title = await first.getAttribute('aria-label');
  await first.getByRole('button', { name: /^Delete/ }).click();
  await expect(first).toContainText(
    /(Cars|More).+previews and builds: \d+ MB\. Deleted for good\./,
  );
  await shot(page, 'wp218e-disk-use-ask');
  await first.getByRole('button', { name: 'Delete', exact: true }).click();
  await expect(dialog.getByRole('listitem', { name: title! })).toHaveCount(0);
  await expect(rows).toHaveCount(1);
  expect(problems).toEqual([]);
});
