/** WP-2.18c: what the first page says, and what becomes of projects there. */
import { createProject, expect, shot, test } from './server';

test.describe.configure({ mode: 'serial' });

test('the first page says what ORSS is and what each button opens', async ({ page }) => {
  await page.goto('/');
  await expect(
    page.getByText(
      'ORSS makes simulated drone and satellite images of a scene, with exact labels.',
    ),
  ).toBeVisible();
  for (const line of [
    'Parked cars, from a drone',
    'Plain ground, from a satellite',
    'A real place, from a map file',
    'An empty project',
    'Many labelled images, for training',
  ])
    await expect(page.getByText(line)).toBeVisible();
  await shot(page, '81-start-empty');
});

test('an example that was not used is opened again, and two projects never read the same', async ({
  page,
}) => {
  const flat = () => page.getByRole('button', { name: 'Flat site example' });
  await page.goto('/');
  await flat().click();
  await expect(page).toHaveURL(/\/p\/([^/]+)\/view3d/);
  const first = new URL(page.url()).pathname.split('/')[2];
  await page.goto('/');
  await flat().click();
  await expect(page).toHaveURL(new RegExp(`/p/${first}/view3d`));

  for (let i = 0; i < 2; i += 1) {
    await page.goto('/');
    await page.getByRole('button', { name: 'New project' }).click();
    await page.getByRole('textbox', { name: /^Name/ }).fill('Harbour');
    await page.getByRole('button', { name: 'Create', exact: false }).click();
    await expect(page).not.toHaveURL(/\/$/);
  }
  await page.goto('/');
  await expect(page.getByRole('link', { name: 'Harbour 2' })).toBeVisible();
  const names = await page.locator('.start-row a > span:first-child').allTextContents();
  expect(names).toContain('Harbour');
  expect(names).toContain('Harbour 2');
  expect(new Set(names).size).toBe(names.length);
});

test('a project is renamed and deleted by keyboard, and what goes is said first', async ({
  page,
}) => {
  await page.goto('/');
  const rename = page.getByRole('button', { name: 'Rename Harbour 2' });
  await rename.focus();
  await page.keyboard.press('Enter');
  await page.getByRole('textbox', { name: 'Name' }).fill('Quay');
  await page.keyboard.press('Enter');
  await expect(page.getByRole('link', { name: 'Quay' })).toBeVisible();

  const remove = page.getByRole('button', { name: 'Delete Quay' });
  await remove.focus();
  await page.keyboard.press('Enter');
  const asked = page.getByRole('dialog', { name: 'Delete “Quay”?' });
  await expect(asked).toContainText(/0 documents, 0 results, \d+ kB\. This cannot be undone\./);
  await shot(page, '82-delete-1440');
  await page.keyboard.press('Escape');
  await expect(page.getByRole('link', { name: 'Quay' })).toBeVisible();
  await remove.click();
  await asked.getByRole('button', { name: 'Delete', exact: true }).click();
  await expect(page.getByRole('link', { name: 'Quay' })).toHaveCount(0);
});

test('a project with a run going on is deleted only once the run is stopped', async ({
  page,
  request,
}) => {
  await createProject(request, 'held', 'Busy one');
  const made = await request.post('/api/v1/projects/held/jobs', {
    data: { operation: 'test.sleep_count', parameters: { steps: 600, step_interval_s: 0.1 } },
  });
  expect(made.status()).toBe(202);
  await page.goto('/');
  await page.getByRole('button', { name: 'Delete Busy one' }).click();
  const asked = page.getByRole('dialog');
  await asked.getByRole('button', { name: 'Delete', exact: true }).click();
  await expect(asked.getByRole('alert')).toContainText('A run is going on');
  await shot(page, '83-delete-busy');
  await asked.getByRole('button', { name: 'Stop runs and delete' }).click();
  await expect(asked).toHaveCount(0);
  await expect(page.getByRole('link', { name: 'Busy one' })).toHaveCount(0);
});

test('the first page fits a phone, dark and light', async ({ page }) => {
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    for (const [width, height] of [
      [1440, 900],
      [1024, 768],
      [390, 844],
    ] as const) {
      await page.setViewportSize({ width, height });
      await page.goto('/');
      await expect(page.locator('.start-row').first()).toBeVisible();
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
        width,
      );
      await shot(page, `84-start-${width}-${scheme}`);
    }
  }
});
