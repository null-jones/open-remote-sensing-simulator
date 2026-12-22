import { createProject, endOfLine, expect, saveExample, shot, test } from './server';

const DOC = '/api/v1/projects/docs/documents/scene/flat';

test.beforeAll(async ({ playwright, server }) => {
  const request = await playwright.request.newContext({ baseURL: server.url });
  for (const slug of ['docs', 'clash', 'draft']) {
    await createProject(request, slug);
    await saveExample(request, slug, 'scene', 'flat_site', 'flat');
  }
  await request.dispose();
});

test('completion, problems at their line, save, history and restore', async ({ page }) => {
  await page.goto('/p/docs/documents/scene/flat');
  await expect(page.getByText(/Saved · revision 1/)).toBeVisible();

  await endOfLine(page, 'material: grass');
  for (let i = 0; i < 5; i += 1) await page.keyboard.press('Backspace');
  await page.keyboard.press('Control+Space');
  const options = page.locator('.cm-tooltip-autocomplete');
  await expect(options).toContainText('grey_30');
  await shot(page, '05-completion');
  await page.keyboard.press('Escape');
  await page.keyboard.type('gras');
  await expect(page.locator('.problems li')).toContainText('gras');
  await expect(page.locator('.problems li')).toContainText(/line \d+/);
  await shot(page, '06-problem-at-line');
  await page.getByRole('button', { name: 'Save' }).click();
  await expect(page.getByRole('alert')).toContainText('Not saved');

  await page.locator('.problems li button').click();
  await page.keyboard.press('End');
  await page.keyboard.type('s');
  await expect(page.getByText('No problems')).toBeVisible();
  await endOfLine(page, 'solar_zenith_deg');
  for (let i = 0; i < 4; i += 1) await page.keyboard.press('Backspace');
  await page.keyboard.type('50');
  await page.keyboard.press('ControlOrMeta+s');
  await expect(page.getByText(/Saved as revision 2/)).toBeVisible();

  await page.getByRole('button', { name: 'History' }).click();
  await page.getByRole('button', { name: /^r1 / }).click();
  await expect(page.locator('.diff')).toContainText('+  solar_zenith_deg: 50.0');
  await shot(page, '07-history');
  await page.getByRole('button', { name: 'Restore r1' }).click();
  await expect(page.getByText(/Saved · revision 3/)).toBeVisible();
  await expect(page.locator('.cm-content')).toContainText('solar_zenith_deg: 35.0');
});

test('a change made elsewhere is followed, or combined with unsaved edits', async ({
  page,
  request,
}) => {
  const url = DOC.replace('docs', 'clash');
  const theirs = async (from: RegExp, to: string, message: string) => {
    const now = await (await request.get(url)).json();
    const response = await request.put(url, {
      data: {
        content: now.text.replace(from, to),
        base_revision: now.revision.revision_id,
        author: 'claude',
        message,
      },
    });
    expect(response.ok()).toBe(true);
  };
  await page.goto('/p/clash/documents/scene/flat');
  await expect(page.getByText(/Saved · revision 1/)).toBeVisible();

  // Nothing unsaved: the editor simply follows.
  await theirs(/solar_azimuth_deg: .*/, 'solar_azimuth_deg: 200', 'Turned the sun west');
  await expect(page.getByText(/Updated to revision 2, saved by claude/)).toBeVisible();
  await expect(page.locator('.cm-content')).toContainText('solar_azimuth_deg: 200.0');

  // Unsaved edits: both wrote the zenith, only they wrote the azimuth next to it.
  await endOfLine(page, 'solar_zenith_deg');
  for (let i = 0; i < 4; i += 1) await page.keyboard.press('Backspace');
  await page.keyboard.type('41');
  await theirs(
    /solar_zenith_deg: .*\n(\s+)solar_azimuth_deg: .*/,
    'solar_zenith_deg: 22\n$1solar_azimuth_deg: 210',
    'Lowered the sun',
  );
  await page.getByRole('button', { name: 'Review and combine' }).click();
  const dialog = page.getByRole('dialog');
  await expect(dialog).toContainText('claude saved revision 3');
  await expect(dialog).toContainText('Lowered the sun');
  await expect(dialog.getByRole('button', { name: 'Combine both' })).toBeDisabled();
  await shot(page, '08-conflict');
  await dialog.getByRole('radio', { name: /Yours/ }).check();
  await dialog.getByRole('button', { name: 'Combine both' }).click();
  await page.getByRole('button', { name: 'Save' }).click();
  await expect(page.getByText(/Saved as revision 4/)).toBeVisible();
  const saved = (await (await request.get(url)).json()).data.sun;
  expect(saved).toMatchObject({ solar_zenith_deg: 41, solar_azimuth_deg: 210 });
});

test('unsaved edits survive a reload and can be discarded', async ({ page }) => {
  await page.goto('/p/draft/documents/scene/flat');
  await expect(page.getByText(/Saved · revision 1/)).toBeVisible();
  await endOfLine(page, 'name: Flat calibration site');
  await page.keyboard.type(' (draft)');
  await expect(page.getByText('Unsaved changes to revision 1')).toBeVisible();
  page.on('dialog', (d) => void d.accept());
  await page.reload();
  await expect(page.locator('.cm-content')).toContainText('(draft)');
  await expect(page.locator('.sidebar .dot')).toBeVisible();
  await page.getByRole('button', { name: 'Discard' }).click();
  await page.getByRole('dialog').getByRole('button', { name: 'Discard' }).click();
  await expect(page.locator('.cm-content')).not.toContainText('(draft)');
  await expect(page.locator('.sidebar .dot')).toHaveCount(0);
});
