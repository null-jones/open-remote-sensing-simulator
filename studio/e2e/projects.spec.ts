import { expect, shot, test } from './server';

test('an empty workspace offers an example, and projects can be created and opened', async ({
  page,
  request,
}) => {
  // The workspace is shared with the other journeys of this worker.
  const { projects } = await (await request.get('/api/v1/projects?limit=1000')).json();
  for (const p of projects) await request.delete(`/api/v1/projects/${p.slug}?force=true`);
  await page.goto('/');
  await expect(page.getByRole('heading', { name: 'No projects yet' })).toBeVisible();
  await shot(page, '01-projects-empty');

  await page.getByRole('button', { name: 'Car park example' }).click();
  await expect(page).toHaveURL(/\/p\/example\/view3d\/run\/car_park/);
  await page.goto('/p/example/documents/run/car_park');
  await expect(page.getByText(/Saved · revision 1/)).toBeVisible();
  await expect(page.getByRole('heading', { name: /^No problems/ })).toBeVisible();

  await page.getByRole('link', { name: 'ORSS Studio' }).click();
  await page.getByRole('button', { name: 'Flat site example' }).click();
  await expect(page).toHaveURL(/\/p\/example-2\/view3d\/run\/flat_site_sentinel2/);
  await page.getByRole('link', { name: 'ORSS Studio' }).click();
  await page.goto('/p/example-2/documents/run/flat_site_sentinel2');
  await expect(page.getByText(/Saved · revision 1/)).toBeVisible();

  await page.getByRole('link', { name: 'ORSS Studio' }).click();
  await page.getByRole('button', { name: 'New project' }).click();
  await page.getByLabel('Name', { exact: true }).fill('Harbour survey');
  await expect(page.getByLabel('Folder name')).toHaveValue('harbour-survey');
  await page.getByRole('button', { name: 'Create project' }).click();
  await expect(page).toHaveURL(/\/p\/harbour-survey\/view3d$/);
  await expect(page.getByRole('button', { name: 'Flat site' })).toBeVisible();
  await shot(page, '02-project-empty');

  await page.getByRole('link', { name: 'ORSS Studio' }).click();
  await expect(page.getByRole('link', { name: 'Harbour survey' })).toBeVisible();
  await shot(page, '03-projects');
  await page.getByRole('link', { name: 'Harbour survey' }).click();
  await expect(page).toHaveURL(/\/p\/harbour-survey\/view3d$/);
});

test('a project is created and a scene written by keyboard alone', async ({ page }) => {
  await page.goto('/');
  await expect(page.getByRole('button', { name: 'New project' })).toBeVisible();
  const tabTo = async (name: string) => {
    for (let i = 0; i < 40; i += 1) {
      await page.keyboard.press('Tab');
      const found = await page.evaluate(() => {
        const e = document.activeElement as HTMLElement;
        return e.getAttribute('aria-label') ?? e.textContent?.trim();
      });
      if (found === name) return;
    }
    throw new Error(`${name} cannot be reached with Tab`);
  };
  await tabTo('New project');
  await shot(page, '04-keyboard-focus');
  await page.keyboard.press('Enter');
  await expect(page.getByRole('dialog')).toBeVisible();
  await page.keyboard.type('Keys only');
  await page.keyboard.press('Enter');
  await expect(page.getByRole('button', { name: 'Flat site', exact: true })).toBeVisible();
  // To write one's own scene instead: the Documents stage.
  await tabTo('Documents');
  await page.keyboard.press('Enter');
  await expect(page.getByRole('heading', { name: 'This project is empty' })).toBeVisible();
  await tabTo('New scene');
  await page.keyboard.press('Enter');
  await page.keyboard.type('flat');
  await expect(page.getByLabel('Start from')).toContainText('Example: flat_site');
  await page.keyboard.press('Tab');
  await page.keyboard.press('Enter');
  await expect(page.getByText('Not saved yet')).toBeVisible();
  await expect(page.locator('.cm-content')).toContainText('kind: scene');
  // Tab indents inside the editor; Escape first lets it move on, as the editor says.
  await page.locator('.cm-content').focus();
  await page.keyboard.press('Escape');
  await page.keyboard.press('Shift+Tab');
  await expect(page.locator('.cm-content')).not.toBeFocused();
  await page.keyboard.press('ControlOrMeta+s');
  await expect(page.getByText(/Saved · revision 1/)).toBeVisible();
});
