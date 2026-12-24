/** WP-2.17g: what a new user tripped over in the Studio. The data and the models are stand-ins
 * served on this computer (e2e/computer.ts). */
import { CAN_RENDER, HAS_DATA_V1, withServer } from './computer';
import { expect, shot, test as base } from './server';

const api = '/api/v1';

base('wp217g: no button before the run check has arrived, then one for all', async ({ page }) => {
  base.skip(!CAN_RENDER || !HAS_DATA_V1, 'needs Mitsuba and the data-v1 files');
  base.setTimeout(600_000);
  await withServer({ shipped: true, models: true }, async (server) => {
    let answer = () => {};
    const held = new Promise<void>((resolve) => (answer = resolve));
    await page.route('**/runs/*/check', async (route) => {
      await held;
      await route.continue();
    });
    await page.goto(server.url);
    const needed = page.waitForResponse((r) => r.url().includes('/models/needed'), {
      timeout: 120_000,
    });
    await page.getByRole('button', { name: 'Car park example' }).click();
    await needed;
    const next = page.locator('.setup-next');
    await expect(next.getByRole('status')).toHaveText('Checking what is needed…');
    // Nowhere on the page, the 3D view's own included.
    await expect(page.getByRole('button', { name: /^Get / }).filter({ visible: true })).toHaveCount(
      0,
    );
    await shot(page, 'g1-checking');

    answer();
    await expect(next.getByRole('button', { name: /^Get data and models · / })).toBeVisible({
      timeout: 60_000,
    });
    await shot(page, 'g1-checked');
  });
});

base('wp217g: the Datasets page names what its button gets', async ({ page }) => {
  base.skip(!CAN_RENDER || !HAS_DATA_V1, 'needs Mitsuba and the data-v1 files');
  base.setTimeout(600_000);
  await withServer({ shipped: true, models: true }, async (server) => {
    await page.request.post(`${server.url}${api}/projects`, {
      data: { slug: 'g17', name: 'g17' },
    });
    await page.request.post(`${server.url}${api}/projects/g17/datasets`, {
      data: { kind: 'lawns', name: 'meadow' },
    });
    await page.goto(`${server.url}/p/g17/datasets/meadow`);
    await expect(
      page.locator('.datasets-next').getByRole('button', { name: /^Get data and models · / }),
    ).toBeVisible({ timeout: 120_000 });
    await shot(page, 'g2-datasets');
  });
});
