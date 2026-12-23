/** A server that cannot render: Simulate is off wherever it can be pressed, and says why. */
import type { Page } from '@playwright/test';

import {
  createProject,
  expect,
  freePort,
  nextTheme,
  saveExample,
  Server,
  shot,
  test,
} from './server';

const COMMAND = 'mise exec -- uv sync --locked --inexact --extra render';

/** The real server, except for what it says about its renderer. */
async function answering(page: Page, state: () => boolean | null) {
  await page.route('**/api/v1/info', async (route) => {
    const response = await route.fetch();
    const can = state();
    const renderer =
      can === false
        ? { can_simulate: false, code: 'renderer_missing', message: 'none', command: COMMAND }
        : { can_simulate: can };
    await route.fulfill({ response, json: { ...(await response.json()), renderer } });
  });
}

const note = (page: Page) => page.getByRole('note', { name: 'Renderer' });
const simulate = (page: Page) => page.getByRole('button', { name: 'Simulate' });
const fullQuality = (page: Page) => page.getByRole('button', { name: /^Full quality/ });

let server: Server;
test.beforeAll(async ({ playwright }) => {
  server = new Server(await freePort(), {}, false);
  await server.start();
  const request = await playwright.request.newContext({ baseURL: server.url });
  await createProject(request, 'no-renderer');
  await saveExample(request, 'no-renderer', 'scene', 'flat_site');
  await saveExample(request, 'no-renderer', 'run', 'flat_site_sentinel2');
  await request.dispose();
});
test.afterAll(async () => {
  await server.stop();
  server.dispose();
});

test('without a renderer Simulate is off in all three places, with the way out', async ({
  page,
  context,
}) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  // Still being tried at first: nothing is claimed, and the Studio asks again by itself.
  let asked = 0;
  await answering(page, () => (asked++ === 0 ? null : false));
  await page.goto(`${server.url}/p/no-renderer/view3d`);
  await expect(note(page)).toContainText('No renderer is installed.');
  await expect(simulate(page)).toBeDisabled();
  await expect(note(page)).not.toContainText(COMMAND);
  await note(page).getByRole('button', { name: 'About Renderer' }).click();
  await expect(note(page)).toContainText(COMMAND);
  await note(page).getByRole('button', { name: 'Copy command' }).click();
  await expect(note(page).getByRole('button', { name: 'Copied' })).toBeVisible();
  expect(await page.evaluate(() => navigator.clipboard.readText())).toBe(COMMAND);
  await shot(page, '60-no-renderer-set-up');

  await page.goto(`${server.url}/p/no-renderer/documents/run/flat_site_sentinel2`);
  await expect(note(page)).toBeVisible();
  await expect(page.getByText('Checked, no problems')).toBeVisible();
  await expect(simulate(page)).toBeDisabled();
  await shot(page, '61-no-renderer-document');

  await page.goto(`${server.url}/p/no-renderer/runs`);
  await expect(page.getByText('Nothing simulated yet.')).toBeVisible();
  await expect(note(page)).toBeVisible();
  await shot(page, '62-no-renderer-simulate');
});

test('a picture already made is still shown, and Full quality is off', async ({
  page,
  request,
}) => {
  const submitted = await request.post(`${server.url}/api/v1/projects/no-renderer/jobs`, {
    data: {
      operation: 'render.run',
      parameters: { preview: true, live_preview: true },
      run_name: 'flat_site_sentinel2',
      inputs: [],
    },
  });
  const { job_id } = await submitted.json();
  await expect
    .poll(
      async () => (await (await request.get(`${server.url}/api/v1/jobs/${job_id}`)).json()).state,
      {
        timeout: 120_000,
      },
    )
    .toBe('succeeded');
  await answering(page, () => false);
  await page.goto(`${server.url}/p/no-renderer/runs/${job_id}`);
  await expect(note(page)).toBeVisible();
  await expect(fullQuality(page)).toHaveAttribute('aria-disabled', 'true');
  await fullQuality(page).click({ force: true });
  await expect(page).toHaveURL(`${server.url}/p/no-renderer/runs/${job_id}`);
  const jobs = await (await request.get(`${server.url}/api/v1/projects/no-renderer/jobs`)).json();
  expect(jobs.jobs).toHaveLength(1);
  await shot(page, '64-no-renderer-finished');
});

test('a renderer installed meanwhile is noticed when the window gets focus', async ({ page }) => {
  let installed = false;
  await answering(page, () => installed);
  await page.goto(`${server.url}/p/no-renderer/view3d`);
  await expect(note(page)).toBeVisible();
  await expect(simulate(page)).toBeDisabled();
  // On a phone and in the light theme the way out still fits.
  await page.setViewportSize({ width: 390, height: 844 });
  await nextTheme(page);
  await note(page).getByRole('button', { name: 'About Renderer' }).click();
  await expect(note(page).getByRole('button', { name: 'Copy command' })).toBeInViewport({
    ratio: 1,
  });
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await shot(page, '63-no-renderer-390-light');
  await page.keyboard.press('Escape');
  installed = true;
  await page.evaluate(() => window.dispatchEvent(new Event('focus')));
  await expect(note(page)).toHaveCount(0);
  await expect(simulate(page)).toBeEnabled();
});
