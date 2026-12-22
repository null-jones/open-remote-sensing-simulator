/** WP-2.2b: a run is checked before rendering, and files changed by hand are dealt with. */
import { readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';

import type { APIRequestContext, Page } from '@playwright/test';

import { createProject, endOfLine, expect, saveExample, shot, test, type Server } from './server';

const SCENE = 'solar_zenith_deg: 35.0';

async function project(request: APIRequestContext, slug: string) {
  await createProject(request, slug);
  await saveExample(request, slug, 'scene', 'flat_site');
  await saveExample(request, slug, 'run', 'flat_site_sentinel2', 's2');
}

/** Another writer saves the scene. */
async function theirs(request: APIRequestContext, slug: string, change: (text: string) => string) {
  const url = `/api/v1/projects/${slug}/documents/scene/flat_site`;
  const now = await (await request.get(url)).json();
  const response = await request.put(url, {
    data: { content: change(now.text), base_revision: now.revision.revision_id, author: 'claude' },
  });
  expect(response.ok()).toBe(true);
}

const sceneFile = (server: Server, slug: string) =>
  path.join(server.workspace, slug, 'documents/scenes/flat_site.yaml');

function editByHand(server: Server, slug: string, change: (text: string) => string) {
  const file = sceneFile(server, slug);
  writeFileSync(file, change(readFileSync(file, 'utf8')));
}

const checks = (page: Page) => page.getByRole('complementary', { name: 'Run check' });

async function openRun(page: Page, slug: string) {
  await page.goto(`/p/${slug}/documents/run/s2`);
  await expect(checks(page).getByRole('heading', { name: 'No layout problems' })).toBeVisible();
}

test('a run shows its summary and plan, and follows the documents', async ({ page, request }) => {
  await project(request, 'check');
  await openRun(page, 'check');
  const panel = checks(page);
  await expect(panel.getByLabel('Summary')).toContainText('px');
  await expect(panel.getByLabel('Summary')).toContainText('at nadir');
  const plan = panel.getByRole('img', { name: /Plan of the scene from above.*3 objects/ });
  await expect(plan).toBeVisible();
  await expect
    .poll(() => plan.evaluate((i: HTMLImageElement) => i.naturalWidth))
    .toBeGreaterThan(0);
  await shot(page, '30-run-check-dark');

  // Zoom with the buttons and, on the picture, with the keyboard.
  const zoom = panel.getByRole('status', { name: 'Plan zoom' });
  await panel.getByRole('button', { name: 'Zoom in' }).click();
  await expect(zoom).toHaveText('150%');
  const picture = panel.getByRole('group', { name: /^Plan picture/ });
  await picture.focus();
  await page.keyboard.press('+');
  await page.keyboard.press('+');
  await expect(zoom).toHaveText('300%');
  await page.keyboard.press('ArrowRight');
  await expect.poll(() => picture.evaluate((e) => e.scrollLeft)).toBeGreaterThan(0);
  await shot(page, '31-run-check-plan-zoomed');
  await page.keyboard.press('0');
  await expect(zoom).toHaveText('100%');

  await panel.getByText('Check as text').click();
  await expect(panel.locator('pre')).toContainText('footprint');

  // Someone else moves a panel out of the picture: the check and plan follow, unasked.
  const before = await plan.getAttribute('src');
  await theirs(request, 'check', (t) => t.replace('[-40.0, 0.0, 0.01]', '[9000.0, 0.0, 0.01]'));
  await expect(panel.getByRole('heading', { name: '1 layout problem' })).toBeVisible();
  await expect.poll(() => plan.getAttribute('src')).not.toBe(before);
  await page.emulateMedia({ colorScheme: 'light' });
  await shot(page, '32-run-check-problem-light');

  // The object named jumps to where it is written, by keyboard.
  const jump = panel.getByRole('link', { name: /panel_dark/ });
  await jump.focus();
  await page.keyboard.press('Enter');
  await expect(page).toHaveURL(/documents\/scene\/flat_site$/);
  await expect(page.locator('.cm-content')).toBeFocused();
  await expect(page.locator('.cm-activeLine')).toContainText('panel_dark:');
  await shot(page, '33-jumped-to-object');

  // And again, to the same place.
  await page.goBack();
  await checks(page)
    .getByRole('link', { name: /panel_dark/ })
    .click();
  await expect(page.locator('.cm-activeLine')).toContainText('panel_dark:');
});

test('the check in a narrow window, with unsaved edits and no server', async ({
  page,
  request,
  server,
}) => {
  await project(request, 'narrow');
  await page.setViewportSize({ width: 800, height: 1000 });
  await openRun(page, 'narrow');
  await endOfLine(page, 'name:');
  await page.keyboard.type(' edited');
  await expect(checks(page).getByText('Unsaved edits are not checked')).toBeVisible();
  await checks(page).getByRole('img').scrollIntoViewIfNeeded();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(800);
  await shot(page, '34-run-check-narrow');

  await server.stop();
  await checks(page).getByRole('button', { name: 'Check again' }).click();
  await expect(checks(page).getByText('This run cannot be checked.')).toBeVisible();
  await shot(page, '35-run-check-server-stopped');
  await server.start();
  await checks(page).getByRole('button', { name: 'Check again' }).click();
  await expect(checks(page).getByRole('heading', { name: 'No layout problems' })).toBeVisible();
});

test('a problem that names a group, and objects partly in view', async ({ page, request }) => {
  await project(request, 'grouped');
  await openRun(page, 'grouped');
  await theirs(request, 'grouped', (t) =>
    t
      // Two panels made one thing, far outside the picture; the third across its edge.
      .replace(/^( +)instance_id: [12]$/gm, '$1instance_id: 1\n$1group: target')
      .replace('[-40.0, 0.0, 0.01]', '[9000.0, 0.0, 0.01]')
      .replace('[0.0, 0.0, 0.01]', '[9020.0, 0.0, 0.01]')
      .replace('[40.0, 0.0, 0.01]', '[1280.0, 0.0, 0.01]'),
  );
  const panel = checks(page);
  await expect(panel.getByRole('heading', { name: '1 layout problem' })).toBeVisible();
  const partly = panel.getByRole('region', { name: 'Partly in view' });
  await expect(partly.getByRole('heading', { name: '1 partly in view' })).toBeVisible();
  await expect(partly.getByRole('link', { name: /panel_bright line \d+/ })).toBeVisible();
  await shot(page, '39-run-check-group-and-partly');

  await panel
    .getByRole('list', { name: 'Layout problems' })
    .getByRole('link', { name: /^target line \d+/ })
    .click();
  await expect(page.locator('.cm-activeLine')).toContainText('panel_dark:');
});

const banner = (page: Page) => page.getByRole('region', { name: 'Files changed by hand' });

test('a hand edit is shown and taken in, by keyboard', async ({ page, request, server }) => {
  await project(request, 'take');
  await openRun(page, 'take');
  await expect(banner(page)).toHaveCount(0);
  editByHand(server, 'take', (t) => t.replace(SCENE, 'solar_zenith_deg: 50.0'));
  await expect(banner(page)).toContainText('documents/scenes/flat_site.yaml');
  await shot(page, '36-hand-edit-banner');

  await banner(page)
    .getByRole('button', { name: /Review the change/ })
    .focus();
  await page.keyboard.press('Enter');
  const dialog = page.getByRole('dialog', { name: /Change to documents/ });
  await expect(dialog).toContainText('+  solar_zenith_deg: 50.0');
  await expect(dialog).toContainText('you can get it back from the history');
  await expect(dialog.getByRole('button', { name: 'Decide later' })).toBeFocused();
  await shot(page, '37-hand-edit-review');
  await dialog.getByRole('button', { name: 'Take it in' }).focus();
  await page.keyboard.press('Enter');
  await expect(page.getByRole('status').filter({ hasText: 'revision 2' })).toBeVisible();
  await expect(banner(page)).toHaveCount(0);
  await page.goto('/p/take/documents/scene/flat_site');
  await expect(page.locator('.cm-content')).toContainText('solar_zenith_deg: 50.0');
});

test('a discarded edit comes back from the history', async ({ page, request, server }) => {
  await project(request, 'discard');
  await openRun(page, 'discard');
  editByHand(server, 'discard', (t) => t.replace(SCENE, 'solar_zenith_deg: 50.0'));
  await banner(page)
    .getByRole('button', { name: /Review the change/ })
    .click();
  await page.getByRole('dialog').getByRole('button', { name: 'Discard the change' }).click();
  await expect(page.getByText('The edit is revision 2 in the history')).toBeVisible();
  await expect(banner(page)).toHaveCount(0);
  expect(readFileSync(sceneFile(server, 'discard'), 'utf8')).toContain(SCENE);

  await page.goto('/p/discard/documents/scene/flat_site');
  await page.getByRole('button', { name: 'History' }).click();
  await expect(page.getByText('Hand edit of the file, then set aside')).toBeVisible();
});

test('an edit history cannot hold says so before it is discarded', async ({
  page,
  request,
  server,
}) => {
  await project(request, 'broken');
  await page.goto('/p/broken/documents/scene/flat_site');
  await expect(page.locator('.cm-content')).toContainText(SCENE);
  editByHand(server, 'broken', (t) => `${t}nonsense: [\n`);
  // Saving over it is refused, and says where to look.
  await endOfLine(page, 'name:');
  await page.keyboard.type(' edited');
  await page.getByRole('button', { name: 'Save' }).click();
  await expect(page.getByText('Review that change above')).toBeVisible();
  await expect(page.getByText('take_in_edits')).toHaveCount(0);

  await page.emulateMedia({ colorScheme: 'light' });
  await page.setViewportSize({ width: 800, height: 900 });
  await banner(page)
    .getByRole('button', { name: /Review the change/ })
    .click();
  const dialog = page.getByRole('dialog');
  await expect(dialog.getByRole('button', { name: 'Take it in' })).toBeDisabled();
  await expect(dialog.getByLabel('Problems in the file')).toContainText(/line \d+/);
  await expect(dialog).toContainText('will NOT be in the history');
  await shot(page, '38-hand-edit-invalid-light-narrow');
  await page.keyboard.press('Escape');
  await expect(dialog).toHaveCount(0);
  expect(readFileSync(sceneFile(server, 'broken'), 'utf8')).toContain('nonsense');

  await banner(page)
    .getByRole('button', { name: /Review the change/ })
    .click();
  await dialog.getByRole('button', { name: 'Discard (not kept in history)' }).click();
  await expect(banner(page)).toHaveCount(0);
  await expect(page.getByRole('status').filter({ hasText: 'revisions/objects' })).toBeVisible();
  expect(readFileSync(sceneFile(server, 'broken'), 'utf8')).not.toContain('nonsense');
});

test('a new project has nothing to report', async ({ page, request }) => {
  await createProject(request, 'unreported');
  await page.goto('/p/unreported/documents');
  await expect(page.getByRole('main')).toBeVisible();
  await expect(banner(page)).toHaveCount(0);
});
