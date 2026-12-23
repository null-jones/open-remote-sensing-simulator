import { readFileSync } from 'node:fs';
import path from 'node:path';

import type { APIRequestContext, Page } from '@playwright/test';

import { createProject, endOfLine, expect, saveExample, shot, test } from './server';

const url = (slug: string) => `/api/v1/projects/${slug}/documents/scene/flat`;
const NAME = 'name: Flat calibration site';

async function project(request: APIRequestContext, slug: string) {
  await createProject(request, slug);
  await saveExample(request, slug, 'scene', 'flat_site', 'flat');
}

/** Another writer saves. */
async function theirs(request: APIRequestContext, slug: string, change: (text: string) => string) {
  const now = await (await request.get(url(slug))).json();
  const response = await request.put(url(slug), {
    data: {
      content: change(now.text),
      base_revision: now.revision.revision_id,
      author: 'claude',
    },
  });
  expect(response.ok()).toBe(true);
}

async function open(page: Page, slug: string) {
  await page.goto(`/p/${slug}/documents/scene/flat`);
  await expect(page.locator('.cm-content')).toContainText('solar_zenith_deg');
}

const content = (page: Page) => page.locator('.cm-content');

test('two tabs never lose each other’s unsaved edits', async ({ page, context, request }) => {
  await project(request, 'tabs');
  const a = page;
  const b = await context.newPage();
  await open(a, 'tabs');
  await open(b, 'tabs');
  await endOfLine(a, NAME);
  await a.keyboard.type(' (from A)');
  await expect(b.getByText('Another tab has unsaved edits')).toBeVisible();

  // B has nothing unsaved and follows the other writer; A's edit is none of its business.
  await theirs(request, 'tabs', (t) => t.replace(/solar_azimuth_deg: .*/, 'solar_azimuth_deg: 99'));
  await expect(content(b)).toContainText('solar_azimuth_deg: 99');
  await a.getByRole('link', { name: 'Simulate', exact: true }).click();
  await a.goBack();
  await expect(content(a)).toContainText('(from A)');

  // Both type: each keeps its own.
  await endOfLine(b, NAME);
  await b.keyboard.type(' (from B)');
  await expect(content(a)).not.toContainText('(from B)');
  await a.reload();
  await expect(content(a)).toContainText('(from A)');
  await expect(content(a)).not.toContainText('(from B)');
  await b.getByRole('button', { name: 'Discard' }).click();
  await b.getByRole('dialog').getByRole('button', { name: 'Discard' }).click();

  // A is closed: its edit is offered, not applied.
  await a.close();
  await expect(b.getByText('A closed tab left unsaved edits')).toBeVisible();
  await expect(content(b)).not.toContainText('(from A)');
  await shot(b, '21-recovery-of-a-closed-tab');
  await b.getByRole('button', { name: 'Open them' }).click();
  await expect(content(b)).toContainText('(from A)');
  await expect(b.getByText('A closed tab left unsaved edits')).toHaveCount(0);
});

test('a slow save keeps what is typed meanwhile and makes no conflict of itself', async ({
  page,
  request,
}) => {
  await project(request, 'sluggish');
  await page.route('**/documents/scene/flat', async (route) => {
    const sent = route.request();
    if (sent.method() === 'PUT' && sent.postDataJSON().dry_run === false)
      await new Promise((r) => setTimeout(r, 2_000));
    await route.continue();
  });
  await open(page, 'sluggish');
  await endOfLine(page, NAME);
  await page.keyboard.type(' one');
  await page.getByRole('button', { name: 'Save' }).click();
  await endOfLine(page, `${NAME} one`);
  await page.keyboard.type(' two');
  await expect(page.getByText(/Saved as revision 2/)).toBeVisible();
  await expect(content(page)).toContainText(`${NAME} one two`);
  await expect(page.getByRole('status').first()).toContainText('Unsaved changes to revision 2');

  // Leaving while the save is under way, and coming back before it has finished.
  await page.getByRole('button', { name: 'Save' }).click();
  await page.getByRole('link', { name: 'Simulate', exact: true }).click();
  await page.goBack();
  await expect(page.getByRole('button', { name: 'Saving…' })).toBeVisible();
  await expect(page.getByText('while you were editing')).toHaveCount(0);
  await expect(page.getByText(/Saved · revision 3/)).toBeVisible();
  await expect(page.getByText('while you were editing')).toHaveCount(0);
});

test('a save that cannot be read back is still a save', async ({ page, request }) => {
  await project(request, 'readback');
  await open(page, 'readback');
  await endOfLine(page, NAME);
  await page.keyboard.type(' kept');
  let broken = true;
  await page.route('**/documents/scene/flat?revision=*', async (route) => {
    if (!broken) return route.continue();
    broken = false;
    await route.abort();
  });
  await page.getByRole('button', { name: 'Save' }).click();
  await expect(page.getByText(/Saved as revision 2/)).toBeVisible();
  await expect(page.getByText(/Saved · revision 2/)).toBeVisible();
  await expect(page.getByText('Not saved')).toHaveCount(0);
  await expect(content(page)).toContainText(`${NAME} kept`);
});

test('comments written in the browser are saved in the file', async ({ page, request, server }) => {
  await project(request, 'comments');
  await open(page, 'comments');
  // The example's own comments survived being saved.
  await expect(content(page)).toContainText('# clockwise from north');
  await endOfLine(page, NAME);
  await page.keyboard.type(' # surveyed in May');
  await page.getByRole('button', { name: 'Save' }).click();
  await expect(page.getByText('Saved as revision 2.')).toBeVisible();
  await expect(page.getByRole('dialog')).toHaveCount(0);
  await expect(content(page)).toContainText('# surveyed in May');
  const file = path.join(server.workspace, 'comments', 'documents/scenes/flat.yaml');
  const stored = readFileSync(file, 'utf8');
  expect(stored).toContain(`${NAME} # surveyed in May
`);
  expect(stored).toContain('# clockwise from north');
  await shot(page, '22-comment-saved');
  await page.reload();
  await expect(content(page)).toContainText('# surveyed in May');
});

test('both additions at one place can be kept, and are shown first', async ({ page, request }) => {
  await project(request, 'both');
  await open(page, 'both');
  await endOfLine(page, 'solar_azimuth_deg');
  await page.keyboard.press('Enter');
  await page.keyboard.type('mine_added: 1');
  await theirs(request, 'both', (t) =>
    t.replace(/solar_azimuth_deg: .*/, 'solar_azimuth_deg: 123'),
  );
  await page.getByRole('button', { name: 'Review and combine' }).click();
  const dialog = page.getByRole('dialog');
  await dialog.getByRole('radio', { name: /Keep both/ }).check();
  const result = dialog.getByLabel('Result of combining');
  await expect(result).toContainText('solar_azimuth_deg: 123');
  await expect(result).toContainText('mine_added: 1');
  await expect(result).not.toContainText('solar_azimuth_deg: 150');
  await shot(page, '24-keep-both');
  await dialog.getByRole('button', { name: 'Combine both' }).click();
  await expect(content(page)).toContainText('mine_added: 1');
});

test('a slow check is not reported as “No problems”', async ({ page, request }) => {
  await project(request, 'checking');
  await open(page, 'checking');
  await expect(page.getByText('No problems')).toBeVisible();
  let release = () => {};
  const held = new Promise<void>((r) => (release = r));
  await page.route('**/documents/scene/flat', async (route) => {
    if (route.request().method() === 'PUT') await held;
    await route.continue();
  });
  await endOfLine(page, NAME);
  await page.keyboard.type(' x');
  await expect(page.getByRole('heading', { name: /Checking…/ })).toBeVisible();
  await expect(page.getByText('No problems')).toHaveCount(0);
  release();
  await expect(page.getByText('No problems')).toBeVisible();
});

test('a busy server is asked again', async ({ page, request }) => {
  await project(request, 'busy');
  await open(page, 'busy');
  let refusals = 2;
  await page.route('**/documents/scene/flat', async (route) => {
    const sent = route.request();
    if (sent.method() !== 'PUT' || sent.postDataJSON().dry_run !== false || refusals === 0)
      return route.continue();
    refusals -= 1;
    await route.fulfill({
      status: 503,
      json: {
        code: 'busy',
        message: 'busy',
        error_type: 'BusyError',
        details: {},
        field_errors: [],
        issues: [],
        valid: [],
      },
    });
  });
  await endOfLine(page, NAME);
  await page.keyboard.type(' again');
  await page.getByRole('button', { name: 'Save' }).click();
  await expect(page.getByText(/Saved as revision 2/)).toBeVisible();
  expect(refusals).toBe(0);
});
