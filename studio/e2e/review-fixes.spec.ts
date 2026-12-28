/** Review of WP-2.18: views told apart when compared, focus, deleting, another tab, export. */
import { spawnSync } from 'node:child_process';
import path from 'node:path';

import type { Page } from '@playwright/test';

import { createProject, expect, shot, test } from './server';

const ROOT = path.resolve(import.meta.dirname, '../..');
const PYTHON = path.join(ROOT, '.venv/bin/python');

/** Gives a sample picture the record a run would have made of its camera. */
const RECORD = `
import json, sys
from dataclasses import replace
from orss.io import Product, read_zarr, write_zarr
folder, scene, altitude, zenith = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
with read_zarr(folder + '/cube.zarr') as found:
    product = found.load()
extra = dict(product.provenance.extra) | {
    'settings': {'scene': scene, 'sensor': 'Drone camera', 'air': 'Summer'},
    'camera': {'rows': product.rows, 'columns': product.cols, 'nadir_gsd_m': altitude / 2000},
    'acquisition': {'view_zenith_deg': zenith, 'view_azimuth_deg': 180.0,
                    'sensor_altitude_m': altitude, 'scene_centre_offset_m': [0.0, 0.0],
                    'solar_zenith_deg': 30.0},
}
write_zarr(Product(product.layers, replace(product.provenance, extra=extra)),
           folder, 'cube.zarr', overwrite=True)
`;

const LONG_NAME = 'W'.repeat(80);

test.describe.configure({ mode: 'serial' });

test.beforeAll(async ({ playwright, server }) => {
  const request = await playwright.request.newContext({ baseURL: server.url });
  await createProject(request, 'views', 'Views');
  const views = [
    ['high', 'Car park', 90, 10],
    ['low', 'Car park', 45, 10],
    ['above', 'Car park', 500, 0],
    ['harbour', 'Harbour', 90, 10],
  ] as const;
  for (const [name, scene, altitude, zenith] of views) {
    server.sample('views', name, 96, 128, 12);
    const folder = path.join(server.workspace, 'views/outputs', name);
    const done = spawnSync(PYTHON, ['-c', RECORD, folder, scene, `${altitude}`, `${zenith}`], {
      cwd: ROOT,
      encoding: 'utf8',
    });
    expect(done.stderr).toBe('');
  }
  await createProject(request, 'long', LONG_NAME);
  await createProject(request, 'gone', 'Going');
  await request.dispose();
});

const idOf = (name: string) => `outputs~${name}~cube.zarr`;

async function compare(page: Page, a: string, b: string) {
  await page.goto(`/p/views/images/${idOf(a)}?with=${idOf(b)}`);
  await expect(page.getByRole('heading', { name: 'Compare' })).toBeVisible();
}

const note = (page: Page) => page.locator('.compare-note');
const figure = (page: Page, side: 'A' | 'B') =>
  page.getByRole('figure', { name: `Picture ${side}` });

test('pictures from two heights are not linked, and each takes its own pixels', async ({
  page,
}) => {
  await compare(page, 'high', 'low');
  await expect(note(page)).toHaveText('Not linked: ground position unknown');
  const options = figure(page, 'B').getByRole('combobox').locator('option');
  await expect(options.filter({ hasText: '45 m' })).toHaveCount(1);
  await expect(page.locator('.compare .chart g[data-curve]')).toHaveCount(3);
  await figure(page, 'B').locator('canvas').click();
  await expect(page.locator('.compare .chart g[data-curve]')).toHaveCount(4);
  await expect(page.locator('.compare-pins li')).toHaveCount(4);
  await shot(page, 'review-not-linked');
  await page.setViewportSize({ width: 390, height: 844 });
  await shot(page, 'review-not-linked-390');
  await page.setViewportSize({ width: 1440, height: 900 });

  // A tilted camera against one looking straight down: the same ground, position unknown.
  await compare(page, 'high', 'above');
  await expect(note(page)).toHaveText('Not linked: ground position unknown');
  await compare(page, 'high', 'harbour');
  await expect(note(page)).toHaveText('Different ground: not linked');
});

test('pins nobody picked are not missed', async ({ page }) => {
  await page.goto(`/p/views/images/${idOf('high')}`);
  await expect(page.locator('.look-pins tr')).toHaveCount(3);
  await page.getByRole('button', { name: 'Display' }).click();
  await page.getByRole('combobox', { name: 'Picture' }).selectOption(idOf('low'));
  await expect(page).toHaveURL(new RegExp(idOf('low')));
  await expect(page.locator('.look-pins tr')).toHaveCount(3);
  await expect(page.getByText('not on this picture')).toHaveCount(0);
});

test('typed-in spectra are marked in the comparison as on Look', async ({ page }) => {
  await page.route('**/typed?*', (route) =>
    route.fulfill({ json: { share: 1, materials: ['paint'] } }),
  );
  await compare(page, 'high', 'low');
  await expect(page.locator('.compare-pins li').first()).toContainText('≈');
  await expect(page.locator('.compare .chart [data-hollow]').first()).toBeAttached();
});

test('focus goes to what took the place of what was used', async ({ page }) => {
  await page.goto(`/p/views/images/${idOf('high')}`);
  const button = page.getByRole('button', { name: 'Compare' });
  await button.focus();
  await page.keyboard.press('Enter');
  await expect(page.getByRole('heading', { name: 'Compare' })).toBeFocused();
  for (const side of ['B', 'A'] as const) {
    const picker = figure(page, side).getByRole('combobox');
    await picker.focus();
    await picker.selectOption(idOf('above'));
    await expect(page).toHaveURL(/above/);
    await expect(figure(page, side).getByRole('combobox')).toBeFocused();
    await picker.selectOption(idOf(side === 'B' ? 'low' : 'high'));
  }
  await page.getByRole('button', { name: 'Done' }).click();
  await expect(page.getByRole('button', { name: 'Compare' })).toBeFocused();
});

test('a very long name keeps the buttons of its dialog in view, and focus stays on the page', async ({
  page,
}) => {
  await page.goto('/');
  await page.getByRole('button', { name: `Delete ${LONG_NAME}` }).click();
  const dialog = page.getByRole('dialog');
  const box = (await dialog.boundingBox())!;
  for (const name of ['Keep it', 'Delete', 'Close']) {
    const found = (await dialog.getByRole('button', { name, exact: true }).boundingBox())!;
    expect(found.x, name).toBeGreaterThanOrEqual(box.x);
    expect(found.x + found.width, name).toBeLessThanOrEqual(box.x + box.width);
  }
  expect(await dialog.evaluate((d) => d.scrollWidth - d.clientWidth)).toBeLessThanOrEqual(0);
  await shot(page, 'review-long-delete');
  await dialog.getByRole('button', { name: 'Delete', exact: true }).click();
  await expect(dialog).toHaveCount(0);
  await expect(page.getByRole('heading', { level: 1 })).toBeFocused();
});

test('a run page left open says that its project is gone', async ({ page }) => {
  let gone = false;
  const missing = {
    status: 404,
    json: { error: { code: 'project_not_found', message: 'no such project' } },
  };
  const running = {
    job_id: 'job-1',
    project: 'gone',
    operation: 'render.run',
    state: 'running',
    submitted_utc: new Date().toISOString(),
    inputs: [],
    change_counter: 1,
  };
  await page.route('**/api/v1/projects/gone', (route) =>
    gone ? route.fulfill(missing) : route.continue(),
  );
  await page.route('**/api/v1/projects/gone/jobs?*', (route) =>
    route.fulfill(gone ? missing : { json: { jobs: [running] } }),
  );
  await page.goto('/p/gone/runs');
  await expect(page.locator('.simulate-bar')).toBeVisible();
  gone = true;
  await expect(page.getByRole('heading', { name: 'This project is not there' })).toBeVisible();
});

test('an export says when its job cannot be asked after, and a double click saves once', async ({
  page,
}) => {
  let posts = 0;
  await page.route('**/export', async (route) => {
    if (route.request().method() !== 'POST') return route.continue();
    posts += 1;
    await route.fulfill({ status: 202, json: { job_id: 'job-x' } });
  });
  await page.route('**/api/v1/jobs/job-x', (route) =>
    route.fulfill({ status: 500, json: { error: { code: 'internal', message: 'lost' } } }),
  );
  await page.goto(`/p/views/images/${idOf('high')}`);
  await page.getByRole('button', { name: 'Export', exact: true }).click();
  const dialog = page.getByRole('dialog', { name: 'Export' });
  await expect(page.getByTestId('export-size')).toContainText('Up to');
  await dialog.getByRole('button', { name: 'Save files' }).evaluate((button: HTMLElement) => {
    button.click();
    button.click();
  });
  await expect(dialog.getByRole('alert')).toBeVisible();
  expect(posts).toBe(1);
});
