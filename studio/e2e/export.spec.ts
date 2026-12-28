/** WP-2.18a: a picture and its numbers are saved from the Look page, through the browser. */
import { spawnSync } from 'node:child_process';
import { existsSync, readdirSync } from 'node:fs';
import path from 'node:path';

import type { Page } from '@playwright/test';

import { createProject, expect, shot, test } from './server';

const ROOT = path.resolve(import.meta.dirname, '../..');
const PYTHON = path.join(ROOT, '.venv/bin/python');

/** Compare what was downloaded with the product, outside the program that wrote both. */
const CHECK = `
import io, sys, zipfile
import numpy as np, tifffile
from orss.io import read_zarr
product = read_zarr(sys.argv[2])
if sys.argv[1].endswith('.tif'):
    assert np.array_equal(tifffile.imread(sys.argv[1]), product['radiance'][...], equal_nan=True)
else:
    with zipfile.ZipFile(sys.argv[1]) as archive:
        names = sorted(n.split('/', 1)[1] for n in archive.namelist())
        print(' '.join(names))
        rows, cols, bands = product['radiance'].shape
        raw = archive.read(next(n for n in archive.namelist() if n.endswith('radiance.img')))
        cube = np.frombuffer(raw, '<f4').reshape(rows, bands, cols).transpose(0, 2, 1)
        assert np.array_equal(cube, product['radiance'][...])
`;

/** The sample has only cubes and labels: give one a height layer as well. */
const ADD_HEIGHT = `
import sys
import numpy as np
from orss.io import Layer, LayerKind, Product, read_zarr, write_zarr
with read_zarr(sys.argv[1] + '/cube.zarr') as found:
    product = found.load()
height = np.ones((product.rows, product.cols), np.float32)
write_zarr(
    Product((*product.layers, Layer('height', height, LayerKind.TRUTH, 'm')), product.provenance),
    sys.argv[1], 'cube.zarr', overwrite=True)
`;

function compare(file: string, product: string) {
  const done = spawnSync(PYTHON, ['-c', CHECK, file, product], { cwd: ROOT, encoding: 'utf8' });
  expect(done.stderr).toBe('');
  return done.stdout.trim();
}

async function saved(page: Page, press: () => Promise<void>) {
  const coming = page.waitForEvent('download');
  await press();
  const download = await coming;
  const name = download.suggestedFilename();
  const file = test.info().outputPath(name);
  await download.saveAs(file);
  return { name, file };
}

const open = async (page: Page) => {
  await page.getByRole('button', { name: 'Export', exact: true }).click();
  await expect(page.getByRole('dialog', { name: 'Export' })).toBeVisible();
  await expect(page.getByTestId('export-size')).toContainText('Up to');
  await page.waitForTimeout(400); // the dialog fades in; pictures are taken of it settled
};

test.beforeAll(async ({ playwright, server }) => {
  const request = await playwright.request.newContext({ baseURL: server.url });
  await createProject(request, 'export');
  server.sample('export', 'small', 96, 128, 12);
  await createProject(request, 'export-layers');
  server.sample('export-layers', 'small', 96, 128, 12);
  const folder = path.join(server.workspace, 'export-layers/outputs/small');
  const added = spawnSync(PYTHON, ['-c', ADD_HEIGHT, folder], { cwd: ROOT, encoding: 'utf8' });
  expect(added.stderr).toBe('');
  await createProject(request, 'export-big');
  // 1000 x 1000 x 40 float32 is 160 MB: more than is written while one waits
  server.sample('export-big', 'big', 1000, 1000, 40);
  await request.dispose();
});

test('the values are saved as a GeoTIFF with their size said first', async ({ page, server }) => {
  const problems: string[] = [];
  page.on('console', (m) => m.type() === 'error' && problems.push(m.text()));
  await page.goto('/p/export/images');
  await expect(page.locator('.look-pins tr')).toHaveCount(3);
  await open(page);
  // 96 x 128 x 12 values of 4 bytes
  await expect(page.getByTestId('export-size')).toHaveText('Up to 0.6 MB');
  await shot(page, 'wp218a-export-choices');
  await page.getByRole('button', { name: 'About the files' }).click();
  await expect(page.getByText('No place on the map')).toBeVisible();
  await page.waitForTimeout(400);
  await shot(page, 'wp218a-export-info');
  await page.keyboard.press('Escape');
  const got = await saved(page, () => page.getByRole('button', { name: 'Save files' }).click());
  expect(got.name).toMatch(/^export.*_radiance\.tif$/);
  compare(got.file, path.join(server.workspace, 'export/outputs/small/cube.zarr'));
  const done = page.getByRole('dialog', { name: 'Export' }).getByRole('status');
  await expect(done).toContainText('_radiance.tif');
  await expect(done).toContainText('Saved in the project folder, under outputs/exports/export');
  await expect(done).toContainText('Your browser downloads');
  // The folder can be shown where ORSS runs on this computer; nothing is opened here.
  await expect(
    page.getByRole('button', { name: /^Show in (Finder|Explorer|Files)$/ }),
  ).toBeVisible();
  await shot(page, 'wp218a-export-done');
  await page.getByRole('button', { name: 'Done' }).click();
  await expect(page.getByRole('dialog')).toHaveCount(0);
  expect(problems).toEqual([]);
});

test('ENVI with the labels and the picture comes as one zip', async ({ page, server }) => {
  await page.goto('/p/export/images');
  await expect(page.locator('.look-pins tr')).toHaveCount(3);
  await open(page);
  await page.getByRole('radio', { name: 'ENVI' }).check({ force: true });
  await page.getByRole('checkbox', { name: 'Labels' }).check();
  await page.getByRole('checkbox', { name: 'Picture (PNG)' }).check();
  await shot(page, 'wp218a-export-envi');
  const got = await saved(page, () => page.getByRole('button', { name: 'Save files' }).click());
  expect(got.name).toMatch(/\.zip$/);
  const names = compare(got.file, path.join(server.workspace, 'export/outputs/small/cube.zarr'));
  expect(names).toContain('radiance.hdr');
  expect(names).toContain('_labels_material_id.tif');
  expect(names).toContain('_labels.json');
  expect(names).toContain('_picture.png');
});

test('a large one shows its progress and arrives the same', async ({ page, server }) => {
  await page.goto('/p/export-big/images');
  await expect(page.locator('.look-pins tr')).toHaveCount(3);
  await open(page);
  await expect(page.getByTestId('export-size')).toHaveText('Up to 160 MB');
  const got = await saved(page, async () => {
    await page.getByRole('button', { name: 'Save files' }).click();
    await expect(page.getByRole('progressbar', { name: 'Writing the files' })).toBeVisible();
    await shot(page, 'wp218a-export-progress');
  });
  compare(got.file, path.join(server.workspace, 'export-big/outputs/big/cube.zarr'));
});

test('cancelling leaves nothing half-written', async ({ page, server }) => {
  await page.goto('/p/export-big/images');
  await expect(page.locator('.look-pins tr')).toHaveCount(3);
  await open(page);
  await page.getByRole('radio', { name: 'ENVI' }).check({ force: true });
  await page.getByRole('radio', { name: 'BSQ' }).check({ force: true });
  const exports = path.join(server.workspace, 'export-big/outputs/exports');
  const before = existsSync(exports) ? readdirSync(exports).sort() : [];
  await page.getByRole('button', { name: 'Save files' }).click();
  await expect(page.getByRole('progressbar', { name: 'Writing the files' })).toBeVisible();
  await page.getByRole('button', { name: 'Cancel' }).click();
  await expect(page.getByRole('dialog')).toHaveCount(0);
  await expect
    .poll(async () => {
      const jobs = await (await page.request.get('/api/v1/projects/export-big/jobs')).json();
      return jobs.jobs.map((j: { state: string }) => j.state);
    })
    .toContain('cancelled');
  await expect.poll(() => readdirSync(exports).sort()).toEqual(before);
});

const jobStates = async (page: Page) => {
  const jobs = await (await page.request.get('/api/v1/projects/export-big/jobs')).json();
  return jobs.jobs as { job_id: string; state: string }[];
};

const bigExport = async (page: Page) => {
  await page.goto('/p/export-big/images');
  await expect(page.locator('.look-pins tr')).toHaveCount(3);
  await open(page);
  await page.getByRole('radio', { name: 'ENVI' }).check({ force: true });
  await page.getByRole('radio', { name: 'BSQ' }).check({ force: true });
};

test('cancel pressed before the server has answered still cancels', async ({ page, server }) => {
  await bigExport(page);
  const exports = path.join(server.workspace, 'export-big/outputs/exports');
  const before = existsSync(exports) ? readdirSync(exports).sort() : [];
  const known = new Set((await jobStates(page)).map((j) => j.job_id));
  let release = () => {};
  const held = new Promise<void>((resolve) => (release = resolve));
  await page.route('**/products/*/export', async (route) => {
    if (route.request().method() !== 'POST') return route.continue();
    const response = await route.fetch(); // the job is started
    await held; // the answer is not there yet
    await route.fulfill({ response });
  });
  await page.getByRole('button', { name: 'Save files' }).click();
  await expect
    .poll(async () => (await jobStates(page)).filter((j) => !known.has(j.job_id)).length)
    .toBe(1);
  await page.getByRole('button', { name: 'Cancel' }).click();
  await expect(page.getByRole('dialog')).toHaveCount(0);
  const cancelled = page.waitForRequest((r) => r.url().endsWith('/cancel'), { timeout: 10_000 });
  release();
  await cancelled;
  await expect
    .poll(async () => (await jobStates(page)).find((j) => !known.has(j.job_id))?.state)
    .toBe('cancelled');
  await expect.poll(() => readdirSync(exports).sort()).toEqual(before);
});

test('a job cancelled elsewhere ends the bar and offers to save again', async ({ page }) => {
  await bigExport(page);
  const answer = page.waitForResponse(
    (r) => r.url().endsWith('/export') && r.request().method() === 'POST',
  );
  await page.getByRole('button', { name: 'Save files' }).click();
  const { job_id } = await (await answer).json();
  await page.request.post(`/api/v1/jobs/${job_id}/cancel`);
  await expect(page.getByText('The export was stopped before it finished.')).toBeVisible();
  await expect(page.getByRole('progressbar')).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Save files' })).toBeEnabled();
  await shot(page, 'wp218a-export-stopped');
});

test('more layers are saved from the collapsed list', async ({ page }) => {
  await page.goto('/p/export-layers/images');
  await expect(page.locator('.look-pins tr')).toHaveCount(3);
  await open(page);
  await expect(page.getByRole('checkbox', { name: 'height' })).toBeHidden();
  await page.getByText('More layers').click();
  await page.getByRole('checkbox', { name: 'height' }).check();
  await shot(page, 'wp218a-export-more-layers');
  const got = await saved(page, () => page.getByRole('button', { name: 'Save files' }).click());
  expect(got.name).toMatch(/\.zip$/);
  await expect(page.getByRole('dialog', { name: 'Export' }).getByRole('status')).toContainText(
    '_height.tif',
  );
  await shot(page, 'wp218a-export-done-zip');
});
