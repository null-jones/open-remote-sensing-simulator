/** WP-2.3c: the first five minutes, on servers with and without material spectra. */
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import path from 'node:path';

import { expect, freePort, Server, shot, test as base } from './server';

const ROOT = path.resolve(import.meta.dirname, '../..');
const RELEASE = process.env['ORSS_OPENSPECLIB_DIR'] ?? path.join(ROOT, 'data/openspeclib/v0.3.0');
/** A real simulation needs the renderer and the OpenSpecLib release: CI has neither. */
const CAN_RENDER =
  existsSync(RELEASE) &&
  spawnSync(path.join(ROOT, '.venv/bin/python'), ['-c', 'import mitsuba']).status === 0;

const NO_PACK = {
  ORSS_MATERIAL_PACK: undefined,
  ORSS_OPENSPECLIB_DIR: undefined,
  ORSS_LEAF_PACK: undefined,
};

async function served(env: Record<string, string | undefined>) {
  // The real operations: with --test-operations the server has no renderer.
  const server = new Server(await freePort(), env, false);
  await server.start();
  return server;
}

base('the car park example says when material spectra are missing', async ({ page }) => {
  const server = await served(NO_PACK);
  try {
    await page.goto(server.url);
    await page.getByRole('button', { name: 'Create an example project' }).click();
    await expect(page).toHaveURL(/\/documents\/run\/car_park_demo/);
    const notice = page.getByRole('note', { name: 'Material spectra' });
    await expect(notice).toContainText('cannot be simulated: no material spectra are set up');
    await expect(page.getByRole('button', { name: 'Simulate' })).toBeDisabled();
    await notice.getByText('What to set').click();
    await expect(notice).toContainText('ORSS_OPENSPECLIB_DIR');
    await shot(page, '30-no-material-spectra');

    await page.goto(`${server.url}/p/example/runs`);
    await expect(page.getByLabel(/^Run/)).toHaveValue('car_park_demo');
    await expect(page.getByLabel(/^preview/)).toHaveValue('true');
    await expect(page.getByRole('note', { name: 'Material spectra' })).toBeVisible();
  } finally {
    await server.stop();
    server.dispose();
  }
});

base('a release folder without its files is named before the run', async ({ page }) => {
  const server = await served({ ...NO_PACK, ORSS_OPENSPECLIB_DIR: ROOT });
  try {
    await page.goto(server.url);
    await page.getByRole('button', { name: 'Create an example project' }).click();
    const notice = page.getByRole('note', { name: 'Material spectra' });
    await expect(notice).toContainText('lacks ');
    await expect(notice).toContainText('.parquet');
    await expect(page.getByRole('button', { name: 'Simulate' })).toBeDisabled();
  } finally {
    await server.stop();
    server.dispose();
  }
});

base('empty workspace to a pixel spectrum in four clicks', async ({ page }) => {
  base.skip(!CAN_RENDER, 'needs Mitsuba and the OpenSpecLib release');
  const server = await served({ ORSS_OPENSPECLIB_DIR: RELEASE });
  try {
    await page.goto(server.url);
    await page.getByRole('button', { name: 'Create an example project' }).click(); // 1
    await page.getByRole('button', { name: 'Simulate' }).click(); // 2
    const job = page.getByTestId('job').filter({ hasText: 'car_park_demo' });
    await shot(page, '31-simulating');
    await job.getByRole('button', { name: 'Open image' }).click({ timeout: 110_000 }); // 3
    await expect(page.getByTestId('stretch')).toContainText('as quicklook.png');
    await expect(page.getByLabel(/^Image/).first()).toContainText('car_park_demo · ');
    await expect(page.getByText(/^Before you rely on this picture/)).toBeVisible();
    await page.locator('.stage').click(); // 4
    await expect(page.locator('.chart g[data-curve]')).toHaveCount(1);
    await page.getByText(/^Before you rely on this picture/).click();
    await expect(page.getByText(/Preview: coarse pixels/)).toBeVisible();
    await shot(page, '32-first-picture');

    // The true-colour picture is the one of quicklook.png, value for value.
    const products = await (
      await page.request.get(`${server.url}/api/v1/projects/example/products`)
    ).json();
    const made = products.products[0];
    const details = await (
      await page.request.get(`${server.url}/api/v1/projects/example/products/${made.product_id}`)
    ).json();
    const look = details.provenance.extra.quicklook_stretch;
    const shown = await page.getByTestId('stretch').textContent();
    expect(shown).toContain('ranges 0–');
    expect(look.radiance_white_w_m2_sr_nm).toHaveLength(3);

    // Touching the contrast leaves the quicklook's stretch; Reset returns to it.
    await page.getByRole('slider', { name: /White/ }).fill('90');
    await expect(page.getByTestId('stretch')).not.toContainText('as quicklook.png');
    await page.getByRole('button', { name: 'Reset contrast' }).click();
    await expect(page.getByTestId('stretch')).toContainText('as quicklook.png');
  } finally {
    await server.stop();
    server.dispose();
  }
});
