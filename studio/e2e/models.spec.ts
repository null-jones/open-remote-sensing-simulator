/**
 * WP-2.14o: the Studio gets a scene's 3D models itself, with the data if both are missing. The
 * models are a made-up release (e2e/models_files.py), served on this computer.
 */
import { readdirSync } from 'node:fs';
import path from 'node:path';

import type { Page } from '@playwright/test';

import {
  CAN_RENDER,
  getData,
  HAS_DATA_V1,
  line,
  looks,
  releaseFolder,
  withServer,
} from './computer';
import { expect, shot, test as base } from './server';

const modelsNote = (page: Page) => page.getByRole('note', { name: '3D models' });
const both = (page: Page) => page.getByRole('note', { name: 'Data', exact: true });
const getModels = (page: Page) => page.getByRole('button', { name: /^Get models/ });
const region = (page: Page) => page.getByRole('region', { name: 'Data' });
const simulate = (page: Page) => page.getByRole('button', { name: 'Simulate', exact: true });
const view = (page: Page) => page.locator('.view3d .toolbar').first();
const gets = (page: Page) => page.getByRole('button', { name: /^Get (data|models|spectra)/ });

/** Every file of the made-up release served as `how` says. */
const archives = (how: { mode?: string; rate?: number }) =>
  Object.fromEntries(
    readdirSync(path.join(releaseFolder(), 'models'))
      .filter((n) => n.endsWith('.zip'))
      .map((n) => [`models/${n}`, how]),
  );

base('3D models alone: one notice, one button, one bar, then it simulates', async ({ page }) => {
  base.skip(!CAN_RENDER || !HAS_DATA_V1, 'needs Mitsuba and the data-v1 files');
  base.setTimeout(600_000);
  await withServer({ included: true, models: true }, async (server) => {
    await page.goto(server.url);
    // The start page knows nothing of models.
    await expect(page.getByRole('button', { name: 'Car park example' })).toBeVisible();
    await expect(line(page)).toHaveCount(0);
    await page.getByRole('button', { name: 'Car park example' }).click();

    await expect(modelsNote(page)).toContainText('Some 3D models are not here.', {
      timeout: 30_000,
    });
    await expect(
      modelsNote(page).getByRole('button', { name: /^Get models · (< )?[\d.]+ MB$/ }),
    ).toBeVisible();
    await expect(view(page).getByText('Models missing')).toBeVisible({ timeout: 60_000 });
    await expect(simulate(page)).toBeDisabled();
    await expect(page.getByText('The documents have errors.')).toHaveCount(0);
    for (const width of [390, 1280]) {
      await page.setViewportSize({ width, height: 844 });
      await expect(gets(page).filter({ visible: true })).toHaveCount(1);
    }
    // Drawn, with pins where the models stand, before it is looked at.
    await expect(page.getByText(/^Preparing /)).toHaveCount(0, { timeout: 120_000 });
    await looks(page, 'm1-setup');
    await modelsNote(page).getByRole('button', { name: 'About 3D models' }).click();
    await expect(modelsNote(page)).toContainText('CC-BY-4.0 · A. Maker');
    await expect(modelsNote(page).getByRole('link', { name: 'Source' }).first()).toHaveAttribute(
      'href',
      'https://x.test/m',
    );
    await looks(page, 'm1-setup-info');
    await page.keyboard.press('Escape');
    await page.goto(`${server.url}/p/example/documents/run/car_park`);
    await expect(modelsNote(page).getByRole('button', { name: /^Get models/ })).toBeVisible();
    await expect(page.getByText(/cannot start/)).toHaveCount(0);
    await looks(page, 'm1-run-check');
    await page.goto(`${server.url}/p/example/view3d/run/car_park`);

    // Offline: one sentence and the way on.
    server.control = { '*': { mode: 'offline' } };
    await getModels(page).click();
    const status = page.locator('.data-line').filter({ hasText: 'The site could not be reached.' });
    await expect(status).toBeVisible({ timeout: 60_000 });
    await looks(page, 'm2-offline');

    server.control = archives({ rate: 3_000 });
    await status.getByRole('button', { name: 'Try again' }).click();
    const bar = page.getByRole('progressbar', { name: 'Getting models' });
    await expect(bar).toBeVisible();
    await expect(region(page)).toContainText(/ of (< )?[\d.]+ MB/);
    await expect(modelsNote(page)).toContainText('Getting models…');
    await looks(page, 'm2-running');
    const other = await page.context().newPage();
    await other.goto(server.url);
    await expect(other.getByRole('progressbar', { name: 'Getting models' })).toBeVisible({
      timeout: 15_000,
    });
    await page.reload();
    await expect(bar).toBeVisible();
    await page.getByRole('button', { name: 'Cancel' }).click();
    await expect(bar).toHaveCount(0, { timeout: 30_000 });
    await expect(page.getByRole('alert')).toHaveCount(0);
    await expect(getModels(page).filter({ visible: true })).toHaveCount(1, { timeout: 15_000 });

    server.control = archives({ rate: 3_000 });
    // Every size the button offers from here on: only the one that is pressed, never what was
    // left in the middle of the fetch.
    const size = await getModels(page).filter({ visible: true }).innerText();
    await page.evaluate(() => {
      const seen = ((window as unknown as { offered: string[] }).offered = [] as string[]);
      new MutationObserver(() => {
        for (const b of document.querySelectorAll('button'))
          if (/^Get models/.test(b.innerText) && !seen.includes(b.innerText))
            seen.push(b.innerText);
      }).observe(document.body, { subtree: true, childList: true, characterData: true });
    });
    await getModels(page).click();
    await expect(page.locator('.data-line', { hasText: 'Models ready.' })).toBeVisible({
      timeout: 60_000,
    });
    // The page updates by itself: the notice and the mark go, and it can be simulated.
    await expect(modelsNote(page)).toHaveCount(0, { timeout: 30_000 });
    const offered = await page.evaluate(() => (window as unknown as { offered: string[] }).offered);
    expect(offered.filter((text) => text !== size)).toEqual([]);
    await expect(view(page).getByText('Models missing')).toHaveCount(0, { timeout: 90_000 });
    await expect(simulate(page)).toBeEnabled({ timeout: 90_000 });
    await expect(page.getByRole('application')).toHaveAttribute('data-detail', 'full', {
      timeout: 120_000,
    });
    await shot(page, 'm3-fetched');
    // A download is no run: the rail knows nothing of the ones that failed.
    await expect(page.getByRole('navigation').getByText('failed')).toHaveCount(0);
    await simulate(page).click();
    await expect(page.locator('.simulate-bar').getByRole('link', { name: 'Look' })).toBeVisible({
      timeout: 300_000,
    });
    await other.close();
  });
});

/** WP-2.14p, point 2. */
base('3D models without a network: simple shapes, with Undo', async ({ page }) => {
  base.skip(!CAN_RENDER || !HAS_DATA_V1, 'needs Mitsuba and the data-v1 files');
  base.setTimeout(600_000);
  await withServer({ included: true, models: true }, async (server) => {
    await page.goto(server.url);
    await page.getByRole('button', { name: 'Car park example' }).click();
    await expect(modelsNote(page)).toContainText('Some 3D models are not here.', {
      timeout: 30_000,
    });
    server.control = { '*': { mode: 'offline' } };
    await getModels(page).click();
    const status = page.locator('.data-line').filter({ hasText: 'The site could not be reached.' });
    await expect(status.getByRole('button', { name: 'Try again' })).toBeVisible({
      timeout: 60_000,
    });
    const simple = status.getByRole('button', { name: 'Use simple shapes' });
    await expect(simple).toBeVisible();
    await looks(page, 'm5-offline');
    await simple.click();
    const done = page.locator('.data-line', { hasText: 'Simple shapes in use.' });
    await expect(done).toBeVisible({ timeout: 60_000 });
    await expect(modelsNote(page)).toHaveCount(0, { timeout: 30_000 });
    await expect(view(page).getByText('Models missing')).toHaveCount(0, { timeout: 90_000 });
    await expect(simulate(page)).toBeEnabled({ timeout: 90_000 });
    await looks(page, 'm5-simple');
    await done.getByRole('button', { name: 'Undo' }).click();
    await expect(modelsNote(page)).toContainText('Some 3D models are not here.', {
      timeout: 30_000,
    });
    await expect(simulate(page)).toBeDisabled();
    await expect(done).toHaveCount(0);
    // And again, to the end.
    await getModels(page).click();
    await status.getByRole('button', { name: 'Use simple shapes' }).click();
    await expect(simulate(page)).toBeEnabled({ timeout: 90_000 });
    await simulate(page).click();
    await expect(page.locator('.simulate-bar').getByRole('link', { name: 'Look' })).toBeVisible({
      timeout: 300_000,
    });
  });
});

base('wp217f: data and 3D models: one click gets both, one can fail alone', async ({ page }) => {
  base.skip(!CAN_RENDER || !HAS_DATA_V1, 'needs Mitsuba and the data-v1 files');
  base.setTimeout(600_000);
  await withServer({ shipped: true, models: true }, async (server) => {
    await page.goto(server.url);
    // The start page is as it was: data only.
    await expect(getData(page)).toHaveText('Get data · 22 MB');
    await page.getByRole('button', { name: 'Car park example' }).click();
    await expect(both(page)).toContainText('This scene needs data.', { timeout: 30_000 });
    await expect(modelsNote(page)).toHaveCount(0);
    await expect(view(page).getByText('Colours missing')).toBeVisible({ timeout: 60_000 });
    await expect(view(page).getByText('Models missing')).toBeVisible();
    for (const width of [390, 1280]) {
      await page.setViewportSize({ width, height: 844 });
      await expect(gets(page).filter({ visible: true })).toHaveCount(1);
    }
    await looks(page, 'm4-both');
    await both(page).getByRole('button', { name: 'About Data' }).click();
    await expect(both(page).getByRole('heading', { name: '3D models' })).toBeVisible();
    await expect(both(page)).toContainText('CC-BY-4.0 · A. Maker');
    await expect(both(page)).toContainText(/measured solar spectrum/);
    await looks(page, 'm4-both-info');
    await page.keyboard.press('Escape');

    server.control = { ...archives({ mode: 'offline' }), '*': { rate: 6_000_000 } };
    // WP-2.17f: not the start page's name, which fetches less.
    await both(page)
      .getByRole('button', { name: /^Get data and models · 2[23] MB$/ })
      .click();
    await expect(page.getByRole('progressbar')).toHaveCount(1);
    await looks(page, 'm4-running');
    const status = page.locator('.data-line').filter({ hasText: 'The site could not be reached.' });
    await expect(status).toBeVisible({ timeout: 60_000 });
    // What arrived is in use; what failed is offered again, alone.
    await expect(modelsNote(page)).toContainText('Some 3D models are not here.', {
      timeout: 30_000,
    });
    await expect(page.getByRole('navigation').getByText('failed')).toHaveCount(0);
    await looks(page, 'm4-one-failed');
    const before = server.requests.length;
    server.control = {};
    await status.getByRole('button', { name: 'Try again' }).click();
    await expect(page.locator('.data-line', { hasText: /ready\./ })).toBeVisible({
      timeout: 60_000,
    });
    expect(server.requests.slice(before).every((r) => r.startsWith('models/'))).toBe(true);
    await expect(modelsNote(page)).toHaveCount(0, { timeout: 30_000 });
    await expect(simulate(page)).toBeEnabled({ timeout: 90_000 });
  });
});
