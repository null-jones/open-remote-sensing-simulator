/** WP-2.3c: the first five minutes, on servers with and without material spectra. */
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

import type { Page } from '@playwright/test';

import { alignment, expect, freePort, Server, shot, test as base, openDisplay } from './server';

const ROOT = path.resolve(import.meta.dirname, '../..');
const RELEASE = process.env['ORSS_OPENSPECLIB_DIR'] ?? path.join(ROOT, 'data/openspeclib/v0.3.0');
const CAN_RENDER_FLAT =
  spawnSync(path.join(ROOT, '.venv/bin/python'), ['-c', 'import mitsuba']).status === 0;
/** The car park also needs the OpenSpecLib release: CI has neither. */
const CAN_RENDER = CAN_RENDER_FLAT && existsSync(RELEASE);

/** Nothing: not the shell's, nor what a checkout has beside it (which unset would find). */
const NO_PACK = {
  ORSS_ASSET_LIBRARY: '',
  ORSS_SOLAR_SPECTRUM: 'synthetic',
  ORSS_GAS_TABLE: '',
  ORSS_MATERIAL_PACK: '',
  ORSS_OPENSPECLIB_DIR: '',
  ORSS_LEAF_PACK: '',
};

async function served(env: Record<string, string | undefined>) {
  // The real operations: with --test-operations the server has no renderer.
  const server = new Server(await freePort(), env, false);
  await server.start();
  return server;
}

/**
 * The 3D view from the sensor, as it opens, is about as bright as the run's own picture: the
 * medians of the two (mostly ground) agree within `within`.
 */
async function asBrightAsSimulated(page: Page, server: Server, run: string, within = 0.1) {
  const api = `${server.url}/api/v1/projects/example`;
  const made = (await (await page.request.get(`${api}/products`)).json()).products[0];
  const written = readFileSync(
    path.join(server.workspace, 'example', path.dirname(made.path), 'quicklook.png'),
  );
  await page.goto(`${server.url}/p/example/view3d/run/${run}`);
  const view = page.getByRole('application');
  await expect(view).toHaveAttribute('data-detail', 'full', { timeout: 90_000 });
  // The last simulated picture, behind Details, is stretched as the quicklook is.
  const details = page.getByRole('button', { name: 'Details' });
  await details.click();
  const thumbnail = page.getByRole('img', { name: /^Simulated radiance/ });
  await expect(thumbnail).toHaveAttribute('src', /[?&]hi=/);
  await details.click();
  await page.getByRole('group', { name: 'View' }).getByRole('button', { name: 'Sensor' }).click();
  const median = async (png: Buffer) =>
    page.evaluate(async (base64) => {
      const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
      const picture = await createImageBitmap(new Blob([bytes], { type: 'image/png' }));
      const canvas = new OffscreenCanvas(picture.width, picture.height);
      const context = canvas.getContext('2d')!;
      context.drawImage(picture, 0, 0);
      const { data } = context.getImageData(0, 0, picture.width, picture.height);
      const grey = [];
      for (let i = 0; i < data.length; i += 4)
        grey.push(0.2126 * data[i]! + 0.7152 * data[i + 1]! + 0.0722 * data[i + 2]!);
      return grey.sort((a, b) => a - b)[grey.length >> 1]!;
    }, png.toString('base64'));
  const simulated = await median(written);
  await expect
    .poll(async () => Math.abs((await median(await view.screenshot())) / simulated - 1))
    .toBeLessThan(within);
}

const simulate = (page: Page) => page.getByRole('button', { name: 'Simulate' });
const notice = (page: Page) => page.getByRole('note', { name: 'Material spectra' });

base('wp217f: without material spectra the car park still comes first', async ({ page }) => {
  const server = await served(NO_PACK);
  try {
    await page.goto(server.url);
    await expect(page.getByRole('heading', { name: 'No projects yet' })).toBeVisible();
    const examples = page.locator('.start-actions button');
    await expect(examples.first()).toHaveText('Car park example');
    await expect(examples.first()).toHaveAttribute('data-kind', 'main');
    await expect(page.getByRole('button', { name: 'Flat site example' })).toHaveAttribute(
      'data-kind',
      'plain',
    );
    await shot(page, '29-empty-without-materials');
    await page.getByRole('button', { name: 'Car park example' }).click();
    await expect(page).toHaveURL(/\/view3d\/run\/car_park/);
    await expect(notice(page)).toContainText('This scene needs material spectra.');
    // No asset library here: said in one line, and nothing to set.
    const models = page.getByRole('note', { name: 'Vehicle models' });
    await expect(models).toHaveText('Cars here are simple shapes.');
    await expect(simulate(page)).toBeDisabled();
    // The button gets them (data.spec.ts); no command and no variable is named.
    await expect(notice(page).getByRole('button', { name: /^Get spectra · / })).toBeVisible();
    await notice(page).getByRole('button', { name: 'About Data' }).click();
    await expect(notice(page)).not.toContainText(/orss |ORSS_/);
    await shot(page, '30-no-material-spectra');
    await page.keyboard.press('Escape');
    // Said on Set up, where the example opens, and beside the run's check too.
    await page.goto(`${server.url}/p/example/documents/run/car_park`);
    await expect(models).toContainText('Cars here are simple shapes.');

    await page.goto(`${server.url}/p/example/runs`);
    await expect(page.locator('.simulate-stage')).toContainText('Nothing simulated yet.');
    await page.locator('.simulate-stage').getByRole('link', { name: 'Set up' }).click();
    await expect(notice(page)).toBeVisible();
    await expect(simulate(page)).toBeDisabled();

    await notice(page).getByRole('button', { name: 'Use the flat site' }).dblclick();
    await expect(page).toHaveURL(/\/p\/example-2\/view3d\/run\/flat_site_sentinel2/);
    await expect(notice(page)).toHaveCount(0);
    await expect(simulate(page)).toBeEnabled();
    const listed = await (await page.request.get(`${server.url}/api/v1/projects`)).json();
    expect(listed.total).toBe(2);
  } finally {
    await server.stop();
    server.dispose();
  }
});

base('with an asset library the cars are its models', async ({ page }) => {
  // two made-up vehicles, from the tests of the recipes: no real library is needed
  const folder = mkdtempSync(path.join(tmpdir(), 'orss-library-'));
  const made = spawnSync(
    path.join(ROOT, '.venv/bin/python'),
    [
      '-c',
      'import sys, pathlib; from tests.scene.recipes.fake_library import make_library; ' +
        'make_library(pathlib.Path(sys.argv[1]))',
      path.join(folder, 'assets'),
    ],
    { cwd: ROOT },
  );
  expect(made.status, made.stderr.toString()).toBe(0);
  const server = await served({ ...NO_PACK, ORSS_ASSET_LIBRARY: path.join(folder, 'assets') });
  try {
    await page.goto(server.url);
    await page.getByRole('button', { name: 'Car park example' }).click();
    // Both notes come of one check, so with the first one there the other would be too.
    await expect(notice(page)).toContainText('This scene needs material spectra.');
    const models = page.getByRole('note', { name: 'Vehicle models' });
    await expect(models).toHaveCount(0);
    await shot(page, '31-car-park-with-models');
    await page.goto(`${server.url}/p/example/documents/run/car_park`);
    await expect(page.getByText('Checked, no problems')).toBeVisible({ timeout: 30_000 });
    await expect(models).toHaveCount(0);
  } finally {
    await server.stop();
    server.dispose();
    rmSync(folder, { recursive: true, force: true });
  }
});

base('a release folder without its files stops the run', async ({ page }) => {
  const server = await served({ ...NO_PACK, ORSS_OPENSPECLIB_DIR: ROOT });
  try {
    await page.goto(server.url);
    await page.getByRole('button', { name: 'Car park example' }).click();
    // Spectra named by the server's own setting cannot be got over: said, without the setting.
    await notice(page).getByRole('button', { name: 'About Material spectra' }).click();
    await expect(notice(page)).toContainText('lacks ');
    await expect(notice(page)).toContainText('.parquet');
    await expect(notice(page)).not.toContainText(/ORSS_|orss /);
    await expect(notice(page).getByRole('button', { name: /^Get / })).toHaveCount(0);
    await expect(simulate(page)).toBeDisabled();
  } finally {
    await server.stop();
    server.dispose();
  }
});

base('the flat site simulates with Mitsuba alone', async ({ page }) => {
  base.skip(!CAN_RENDER_FLAT, 'needs Mitsuba');
  base.setTimeout(300_000);
  const server = await served(NO_PACK);
  try {
    await page.goto(server.url);
    await page.getByRole('button', { name: 'Flat site example' }).click();
    // Unsaved text is not simulated.
    await expect(simulate(page)).toBeEnabled();
    await page.goto(`${server.url}/p/example/documents/run/flat_site_sentinel2`);
    await expect(simulate(page)).toBeEnabled();
    await page.locator('.cm-line', { hasText: 'name:' }).first().click();
    await page.keyboard.press('End');
    await page.keyboard.type(' edited');
    await expect(simulate(page)).toBeDisabled();
    await page.getByRole('button', { name: 'Discard' }).click();
    await page.getByRole('dialog').getByRole('button', { name: 'Discard', exact: true }).click();

    // While the request is on its way the button is off, and a double click starts one run.
    let started = 0;
    await page.route('**/api/v1/projects/*/jobs', async (route) => {
      if (route.request().method() === 'POST') {
        started += 1;
        await new Promise((r) => setTimeout(r, 1_500));
      }
      await route.continue();
    });
    await simulate(page).dblclick();
    await expect(simulate(page)).toBeDisabled();
    await expect(page).toHaveURL(/\/runs\/job-/);
    expect(started).toBe(1);
    await expect(page.getByRole('heading', { name: 'Simulate' })).toBeFocused();
    await page
      .locator('.simulate-bar')
      .getByRole('link', { name: 'Look' })
      .click({ timeout: 240_000 });
    await expect(page.getByTestId('stretch')).toContainText('as quicklook.png');
    await expect(page.getByRole('radio', { name: 'True colour' })).toBeChecked();
    // What it was made with, from the run's own record, and three pixels picked from its labels.
    // The example gives the sun by its angles, so there is no clock time to show.
    for (const text of ['Flat calibration site', 'Sentinel-2A', 'Sun 55° high', 'clear'])
      await expect(page.getByTestId('settings')).toContainText(text);
    await expect(page.locator('.look-pins tr')).toHaveCount(3);
    await expect(page.locator('.chart g[data-curve]')).toHaveCount(3);
    // Two panels are told apart by what they reflect.
    for (const name of ['Panel 60 %', 'Panel 5 %'])
      await expect(page.locator('.look-pins')).toContainText(name);
    // Its spectra were typed into the scene: each pin says so, by its name where no numbers fit.
    for (const row of await page.locator('.look-pins tr').all())
      await expect(row).toContainText('≈');
    await expect(page.getByLabel('Picked pixel', { exact: true })).toContainText('≈ Not measured');
    await shot(page, '33-flat-site-true-colour');
    // Seen from orbit, haze lifts this dark grass by about 14 %; the 3D view draws the
    // surfaces alone.
    await asBrightAsSimulated(page, server, 'flat_site_sentinel2', 0.2);
  } finally {
    await server.stop();
    server.dispose();
  }
});

base('empty workspace to a pixel spectrum in four clicks', async ({ page }) => {
  base.skip(!CAN_RENDER, 'needs Mitsuba and the OpenSpecLib release');
  base.setTimeout(300_000);
  const server = await served({ ORSS_OPENSPECLIB_DIR: RELEASE });
  // Every request from the start: the browser's own timing buffer holds only 250 of them.
  const asked: string[] = [];
  page.on('request', (r) => asked.push(r.url()));
  try {
    await page.goto(server.url);
    const carPark = page.getByRole('button', { name: 'Car park example' });
    await expect(carPark).toHaveAttribute('data-kind', 'main');
    await shot(page, '29-empty-with-materials');
    await carPark.click(); // 1
    await expect(simulate(page)).toBeEnabled();
    await shot(page, '29-after-first-click');
    // Quick is chosen until the project has its first picture.
    await expect(page.getByRole('radio', { name: /^Quick · / })).toBeChecked();
    const clicked = Date.now();
    await simulate(page).click(); // 2
    await expect(page.locator('.simulate-bar').getByRole('progressbar')).toBeVisible();
    await shot(page, '31-simulating');
    const toLook = page.locator('.simulate-bar').getByRole('link', { name: 'Look' });
    await expect(toLook).toBeVisible({ timeout: 240_000 });
    console.log(`first picture ${((Date.now() - clicked) / 1000).toFixed(1)} s after Simulate`);
    await toLook.click(); // 3
    await expect(page.getByTestId('stretch')).toContainText('as quicklook.png');
    await expect(page.locator('.look-pins tr')).toHaveCount(3);
    for (const text of ['Car park', 'Drone camera', 'UTC', 'clear'])
      await expect(page.getByTestId('settings')).toContainText(text);
    for (const name of ['White', 'grass'])
      await expect(page.locator('.look-pins')).toContainText(name);
    // Three different things: the third is of a class of its own, not the second car's paint.
    const names = await page.locator('.look-pins .look-name').allTextContents();
    expect(new Set(names).size).toBe(3);
    expect(names.filter((n) => /car$/.test(n.trim()))).toHaveLength(1);
    // The car's paint was typed in, the grass measured. By name: which pin is which comes from
    // the scene, and changes with it.
    const pin = page.getByLabel('Picked pixel', { exact: true });
    const row = (name: string) => page.locator('.look-pins tr', { hasText: name });
    await expect(row('White')).toContainText('≈');
    await expect(row('grass')).not.toContainText('≈');
    await row('grass').locator('.look-pin-row').click();
    await expect(pin).not.toContainText('Not measured');
    await row('White').locator('.look-pin-row').click();
    await expect(pin).toContainText('≈ Not measured');
    // The mark holds in radiance, and stays off the measured grass.
    await page.getByRole('radio', { name: 'Radiance' }).check({ force: true });
    await expect(row('White')).toContainText('≈');
    await expect(row('grass')).not.toContainText('≈');
    await page.getByRole('radio', { name: 'Reflectance' }).check({ force: true });
    // Numbers stay under their bands whichever labels are on.
    const labels = page.getByRole('group', { name: 'Label layer' }).getByRole('radio');
    // None and every layer there is: the loop must not be empty.
    await expect(labels).toHaveCount(4);
    for (let layer = 0; layer < (await labels.count()); layer += 1) {
      await labels.nth(layer).check({ force: true });
      const found = await alignment(page);
      expect(found.columns).toBe(5);
      expect(found.worst).toBeLessThanOrEqual(1);
      expect(found.overflow).toBeLessThanOrEqual(0);
      expect(found.cut).toBe(0);
    }
    await expect(page.getByLabel('Legend')).not.toContainText('_');
    await labels.first().check({ force: true });
    // A band clicked in the reflectance curves is shown as the picture.
    await page.locator('.chart svg > rect').click({ position: { x: 5, y: 30 } });
    await expect(page.getByTestId('shown')).toHaveText(/^\d+ nm$/);
    await page.getByRole('radio', { name: 'True colour' }).check({ force: true });
    await expect(page.getByTestId('stretch')).toContainText('as quicklook.png');
    await shot(page, '32-after-third-click');
    await page.locator('.stage').click(); // 4
    await expect(page.locator('.chart g[data-curve]')).toHaveCount(1);
    await shot(page, '32-first-picture');
    await page.getByRole('button', { name: /caveats?, worst/ }).click();
    await page.locator('summary', { hasText: 'Preview quality' }).click();
    await expect(page.getByText(/Quick preview: bigger pixels/)).toBeVisible();
    // The pointer away first: left over the mark, it opens the note again, over what comes next.
    await page.mouse.move(0, 0);
    await page.keyboard.press('Escape');
    await expect(page.getByRole('group', { name: 'Caveats' })).toBeHidden();
    await openDisplay(page);
    await expect(page.getByRole('combobox', { name: 'Picture' })).toContainText(/Drone · Quick/);

    // It is this run's product, and its pixels are those of quicklook.png.
    const api = `${server.url}/api/v1/projects/example`;
    const { jobs } = await (await page.request.get(`${api}/jobs`)).json();
    const made = (await (await page.request.get(`${api}/products`)).json()).products[0];
    expect(made.path.startsWith(`${jobs[0].output_path}/`)).toBe(true);
    await expect(page).toHaveURL(new RegExp(made.product_id.replaceAll('.', '\\.')));
    const details = await (await page.request.get(`${api}/products/${made.product_id}`)).json();
    const look = details.provenance.extra.quicklook_stretch;
    const query = new URLSearchParams([
      ...look.bands.map((b: number) => ['band', `${b}`]),
      ...look.bands.map(() => ['lo', '0']),
      ...look.radiance_white_w_m2_sr_nm.map((w: number) => ['hi', `${w}`]),
      ['gamma', `${look.gamma}`],
      ['max_dim', '4096'],
    ]);
    // The picture on screen was asked for in the same terms.
    expect(asked.some((u) => u.includes('image.png') && u.includes('gamma=2.2'))).toBe(true);
    const viewed = await page.request.get(
      `${api}/products/${made.product_id}/layers/radiance/image.png?${query}`,
    );
    const written = readFileSync(
      path.join(server.workspace, 'example', path.dirname(made.path), 'quicklook.png'),
    );
    const most = await page.evaluate(
      async (pair) => {
        const [a, b] = await Promise.all(
          pair.map(async (base64) => {
            // Decoded here: the server's content security policy allows no fetch of a data URL.
            const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
            const blob = new Blob([bytes], { type: 'image/png' });
            const picture = await createImageBitmap(blob, { colorSpaceConversion: 'none' });
            const canvas = new OffscreenCanvas(picture.width, picture.height);
            const context = canvas.getContext('2d')!;
            context.drawImage(picture, 0, 0);
            return context.getImageData(0, 0, picture.width, picture.height).data;
          }),
        );
        if (a!.length !== b!.length) return 256;
        return a!.reduce((w, v, i) => Math.max(w, Math.abs(v - b![i]!)), 0);
      },
      [(await viewed.body()).toString('base64'), written.toString('base64')],
    );
    expect(most).toBeLessThanOrEqual(1); // a value on a half level may round either way

    // Gamma alone keeps the quicklook's range; White leaves it; Reset returns.
    await page.getByRole('slider', { name: /Gamma/ }).fill('1.5');
    await expect(page.getByTestId('stretch')).toContainText('as quicklook.png');
    await page.getByRole('slider', { name: /White/ }).fill('90');
    await expect(page.getByTestId('stretch')).not.toContainText('as quicklook.png');
    await page.getByRole('button', { name: 'Reset contrast' }).click();
    await expect(page.getByTestId('stretch')).toContainText('as quicklook.png');
    await asBrightAsSimulated(page, server, 'car_park');
  } finally {
    await server.stop();
    server.dispose();
  }
});
