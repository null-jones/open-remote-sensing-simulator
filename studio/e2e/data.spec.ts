/**
 * WP-2.14m: the Studio gets the data itself. The server is an installed ORSS on an empty
 * computer (e2e/data_server.py) and the downloads come from e2e/downloads.py on this computer.
 */
import { spawn, spawnSync, type ChildProcess } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

import type { Page } from '@playwright/test';

import { expect, freePort, Server, shot, test as base, homeEnv } from './server';

const ROOT = path.resolve(import.meta.dirname, '../..');
const PYTHON = path.join(ROOT, '.venv/bin/python');
const RELEASE = process.env['ORSS_OPENSPECLIB_DIR'] ?? path.join(ROOT, 'data/openspeclib/v0.3.0');
const GAS = process.env['ORSS_GAS_TABLE'] ?? path.join(ROOT, 'data/hitran/gas_table.npz');
const CAN_RENDER = spawnSync(PYTHON, ['-c', 'import mitsuba']).status === 0;

const SUN = 'hybrid_reference_spectrum_p1nm_resolution_c2022-11-30_with_unc.nc';
const SPECTRA = ['ecosis', 'ecostress', 'madlib', 'slum', 'usgs_splib07'].map(
  (n) => `${n}.parquet`,
);

/** Once per worker: the files served. */
let folder: string | undefined;
function files() {
  if (folder) return folder;
  folder = mkdtempSync(path.join(tmpdir(), 'orss-e2e-files-'));
  const args = ['studio/e2e/data_files.py', folder, ...(existsSync(RELEASE) ? [RELEASE] : [])];
  const made = spawnSync(PYTHON, args, { cwd: ROOT, encoding: 'utf8' });
  if (made.status !== 0) throw new Error(made.stderr);
  return folder;
}
process.on('exit', () => folder && rmSync(folder, { recursive: true, force: true }));

type Control = Record<string, { mode?: string; after?: number; rate?: number }>;

interface Options {
  /** Spectra that build, from the release; else made-up bytes. */
  real?: boolean;
  /** Also offer the gas table, as a ready-made file. */
  gas?: boolean;
  /** Files whose size the catalogue states wrongly: more than any disk holds. */
  huge?: string[];
}

class DataServer extends Server {
  private web: ChildProcess | undefined;

  constructor(
    port: number,
    readonly options: Options = {},
  ) {
    super(port, {}, false);
  }

  set control(how: Control) {
    writeFileSync(path.join(files(), 'control.json'), JSON.stringify(how));
  }

  get requests() {
    const log = path.join(files(), 'requests.log');
    return existsSync(log) ? readFileSync(log, 'utf8').trim().split('\n') : [];
  }

  private async serveFiles() {
    this.control = {};
    rmSync(path.join(files(), 'requests.log'), { force: true });
    this.web = spawn(PYTHON, ['studio/e2e/downloads.py', files()], {
      cwd: ROOT,
      stdio: ['ignore', 'pipe', 'inherit'],
    });
    return new Promise<number>((resolve) =>
      this.web!.stdout!.once('data', (d: Buffer) => resolve(Number(d.toString()))),
    );
  }

  private catalogue(port: number) {
    const file = (name: string, from: string) => {
      const content = readFileSync(from);
      return {
        file: path.basename(from),
        url: `http://127.0.0.1:${port}/${name}`,
        bytes: this.options.huge?.includes(name) ? 1e15 : content.length,
        sha256: createHash('sha256').update(content).digest('hex'),
        licence: 'CC BY 4.0',
        citation: 'Made up',
      };
    };
    const set = (
      name: string,
      provides: string,
      title: string,
      folder_: string,
      list: object[],
    ) => ({
      provides,
      name,
      title,
      purpose: 'for the journeys',
      folder: folder_,
      page: 'https://example.invalid/data',
      licence: 'CC BY 4.0',
      files: list,
    });
    const spectra = SPECTRA.map((n) =>
      file(
        this.options.real ? `real/${n}` : n,
        path.join(files(), this.options.real ? 'real' : '', n),
      ),
    );
    const gas = this.options.gas && existsSync(GAS);
    if (gas) writeFileSync(path.join(files(), 'gas_table.npz'), readFileSync(GAS));
    return {
      schema_version: '1.0.0',
      hosts: ['127.0.0.1'],
      schemes: ['http'],
      datasets: [
        set('openspeclib', 'spectra', 'Material spectra', 'openspeclib/v0.3.0', spectra),
        set('solar', 'sun', 'Measured sun', 'solar', [file(SUN, path.join(files(), SUN))]),
      ],
      built: [
        {
          name: 'gas-table',
          provides: 'gas',
          title: 'Gas absorption table',
          purpose: 'for the journeys',
          folder: 'hitran',
          file: 'gas_table.npz',
          page: 'https://example.invalid/gas',
          licence: 'CC BY 4.0',
          download_bytes: 100,
          minutes: 1,
          ...(gas ? { ready: file('gas_table.npz', path.join(files(), 'gas_table.npz')) } : {}),
        },
      ],
    };
  }

  private written = '';

  protected override launch() {
    const env = { ...process.env };
    for (const name of Object.keys(env))
      if (/^ORSS_(MATERIAL_PACK|OPENSPECLIB_DIR|LEAF_PACK|ASSET_LIBRARY|SOLAR|GAS)/.test(name))
        delete env[name];
    return spawn(PYTHON, ['studio/e2e/data_server.py', this.written, ...this.args()], {
      cwd: ROOT,
      stdio: process.env['ORSS_E2E_LOG'] ? 'inherit' : 'ignore',
      env: { ...env, ...homeEnv(this.home), PYTHONPATH: ROOT },
    });
  }

  override async start() {
    const port = await this.serveFiles();
    this.written = path.join(this.home, 'catalogue.json');
    writeFileSync(this.written, JSON.stringify(this.catalogue(port)));
    await super.start();
  }

  override async stop() {
    this.web?.kill();
    await super.stop();
  }
}

async function withServer(options: Options, run: (server: DataServer) => Promise<void>) {
  const server = new DataServer(await freePort(), options);
  try {
    await server.start();
    await run(server);
  } finally {
    await server.stop();
    server.dispose();
  }
}

const line = (page: Page) => page.locator('.start-data');
const ready = (page: Page) => page.locator('.data-line', { hasText: 'Data ready.' });
const getData = (page: Page) => page.getByRole('button', { name: /^Get data · / });
const bar = (page: Page) => page.getByRole('progressbar', { name: 'Getting data' });
const spectraNote = (page: Page) => page.getByRole('note', { name: 'Material spectra' });
const sunNote = (page: Page) => page.getByRole('note', { name: 'Sun and gases' });

/** Each state in light and dark, on a desktop and a phone. */
async function looks(page: Page, name: string) {
  for (const scheme of ['light', 'dark'] as const)
    for (const width of [1280, 390]) {
      await page.setViewportSize({ width, height: width < 600 ? 844 : 800 });
      // Still, so that no screenshot catches a note half faded in.
      await page.emulateMedia({ colorScheme: scheme, reducedMotion: 'reduce' });
      await shot(page, `${name}-${scheme}-${width}`);
    }
  await page.setViewportSize({ width: 1280, height: 800 });
}

base('first start: one button, one bar, in every tab, across a reload', async ({ page }) => {
  await withServer({}, async (server) => {
    server.control = { '*': { rate: 700_000 } };
    await page.goto(server.url);
    await expect(line(page)).toContainText('Some data is not here yet.');
    await expect(getData(page)).toHaveText(/Get data · 7\.\d MB/);
    // The one thing that needs none stays the next step.
    await expect(page.getByRole('button', { name: 'Flat site example' })).toHaveAttribute(
      'data-kind',
      'main',
    );
    await line(page).getByRole('button', { name: 'About Data' }).click();
    await expect(line(page)).toContainText('Material spectra');
    await expect(line(page)).toContainText('CC BY 4.0');
    await expect(line(page)).toContainText('Not included in this copy of ORSS');
    await looks(page, 'd1-start-info');
    await page.keyboard.press('Escape');
    await looks(page, 'd1-start');

    const other = await page.context().newPage();
    await other.goto(server.url);
    await expect(getData(other)).toBeVisible();

    // By keyboard.
    await getData(page).focus();
    await page.keyboard.press('Enter');
    await expect(bar(page)).toBeVisible();
    await expect(page.getByRole('region', { name: 'Data' })).toBeFocused();
    await expect(page.getByRole('region', { name: 'Data' })).toContainText(/ of 7\.\d MB/);
    await expect(getData(page)).toHaveCount(0);
    await expect(bar(other)).toBeVisible({ timeout: 15_000 });
    await expect(page.getByRole('region', { name: 'Data' })).toContainText('left', {
      timeout: 15_000,
    });
    await looks(page, 'd1-running');

    await page.reload();
    await expect(bar(page)).toBeVisible();
    await expect(page.getByRole('region', { name: 'Data' })).toContainText(/ of 7\.\d MB/);

    // Work goes on: the flat site needs nothing.
    await page.getByRole('button', { name: 'Flat site example' }).click();
    await expect(page).toHaveURL(/\/view3d\/run\/flat_site/);
    await expect(bar(page)).toBeVisible();

    await page.getByRole('button', { name: 'Cancel' }).click();
    await expect(bar(page)).toHaveCount(0);
    await expect(bar(other)).toHaveCount(0, { timeout: 15_000 });
    await page.goto(server.url);
    // What came stays: there is less to get.
    await expect(getData(page)).toBeVisible();
    await expect(page.getByRole('alert')).toHaveCount(0);

    server.control = { '*': { rate: 2_500_000 } };
    await getData(page).click();
    await expect(ready(page)).toBeVisible({
      timeout: 30_000,
    });
    await looks(page, 'd1-ready');
    await expect(ready(page)).toHaveCount(0, { timeout: 15_000 });
    await expect(line(page)).toHaveCount(0);
    await expect(getData(other)).toHaveCount(0, { timeout: 15_000 });
    await other.close();
  });
});

for (const [what, how, said] of [
  ['offline', { '*': { mode: 'offline' } }, 'The site could not be reached.'],
  ['broken off', { '*': { mode: 'cut', after: 400_000 } }, 'The download broke off.'],
  ['a site that refuses', { '*': { mode: 'status' } }, 'The site could not be reached.'],
] as const)
  base(`failure: ${what}, then on from where it stopped`, async ({ page }) => {
    await withServer({}, async (server) => {
      server.control = how;
      await page.goto(server.url);
      await getData(page).click();
      const status = page.locator('.data-line').filter({ hasText: said });
      await expect(status).toBeVisible({ timeout: 60_000 });
      await looks(page, `d3-${what.replaceAll(' ', '-')}`);
      // Still said after a reload, with the same way on.
      await page.reload();
      await expect(status).toBeVisible();
      server.control = {};
      await status.getByRole('button', { name: 'Try again' }).click();
      await expect(ready(page)).toBeVisible({ timeout: 30_000 });
      await expect(getData(page)).toHaveCount(0);
      if (what === 'broken off')
        expect(server.requests.some((r) => r.endsWith('bytes=400000-'))).toBe(true);
    });
  });

base('failure: a full disk is said plainly', async ({ page }) => {
  await withServer({ huge: ['ecosis.parquet'] }, async (server) => {
    await page.goto(server.url);
    await getData(page).click();
    const status = page.locator('.data-line').filter({ hasText: 'The disk is full.' });
    await expect(status).toBeVisible({ timeout: 30_000 });
    await expect(status.getByRole('button', { name: 'Try again' })).toBeVisible();
    await looks(page, 'd3-disk-full');
  });
});

base('what is missing has the button where it is missing', async ({ page }) => {
  // With the release, spectra that build, so that the colours can be seen to arrive.
  const real = existsSync(RELEASE);
  await withServer({ real }, async (server) => {
    await page.goto(server.url);
    await page.getByRole('button', { name: 'Car park example' }).click();
    await expect(spectraNote(page)).toContainText('This scene needs material spectra.');
    await expect(
      spectraNote(page).getByRole('button', { name: /^Get data · [\d.]+ MB$/ }),
    ).toBeVisible({ timeout: 15_000 });
    const models = page.getByRole('note', { name: 'Vehicle models' });
    await expect(models).toHaveText('Cars here are simple shapes.');
    // One button at a time: the 3D view keeps its mark and leaves the button to the notice.
    const view = page.locator('.view3d .toolbar').first();
    await expect(view.getByText('Colours missing')).toBeVisible({ timeout: 60_000 });
    for (const width of [390, 1280]) {
      await page.setViewportSize({ width, height: 844 });
      await expect(getData(page).filter({ visible: true })).toHaveCount(1);
      await expect(view.getByRole('button', { name: 'About the missing colours' })).toBeVisible();
    }
    await looks(page, 'd2-setup');
    await spectraNote(page).getByRole('button', { name: 'About Data' }).click();
    await looks(page, 'd2-setup-info');
    await page.keyboard.press('Escape');
    await page.goto(`${server.url}/p/example/documents/run/car_park`);
    await expect(spectraNote(page).getByRole('button', { name: /^Get data · / })).toBeVisible();
    await looks(page, 'd2-run-check');

    // With the spectra there, the sun is what is left.
    await page.goto(`${server.url}/p/example/view3d/run/car_park`);
    server.control = { '*': { rate: 4_000_000 } };
    await spectraNote(page)
      .getByRole('button', { name: /^Get data · / })
      .click();
    await expect(spectraNote(page)).toContainText('Getting data…');
    // The page updates by itself.
    await expect(spectraNote(page)).toHaveCount(0, { timeout: 60_000 });
    if (real) await expect(view.getByText('Colours missing')).toHaveCount(0, { timeout: 90_000 });
    await expect(sunNote(page)).toContainText('No measured sun.');
    await expect(sunNote(page).getByRole('button', { name: /^Get data · / })).toBeVisible();
    await looks(page, 'd2-sun');
    await sunNote(page)
      .getByRole('button', { name: /^Get data · / })
      .click();
    await expect(sunNote(page)).toHaveCount(0, { timeout: 30_000 });
  });
});

base('About lists the data, with size, licence and source behind the mark', async ({ page }) => {
  await withServer({}, async (server) => {
    await page.goto(server.url);
    await page.getByRole('button', { name: 'About ORSS' }).click();
    const about = page.getByRole('dialog');
    await expect(about.getByRole('heading', { name: 'Data' })).toBeVisible();
    await expect(about.getByRole('listitem')).toHaveCount(3);
    await expect(about.getByRole('listitem').first()).toHaveText('Material spectra · not here');
    await looks(page, 'd4-about');
    const gas = about.getByRole('listitem').filter({ hasText: 'Gas absorption table' });
    await gas.getByRole('button', { name: 'About Gas absorption table' }).focus();
    await page.keyboard.press('Enter');
    await expect(gas).toContainText('Not included in this copy of ORSS');
    await expect(gas.getByRole('link', { name: 'Source' })).toHaveAttribute(
      'href',
      'https://example.invalid/gas',
    );
    await looks(page, 'd4-about-info');
    await page.keyboard.press('Escape');
    await expect(about).toBeVisible();

    // The same button under the list.
    server.control = { '*': { rate: 2_000_000 } };
    const get = about.getByRole('button', { name: /^Get data · / });
    await get.focus();
    await page.keyboard.press('Enter');
    await expect(about).toContainText('Getting data…');
    // The focus stays in the dialog, where the button was.
    await expect(about.locator(':focus')).toContainText('Getting data…');
    await expect(about.getByRole('listitem').first()).toHaveText('Material spectra', {
      timeout: 60_000,
    });
    await expect(get).toHaveCount(0);
    await looks(page, 'd4-about-got');
    // The next Tab goes on in the dialog.
    await page.keyboard.press('Tab');
    await expect(about.locator(':focus')).toHaveCount(1);
  });
});

base('from an empty computer to a simulated car park', async ({ page }) => {
  base.skip(
    !CAN_RENDER || !existsSync(RELEASE),
    'needs Mitsuba and the OpenSpecLib release (for spectra that build)',
  );
  base.setTimeout(600_000);
  await withServer({ real: true, gas: true }, async (server) => {
    await page.goto(server.url);
    await expect(line(page)).toBeVisible();
    await getData(page).click();
    await expect(ready(page)).toBeVisible({ timeout: 60_000 });
    await expect(line(page)).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'Car park example' })).toHaveAttribute(
      'data-kind',
      'main',
    );
    await page.getByRole('button', { name: 'Car park example' }).click();
    const simulate = page.getByRole('button', { name: 'Simulate' });
    await expect(simulate).toBeEnabled({ timeout: 120_000 });
    await expect(spectraNote(page)).toHaveCount(0);
    await expect(sunNote(page)).toHaveCount(0);
    await expect(page.getByRole('application')).toHaveAttribute('data-detail', 'full', {
      timeout: 120_000,
    });
    await expect(page.getByText('Colours missing')).toHaveCount(0);
    await shot(page, 'd5-car-park-set-up');
    await simulate.click();
    const look = page.locator('.simulate-bar').getByRole('link', { name: 'Look' });
    await expect(look).toBeVisible({ timeout: 300_000 });
    await look.click();
    await expect(page.locator('.look-pins tr')).toHaveCount(3, { timeout: 60_000 });
    await shot(page, 'd5-car-park-look');
    await page.getByRole('button', { name: /caveats?, worst/ }).click();
    await expect(page.getByText('No gas absorption')).toHaveCount(0);
    await expect(page.getByText('Synthetic sun')).toHaveCount(0);
  });
});

base('a picture made without them offers them for the next one', async ({ page }) => {
  base.skip(!CAN_RENDER, 'needs Mitsuba');
  base.setTimeout(400_000);
  await withServer({ gas: true }, async (server) => {
    await page.goto(server.url);
    await page.getByRole('button', { name: 'Flat site example' }).click();
    await page.getByRole('button', { name: 'Simulate' }).click({ timeout: 60_000 });
    const look = page.locator('.simulate-bar').getByRole('link', { name: 'Look' });
    await expect(look).toBeVisible({ timeout: 300_000 });
    await look.click();
    await page.getByRole('button', { name: /caveats?, worst/ }).click();
    await page.locator('summary', { hasText: 'Synthetic sun' }).click();
    const inside = page.locator('details[open]');
    await expect(inside.getByRole('button', { name: /^Get data · / })).toBeVisible();
    await looks(page, 'd2-look-caveat');
    await inside.getByRole('button', { name: /^Get data · / }).click();
    await expect(ready(page)).toBeVisible({ timeout: 60_000 });
  });
});
