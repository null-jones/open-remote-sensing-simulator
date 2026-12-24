/**
 * An installed ORSS on an empty computer (e2e/data_server.py), its downloads served on this
 * computer (e2e/downloads.py), and what the journeys about them look at.
 */
import { spawn, spawnSync, type ChildProcess } from 'node:child_process';
import { createHash } from 'node:crypto';
import { cpSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

import type { Page } from '@playwright/test';

import { freePort, Server, shot, homeEnv } from './server';

const ROOT = path.resolve(import.meta.dirname, '../..');
const PYTHON = path.join(ROOT, '.venv/bin/python');
/** The files of the data release data-v1, as the shipped catalogue pins them
 * (scripts/build_data_release.py makes them). Without them the journeys that need them skip. */
const DATA_V1 = process.env['ORSS_DATA_V1'] ?? '';
export const HAS_DATA_V1 = !!DATA_V1 && existsSync(path.join(DATA_V1, 'spectra.parquet'));
const GAS = process.env['ORSS_GAS_TABLE'] ?? path.join(ROOT, 'data/hitran/gas_table.npz');
export const CAN_RENDER = spawnSync(PYTHON, ['-c', 'import mitsuba']).status === 0;

const SUN = 'hybrid_reference_spectrum_p1nm_resolution_c2022-11-30_with_unc.nc';
const SPECTRA = ['ecosis', 'ecostress', 'madlib', 'slum', 'usgs_splib07'].map(
  (n) => `${n}.parquet`,
);

/** Once per worker: the files served. */
let folder: string | undefined;
function files() {
  if (folder) return folder;
  folder = mkdtempSync(path.join(tmpdir(), 'orss-e2e-files-'));
  const made = spawnSync(PYTHON, ['studio/e2e/data_files.py', folder], {
    cwd: ROOT,
    encoding: 'utf8',
  });
  if (made.status !== 0) throw new Error(made.stderr);
  if (HAS_DATA_V1) cpSync(DATA_V1, path.join(folder, 'data-v1'), { recursive: true });
  const release = spawnSync(PYTHON, ['studio/e2e/models_files.py', path.join(folder, 'models')], {
    cwd: ROOT,
    encoding: 'utf8',
  });
  if (release.status !== 0) throw new Error(release.stderr);
  return folder;
}
/** Where the files served are: the made-up release of models is in `models/`. */
export const releaseFolder = () => files();
process.on('exit', () => folder && rmSync(folder, { recursive: true, force: true }));

type Control = Record<string, { mode?: string; after?: number; rate?: number }>;

interface Options {
  /** The shipped catalogue and the real files of data-v1; else made-up ones. */
  shipped?: boolean;
  /** The application came with the data: nothing to fetch. */
  included?: boolean;
  /** Also offer the gas table, as a ready-made file. */
  gas?: boolean;
  /** Files whose size the catalogue states wrongly: more than any disk holds. */
  huge?: string[];
  /** The recipes choose from published models, a made-up release of them. */
  models?: boolean;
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
    const spectra = SPECTRA.map((n) => file(n, path.join(files(), n)));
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
  private files = 0;

  protected override launch() {
    const env = { ...process.env };
    for (const name of Object.keys(env))
      if (
        /^ORSS_(MATERIAL_PACK|OPENSPECLIB_DIR|LEAF_PACK|ASSET_LIBRARY|PUBLISHED_MODELS|SOLAR|GAS)/.test(
          name,
        )
      )
        delete env[name];
    return spawn(PYTHON, ['studio/e2e/data_server.py', this.written, ...this.args()], {
      cwd: ROOT,
      stdio: process.env['ORSS_E2E_LOG'] ? 'inherit' : 'ignore',
      env: {
        ...env,
        ...homeEnv(this.home),
        PYTHONPATH: ROOT,
        ...(this.options.included ? { ORSS_TEST_INCLUDED: DATA_V1 } : {}),
        ...(this.options.models
          ? {
              // Published models are on by default: no variable says so.
              ORSS_TEST_MODELS_DIR: path.join(files(), 'models'),
              ORSS_TEST_MODELS_URL: `http://127.0.0.1:${this.files}/models/`,
            }
          : { ORSS_PUBLISHED_MODELS: 'off' }),
      },
    });
  }

  override async start() {
    const port = await this.serveFiles();
    this.files = port;
    if (this.options.shipped || this.options.included)
      this.written = `shipped@http://127.0.0.1:${port}/data-v1`;
    else {
      this.written = path.join(this.home, 'catalogue.json');
      writeFileSync(this.written, JSON.stringify(this.catalogue(port)));
    }
    await super.start();
  }

  override async stop() {
    this.web?.kill();
    await super.stop();
  }
}

export async function withServer(options: Options, run: (server: DataServer) => Promise<void>) {
  const server = new DataServer(await freePort(), options);
  try {
    await server.start();
    await run(server);
  } finally {
    await server.stop();
    server.dispose();
  }
}

export const line = (page: Page) => page.locator('.start-data');
export const ready = (page: Page) => page.locator('.data-line', { hasText: 'Data ready.' });
export const getData = (page: Page) => page.getByRole('button', { name: /^Get data · / });
export const bar = (page: Page) => page.getByRole('progressbar', { name: 'Getting data' });
export const spectraNote = (page: Page) => page.getByRole('note', { name: 'Material spectra' });
export const sunNote = (page: Page) => page.getByRole('note', { name: 'Sun and gases' });

/** Each state in light and dark, on a desktop and a phone. */
export async function looks(page: Page, name: string) {
  for (const scheme of ['light', 'dark'] as const)
    for (const width of [1280, 390]) {
      await page.setViewportSize({ width, height: width < 600 ? 844 : 800 });
      // Still, so that no screenshot catches a note half faded in.
      await page.emulateMedia({ colorScheme: scheme, reducedMotion: 'reduce' });
      await shot(page, `${name}-${scheme}-${width}`);
    }
  await page.setViewportSize({ width: 1280, height: 800 });
}
