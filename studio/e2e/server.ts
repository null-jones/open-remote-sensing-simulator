import { spawn, spawnSync, type ChildProcess } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import path from 'node:path';

import { test as base, expect, type APIRequestContext, type Page } from '@playwright/test';

export { expect };

const ROOT = path.resolve(import.meta.dirname, '../..');
const SHOTS =
  process.env['ORSS_SHOTS'] ?? path.resolve(import.meta.dirname, '../test-results/shots');
const PYTHON = path.join(ROOT, '.venv/bin/python');

/** A journey must not depend on the data set up in the developer's shell, nor on what `orss
 * serve` finds beside a checkout (a variable set to nothing turns that off): a server has
 * spectra and models only when the test gives them to it. */
export const NO_DATA = {
  ORSS_MATERIAL_PACK: '',
  ORSS_OPENSPECLIB_DIR: '',
  ORSS_LEAF_PACK: '',
  ORSS_ASSET_LIBRARY: '',
  ORSS_PUBLISHED_MODELS: 'off',
  ORSS_SOLAR_SPECTRUM: 'synthetic',
  ORSS_GAS_TABLE: '',
};

/** A home directory's variables on macOS, Windows and Linux, so that a server finds no data,
 * settings or caches of this computer (orss/_folders.py). */
export const homeEnv = (home: string) => ({
  HOME: home,
  USERPROFILE: home,
  APPDATA: path.join(home, 'AppData', 'Roaming'),
  LOCALAPPDATA: path.join(home, 'AppData', 'Local'),
  XDG_DATA_HOME: path.join(home, '.local', 'share'),
  XDG_CACHE_HOME: path.join(home, '.cache'),
  XDG_STATE_HOME: path.join(home, '.local', 'state'),
  XDG_CONFIG_HOME: path.join(home, '.config'),
});

export const freePort = () =>
  new Promise<number>((resolve) => {
    const server = createServer().listen(0, '127.0.0.1', () => {
      const { port } = server.address() as { port: number };
      server.close(() => resolve(port));
    });
  });

export class Server {
  protected child: ChildProcess | undefined;
  readonly workspace = mkdtempSync(path.join(tmpdir(), 'orss-e2e-'));
  /** Its own, and empty: what a server has is what the test names. */
  readonly home = mkdtempSync(path.join(tmpdir(), 'orss-e2e-home-'));

  constructor(
    readonly port: number,
    private env: Record<string, string | undefined> = {},
    private testOperations = true,
  ) {}

  get url() {
    return `http://127.0.0.1:${this.port}`;
  }

  protected args() {
    return [
      'serve',
      ...['--workspace', this.workspace, '--port', String(this.port)],
      ...(this.testOperations ? ['--test-operations'] : []),
      // Another build than studio/dist, so that one can look while others run against that.
      ...(process.env['ORSS_E2E_STUDIO'] ? ['--studio', process.env['ORSS_E2E_STUDIO']] : []),
    ];
  }

  protected launch(): ChildProcess {
    return spawn(path.join(ROOT, '.venv/bin/orss'), this.args(), {
      cwd: ROOT,
      stdio: 'ignore',
      env: { ...process.env, ...homeEnv(this.home), ...NO_DATA, ...this.env },
    });
  }

  async start() {
    this.child = this.launch();
    for (let i = 0; i < 600; i += 1) {
      const up = await fetch(`${this.url}/api/v1/info`).then(
        (r) => r.ok,
        () => false,
      );
      if (up) return;
      await new Promise((r) => setTimeout(r, 200));
    }
    throw new Error('orss serve did not start');
  }

  async stop() {
    const child = this.child;
    this.child = undefined;
    if (!child || child.exitCode !== null) return;
    const gone = new Promise((r) => child.once('exit', r));
    child.kill('SIGINT');
    const force = setTimeout(() => child.kill('SIGKILL'), 8_000);
    await gone;
    clearTimeout(force);
  }

  dispose() {
    rmSync(this.workspace, { recursive: true, force: true });
    rmSync(this.home, { recursive: true, force: true });
  }

  /** Delete a project from under the running server, as another program might. */
  remove(slug: string) {
    rmSync(path.join(this.workspace, slug), { recursive: true, force: true });
  }

  /** Write the position-coded products of e2e/cube.py into a project. */
  cubes(slug: string) {
    const done = spawnSync(PYTHON, ['studio/e2e/cube.py', path.join(this.workspace, slug)], {
      cwd: ROOT,
      encoding: 'utf8',
    });
    if (done.status !== 0) throw new Error(done.stderr);
  }

  /** Write a synthetic cube into a project (studio/scripts/make_sample_products.py). */
  sample(slug: string, name = 'demo', rows = 256, cols = 320, bands = 60) {
    const done = spawnSync(
      PYTHON,
      [
        'studio/scripts/make_sample_products.py',
        path.join(this.workspace, slug),
        ...['--name', name, '--rows', `${rows}`, '--cols', `${cols}`, '--bands', `${bands}`],
      ],
      { cwd: ROOT, encoding: 'utf8' },
    );
    if (done.status !== 0) throw new Error(done.stderr);
  }
}

export const test = base.extend<object, { server: Server }>({
  server: [
    async ({}, use) => {
      const server = new Server(await freePort());
      await server.start();
      await use(server);
      await server.stop();
      server.dispose();
    },
    { scope: 'worker', timeout: 180_000 },
  ],
  baseURL: async ({ server }, use) => use(server.url),
});

/** The theme button goes round: system, light, dark. */
/** The Look page picks three pixels by itself; waits for them, then takes them away. */
export async function clearStartPins(page: Page) {
  await expect(page.locator('.look-pins tr')).toHaveCount(3);
  await page.getByRole('button', { name: 'Clear' }).click();
  await expect(page.locator('.look-pins tr')).toHaveCount(0);
}
/** Layers, bands, contrast and the other pictures are behind "Display". */
export const openDisplay = (page: Page) => page.getByRole('button', { name: 'Display' }).click();
export const nextTheme = (page: Page) => page.getByRole('button', { name: /^Theme:/ }).click();

export const shot = (page: Page, name: string) =>
  page.screenshot({ path: path.join(SHOTS, `${name}.png`) });

export async function createProject(request: APIRequestContext, slug: string, name = slug) {
  const response = await request.post('/api/v1/projects', { data: { slug, name } });
  expect(response.status()).toBe(201);
}

export async function saveExample(
  request: APIRequestContext,
  slug: string,
  kind: string,
  name: string,
  as = name,
) {
  const example = await (await request.get(`/api/v1/examples/${kind}/${name}`)).json();
  const response = await request.put(`/api/v1/projects/${slug}/documents/${kind}/${as}`, {
    data: { content: example.text, author: 'test' },
  });
  expect(response.ok()).toBe(true);
}

/** Put the cursor at the end of the editor line holding `text`. */
export async function endOfLine(page: Page, text: string) {
  await page.locator('.cm-line', { hasText: text }).first().click();
  await page.keyboard.press('End');
}

/** How far each value cell's middle is from its column header's, at most; and any overlap. */
export async function alignment(page: Page) {
  return page.locator('.look-table').evaluate((table) => {
    const box = (e: Element) => e.getBoundingClientRect();
    const middle = (e: Element) => box(e).left + box(e).width / 2;
    const heads = [...table.querySelectorAll('thead th')];
    let worst = 0;
    let overflow = 0;
    // Value cells partly under the held columns or past the frame: a number cut short.
    let cut = 0;
    const frame = table.parentElement!.getBoundingClientRect();
    const from = heads.length ? box(heads[0]!).right : frame.left;
    const to = heads.length ? box(heads.at(-1)!).left : frame.right;
    for (const row of table.querySelectorAll('tbody tr')) {
      const cells = [...row.children];
      for (let i = 1; i < cells.length - 1; i += 1) {
        worst = Math.max(worst, Math.abs(middle(cells[i]!) - middle(heads[i]!)));
        // Text wider than its cell would run into its neighbour.
        overflow = Math.max(overflow, cells[i]!.scrollWidth - cells[i]!.clientWidth);
        const cell = box(cells[i]!);
        if (cell.left < to - 1 && cell.right > to + 1) cut += 1;
        if (cell.left < from - 1 && cell.right > from + 1) cut += 1;
      }
    }
    return { columns: heads.length - 2, worst, overflow, cut };
  });
}
