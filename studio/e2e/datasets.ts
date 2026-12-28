/** What the journeys of a build, and of the fixes to it, share: a real `orss serve` that
 * renders, with the faults of e2e/faults. */
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

import type { Page } from '@playwright/test';

import { expect, freePort, Server, shot, test as base } from './server';

const ROOT = path.resolve(import.meta.dirname, '../..');
const RELEASE = process.env['ORSS_OPENSPECLIB_DIR'] ?? path.join(ROOT, 'data/openspeclib/v0.3.0');
const LIBRARY = process.env['ORSS_ASSET_LIBRARY'] ?? '';
export const CAN_RENDER =
  existsSync(RELEASE) &&
  existsSync(LIBRARY) &&
  spawnSync(path.join(ROOT, '.venv/bin/python'), ['-c', 'import mitsuba']).status === 0;
export const api = '/api/v1';
export const LONG = 600_000;

export type Faulty = Server & {
  faults: string;
  /** The server's record of how long images took, which its time estimates start from. */
  timings: string;
  fault: (name: string, value?: string) => void;
  mend: () => void;
};

export const test = base.extend<object, { real: Faulty }>({
  real: [
    async ({}, use) => {
      const caches = mkdtempSync(path.join(tmpdir(), 'orss-e2e-caches-'));
      const flags = mkdtempSync(path.join(tmpdir(), 'orss-e2e-faults-'));
      const server = new Server(
        await freePort(),
        {
          ORSS_ASSET_LIBRARY: LIBRARY,
          ORSS_OPENSPECLIB_DIR: RELEASE,
          ORSS_PACK_CACHE: path.join(caches, 'pack'),
          ORSS_TABLE_CACHE: path.join(caches, 'table'),
          ORSS_SCENE_CACHE: path.join(caches, 'scene'),
          ORSS_SURFACE_CACHE: path.join(caches, 'surface'),
          ORSS_VIEW_CACHE: path.join(caches, 'view'),
          ORSS_TIMINGS: path.join(caches, 'timings.jsonl'),
          PYTHONPATH: path.join(import.meta.dirname, 'faults'),
          ORSS_E2E_FAULTS: flags,
        },
        false,
      ) as Faulty;
      const names = ['disk', 'render', 'hold'];
      server.faults = flags;
      server.timings = path.join(caches, 'timings.jsonl');
      server.fault = (name, value = '') => writeFileSync(path.join(flags, name), value);
      server.mend = () => names.forEach((n) => rmSync(path.join(flags, n), { force: true }));
      await server.start();
      await use(server);
      server.mend();
      await server.stop();
      server.dispose();
      rmSync(caches, { recursive: true, force: true });
      rmSync(flags, { recursive: true, force: true });
    },
    { scope: 'worker', timeout: 180_000 },
  ],
});

export function watch(page: Page) {
  const problems: string[] = [];
  page.on('console', (m) => m.type() === 'error' && problems.push(m.text()));
  page.on('pageerror', (e) => problems.push(e.message));
  page.on('response', (r) => r.status() >= 400 && problems.push(`${r.status()} ${r.url()}`));
  return problems;
}

/** A project with small sets of these names, and the page at the first one. */
export async function setsOf(page: Page, real: Server, slug: string, names: string[], count = 8) {
  const at = `${real.url}${api}/projects`;
  await page.request.post(at, { data: { slug, name: slug } });
  for (const name of names) {
    await page.request.post(`${at}/${slug}/datasets`, { data: { kind: 'car-parks', name } });
    await resize(page, real, slug, name, count);
  }
}

export async function resize(page: Page, real: Server, slug: string, name: string, count: number) {
  const done = await page.request.patch(
    `${real.url}${api}/projects/${slug}/documents/dataset/${name}`,
    {
      data: {
        // 64 px images of a car park made to fill them hold almost no vehicle: these journeys
        // are about the page, so they keep the car park of the images before the switch
        patch: { count, sensor: { chip_px: 64 }, car_park: { fill_image: false } },
        patch_format: 'merge_patch',
        base_revision: null,
      },
    },
  );
  expect(done.ok(), await done.text()).toBe(true);
}

export const go = (page: Page, real: Server, slug: string, name?: string) =>
  page.goto(`${real.url}/p/${slug}/datasets${name ? `/${name}` : ''}`);

export const button = (page: Page, name: string | RegExp) =>
  page.getByRole('button', { name, exact: typeof name === 'string' });

export const line = (page: Page) => page.locator('.datasets-line-of');
export const made = (page: Page) => page.locator('.datasets-grid [data-state=made]');

/** The words on the page's own part, without numbers, units, names of sets and the frame. */
export const words = (page: Page) =>
  page.locator('#main').evaluate((root) => {
    const found: string[] = [];
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      const element = node.parentElement!;
      if (element.closest('.ui-sr, legend, h2, .datasets-caption, .ui-toasts, dialog')) continue;
      const box = element.getBoundingClientRect();
      if (!box.width || !box.height || getComputedStyle(element).visibility === 'hidden') continue;
      for (const word of (node.textContent ?? '').split(/\s+/))
        if (/^[A-Za-z]{2,}/.test(word) && !/^(MB|GB|cm|min)$/.test(word)) found.push(word);
    }
    return found;
  });

export async function within(page: Page, limit: number, state: string) {
  const said = await words(page);
  console.log(`words ${state}: ${said.length}: ${said.join(' ')}`);
  expect(said.length, said.join(' ')).toBeLessThanOrEqual(limit);
}

/** A picture of the state in both themes, wide and on a phone. */
export async function pictures(page: Page, name: string, phone = true) {
  for (const scheme of ['dark', 'light'] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.waitForTimeout(500); // colours change over a moment
    await shot(page, `wp24g6-${name}-${scheme}`);
  }
  if (phone) {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(500);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      390,
    );
    await shot(page, `wp24g6-${name}-390`);
    await page.setViewportSize({ width: 1440, height: 900 });
  }
  await page.emulateMedia({ colorScheme: 'dark' });
}
