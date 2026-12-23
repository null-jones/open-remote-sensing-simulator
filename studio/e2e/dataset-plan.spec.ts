/** WP-2.4g3: what the plan of a set knows, opened by its addresses against a real `orss serve`.
 * The journey that renders needs the renderer, the asset library (ORSS_ASSET_LIBRARY) and the
 * OpenSpecLib release. Getting missing data is shown with a stand-in server by
 * tests/api/test_dataset_plan.py: this server would download the real data. */
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

import type { APIRequestContext } from '@playwright/test';

import { createProject, expect, freePort, Server, shot, test } from './server';

const ROOT = path.resolve(import.meta.dirname, '../..');
const RELEASE = process.env['ORSS_OPENSPECLIB_DIR'] ?? path.join(ROOT, 'data/openspeclib/v0.3.0');
const LIBRARY = process.env['ORSS_ASSET_LIBRARY'] ?? '';
const CAN_RENDER =
  existsSync(RELEASE) &&
  existsSync(LIBRARY) &&
  spawnSync(path.join(ROOT, '.venv/bin/python'), ['-c', 'import mitsuba']).status === 0;
const api = '/api/v1';
const LONG = 900_000;

async function get(request: APIRequestContext, url: string) {
  return (await request.get(`${api}${url}`)).json();
}

async function make(request: APIRequestContext, slug: string, patch: object) {
  await createProject(request, slug);
  await request.post(`${api}/projects/${slug}/datasets`, {
    data: { kind: 'car-parks', name: 'cars' },
  });
  await change(request, slug, patch);
}

async function change(request: APIRequestContext, slug: string, patch: object) {
  const changed = await request.patch(`${api}/projects/${slug}/documents/dataset/cars`, {
    data: { patch, patch_format: 'merge_patch', base_revision: null },
  });
  expect(changed.ok(), await changed.text()).toBe(true);
}

async function vehicles(request: APIRequestContext, slug: string, id = 'vehicle') {
  const found = await get(request, `/projects/${slug}/datasets/cars/objects`);
  return found.classes.find((item: { id: string }) => item.id === id);
}

test('WP-2.4g3.3 twenty images are marked few, and the number proposed is not', async ({
  page,
  request,
}) => {
  test.setTimeout(LONG);
  await make(request, 'few', { count: 20 });
  const found = await vehicles(request, 'few');
  expect(found.few).toBe('test');
  await page.goto(`${api}/projects/few/datasets/cars/objects`);
  await shot(page, 'wp24g3-3-few');
  await change(request, 'few', { count: found.images_needed });
  expect((await vehicles(request, 'few')).few).toBeNull();
  await page.reload();
  await shot(page, 'wp24g3-3-proposed');
});

test('WP-2.4g3.4 without spectra the plan names them', async ({ page, playwright }) => {
  // every data variable is empty (NO_DATA), and the data folder is a fresh one
  const home = mkdtempSync(path.join(tmpdir(), 'orss-e2e-home-'));
  const server = new Server(await freePort(), {
    HOME: home,
    XDG_DATA_HOME: path.join(home, 'data'),
  });
  await server.start();
  const request = await playwright.request.newContext({ baseURL: server.url });
  try {
    await make(request, 'bare', { count: 4 });
    const plan = await get(request, '/projects/bare/datasets/cars/plan');
    expect(plan.needs.filter((need: { required: boolean }) => need.required)).not.toEqual([]);
    expect(plan.next_step).toContain('missing data');
    await page.goto(`${server.url}${api}/projects/bare/datasets/cars/plan`);
    await shot(page, 'wp24g3-4-needs');
  } finally {
    await request.dispose();
    await server.stop();
    server.dispose();
    rmSync(home, { recursive: true, force: true });
  }
});

test('WP-2.4g3.1 and .2: the time measured here holds the rest, the forecast the labels', async ({
  page,
  playwright,
}) => {
  test.skip(!CAN_RENDER, 'needs the renderer, the asset library and the release');
  test.setTimeout(3 * LONG);
  const caches = mkdtempSync(path.join(tmpdir(), 'orss-e2e-caches-'));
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
    },
    false,
  );
  await server.start();
  const request = await playwright.request.newContext({ baseURL: server.url });
  try {
    await make(request, 'timed', { count: 12, sensor: { chip_px: 64 } });
    // every vehicle of a car park is a `vehicle` or a `truck`
    const said = [await vehicles(request, 'timed'), await vehicles(request, 'timed', 'truck')]
      .flatMap((forecast) => Object.values(forecast.objects as Record<string, number>))
      .reduce((a, b) => a + b);
    const accepted = await request.post(`${api}/projects/timed/jobs`, {
      data: { operation: 'dataset.build', parameters: { dataset: 'cars' } },
    });
    const first = (await accepted.json()).job_id as string;
    await expect
      .poll(async () => (await get(request, `/jobs/${first}/dataset/chips`)).chip_ids.length, {
        timeout: LONG,
      })
      .toBeGreaterThanOrEqual(4);
    await request.post(`${api}/jobs/${first}/cancel`);
    await expect
      .poll(async () => (await get(request, `/jobs/${first}`)).state, { timeout: LONG })
      .toBe('cancelled');
    const plan = await get(request, '/projects/timed/datasets/cars/plan');
    expect(plan.time.measured_here).toBe(true);
    await page.goto(`${server.url}${api}/projects/timed/datasets/cars/plan`);
    await shot(page, 'wp24g3-1-measured-here');
    const resumed = (
      await (await request.post(`${api}/jobs/${first}/dataset/resume`, { data: {} })).json()
    ).job_id as string;
    await expect
      .poll(async () => (await get(request, `/jobs/${resumed}`)).state, { timeout: LONG })
      .toBe('succeeded');
    const chips = (await get(request, `/jobs/${resumed}/dataset/chips`)).chips;
    const taken = chips
      .filter((chip: { state: string }) => chip.state === 'made')
      .reduce((sum: number, chip: { seconds: number }) => sum + chip.seconds, 0);
    const seconds = chips.map(
      (chip: { state: string; recipe: string; seconds: number }) =>
        `${chip.state} ${chip.recipe} ${chip.seconds}`,
    );
    const said_time = `${JSON.stringify(plan.time)} ${JSON.stringify(seconds)}`;
    console.log(said_time);
    expect(taken, said_time).toBeGreaterThanOrEqual(plan.time.low_s);
    expect(taken, said_time).toBeLessThanOrEqual(plan.time.high_s);

    const folder = path.join(
      server.workspace,
      'timed',
      (await get(request, `/jobs/${resumed}`)).output_path,
      'dataset/chips',
    );
    let labelled = 0;
    for (const chip of readdirSync(folder)) {
      const found = JSON.parse(readFileSync(path.join(folder, chip, 'annotations.json'), 'utf8'));
      labelled += found.annotations.filter(
        (a: { inside_fraction: number }) => a.inside_fraction >= 0.5,
      ).length;
    }
    expect(Math.abs(said - labelled), `${said} said, ${labelled} labelled`).toBeLessThanOrEqual(
      Math.max(2, 0.1 * labelled),
    );
    await page.goto(`${server.url}${api}/jobs/${resumed}/dataset/contact-sheet.png`);
    await shot(page, 'wp24g3-2-labelled');
  } finally {
    await request.dispose();
    await server.stop();
    server.dispose();
    rmSync(caches, { recursive: true, force: true });
  }
});
