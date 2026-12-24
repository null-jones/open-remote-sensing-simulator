/** WP-2.4g2: a build watched, stopped, resumed and finished early, by the addresses alone,
 * against a real `orss serve` that really renders, images of 64 pixels. Needs the renderer,
 * the asset library (ORSS_ASSET_LIBRARY) and the OpenSpecLib release. */
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

import type { APIRequestContext } from '@playwright/test';

import { createProject, expect, freePort, saveExample, Server, shot, test } from './server';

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

async function listed(request: APIRequestContext, job: string): Promise<string[]> {
  return (await get(request, `/jobs/${job}/dataset/chips`)).chip_ids ?? [];
}

async function ends(request: APIRequestContext, job: string, state: string) {
  await expect
    .poll(async () => (await get(request, `/jobs/${job}`)).state, { timeout: LONG })
    .toBe(state);
}

test('WP-2.4g2 a build is seen into, resumed, finished early, one at a time', async ({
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
    await createProject(request, 'g2');
    for (const name of ['one', 'two']) {
      await request.post(`${api}/projects/g2/datasets`, { data: { kind: 'car-parks', name } });
      const patched = await request.patch(`${api}/projects/g2/documents/dataset/${name}`, {
        data: {
          patch: { count: 8, sensor: { chip_px: 64 } },
          patch_format: 'merge_patch',
          base_revision: null,
        },
      });
      expect(patched.ok(), await patched.text()).toBe(true);
    }
    const build = async (name: string) => {
      const accepted = await request.post(`${api}/projects/g2/jobs`, {
        data: { operation: 'dataset.build', parameters: { dataset: name } },
      });
      expect(accepted.status(), await accepted.text()).toBe(202);
      return (await accepted.json()).job_id as string;
    };
    const resume = async (job: string, made_only = false) => {
      const accepted = await request.post(`${api}/jobs/${job}/dataset/resume`, {
        data: { made_only },
      });
      expect(accepted.status(), await accepted.text()).toBe(202);
      return (await accepted.json()).job_id as string;
    };
    const atLeast = (job: string, count: number) =>
      expect
        .poll(async () => (await listed(request, job)).length, { timeout: LONG })
        .toBeGreaterThanOrEqual(count);

    // 1. while it runs, the third image opens with its boxes at its address
    const first = await build('one');
    const second = await build('two');
    await atLeast(first, 3);
    expect((await get(request, `/jobs/${first}`)).state).toBe('running');
    const third = `${server.url}${api}/jobs/${first}/dataset/chips/00002`;
    await page.goto(`${third}/picture.png?layer=objects&size=512`);
    await shot(page, 'wp24g2-1-third-image-while-running');
    const car = (await get(request, `/jobs/${first}/dataset/chips?class=vehicle`)).chip_ids[0];
    await page.goto(
      `${server.url}${api}/jobs/${first}/dataset/chips/${car}/picture.png?layer=objects&size=512`,
    );
    await shot(page, 'wp24g2-1-boxes-while-running');

    // 5. the second build waits; a simulation does not
    await saveExample(request, 'g2', 'scene', 'flat_site');
    await saveExample(request, 'g2', 'run', 'flat_site_sentinel2', 's2');
    const simulation = await request.post(`${api}/projects/g2/jobs`, {
      data: { operation: 'render.run', run_name: 's2', parameters: { preview: true } },
    });
    expect(simulation.status(), await simulation.text()).toBe(202);
    await ends(request, (await simulation.json()).job_id, 'succeeded');
    expect((await get(request, `/jobs/${second}`)).state).toBe('queued');
    await page.goto(`${server.url}${api}/jobs/${second}`);
    await shot(page, 'wp24g2-5-second-build-waits');
    await request.post(`${api}/jobs/${second}/cancel`);

    // 2. a stop and start of the server, a cancel and a killed worker lose none of the list
    const before = await listed(request, first);
    await server.stop();
    await server.start();
    expect((await listed(request, first)).slice(0, before.length)).toEqual(before);
    await request.post(`${api}/jobs/${first}/cancel`);
    await ends(request, first, 'cancelled');
    const cancelled = await listed(request, first);
    expect(cancelled.length).toBeGreaterThanOrEqual(before.length);
    await page.goto(`${server.url}${api}/projects/g2/datasets`);
    await shot(page, 'wp24g2-2-paused-set');

    // 3. resume renders none again, also when the document has changed
    await request.patch(`${api}/projects/g2/documents/dataset/one`, {
      data: { patch: { seed: 99 }, patch_format: 'merge_patch', base_revision: null },
    });
    const resumed = await resume(first);
    await atLeast(resumed, cancelled.length + 1);
    const state = await get(request, `/jobs/${resumed}/dataset/chips`);
    expect(
      state.chips.slice(0, cancelled.length).map((chip: { state: string }) => chip.state),
    ).toEqual(cancelled.map(() => 'reused'));
    await page.goto(`${server.url}${api}/jobs/${resumed}/dataset/chips`);
    await shot(page, 'wp24g2-3-reused');
    const record = path.join(server.workspace, '.orss-jobs', resumed, 'state.json');
    process.kill(JSON.parse(readFileSync(record, 'utf8')).worker_pid, 'SIGKILL');
    await ends(request, resumed, 'failed');
    expect((await listed(request, resumed)).length).toBeGreaterThan(cancelled.length);

    // 4. finish early gives a set that passes `orss dataset check`
    const early = await resume(resumed, true);
    await ends(request, early, 'succeeded');
    const report = await get(request, `/jobs/${early}/dataset`);
    expect(report).toMatchObject({ complete: true, chips: report.wanted });
    const folder = path.join(
      server.workspace,
      'g2',
      (await get(request, `/jobs/${early}`)).output_path,
      'dataset',
    );
    const checked = spawnSync(path.join(ROOT, '.venv/bin/orss'), ['dataset', 'check', folder], {
      encoding: 'utf8',
    });
    expect(checked.status, checked.stdout + checked.stderr).toBe(0);
    await page.goto(`${server.url}${api}/jobs/${early}/dataset/contact-sheet.png`);
    await shot(page, 'wp24g2-4-finished-early');
  } finally {
    await request.dispose();
    await server.stop();
    server.dispose();
    rmSync(caches, { recursive: true, force: true });
  }
});
