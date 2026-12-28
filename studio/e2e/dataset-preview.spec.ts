/** WP-2.4g4: a preview of a set, by its addresses, against a real `orss serve` that really
 * renders, images of 64 pixels. Needs the renderer, the asset library (ORSS_ASSET_LIBRARY) and
 * the OpenSpecLib release. */
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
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

async function boxes(request: APIRequestContext, job: string, chip: string) {
  const detail = await get(request, `/jobs/${job}/dataset/chips/${chip}`);
  return detail.objects_list.map((object: { bbox_px: number[] }) => object.bbox_px);
}

test('WP-2.4g4 a preview shows its first picture early, matches the set, and replaces itself', async ({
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
    await createProject(request, 'g4');
    await request.post(`${api}/projects/g4/datasets`, {
      data: { kind: 'car-parks', name: 'cars' },
    });
    await request.patch(`${api}/projects/g4/documents/dataset/cars`, {
      data: {
        // about 25 m of ground: in fewer there is often no car to compare
        patch: { count: 4, sensor: { chip_px: 192 } },
        patch_format: 'merge_patch',
        base_revision: null,
      },
    });
    const submit = async (operation: string, parameters: object) => {
      const accepted = await request.post(`${api}/projects/g4/jobs`, {
        data: { operation, parameters },
      });
      expect(accepted.status(), await accepted.text()).toBe(202);
      return (await accepted.json()).job_id as string;
    };
    const ids = async (job: string) =>
      (await get(request, `/jobs/${job}/dataset/chips`)).chip_ids as string[];
    const done = (job: string) =>
      expect
        .poll(async () => (await get(request, `/jobs/${job}`)).state, { timeout: LONG })
        .toBe('succeeded');

    const preview = await submit('dataset.preview', { dataset: 'cars' });
    await expect.poll(async () => (await ids(preview)).length, { timeout: LONG }).toBe(1);
    expect((await get(request, `/jobs/${preview}`)).state).toBe('running');
    await page.goto(
      `${server.url}${api}/jobs/${preview}/dataset/chips/00000/picture.png?layer=objects&size=512`,
    );
    await shot(page, 'wp24g4-1-first-while-running');
    await done(preview);
    expect(await ids(preview)).toHaveLength(4);

    const built = await submit('dataset.build', { dataset: 'cars' });
    await done(built);
    let compared = 0;
    for (const chip of await ids(preview)) {
      const [few, full] = [await boxes(request, preview, chip), await boxes(request, built, chip)];
      expect(few.length, chip).toBe(full.length);
      few.forEach((box: number[], i: number) => {
        box.forEach((value, k) => {
          expect(Math.abs(value - full[i][k]), `${chip} box ${i}`).toBeLessThanOrEqual(1);
          compared += 1;
        });
      });
    }
    expect(compared).toBeGreaterThan(0);
    await page.goto(`${server.url}${api}/jobs/${built}/dataset/contact-sheet.png`);
    await shot(page, 'wp24g4-2-full-set');

    const again = await submit('dataset.preview', { dataset: 'cars', images: 1 });
    await done(again);
    expect(existsSync(path.join(server.workspace, 'g4', 'outputs', preview))).toBe(false);
    expect(await ids(preview)).toEqual([]);
    expect(await ids(again)).toEqual(['00000']);
    await page.goto(`${server.url}${api}/projects/g4/datasets`);
    await shot(page, 'wp24g4-3-replaced');
  } finally {
    await request.dispose();
    await server.stop();
    server.dispose();
    rmSync(caches, { recursive: true, force: true });
  }
});
