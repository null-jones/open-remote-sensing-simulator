/** WP-2.9c c-3: a scene on a made-up hill, in the 3D view of the real server. */
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import path from 'node:path';

import type { APIRequestContext, Page } from '@playwright/test';

import { createProject, expect, shot, test } from './server';

const ROOT = path.resolve(import.meta.dirname, '../..');

// A round hill, 45 m high, and a smaller ridge: posts 0.0002 degrees apart, about 20 m.
const DEM = `
import sys, numpy as np, pathlib
from tests.geo.tiff_writer import GeoTiff
from orss.geo import LocalFrame
at = (np.arange(101) - 50) * 0.0002
lat, lon = np.meshgrid(45.0 - at, -3.0 + at, indexing='ij')
east, north = LocalFrame(45.0, -3.0).to_local(lat, lon)
z = 100 + 45 * np.exp(-((east + 40) ** 2 + (north - 20) ** 2) / 120.0 ** 2) + 0.05 * east
data = GeoTiff(z.astype(np.float32), scale=(0.0002, 0.0002), origin=(-3.01, 45.01),
               raster_type=2).bytes()
folder = pathlib.Path(sys.argv[1]); folder.mkdir(parents=True, exist_ok=True)
(folder / 'dem.tif').write_bytes(data)
import hashlib; print(hashlib.sha256(data).hexdigest())
`;

const scene = (sha: string) => `kind: scene
schema_version: 0
origin: {latitude_deg: 45.0, longitude_deg: -3.0}
sun: {type: angles, solar_zenith_deg: 45, solar_azimuth_deg: 130}
ground:
  type: terrain
  material: grass
  elevation: {path: dem.tif, sha256: '${sha}', vertical_datum: EGM2008, unit: m, credit: made up}
materials:
  grass: {reflectance: 0.25}
  red: {reflectance: {type: tabulated, wavelength_nm: [380, 580, 590, 900], values: [0.05, 0.05, 0.8, 0.8]}}
objects:
  hut:
    geometry: {type: box, size_m: [24, 18, 10]}
    transform: {translation_m: [30, -20, 5]}
    material: red
    semantic_class: building
    instance_id: 1
  house:
    geometry: {type: box, size_m: [20, 14, 8]}
    transform: {translation_m: [-40, -50, 4]}
    seat: plinth
    material: grass
    semantic_class: building
    instance_id: 2
`;

const RUN = `kind: run
schema_version: 0
scene: {path: scenes/hill.yaml}
sensor: {path: sensors/rgbn.yaml}
atmosphere: {preset: midlatitude_summer_clear}
seed: 1
`;

type Vec = [number, number, number];
type Stage = { up(e: number, n: number): number; project(p: Vec): [number, number] };

async function put(request: APIRequestContext, kind: string, name: string, content: string) {
  const response = await request.put(`/api/v1/projects/hill3d/documents/${kind}/${name}`, {
    data: { content, author: 'test' },
  });
  expect(response.ok(), await response.text()).toBe(true);
}

const canvas = (page: Page) => page.getByRole('application');

const up = (page: Page, points: [number, number][]) =>
  canvas(page).evaluate((element, wanted) => {
    const stage = (element as unknown as { orssStage: Stage }).orssStage;
    return wanted.map(([e, n]) => stage.up(e, n));
  }, points);

async function drawn(page: Page) {
  await expect(canvas(page)).toHaveAttribute('data-detail', 'full');
  await expect(page.locator('.view3d-progress')).toHaveCount(0);
  await page.waitForTimeout(300);
}

/** How much of the picture is not one of its two most common colours: a flat plane under one
 * light is nearly all one, hills shade into many. */
const shades = (page: Page) =>
  canvas(page).evaluate((element) => {
    const source = element as HTMLCanvasElement;
    const copy = document.createElement('canvas');
    Object.assign(copy, { width: 160, height: 100 });
    const context = copy.getContext('2d')!;
    context.drawImage(source, 0, 0, 160, 100);
    const data = context.getImageData(0, 0, 160, 100).data;
    const found = new Set<string>();
    for (let i = 0; i < data.length; i += 4)
      // The ground is grey: its red, green and blue agree.
      if (data[i + 3]! > 250 && Math.abs(data[i]! - data[i + 1]!) < 3) found.add(`${data[i + 1]}`);
    return found.size;
  });

test('c3: the hill is in the 3D view, and what stands on it stands on it', async ({
  page,
  request,
  server,
}) => {
  await createProject(request, 'hill3d');
  const folder = path.join(server.workspace, 'hill3d', 'documents', 'scenes');
  const made = spawnSync(path.join(ROOT, '.venv/bin/python'), ['-c', DEM, folder], {
    cwd: ROOT,
    encoding: 'utf8',
  });
  expect(made.status, made.stderr).toBe(0);
  await put(request, 'scene', 'hill', scene(made.stdout.trim()));
  await put(
    request,
    'sensor',
    'rgbn',
    readFileSync(path.join(ROOT, 'examples/sensors/aerial_rgbn.yaml'), 'utf8'),
  );
  await put(request, 'run', 'view', RUN);

  const url = '/api/v1/projects/hill3d/view3d?run=view';
  const info = await (await request.get(url)).json();
  expect(info.terrain.highest_m - info.terrain.lowest_m).toBeGreaterThan(30);

  await page.goto('/p/hill3d/view3d/run/view');
  await drawn(page);
  await shot(page, '3d-terrain-opened');
  // The drawn ground has the relief: the hill top against the ground beside it.
  const [top, away] = await up(page, [
    [-40, 20],
    [80, -60],
  ]);
  expect(top! - away!).toBeGreaterThan(25);

  // The hut's base is the lowest ground under its footprint, as the server places it.
  const hut = info.objects.find((o: { id: string }) => o.id === 'hut');
  const under: [number, number][] = [];
  for (let i = 0; i <= 12; i += 1)
    for (let j = 0; j <= 9; j += 1) under.push([18 + 2 * i, -29 + 2 * j]);
  const lowest = Math.min(...(await up(page, under)));
  expect(Math.abs(lowest - hut.base_m)).toBeLessThan(info.terrain.height_error_m + 0.2);
  expect(Math.abs(hut.base_m)).toBeGreaterThan(2); // not on the flat plane

  // The footprint's outline lies along the ground.
  const gap = await canvas(page).evaluate((element) => {
    const stage = (element as unknown as { orssStage: Record<string, never> }).orssStage;
    const s = stage as unknown as Stage & {
      footprint: { children: { geometry: { getAttribute(n: string): never } }[] };
      info: { origin_m: number[] };
    };
    const points = s.footprint.children[0]!.geometry.getAttribute('position') as unknown as {
      count: number;
      getX(i: number): number;
      getY(i: number): number;
      getZ(i: number): number;
    };
    const [ox, oy, oz] = s.info.origin_m as [number, number, number];
    let worst = 0;
    for (let i = 0; i < points.count; i += 1) {
      const height = s.up(points.getX(i) + ox, oy - points.getZ(i));
      worst = Math.max(worst, Math.abs(points.getY(i) + oz - height));
    }
    return { worst, count: points.count };
  });
  expect(gap.count).toBeGreaterThan(200);
  expect(gap.worst).toBeLessThan(0.05);

  // The hills are seen: the ground shades into many tones.
  expect(await shades(page)).toBeGreaterThan(15);

  // A click on the ground answers with its place, height and all.
  await page.getByRole('button', { name: 'Details', exact: true }).click();
  await page.getByRole('button', { name: 'Top', exact: true }).click();
  await page.waitForTimeout(300);
  const spot = await canvas(page).evaluate((element) => {
    const stage = (element as unknown as { orssStage: Stage }).orssStage;
    const [x, y] = stage.project([-5, -20, stage.up(-5, -20)]);
    const rect = element.getBoundingClientRect();
    return [rect.left + x, rect.top + y] as [number, number];
  });
  await page.mouse.click(...spot);
  const selected = page.getByRole('region', { name: 'Selected' });
  await expect(selected.getByRole('heading')).toHaveText('Ground');
  const [height] = await up(page, [[-5, -20]]);
  const said = await selected.locator('dt:text-is("Place") + dd').innerText();
  expect(Number(said.match(/, (-?[\d.]+) m up/)![1])).toBeCloseTo(height!, 0);
  await page.getByRole('button', { name: '3D', exact: true }).click();
  await page.getByRole('button', { name: 'Details', exact: true }).click();
  await drawn(page);

  for (const [width, high] of [
    [1280, 800],
    [390, 844],
  ] as const) {
    await page.setViewportSize({ width, height: high });
    for (const theme of ['dark', 'light'] as const) {
      await page.emulateMedia({ colorScheme: theme });
      await page.waitForTimeout(500);
      await shot(page, `3d-terrain-${width}-${theme}`);
    }
  }
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.getByRole('button', { name: 'Details', exact: true }).click();
  await page.getByRole('button', { name: 'Sensor', exact: true }).click();
  await page.waitForTimeout(500);
  await shot(page, '3d-terrain-sensor');
});
