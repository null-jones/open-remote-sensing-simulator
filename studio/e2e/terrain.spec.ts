/** WP-2.9c c-2: a scene on terrain from an elevation file of the project, seen on the plan. */
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import path from 'node:path';

import { createProject, expect, shot, test } from './server';

const ROOT = path.resolve(import.meta.dirname, '../..');

test('c2: terrain imported over HTTP is on the plan, shaded, contoured and said', async ({
  page,
  request,
  server,
}) => {
  await createProject(request, 'hill');
  const folder = path.join(server.workspace, 'hill');
  const made = spawnSync(
    path.join(ROOT, '.venv/bin/python'),
    [
      '-c',
      'import sys, pathlib; from tests.geo.terrain_dems import write_ramp; ' +
        'write_ramp(pathlib.Path(sys.argv[1]))',
      folder,
    ],
    { cwd: ROOT, encoding: 'utf8' },
  );
  expect(made.status, made.stderr).toBe(0);
  const imported = await request.post('/api/v1/projects/hill/terrain', {
    data: {
      name: 'ramp',
      source: 'dem.tif',
      centre: [45, -30],
      size_m: [400, 300],
      unit: 'm',
      vertical_datum: 'EGM2008',
    },
  });
  expect(imported.ok(), await imported.text()).toBe(true);

  const scene = '/api/v1/projects/hill/documents/scene/ramp';
  const now = await (await request.get(scene)).json();
  const hut =
    'objects:\n  hut:\n    geometry: {type: box, size_m: [20, 12, 5]}\n' +
    '    transform: {translation_m: [40, 20, 2.5]}\n    material: ground\n' +
    '    semantic_class: building\n    instance_id: 1\n';
  const put = async (kind: string, name: string, data: object) => {
    const response = await request.put(`/api/v1/projects/hill/documents/${kind}/${name}`, {
      data: { author: 'test', ...data },
    });
    expect(response.ok(), await response.text()).toBe(true);
  };
  await put('scene', 'ramp', {
    content: now.text + hut,
    base_revision: now.revision.revision_id,
  });
  await put('sensor', 'rgbn', {
    content: readFileSync(path.join(ROOT, 'examples/sensors/aerial_rgbn.yaml'), 'utf8'),
  });
  await put('run', 'view', {
    content:
      'kind: run\nschema_version: 0\nscene: {path: scenes/ramp.yaml}\n' +
      'sensor: {path: sensors/rgbn.yaml}\n' +
      'atmosphere: {preset: midlatitude_summer_clear}\nseed: 1\n',
  });

  await page.goto('/p/hill/documents/run/view');
  const panel = page.getByRole('complementary', { name: 'Run check' });
  const plan = panel.getByRole('img', {
    name: /Plan of the scene from above.*1 objects.*Terrain on the plan, heights above EGM2008/,
  });
  await expect(plan).toBeVisible();
  await expect(plan).toHaveAccessibleName(/Contour lines every [\d.]+ m/);
  await expect
    .poll(() => plan.evaluate((i: HTMLImageElement) => i.naturalWidth))
    .toBeGreaterThan(0);
  await expect(panel.getByRole('list', { name: 'Notes' })).toContainText('m elevation under');
  await expect(panel.getByRole('list', { name: 'Layout problems' })).toContainText(
    'cuts into the ground',
  );
  await plan.scrollIntoViewIfNeeded();
  await shot(page, '80-terrain-plan-dark');
  await page.emulateMedia({ colorScheme: 'light' });
  await shot(page, '81-terrain-plan-light');
});
