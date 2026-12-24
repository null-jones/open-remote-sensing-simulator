/** WP-2.4g1 and g2: the addresses of the dataset service, opened in a browser against a real
 * `orss serve`. There is no page for them yet. */
import { expect, createProject, shot, test } from './server';

const api = '/api/v1';

test('WP-2.4g1.1 the browser shows the kinds, with a path for every control', async ({
  page,
  request,
}) => {
  await page.goto(`${api}/dataset-kinds`);
  await expect(page.locator('body')).toContainText('"car-parks"');
  await shot(page, 'wp24g1-1-kinds');
  await createProject(request, 'g1a');
  const kinds = await (await request.get(`${api}/dataset-kinds`)).json();
  for (const kind of kinds) {
    const made = await (
      await request.post(`${api}/projects/g1a/datasets`, { data: { kind: kind.id } })
    ).json();
    for (const control of kind.controls) {
      const pair = control.type === 'range' || control.type === 'int_range';
      for (const value of pair
        ? [
            { min: control.min, max: control.min },
            { min: control.max, max: control.max },
            { min: control.min, max: control.max },
          ]
        : [control.min, control.max]) {
        const patched = await request.patch(`${api}/projects/g1a/documents/dataset/${made.name}`, {
          data: {
            patch: [{ op: 'replace', path: control.path, value }],
            patch_format: 'json_patch',
            base_revision: null,
            dry_run: true,
          },
        });
        expect(await patched.json(), `${kind.id} ${control.id}`).toMatchObject({ valid: true });
      }
    }
  }
});

test('WP-2.4g1.2 two sets of one kind get different seeds, and a list with states', async ({
  page,
  request,
}) => {
  await createProject(request, 'g1b');
  for (let i = 0; i < 2; i += 1) {
    await request.post(`${api}/projects/g1b/datasets`, { data: { kind: 'car-parks' } });
  }
  await page.goto(`${api}/projects/g1b/datasets`);
  await expect(page.locator('body')).toContainText('"draft"');
  await shot(page, 'wp24g1-2-list');
  const seeds = [];
  for (const name of ['car-parks', 'car-parks-2']) {
    const found = await request.get(`${api}/projects/g1b/documents/dataset/${name}`);
    seeds.push((await found.json()).data.seed);
  }
  expect(seeds).toEqual([1, 2]);
});

test('WP-2.4g1.3 a copy equals its original but for name and seed', async ({ page, request }) => {
  await createProject(request, 'g1c');
  await request.post(`${api}/projects/g1c/datasets`, { data: { kind: 'car-parks' } });
  await request.post(`${api}/projects/g1c/datasets`, { data: { copy_of: 'car-parks' } });
  const read = async (name: string) =>
    (await (await request.get(`${api}/projects/g1c/documents/dataset/${name}`)).json()).data;
  const [original, copy] = [await read('car-parks'), await read('car-parks-2')];
  expect(copy.seed).not.toBe(original.seed);
  expect({ ...copy, seed: 0 }).toEqual({ ...original, seed: 0 });
  await page.goto(`${api}/projects/g1c/documents/dataset/car-parks-2`);
  await shot(page, 'wp24g1-3-copy');
});
