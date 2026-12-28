/** WP-2.18c on real pictures: two suns and two heights of the car park, their names, the pixels
 * kept by ground position, and the plain words. Needs Mitsuba and the OpenSpecLib release. */
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import path from 'node:path';

import { createExample, served } from './simulate-helpers';
import { expect, shot, test } from './server';

const ROOT = path.resolve(import.meta.dirname, '../..');
const RELEASE = process.env['ORSS_OPENSPECLIB_DIR'] ?? path.join(ROOT, 'data/openspeclib/v0.3.0');
const CAN_RENDER =
  spawnSync(path.join(ROOT, '.venv/bin/python'), ['-c', 'import mitsuba']).status === 0 &&
  existsSync(RELEASE);

test('results that differ in sun and height are named, kept and compared', async ({ page }) => {
  test.skip(!CAN_RENDER, 'needs Mitsuba and the OpenSpecLib release');
  test.setTimeout(600_000);
  const server = await served({ ORSS_OPENSPECLIB_DIR: RELEASE });
  try {
    const slug = await createExample(page.request, server.url);
    const api = `${server.url}/api/v1/projects/${slug}`;
    const runs = `${api}/documents/run`;
    const made = await (await page.request.get(`${runs}/car_park_demo`)).json();
    const base = (made.text as string).replace('view_zenith_deg: 10', 'view_zenith_deg: 0');
    const variants = {
      car_park_demo: base,
      evening: base.replace('T10:30:00Z', 'T17:30:00Z'),
      high: base.replace('sensor_altitude_m: 180', 'sensor_altitude_m: 250'),
    };
    for (const [name, content] of Object.entries(variants)) {
      const saved = await page.request.put(`${runs}/${name}`, {
        data: {
          content,
          author: 'test',
          ...(name === 'car_park_demo' ? { base_revision: made.revision.revision_id } : {}),
        },
      });
      expect(saved.ok(), await saved.text()).toBe(true);
      const job = await page.request.post(`${api}/jobs`, {
        data: { operation: 'render.run', parameters: { preview: true }, run_name: name },
      });
      expect(job.status()).toBe(202);
      const { job_id } = await job.json();
      await expect
        .poll(
          async () =>
            (await (await page.request.get(`${server.url}/api/v1/jobs/${job_id}`)).json()).state,
          { timeout: 300_000 },
        )
        .toBe('succeeded');
    }

    // Names say what differs, and no two read the same.
    await page.goto(`${server.url}/p/${slug}/runs`);
    const names = page.locator('.simulate-runs .simulate-name');
    await expect(names).toHaveCount(3);
    await expect.poll(async () => (await names.allTextContents()).join(' ')).toMatch(/sun \d+°/);
    const said = await names.allTextContents();
    expect(new Set(said).size).toBe(3);
    await expect(page.locator('.simulate-runs time').first()).toHaveText(/ago|now/);
    await shot(page, '85-history-names');
    await page.getByRole('button', { name: /This run/ }).click();
    const about = page.getByRole('group', { name: 'This run' });
    await expect(about.getByText('Sensor')).toBeVisible();
    await expect(about.getByText('Operation')).not.toBeVisible();
    await shot(page, '86-this-run');
    await about.getByText('Technical details').click();
    await expect(about.getByText('render.run')).toBeVisible();
    await page.keyboard.press('Escape');

    const listed = await (await page.request.get(`${api}/products`)).json();
    const products = listed.products as { product_id: string; time_utc: string; path: string }[];
    expect(products).toHaveLength(3);
    const [noon, evening, high] = ['T10:30', 'T17:30', ''].map((time, i) => {
      const all = products.filter((p) => p.time_utc.includes(time));
      return (i === 2 ? products.at(0)! : all.at(-1)!).product_id;
    });
    expect(high).toBeTruthy();

    // The same pixels on the ground after a change of picture, and the chart's quantity.
    await page.goto(`${server.url}/p/${slug}/images/${noon}`);
    const pins = page.locator('.look-pins tr');
    await expect(pins).toHaveCount(3);
    await page.getByRole('radio', { name: 'Radiance' }).check();
    const before = await pins.locator('.ui-sr').allTextContents();
    await page.getByRole('button', { name: 'Display' }).click();
    const picker = page.getByRole('combobox', { name: 'Picture' });
    expect(new Set(await picker.locator('option').allTextContents()).size).toBe(3);
    await picker.selectOption(evening!);
    await expect(page).toHaveURL(new RegExp(evening!));
    await expect(pins).toHaveCount(3);
    expect(await pins.locator('.ui-sr').allTextContents()).toEqual(before);
    await expect(page.getByRole('radio', { name: 'Radiance' })).toBeChecked();
    await expect(page.getByText('Rendering…')).toHaveCount(0, { timeout: 60_000 });
    await shot(page, '87-look-kept');

    // Caveats in plain words; codes and paths behind "Technical details".
    await page.getByRole('button', { name: /caveats?, worst/ }).click();
    const caveats = page.getByRole('group', { name: 'Caveats' });
    await expect(caveats).toBeVisible();
    // One note is open at a time: each is opened and read, its technical part left closed.
    const notes = caveats.locator('details:not(.technical) > summary');
    expect(await notes.count()).toBeGreaterThan(5);
    for (const note of await notes.all()) {
      await note.click();
      expect(await caveats.innerText()).not.toMatch(/\[[a-z_]+\]|run:\/|illustrative_|gap_fills/);
    }
    await shot(page, '88-caveats');
    await page.keyboard.press('Escape');

    await page.goto(`${server.url}/p/${slug}/images/${noon}?with=${evening}`);
    await expect(page.getByRole('heading', { name: 'Compare' })).toBeVisible();
    await expect(page.locator('.compare .chart g[data-curve]')).toHaveCount(6);
    await expect(page.getByRole('status').filter({ hasText: 'not linked' })).toHaveCount(0);
    await expect(page.getByText('Rendering…')).toHaveCount(0, { timeout: 60_000 });
    await shot(page, '89-compare-suns');
  } finally {
    await server.stop();
    server.dispose();
  }
});

test('a tilted drone at two heights and a satellite are not linked by pixel number', async ({
  page,
}) => {
  test.skip(!CAN_RENDER, 'needs Mitsuba and the OpenSpecLib release');
  test.setTimeout(600_000);
  const server = await served({ ORSS_OPENSPECLIB_DIR: RELEASE });
  try {
    const slug = await createExample(page.request, server.url);
    const api = `${server.url}/api/v1/projects/${slug}`;
    const runs = `${api}/documents/run`;
    const made = await (await page.request.get(`${runs}/car_park_demo`)).json();
    const tilted = made.text as string;
    const variants = {
      low: tilted.replace('sensor_altitude_m: 180', 'sensor_altitude_m: 90'),
      orbit: tilted
        .replace('{path: sensors/uav_multispectral.yaml}', '{preset: sentinel2a_msi}')
        .replace(/ +sensor_altitude_m: 180\n/, '')
        .replace('view_zenith_deg: 10', 'view_zenith_deg: 0'),
      high: tilted,
    };
    const made_by: Record<string, string> = {};
    for (const [name, content] of Object.entries(variants)) {
      const target = name === 'high' ? 'car_park_demo' : name;
      if (name !== 'high') {
        const saved = await page.request.put(`${runs}/${target}`, {
          data: { content, author: 'test' },
        });
        expect(saved.ok(), await saved.text()).toBe(true);
      }
      const job = await page.request.post(`${api}/jobs`, {
        data: { operation: 'render.run', parameters: { preview: true }, run_name: target },
      });
      expect(job.status(), await job.text()).toBe(202);
      const { job_id } = await job.json();
      await expect
        .poll(
          async () =>
            (await (await page.request.get(`${server.url}/api/v1/jobs/${job_id}`)).json()).state,
          { timeout: 300_000 },
        )
        .toBe('succeeded');
      const done = await (await page.request.get(`${server.url}/api/v1/jobs/${job_id}`)).json();
      const { products } = await (await page.request.get(`${api}/products`)).json();
      made_by[name] = (products as { product_id: string; path: string }[]).find((p) =>
        p.path.startsWith(`${done.output_path}/`),
      )!.product_id;
    }

    for (const [other, shot_name] of [
      ['low', 'review-heights'],
      ['orbit', 'review-satellite'],
    ] as const) {
      await page.goto(`${server.url}/p/${slug}/images/${made_by['high']}?with=${made_by[other]}`);
      await expect(page.locator('.compare-note')).toHaveText('Not linked: ground position unknown');
      await expect(page.locator('.compare .chart g[data-curve]')).toHaveCount(3);
      await expect(page.getByText('Rendering…')).toHaveCount(0, { timeout: 60_000 });
      await page.getByRole('figure', { name: 'Picture B' }).locator('canvas').click();
      await expect(page.locator('.compare .chart g[data-curve]')).toHaveCount(4);
      await shot(page, shot_name);
      await page.setViewportSize({ width: 390, height: 844 });
      await shot(page, `${shot_name}-390`);
      await page.setViewportSize({ width: 1440, height: 900 });
    }
    const options = page.getByRole('figure', { name: 'Picture B' }).locator('option');
    await expect(options.filter({ hasText: '90 m' })).toHaveCount(1);
  } finally {
    await server.stop();
    server.dispose();
  }
});
