// WP-2.4c after review: full quality from Simulate, and what the page says when something is not
// there. The journeys with a picture need Mitsuba and the OpenSpecLib release, as CI has not.
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import path from 'node:path';

import type { Page } from '@playwright/test';

import { createExample, FULL_RUN, served } from './simulate-helpers';
import { createProject, expect, shot, test } from './server';

const bar = (page: Page) => page.locator('.simulate-bar');
const stageArea = (page: Page) => page.locator('.simulate-stage');
const picture = (page: Page) => page.locator('.simulate-picture canvas');
const full = (page: Page) => bar(page).getByRole('button', { name: /^Full quality/ });
const look = (page: Page) => bar(page).getByRole('link', { name: 'Look' });
const runs = (page: Page) => page.getByRole('navigation', { name: 'Earlier runs' });

const ROOT = path.resolve(import.meta.dirname, '../..');
const RELEASE = process.env['ORSS_OPENSPECLIB_DIR'] ?? path.join(ROOT, 'data/openspeclib/v0.3.0');
const CAN_RENDER =
  spawnSync(path.join(ROOT, '.venv/bin/python'), ['-c', 'import mitsuba']).status === 0 &&
  existsSync(RELEASE);

/** Starts a quick run of the car park and opens it, finished. */
async function quickRun(page: Page, url: string, slug: string) {
  const made = await page.request.post(`${url}/api/v1/projects/${slug}/jobs`, {
    data: { ...FULL_RUN, parameters: { preview: true } },
  });
  const { job_id } = (await made.json()) as { job_id: string };
  await page.goto(`${url}/p/${slug}/runs/${job_id}`);
  await expect(picture(page)).toHaveAttribute('data-version', 'final', { timeout: 400_000 });
  return job_id;
}

test('full quality: beside a quick picture, main once it was looked at, and it runs', async ({
  page,
}) => {
  test.skip(!CAN_RENDER, 'needs Mitsuba and the OpenSpecLib release');
  test.setTimeout(900_000);
  const server = await served({ ORSS_OPENSPECLIB_DIR: RELEASE });
  try {
    const slug = await createExample(page.request, server.url);
    const quick = await quickRun(page, server.url, slug);
    await expect(stageArea(page).getByText('Quick')).toBeVisible();
    await expect(full(page)).toContainText(/1280 × 960 · (about )?[\d.]+( to [\d.]+)? (s|min|h)/);
    // Not looked at yet: Look is the one main button.
    await expect(look(page)).toHaveAttribute('data-kind', 'main');
    await expect(full(page)).toHaveAttribute('data-kind', 'plain');
    await shot(page, '90-simulate-full-offered');

    await look(page).click();
    await expect(page).toHaveURL(/\/images\//);
    // Looked at once the picture itself is on the screen, which comes after its canvas.
    await expect(page.getByTestId('stretch')).toContainText('as quicklook.png', {
      timeout: 120_000,
    });
    await page.goBack();
    await expect(full(page)).toHaveAttribute('data-kind', 'main');
    await expect(look(page)).toHaveAttribute('data-kind', 'plain');
    await shot(page, '91-simulate-full-main');

    await page.setViewportSize({ width: 1024, height: 768 });
    await expect(picture(page)).toBeInViewport({ ratio: 1 });
    await expect(full(page)).toBeInViewport({ ratio: 1 });
    await expect(look(page)).toBeInViewport({ ratio: 1 });
    await shot(page, '91b-simulate-full-1024');

    await page.setViewportSize({ width: 390, height: 844 });
    await expect(picture(page)).toBeInViewport({ ratio: 1 });
    await expect(full(page)).toBeInViewport({ ratio: 1 });
    await expect(look(page)).toBeInViewport({ ratio: 1 });
    await shot(page, '92-simulate-full-phone');
    await page.setViewportSize({ width: 1440, height: 900 });

    // By keyboard: a full run is really submitted, and shown.
    await full(page).focus();
    await page.keyboard.press('Enter');
    await expect(page).toHaveURL(new RegExp(`/p/${slug}/runs/(?!${quick})[^/]+$`));
    const full_run = page.url().split('/').at(-1)!;
    await expect(picture(page)).toHaveAttribute('aria-label', 'Picture so far', {
      timeout: 300_000,
    });
    // It is a full run that was submitted: the whole camera, not the quick one.
    const preview = `${server.url}/api/v1/projects/${slug}/jobs/${full_run}/preview`;
    expect(await (await page.request.get(preview)).json()).toMatchObject({
      live: { quick: false, image_width: 1280, image_height: 960 },
    });
    await expect(stageArea(page).getByText('Quick')).toHaveCount(0);
    await shot(page, '93-simulate-full-running');
    await page.getByRole('button', { name: 'Stop' }).click();
    await expect(bar(page)).toContainText('Stopped');
  } finally {
    await server.stop();
    server.dispose();
  }
});

test('full quality that cannot run is off, and says why', async ({ page }) => {
  test.skip(!CAN_RENDER, 'needs Mitsuba and the OpenSpecLib release');
  test.setTimeout(900_000);
  const server = await served({ ORSS_OPENSPECLIB_DIR: RELEASE, ORSS_MEMORY_BUDGET_GB: '9' });
  try {
    const slug = await createExample(page.request, server.url);
    const job_id = await quickRun(page, server.url, slug);
    // The camera is made far larger afterwards: a quick run of it still fits (6 to 8 GB, by the
    // machine's memory), a full one does not (10 GB or more).
    const url = `${server.url}/api/v1/projects/${slug}/documents/sensor/uav_multispectral`;
    const sensor = (await (await page.request.get(url)).json()) as {
      text: string;
      revision: { revision_id: string };
    };
    const content = sensor.text
      .replace('columns: 1280', 'columns: 16000')
      .replace('rows: 960', 'rows: 16000');
    expect(content).not.toBe(sensor.text);
    const saved = await page.request.put(url, {
      data: { content, author: 'test', base_revision: sensor.revision.revision_id },
    });
    expect(saved.ok()).toBe(true);

    await page.goto(`${server.url}/p/${slug}/runs/${job_id}`);
    await expect(full(page)).toHaveAttribute('aria-disabled', 'true', { timeout: 120_000 });
    await expect(look(page)).toHaveAttribute('data-kind', 'main');
    let posted = 0;
    page.on('request', (r) => r.method() === 'POST' && r.url().endsWith('/jobs') && (posted += 1));
    await full(page).focus();
    await page.keyboard.press('Enter');
    await bar(page).getByRole('button', { name: 'About Full quality' }).click();
    await expect(page.getByRole('group', { name: 'Full quality', exact: true })).toContainText(
      /memory|disk/i,
    );
    expect(posted).toBe(0);
    await shot(page, '94-simulate-full-refused');
  } finally {
    await server.stop();
    server.dispose();
  }
});

test('a live picture that stops is taken away, with its figures', async ({ page }) => {
  test.skip(!CAN_RENDER, 'needs Mitsuba and the OpenSpecLib release');
  test.setTimeout(900_000);
  const server = await served({ ORSS_OPENSPECLIB_DIR: RELEASE });
  try {
    const slug = await createExample(page.request, server.url);
    const made = await page.request.post(`${server.url}/api/v1/projects/${slug}/jobs`, {
      data: FULL_RUN,
    });
    const { job_id } = (await made.json()) as { job_id: string };
    await page.goto(`${server.url}/p/${slug}/runs/${job_id}`);
    await expect(bar(page)).toContainText('Light paths', { timeout: 300_000 });
    // The next picture cannot be written: a folder stands where the file goes.
    const file = path.join(server.workspace, '.orss-jobs', job_id, 'preview.png');
    rmSync(file);
    mkdirSync(file);
    writeFileSync(path.join(file, 'kept'), '');
    await expect(stageArea(page)).toContainText('The live picture stopped.', { timeout: 120_000 });
    await expect(picture(page)).toHaveCount(0);
    await expect(bar(page)).not.toContainText(/Light paths|Noise|left/);
    await expect(bar(page)).toContainText('Simulating');
    await shot(page, '95-simulate-live-lost');
    await page.getByRole('button', { name: 'Stop' }).click();
    await expect(bar(page)).toContainText('Stopped');
  } finally {
    await server.stop();
    server.dispose();
  }
});

test('Look is there at once, and a list of pictures that fails says so', async ({ page }) => {
  test.skip(!CAN_RENDER, 'needs Mitsuba and the OpenSpecLib release');
  test.setTimeout(900_000);
  const server = await served({ ORSS_OPENSPECLIB_DIR: RELEASE });
  try {
    const slug = await createExample(page.request, server.url);
    const failing = `**/api/v1/projects/${slug}/products?*`;
    await page.route(failing, (route) =>
      route.fulfill({ status: 500, contentType: 'application/json', body: '{}' }),
    );
    const job_id = await quickRun(page, server.url, slug);
    await expect(look(page)).toHaveAttribute('href', new RegExp(`/images/${job_id}~product.zarr$`));
    await expect(bar(page)).toContainText('The list of pictures could not be read.');
    await shot(page, '96-simulate-list-failed');
    await page.unroute(failing);
    await bar(page).getByRole('button', { name: 'Try again' }).click();
    await expect(bar(page)).not.toContainText('could not be read');
  } finally {
    await server.stop();
    server.dispose();
  }
});

test('a run is gone only if the server says so', async ({ page, request }) => {
  await createProject(request, 'where');
  const wanted = '**/api/v1/jobs/nothing-there';
  await page.route(wanted, (route) =>
    route.fulfill({ status: 500, contentType: 'application/json', body: '{}' }),
  );
  await page.goto('/p/where/runs/nothing-there');
  await expect(stageArea(page)).toContainText('The server had a problem.');
  await expect(stageArea(page)).not.toContainText('no longer there');
  await shot(page, '97-simulate-server-problem');
  await page.unroute(wanted);
  await stageArea(page).getByRole('button', { name: 'Try again' }).click();
  await expect(stageArea(page)).toContainText('That run is no longer there.');
});

test('a server problem keeps what was last known on screen', async ({ page, request }) => {
  await createProject(request, 'kept');
  const made = await request.post('/api/v1/projects/kept/jobs', {
    data: { operation: 'test.sleep_count', parameters: { steps: 600, step_interval_s: 0.1 } },
  });
  const { job_id } = (await made.json()) as { job_id: string };
  await page.goto('/p/kept/runs');
  await expect(bar(page)).toContainText('Simulating');
  const list = '**/api/v1/projects/kept/jobs?*';
  await page.route(list, (route) =>
    route.fulfill({ status: 500, contentType: 'application/json', body: '{}' }),
  );
  await expect(bar(page)).toContainText('The server had a problem.', { timeout: 60_000 });
  await expect(bar(page)).toContainText('Simulating');
  await page.unroute(list);
  await bar(page).getByRole('button', { name: 'Try again' }).click();
  await expect(bar(page)).not.toContainText('The server had a problem.');
  await request.post(`/api/v1/jobs/${job_id}/cancel`);
});

test('the strip shows the chosen run, at one height, and says where it ends', async ({
  page,
  request,
}) => {
  await createProject(request, 'long-strip');
  const ids: string[] = [];
  for (let i = 0; i < 14; i += 1) {
    const made = await request.post('/api/v1/projects/long-strip/jobs', {
      data: { operation: 'test.sleep_count', parameters: { steps: 1, step_interval_s: 0 } },
    });
    ids.push(((await made.json()) as { job_id: string }).job_id);
  }
  await expect
    .poll(async () => {
      const all = await (await request.get('/api/v1/projects/long-strip/jobs')).json();
      return (all as { jobs: { state: string }[] }).jobs.filter((j) => j.state === 'succeeded')
        .length;
    })
    .toBe(14);
  // As if the server had older runs than it lists.
  await page.route('**/api/v1/projects/long-strip/jobs?*', async (route) => {
    const response = await route.fetch();
    await route.fulfill({ response, json: { ...(await response.json()), next_cursor: 'more' } });
  });
  await page.setViewportSize({ width: 800, height: 700 });
  await page.goto(`/p/long-strip/runs/${ids[0]}`);
  const items = runs(page).getByRole('link');
  await expect(items).toHaveCount(14);
  await expect(items.last()).toHaveAttribute('aria-current', 'page');
  await expect(items.last()).toBeInViewport({ ratio: 1 });
  const heights = await items.evaluateAll((all) =>
    all.map((a) => Math.round(a.getBoundingClientRect().height)),
  );
  expect(new Set(heights).size).toBe(1);
  await expect(runs(page)).toContainText('Newest 14 only');
});

test('the whole way: Set up, quick with its live picture, Look, back, Full quality first', async ({
  page,
}) => {
  test.skip(!CAN_RENDER, 'needs Mitsuba and the OpenSpecLib release');
  test.setTimeout(900_000);
  const server = await served({ ORSS_OPENSPECLIB_DIR: RELEASE });
  try {
    await page.goto(server.url);
    await page.getByRole('button', { name: 'Car park example' }).click();
    await expect(page.getByRole('radio', { name: /^Quick · / })).toBeChecked();
    await page.getByRole('button', { name: 'Simulate', exact: true }).click();
    // Quick runs have the live picture as well.
    await expect(picture(page)).toHaveAttribute('aria-label', 'Picture so far', {
      timeout: 300_000,
    });
    await shot(page, '98-whole-way-live');
    await expect(picture(page)).toHaveAttribute('data-version', 'final', { timeout: 400_000 });
    await expect(look(page)).toHaveAttribute('data-kind', 'main');
    await expect(full(page)).toHaveAttribute('data-kind', 'plain');
    await look(page).click();
    // Looked at once the picture itself is on the screen.
    await expect(page.getByTestId('stretch')).toContainText('as quicklook.png', {
      timeout: 120_000,
    });
    await shot(page, '98b-whole-way-look');
    await page.goBack();
    await expect(full(page)).toHaveAttribute('data-kind', 'main');
    await expect(look(page)).toHaveAttribute('data-kind', 'plain');
    await shot(page, '98c-whole-way-back');
  } finally {
    await server.stop();
    server.dispose();
  }
});
