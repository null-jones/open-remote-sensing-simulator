// WP-2.4c, Simulate with the live picture: each acceptance point on a real `orss serve`.
// Counting jobs stand in for runs where no picture is needed; the picture is checked on a real
// render (needs Mitsuba and the OpenSpecLib release, as CI has not).
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import path from 'node:path';

import type { APIRequestContext, Page } from '@playwright/test';

import { createExample, FULL_RUN, served } from './simulate-helpers';
import { createProject, expect, freePort, nextTheme, Server, shot, test } from './server';

const bar = (page: Page) => page.locator('.simulate-bar');
const stageArea = (page: Page) => page.locator('.simulate-stage');
const picture = (page: Page) => page.locator('.simulate-picture canvas');
const stop = (page: Page) => page.getByRole('button', { name: 'Stop' });
/** What is announced: the page's one live region. */
const told = (page: Page) => page.locator('.simulate [role="status"].ui-sr');

async function submit(
  request: APIRequestContext,
  slug: string,
  data: object,
): Promise<{ job_id: string }> {
  const made = await request.post(`/api/v1/projects/${slug}/jobs`, { data });
  expect(made.status()).toBe(202);
  return (await made.json()) as { job_id: string };
}
const count = (request: APIRequestContext, slug: string, steps = 600, interval = 0.1) =>
  submit(request, slug, {
    operation: 'test.sleep_count',
    parameters: { steps, step_interval_s: interval },
  });
const state = async (request: APIRequestContext, job: string) =>
  ((await (await request.get(`/api/v1/jobs/${job}`)).json()) as { state: string }).state;
const cancel = (request: APIRequestContext, job: string) =>
  request.post(`/api/v1/jobs/${job}/cancel`);

/** The words the eye reads in the whole window, numbers and units' numbers left out. */
const words = (page: Page) =>
  page.evaluate(() => {
    const found: string[] = [];
    const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    for (let node = walk.nextNode(); node; node = walk.nextNode()) {
      const holder = node.parentElement!;
      const clipped = holder.closest('.ui-sr') || holder.getBoundingClientRect().width <= 1;
      if (clipped || !holder.checkVisibility()) continue;
      found.push(...(node.textContent!.match(/[\p{L}’']{2,}/gu) ?? []));
    }
    return found;
  });

test('no run yet: one sentence and the way to Set up', async ({ page, request }) => {
  await createProject(request, 'none');
  await page.goto('/p/none/runs');
  await expect(stageArea(page)).toHaveText(/^Nothing simulated yet\.\s*Set up$/);
  await expect(bar(page)).toHaveCount(0);
  await shot(page, '70-simulate-none');
  await stageArea(page).getByRole('link', { name: 'Set up' }).click();
  await expect(page).toHaveURL(/\/p\/none\/view3d$/);
});

test('a run is followed: progress, one Stop that answers at once, and what was kept', async ({
  page,
  request,
}) => {
  await createProject(request, 'run-follow');
  const { job_id } = await count(request, 'run-follow');
  await page.goto(`/p/run-follow/runs`);
  const progress = page.getByRole('progressbar', { name: 'Progress' });
  await expect(progress).toBeVisible();
  const first = Number(await progress.getAttribute('aria-valuenow'));
  await expect
    .poll(async () => Number(await progress.getAttribute('aria-valuenow')))
    .toBeGreaterThan(first);
  // No estimate of time, paths or noise is given by this work, so none is shown.
  await expect(bar(page)).not.toContainText(/left|Light paths|Noise/);
  await expect(stageArea(page)).toContainText(/Step \d+ of 600/);
  await expect(told(page)).toHaveText('Simulating');
  expect((await words(page)).length).toBeLessThanOrEqual(30);
  await shot(page, '71-simulate-counting');

  // Held back so that what the page says before the server answers can be seen.
  let release = () => {};
  await page.route('**/cancel', async (route) => {
    await new Promise<void>((r) => (release = r));
    await route.continue();
  });
  await stop(page).focus();
  await page.keyboard.press('Enter');
  await expect(bar(page)).toContainText('Stopping');
  await expect(stop(page)).toHaveAttribute('aria-disabled', 'true');
  await expect(stop(page)).toBeFocused();
  release();
  await expect(stageArea(page)).toContainText('Stopped. Nothing was saved.');
  await expect(stop(page)).toHaveCount(0);
  await expect(told(page)).toHaveText('Stopped');
  // Focus moves to what took Stop's place.
  await expect(bar(page).getByRole('link', { name: 'Set up' })).toBeFocused();
  expect(await state(request, job_id)).toBe('cancelled');
});

test('a queued run says so, with its place', async ({ page, request }) => {
  await createProject(request, 'in-line');
  const jobs = [];
  for (let i = 0; i < 4; i += 1) jobs.push((await count(request, 'in-line')).job_id);
  await page.goto(`/p/in-line/runs/${jobs[3]}`);
  await expect(stageArea(page)).toContainText('Queued, number 2 in line.');
  await expect(bar(page)).toContainText('Queued, number 2 in line');
  await expect(told(page)).toHaveText('Queued');
  await shot(page, '72-simulate-queued');
  await cancel(request, jobs[2]!);
  await expect(stageArea(page)).toContainText('Queued, next in line.');
  // It takes its turn without a reload.
  await cancel(request, jobs[0]!);
  await expect(bar(page)).toContainText('Simulating');
  for (const job of jobs) await cancel(request, job);
});

test('a failure says what went wrong and what to do, with the log behind a mark', async ({
  page,
  request,
}) => {
  await createProject(request, 'run-broken');
  const { job_id } = await submit(request, 'run-broken', {
    operation: 'test.fail',
    parameters: { message: 'the atmosphere table is missing' },
  });
  await page.goto('/p/run-broken/runs');
  const alert = stageArea(page).getByRole('alert');
  await expect(alert).toContainText('The atmosphere table is missing.');
  await expect(alert).toContainText('Change it in Set up and try again.');
  await expect(told(page)).toContainText('Failed. ');
  // The technical id is behind the mark, not on screen.
  await expect(page.getByText(job_id, { exact: true })).toHaveCount(0);
  await shot(page, '73-simulate-failed');
  await bar(page).getByRole('button', { name: 'About This run' }).click();
  await expect(page.getByText(job_id, { exact: true })).not.toBeVisible();
  await page.getByText('Technical details').click();
  await expect(page.getByText(job_id, { exact: true })).toBeVisible();
  await expect(page.getByLabel('Log', { exact: true })).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(page.getByText(job_id, { exact: true })).toHaveCount(0);
  await expect(bar(page).getByRole('link', { name: 'Set up' })).toBeVisible();
});

test('a finished run keeps everything it logged behind the mark', async ({ page, request }) => {
  await createProject(request, 'logs');
  const { job_id } = await count(request, 'logs', 60, 0);
  await expect.poll(() => state(request, job_id)).toBe('succeeded');
  const logged: string[] = [];
  page.on('request', (r) => r.url().includes(`/jobs/${job_id}/log`) && logged.push(r.url()));
  await page.goto(`/p/logs/runs/${job_id}`);
  await expect(bar(page)).toContainText('Finished');
  // Not asked for while nobody reads it.
  await expect(page.getByLabel('Log', { exact: true })).toHaveCount(0);
  expect(logged).toEqual([]);
  await bar(page).getByRole('button', { name: 'About This run' }).click();
  const log = page.getByLabel('Log', { exact: true });
  await expect(log).toContainText('finished step 1\n');
  await expect(log).toContainText('finished step 60');
});

test('a reload and a second tab come back to the run, and a new run is followed', async ({
  page,
  request,
  context,
}) => {
  await createProject(request, 'run-tabs');
  const first = (await count(request, 'run-tabs', 100)).job_id;
  await page.goto('/p/run-tabs/runs');
  await expect(bar(page)).toContainText('Simulating');
  await page.reload();
  await expect(bar(page)).toContainText('Simulating');
  const other = await context.newPage();
  await other.goto('/p/run-tabs/runs');
  await expect(bar(other)).toContainText('Simulating');
  await expect(bar(page)).toContainText('Finished', { timeout: 60_000 });
  await expect(bar(other)).toContainText('Finished');
  const second = (await count(request, 'run-tabs')).job_id;
  for (const tab of [page, other]) await expect(bar(tab)).toContainText('Simulating');
  await cancel(request, second);
  expect(await state(request, first)).toBe('succeeded');
});

test('a lost connection and a restarted server come back by themselves', async ({ page }) => {
  const server = new Server(await freePort());
  await server.start();
  try {
    const request = page.request;
    await request.post(`${server.url}/api/v1/projects`, {
      data: { slug: 'gone', name: 'gone' },
    });
    const made = await request.post(`${server.url}/api/v1/projects/gone/jobs`, {
      data: { operation: 'test.sleep_count', parameters: { steps: 600, step_interval_s: 0.1 } },
    });
    const { job_id } = (await made.json()) as { job_id: string };
    await page.goto(`${server.url}/p/gone/runs`);
    const progress = page.getByRole('progressbar', { name: 'Progress' });
    await expect(progress).toBeVisible();
    await server.stop();
    const gone = page.getByRole('alert').filter({ hasText: 'ORSS isn’t answering.' });
    await expect(gone).toContainText('Start orss serve again.');
    // What was last known stays on screen.
    await expect(bar(page)).toContainText('Simulating');
    const before = Number(await progress.getAttribute('aria-valuenow'));
    await server.start();
    await expect(gone).toHaveCount(0);
    await expect
      .poll(async () => Number(await progress.getAttribute('aria-valuenow')))
      .toBeGreaterThan(before);
    await request.post(`${server.url}/api/v1/jobs/${job_id}/cancel`);
    await expect(bar(page)).toContainText('Stopped');
  } finally {
    await server.stop();
    server.dispose();
  }
});

test('a hidden page asks for nothing about the picture', async ({ page, request }) => {
  await createProject(request, 'hidden');
  const { job_id } = await count(request, 'hidden');
  const asked: string[] = [];
  page.on('request', (r) => r.url().includes('/preview') && asked.push(r.url()));
  await page.goto('/p/hidden/runs');
  await expect.poll(() => asked.length).toBeGreaterThan(1);
  const hide = (hidden: boolean) =>
    page.evaluate((hidden) => {
      Object.defineProperty(document, 'visibilityState', {
        configurable: true,
        get: () => (hidden ? 'hidden' : 'visible'),
      });
      document.dispatchEvent(new Event('visibilitychange', { bubbles: true }));
    }, hidden);
  await hide(true);
  await page.waitForTimeout(500);
  const held = asked.length;
  await page.waitForTimeout(6_000);
  expect(asked.length).toBe(held);
  await hide(false);
  await expect.poll(() => asked.length).toBeGreaterThan(held);
  await cancel(request, job_id);
});

const runs = (page: Page) => page.getByRole('navigation', { name: 'Earlier runs' });

/** Text on the page under 4.5 to 1 against what is behind it. */
const faint = (page: Page) =>
  page.evaluate(() => {
    const rgb = (c: string) => (c.match(/[\d.]+/g) ?? []).map(Number);
    const light = (c: number[]) =>
      c.slice(0, 3).reduce((sum, v, i) => {
        const x = v / 255;
        const lin = x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4;
        return sum + lin * [0.2126, 0.7152, 0.0722][i]!;
      }, 0);
    const behind = (el: Element | null): number[] => {
      for (; el; el = el.parentElement) {
        const c = rgb(getComputedStyle(el).backgroundColor);
        if ((c[3] ?? 1) > 0.5 && c.length) return c;
      }
      return [255, 255, 255];
    };
    const found: string[] = [];
    for (const el of document.querySelectorAll('.simulate *')) {
      const text = [...el.childNodes].some((n) => n.nodeType === 3 && n.textContent!.trim());
      if (!text || !el.checkVisibility() || el.closest('.ui-sr, [aria-disabled]')) continue;
      const [a, b] = [light(rgb(getComputedStyle(el).color)), light(behind(el))];
      const ratio = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
      if (ratio < 4.5) found.push(`${el.textContent} ${ratio.toFixed(2)}`);
    }
    return found;
  });

test('earlier runs: choose one, and remove one only after asking', async ({ page, request }) => {
  await createProject(request, 'history');
  const old = (await count(request, 'history', 60, 0)).job_id;
  await expect.poll(() => state(request, old)).toBe('succeeded');
  const failed = (
    await submit(request, 'history', {
      operation: 'test.fail',
      parameters: { message: 'no table' },
    })
  ).job_id;
  await expect.poll(() => state(request, failed)).toBe('failed');
  await page.goto('/p/history/runs');
  const items = runs(page).getByRole('link');
  await expect(items).toHaveCount(2);
  await expect(items.first()).toHaveAttribute('aria-current', 'page');
  await expect(items.first()).toContainText('Failed');
  // An age, which cannot be taken for a length of time, with the whole date under the pointer.
  const when = items.first().locator('time');
  await expect(when).toHaveText(/ago|just now/);
  await expect(when).toHaveAttribute('title', /\d{4}/);
  // Nothing technical on screen.
  await expect(runs(page)).not.toContainText(/test\.|[0-9a-f]{8}/);
  await items.nth(1).click();
  await expect(page).toHaveURL(new RegExp(`/p/history/runs/${old}$`));
  await expect(bar(page)).toContainText('Finished');
  await expect(items.nth(1)).toHaveAttribute('aria-current', 'page');
  await items.first().focus();
  await page.keyboard.press('Enter');
  await expect(items.first()).toHaveAttribute('aria-current', 'page');
  await expect(items.first()).toBeFocused();
  await items.nth(1).click();
  await shot(page, '79-simulate-history');

  const remove = runs(page).getByRole('button', { name: 'Remove this run' });
  await expect(remove).toHaveCount(1);
  await remove.click();
  const asking = page.getByRole('dialog', { name: 'Remove this run?' });
  await expect(asking).toContainText('This cannot be undone.');
  await expect(asking.getByRole('button', { name: 'Keep it' })).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(asking).toHaveCount(0);
  await expect(remove).toBeFocused();
  await expect(items).toHaveCount(2);

  await remove.click();
  await asking.getByRole('button', { name: 'Remove', exact: true }).click();
  await expect(items).toHaveCount(1);
  await expect(page).toHaveURL(/\/p\/history\/runs$/);
  await expect(items.first()).toBeFocused();
  await expect(bar(page)).toContainText('Failed');
  expect((await request.get(`/api/v1/jobs/${old}`)).status()).toBe(404);
});

test('a run that is at work cannot be removed', async ({ page, request }) => {
  await createProject(request, 'atwork');
  const { job_id } = await count(request, 'atwork');
  await page.goto('/p/atwork/runs');
  await expect(runs(page).getByRole('link')).toContainText('Simulating');
  await expect(runs(page).getByRole('button', { name: 'Remove this run' })).toHaveCount(0);
  await cancel(request, job_id);
  await expect(runs(page).getByRole('button', { name: 'Remove this run' })).toBeVisible();
});

test('keyboard order, contrast and a phone without scrolling', async ({ page, request }) => {
  await createProject(request, 'run-keys');
  const first = (await count(request, 'run-keys', 60, 0)).job_id;
  await expect.poll(() => state(request, first)).toBe('succeeded');
  const { job_id } = await count(request, 'run-keys');
  await page.goto('/p/run-keys/runs');
  await expect(bar(page)).toContainText('Simulating');
  const items = runs(page).getByRole('link');
  await expect(items).toHaveCount(2);
  // The runs, then the mark, then the one step. The mark opens its note on focus: closed again
  // before going on, or the next stop is inside it.
  await items.first().focus();
  const about = bar(page).getByRole('button', { name: 'About This run' });
  for (const next of [items.nth(1), about]) {
    await page.keyboard.press('Tab');
    await expect(next).toBeFocused();
  }
  await page.keyboard.press('Escape');
  await page.keyboard.press('Tab');
  await expect(stop(page)).toBeFocused();
  const ring = await stop(page).evaluate((b) => getComputedStyle(b).outlineStyle);
  expect(ring).not.toBe('none');
  for (let theme = 0; theme < 3; theme += 1) {
    expect(await faint(page)).toEqual([]);
    await nextTheme(page);
    await page.waitForTimeout(400);
  }
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(stageArea(page)).toBeInViewport({ ratio: 1 });
  await expect(stop(page)).toBeInViewport({ ratio: 1 });
  await expect(items.first()).toBeInViewport({ ratio: 1 });
  // Nothing of this page is below the window. (The document itself can be 1 px taller: the
  // frame's own live region, under the rail.)
  const below = await page.locator('.simulate').evaluate((root) => ({
    bottom: root.getBoundingClientRect().bottom - window.innerHeight,
    inside: root.scrollHeight - root.clientHeight,
    document: document.documentElement.scrollHeight - window.innerHeight,
  }));
  expect(below.bottom).toBeLessThanOrEqual(0);
  expect(below.inside).toBeLessThanOrEqual(0);
  expect(below.document).toBeLessThanOrEqual(1);
  await shot(page, '80-simulate-phone-history');
  await cancel(request, job_id);
});

const ROOT = path.resolve(import.meta.dirname, '../..');
const RELEASE = process.env['ORSS_OPENSPECLIB_DIR'] ?? path.join(ROOT, 'data/openspeclib/v0.3.0');
const CAN_RENDER =
  spawnSync(path.join(ROOT, '.venv/bin/python'), ['-c', 'import mitsuba']).status === 0 &&
  existsSync(RELEASE);

/** What the canvas holds, as a fingerprint. */
const pixels = (page: Page) => picture(page).evaluate((c) => (c as HTMLCanvasElement).toDataURL());

test('a real render: the coarse picture, then tiles, then the finished one', async ({ page }) => {
  test.skip(!CAN_RENDER, 'needs Mitsuba and the OpenSpecLib release');
  test.setTimeout(900_000);
  const server = await served({ ORSS_OPENSPECLIB_DIR: RELEASE });
  try {
    const slug = await createExample(page.request, server.url);
    // Every draw on a canvas, with how opaque it was: how changes of the picture are shown.
    await page.addInitScript(() => {
      const draws: { alpha: number; at: number }[] = [];
      Object.assign(window, { __draws: draws });
      const draw = CanvasRenderingContext2D.prototype.drawImage;
      CanvasRenderingContext2D.prototype.drawImage = function (...args: unknown[]) {
        if (this.canvas.isConnected) draws.push({ alpha: this.globalAlpha, at: performance.now() });
        return (draw as (...a: unknown[]) => void).apply(this, args);
      };
    });
    const start = async () => {
      const made = await page.request.post(`${server.url}/api/v1/projects/${slug}/jobs`, {
        data: FULL_RUN,
      });
      return ((await made.json()) as { job_id: string }).job_id;
    };
    /** The longest run of part-opaque draws, ms, and how many there were. */
    const fades = () =>
      page.evaluate(() => {
        const draws = (window as unknown as { __draws: { alpha: number; at: number }[] }).__draws;
        let from: number | undefined;
        let longest = 0;
        let partly = 0;
        for (const d of draws) {
          if (d.alpha < 1) {
            from ??= d.at;
            partly += 1;
          } else if (from !== undefined) {
            longest = Math.max(longest, d.at - from);
            from = undefined;
          }
        }
        return { longest, partly };
      });

    // Stopping a run that has a picture: it stays, marked as not saved.
    const stopped = await start();
    await page.goto(`${server.url}/p/${slug}/runs/${stopped}`);
    await expect(picture(page)).toBeVisible({ timeout: 300_000 });
    await stop(page).click();
    await expect(bar(page)).toContainText('Stopped');
    await expect(stageArea(page).getByText('Not saved')).toBeVisible();
    await expect(picture(page)).toBeVisible();
    await shot(page, '78-simulate-stopped');

    // With reduced motion, a new picture is put up at once.
    await page.emulateMedia({ reducedMotion: 'reduce' });
    const calm = await start();
    await page.goto(`${server.url}/p/${slug}/runs/${calm}`);
    await expect(picture(page)).toBeVisible({ timeout: 300_000 });
    const version = await picture(page).getAttribute('data-version');
    await expect(picture(page)).not.toHaveAttribute('data-version', version!, { timeout: 300_000 });
    expect((await fades()).partly).toBe(0);
    await stop(page).click();
    await expect(bar(page)).toContainText('Stopped');
    await page.emulateMedia({ reducedMotion: 'no-preference' });

    const job_id = await start();
    const images: string[] = [];
    page.on('request', (r) => r.url().endsWith('/preview.png') && images.push(r.url()));
    await page.goto(`${server.url}/p/${slug}/runs/${job_id}`);

    await expect(picture(page)).toBeVisible({ timeout: 300_000 });
    const first = await picture(page).getAttribute('data-version');
    expect(Number(first)).toBeGreaterThan(0);
    // The true aspect ratio and sharp pixels.
    const shape = await picture(page).evaluate((c) => {
      const canvas = c as HTMLCanvasElement;
      const box = canvas.getBoundingClientRect();
      return {
        drawn: canvas.width / canvas.height,
        shown: box.width / box.height,
        rendering: getComputedStyle(canvas).imageRendering,
      };
    });
    expect(Math.abs(shape.shown / shape.drawn - 1)).toBeLessThan(0.01);
    expect(shape.rendering).toBe('pixelated');
    const early = await pixels(page);
    await expect(bar(page)).toContainText('Light paths', { timeout: 300_000 });
    await expect(bar(page)).toContainText(/Noise ≈/);
    await expect(bar(page)).toContainText(/left/, { timeout: 300_000 });
    await expect.poll(() => pixels(page)).not.toBe(early);
    expect((await words(page)).length).toBeLessThanOrEqual(30);
    await shot(page, '74-simulate-live-dark');
    await nextTheme(page);
    // Past the theme's own transitions.
    await page.waitForTimeout(400);
    await shot(page, '75-simulate-live-light');
    await page.setViewportSize({ width: 390, height: 844 });
    await expect(picture(page)).toBeInViewport({ ratio: 1 });
    await expect(stop(page)).toBeInViewport({ ratio: 1 });
    await expect(bar(page).getByText('Light paths')).toBeInViewport({ ratio: 1 });
    await shot(page, '76-simulate-live-phone');
    await page.setViewportSize({ width: 1024, height: 768 });
    await expect(picture(page)).toBeInViewport({ ratio: 1 });
    await expect(stop(page)).toBeInViewport({ ratio: 1 });
    await shot(page, '76b-simulate-live-1024');
    await page.setViewportSize({ width: 1440, height: 900 });
    await nextTheme(page);

    await expect(picture(page)).toHaveAttribute('data-version', 'final', { timeout: 400_000 });
    await expect(bar(page)).toContainText('Finished');
    await expect(bar(page).getByRole('link', { name: 'Look' })).toBeVisible();
    // Changes faded in, each in 200 ms (and a frame or two on a busy machine).
    const faded = await fades();
    expect(faded.partly).toBeGreaterThan(0);
    expect(faded.longest).toBeLessThan(600);
    await shot(page, '77-simulate-finished');
    // A finished picture is fetched once and then left alone.
    const fetched = images.length;
    await page.waitForTimeout(6_000);
    expect(images.length).toBe(fetched);
    await bar(page).getByRole('link', { name: 'Look' }).click();
    await expect(page).toHaveURL(/\/images\//);
  } finally {
    await server.stop();
    server.dispose();
  }
});

test('a quick run shows its picture while it works, and is marked in the strip', async ({
  page,
}) => {
  test.skip(!CAN_RENDER, 'needs Mitsuba and the OpenSpecLib release');
  test.setTimeout(900_000);
  const server = await served({ ORSS_OPENSPECLIB_DIR: RELEASE });
  try {
    const slug = await createExample(page.request, server.url);
    const made = await page.request.post(`${server.url}/api/v1/projects/${slug}/jobs`, {
      data: { ...FULL_RUN, parameters: { preview: true } },
    });
    const { job_id } = (await made.json()) as { job_id: string };
    await page.goto(`${server.url}/p/${slug}/runs`);
    await expect(picture(page)).toHaveAttribute('aria-label', 'Picture so far', {
      timeout: 300_000,
    });
    await shot(page, '81-simulate-quick-live');
    await expect(picture(page)).toHaveAttribute('data-version', 'final', { timeout: 400_000 });
    const item = runs(page).getByRole('link');
    await expect(item).toContainText('Quick');
    await expect(item.locator('img')).toHaveJSProperty('complete', true);
    // The line under a finished picture: what it was made with, from the run's own record.
    await expect(bar(page)).toContainText(
      /Test scene, car park .+ · Drone camera, 5 bands · 21 Jun 10:30 UTC/,
    );
    // At most thirty words, of which four are left to the scene's name: that is its owner's.
    const name = 'Test scene, car park with cars as boxes'.split(' ');
    expect((await words(page)).length - name.length).toBeLessThanOrEqual(26);
    await shot(page, '82-simulate-quick-finished');
    await page.request.delete(`${server.url}/api/v1/jobs/${job_id}`);
  } finally {
    await server.stop();
    server.dispose();
  }
});

test('a failure for something that is not there opens the file that names it', async ({ page }) => {
  test.skip(!CAN_RENDER, 'needs Mitsuba and the OpenSpecLib release');
  test.setTimeout(900_000);
  const server = await served({ ORSS_OPENSPECLIB_DIR: RELEASE });
  try {
    const slug = await createExample(page.request, server.url);
    const url = `${server.url}/api/v1/projects/${slug}/documents/scene/car_park_demo`;
    const scene = (await (await page.request.get(url)).json()) as {
      text: string;
      revision: { revision_id: string };
    };
    const content = scene.text.replace(
      'type: class, class: pavement.asphalt_aged, draw: per_scene',
      "type: library, spectrum_ids: ['usgs_splib07:no_such_spectrum']",
    );
    expect(content).not.toBe(scene.text);
    const saved = await page.request.put(url, {
      data: { content, author: 'test', base_revision: scene.revision.revision_id },
    });
    expect(saved.ok()).toBe(true);
    const made = await page.request.post(`${server.url}/api/v1/projects/${slug}/jobs`, {
      data: FULL_RUN,
    });
    expect(made.status()).toBe(202);
    await page.goto(`${server.url}/p/${slug}/runs`);
    const alert = stageArea(page).getByRole('alert');
    await expect(alert).toContainText('Spectrum ', { timeout: 300_000 });
    await expect(alert).toContainText('Mend it in the scene file.');
    await shot(page, '83-simulate-mend');
    await bar(page).getByRole('link', { name: 'Open scene' }).click();
    await expect(page).toHaveURL(/\/documents\/scene\/car_park_demo$/);
  } finally {
    await server.stop();
    server.dispose();
  }
});
