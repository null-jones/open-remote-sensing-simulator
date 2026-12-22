// WP-2.4e-1: the frame of the Studio, on the real server.
import path from 'node:path';

import type { APIRequestContext, Page } from '@playwright/test';

import { createProject, expect, saveExample, shot, test, type Server } from './server';

const rail = (page: Page) => page.getByRole('navigation', { name: 'Stages' });
const stage = (page: Page, name: string) => rail(page).getByRole('link', { name, exact: true });
const heading = (page: Page, name: string) => page.getByRole('heading', { name, level: 1 });
const menu = (page: Page) => page.getByRole('group', { name: 'Project menu' });
const openMenu = (page: Page) => page.getByRole('button', { name: /^Project / }).click();
/** A picture of the page at rest: loaded, and nothing still fading or moving. */
async function still(page: Page, name: string) {
  await expect(page.getByText(/^Loading/)).toHaveCount(0);
  await page.evaluate(() =>
    Promise.all(
      document
        .getAnimations()
        .filter((a) => a.effect?.getTiming().iterations !== Infinity)
        .map((a) => a.finished.catch(() => undefined)),
    ),
  );
  await expect(page.locator('h1, h2, canvas, .viewer').first()).toBeAttached();
  await shot(page, name);
}

/** The word under a stage, and what is read out with it. */
const mark = (page: Page, name: string) => stage(page, name).locator('.ui-rail-mark');
const told = (page: Page, name: string) =>
  expect.poll(() =>
    stage(page, name).evaluate((link) => {
      const id = link.getAttribute('aria-describedby');
      return id ? document.getElementById(id)!.textContent : '';
    }),
  );

async function flatProject(request: APIRequestContext, slug: string, name = slug) {
  await createProject(request, slug, name);
  await saveExample(request, slug, 'scene', 'flat_site');
  await saveExample(request, slug, 'run', 'flat_site_sentinel2');
}

async function job(request: APIRequestContext, slug: string, data: object) {
  const made = await request.post(`/api/v1/projects/${slug}/jobs`, { data });
  expect(made.status()).toBe(202);
  return (await made.json()) as { job_id: string };
}

/** A finished job of the saved run, with a picture where it says its output is: the test server
 * has no renderer, so the sample script writes the cube. */
async function picture(request: APIRequestContext, server: Server, slug: string) {
  const { job_id } = await job(request, slug, {
    operation: 'test.echo_inputs',
    parameters: {},
    run_name: 'flat_site_sentinel2',
  });
  const state = async () =>
    (await (await request.get(`/api/v1/jobs/${job_id}`)).json()) as {
      state: string;
      output_path: string;
    };
  await expect.poll(async () => (await state()).state).toBe('succeeded');
  const { output_path } = await state();
  server.sample(slug, path.relative('outputs', output_path), 32, 40, 8);
}

async function edit(request: APIRequestContext, slug: string, change: (text: string) => string) {
  const at = `/api/v1/projects/${slug}/documents/run/flat_site_sentinel2`;
  const { text, revision } = await (await request.get(at)).json();
  const next = change(text);
  expect(next).not.toBe(text);
  const saved = await request.put(at, {
    data: { content: next, author: 'test', base_revision: revision.revision_id },
  });
  expect(saved.ok()).toBe(true);
}

test('old addresses open their stage, and back, forward and reload keep the place', async ({
  page,
  request,
}) => {
  await flatProject(request, 'places', 'Harbour');
  const places: [string, string][] = [
    ['/p/places', 'Set up'],
    ['/p/places/documents/scene/flat_site', 'Documents'],
    ['/p/places/runs', 'Simulate'],
    ['/p/places/images', 'Look'],
    ['/p/places/view3d/scene/flat_site', 'Set up'],
  ];
  for (const [address, name] of places) {
    await page.goto(address);
    await expect(heading(page, name)).toBeVisible();
    await expect(page).toHaveTitle(`${name} · Harbour · ORSS Studio`);
    await expect(rail(page).locator('[aria-current="page"]')).toHaveText(new RegExp(`^${name}`));
  }
  await stage(page, 'Simulate').click();
  await stage(page, 'Look').click();
  await expect(page).toHaveURL(/\/p\/places\/images$/);
  await page.goBack();
  await expect(page).toHaveURL(/\/runs$/);
  await expect(heading(page, 'Simulate')).toBeFocused();
  await page.goBack();
  await expect(heading(page, 'Set up')).toBeVisible();
  await page.goForward();
  await expect(heading(page, 'Simulate')).toBeVisible();
  await page.reload();
  await expect(page).toHaveURL(/\/p\/places\/runs$/);
  await expect(heading(page, 'Simulate')).toBeVisible();
});

test('the rail tells what is done, what runs, what failed and what changed', async ({
  page,
  request,
  server,
}) => {
  await createProject(request, 'state');
  await page.goto('/p/state/runs');
  const reached = (name: string) =>
    stage(page, name).evaluate((link) => link.parentElement!.style.getPropertyValue('--reached'));
  await told(page, 'Simulate').toBe('');
  expect(await reached('Simulate')).toBe('0');

  await saveExample(request, 'state', 'scene', 'flat_site');
  await saveExample(request, 'state', 'run', 'flat_site_sentinel2');
  await expect.poll(() => reached('Simulate')).toBe('1');
  await told(page, 'Set up').toBe('done');
  expect(await reached('Look')).toBe('0');

  const long = await job(request, 'state', {
    operation: 'test.sleep_count',
    parameters: { steps: 600, step_interval_s: 0.1 },
  });
  await expect(mark(page, 'Simulate')).toHaveText(/^[1-9]\d* %$/);
  await told(page, 'Simulate').toMatch(/^running, \d+ %$/);
  await expect.poll(async () => Number(await reached('Look'))).toBeGreaterThan(0);
  await still(page, '50-rail-running');
  await request.post(`/api/v1/jobs/${long.job_id}/cancel`);
  await expect(mark(page, 'Simulate')).toHaveCount(0);

  await job(request, 'state', { operation: 'test.fail', parameters: { message: 'no' } });
  await expect(mark(page, 'Simulate')).toHaveText('failed');
  await told(page, 'Simulate').toBe('the last run failed');

  await picture(request, server, 'state');
  await expect(mark(page, 'Simulate')).toHaveCount(0);
  await told(page, 'Look').toBe('has an image');
  await expect.poll(() => reached('Look')).toBe('1');
  await expect(mark(page, 'Set up')).toHaveCount(0);

  // A comment makes a revision but says nothing new.
  await edit(request, 'state', (text) => `# a note\n${text}`);
  const asked = page.waitForResponse((r) => r.url().includes('/history'));
  await page.reload();
  await told(page, 'Look').toBe('has an image');
  await asked;
  await expect(mark(page, 'Set up')).toHaveCount(0);

  await edit(request, 'state', (text) =>
    text.replace('samples_per_pixel: 64', 'samples_per_pixel: 32'),
  );
  await expect(mark(page, 'Set up')).toHaveText('changed');
  await told(page, 'Set up').toBe('changed since the last picture');
  await still(page, '51-rail-changed');
});

test('a run without a figure yet is named in words', async ({ page, request }) => {
  await createProject(request, 'early');
  const slow = await job(request, 'early', {
    operation: 'test.sleep_count',
    parameters: { steps: 1, step_interval_s: 20 },
  });
  await page.goto('/p/early/runs');
  await expect(mark(page, 'Simulate')).toHaveText('starting');
  await told(page, 'Simulate').toBe('starting');
  await request.post(`/api/v1/jobs/${slow.job_id}/cancel`);
});

test('a project address opens Set up when there is a run, Documents otherwise', async ({
  page,
  request,
}) => {
  await createProject(request, 'bare-empty');
  await flatProject(request, 'bare-run');
  await page.goto('/');
  await page.goto('/p/bare-run');
  await expect(page).toHaveURL(/\/p\/bare-run\/view3d$/);
  await expect(heading(page, 'Set up')).toBeVisible();
  // It took the bare address's place in the history, so Back leaves the project.
  await page.goBack();
  await expect(heading(page, 'Projects')).toBeVisible();
  await page.goto('/p/bare-empty');
  await expect(page.getByRole('heading', { name: 'This project is empty' })).toBeVisible();
  // A run written while Documents is shown does not take the page away.
  await saveExample(request, 'bare-empty', 'scene', 'flat_site');
  await saveExample(request, 'bare-empty', 'run', 'flat_site_sentinel2');
  await expect(page.getByRole('link', { name: 'flat_site_sentinel2' })).toBeVisible();
  await expect(page).toHaveURL(/\/p\/bare-empty$/);
});

test('one main button on each stage, and one accent in both themes', async ({ page, request }) => {
  await flatProject(request, 'one');
  const mains = page.locator('button.primary:visible, [data-kind="main"]:visible');
  const accents = () =>
    page.evaluate(() => {
      const style = getComputedStyle(document.documentElement);
      return [style.getPropertyValue('--accent'), style.getPropertyValue('--ui-accent')];
    });
  for (const [address, count] of [
    ['/p/one/view3d', 1],
    ['/p/one/runs', 1],
    ['/p/one/images', 0],
    ['/p/one/documents/run/flat_site_sentinel2', 1],
  ] as const) {
    await page.goto(address);
    await page.waitForLoadState('networkidle');
    await expect(mains).toHaveCount(count);
  }
  for (const next of ['Light theme', 'Dark theme']) {
    const [old, ours] = await accents();
    expect(old).toBe(ours);
    await page.getByRole('button', { name: next }).click();
  }
  // With projects there, the newest is the one marked.
  await createProject(request, 'one-newer', 'Newer');
  await page.goto('/');
  await expect(page.locator('a[data-newest]')).toHaveAttribute('aria-label', 'Newer');
  await expect(mains).toHaveCount(0);
});

test('the menu switches, makes projects and leads to earlier runs', async ({ page, request }) => {
  await flatProject(request, 'menu-a', 'Menu A');
  await createProject(request, 'menu-b', 'Menu B');
  const made = await job(request, 'menu-a', {
    operation: 'test.sleep_count',
    parameters: { steps: 1, step_interval_s: 0 },
    label: 'First count',
  });
  await page.goto('/p/menu-a/documents');
  await openMenu(page);
  await expect(menu(page)).toBeVisible();
  await expect(menu(page).getByRole('link', { name: /Menu A/ })).toHaveAttribute(
    'aria-current',
    'page',
  );
  await still(page, '52-menu');
  await menu(page)
    .getByRole('link', { name: /First count/ })
    .click();
  await expect(page).toHaveURL(new RegExp(`/p/menu-a/runs/${made.job_id}$`));
  await expect(menu(page)).toBeHidden();

  await openMenu(page);
  await menu(page)
    .getByRole('link', { name: /Menu B/ })
    .click();
  await expect(page).toHaveURL(/\/p\/menu-b$/);
  await expect(page.getByRole('button', { name: 'Project Menu B' })).toBeVisible();
  await expect(heading(page, 'Documents')).toBeFocused();

  await openMenu(page);
  await menu(page).getByRole('button', { name: 'New project' }).click();
  await page.getByLabel('Name', { exact: true }).fill('From the menu');
  await page.getByRole('button', { name: 'Create project' }).click();
  await expect(page).toHaveURL(/\/p\/from-the-menu$/);
  await expect(page.getByRole('heading', { name: 'This project is empty' })).toBeVisible();

  await openMenu(page);
  await menu(page).getByRole('button', { name: 'Flat site example' }).click();
  await expect(page).toHaveURL(/\/p\/example[-\d]*\/view3d\/run\/flat_site_sentinel2/);
  await expect(menu(page)).toBeHidden();
  await openMenu(page);
  await menu(page).getByRole('link', { name: 'All projects' }).click();
  await expect(heading(page, 'Projects')).toBeFocused();
});

/** Tab until the focused thing is the named one; returns the names passed on the way. */
async function tabTo(page: Page, wanted: RegExp, limit = 40) {
  // Not before there is a page to go through.
  await expect(rail(page)).toBeVisible();
  const passed: string[] = [];
  for (let i = 0; i < limit; i += 1) {
    await page.keyboard.press('Tab');
    const found = await page.evaluate(() => {
      const e = document.activeElement as HTMLElement;
      return e.getAttribute('aria-label') ?? e.textContent?.trim() ?? '';
    });
    passed.push(found);
    if (wanted.test(found)) return passed;
  }
  throw new Error(`${wanted} cannot be reached with Tab: ${passed.join(', ')}`);
}

test('by keyboard alone: order, stages, menu, theme', async ({ page, request }) => {
  await flatProject(request, 'keys-a', 'Keys A');
  await createProject(request, 'keys-b', 'Keys B');
  await page.goto('/p/keys-a/runs');
  await expect(page.getByRole('button', { name: 'Project Keys A' })).toBeVisible();
  const order = await tabTo(page, /theme$/);
  expect(order).toEqual([
    'Skip to content',
    'ORSS Studio, all projects',
    'Set up',
    'Simulate',
    'Look',
    'Documents',
    'Project Keys A',
    expect.stringMatching(/theme$/),
  ]);
  const before = await page.locator('html').getAttribute('data-theme');
  await page.keyboard.press('Enter');
  await expect(page.locator('html')).not.toHaveAttribute('data-theme', before!);

  await page.keyboard.press('Shift+Tab');
  await page.keyboard.press('Enter');
  await expect(menu(page)).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(menu(page)).toBeHidden();
  await expect(page.getByRole('button', { name: 'Project Keys A' })).toBeFocused();
  await page.keyboard.press('Enter');
  await tabTo(page, /^Keys Bkeys-b$/);
  await still(page, '53-keyboard-menu');
  await page.keyboard.press('Enter');
  await expect(heading(page, 'Documents')).toBeFocused();

  await page.goto('/p/keys-a/images');
  await tabTo(page, /^Documents$/);
  await page.keyboard.press('Enter');
  await expect(heading(page, 'Documents')).toBeFocused();
  await page.keyboard.press('Shift+Tab');
  await page.goto('/p/keys-a/images');
  await tabTo(page, /^Set up$/);
  await still(page, '54-keyboard-rail');
  await page.keyboard.press('Enter');
  await expect(heading(page, 'Set up')).toBeFocused();
  // The next step of Set up comes after the picture's tools, the light, the air and the quality.
  await expect(page.getByRole('button', { name: 'Simulate', exact: true })).toBeEnabled();
  await tabTo(page, /^Simulate$/, 30);
});

test('focus reaches a stage whose code is still loading', async ({ page, request }) => {
  await createProject(request, 'slow');
  await page.goto('/p/slow/images');
  await page.route(/\/assets\/Runs-.*\.js$/, async (route) => {
    await new Promise((r) => setTimeout(r, 1500));
    await route.continue();
  });
  await stage(page, 'Simulate').click();
  await expect(heading(page, 'Simulate')).toBeFocused();
  await expect(page.getByRole('heading', { name: 'Nothing has run yet' })).toBeVisible();
  await expect(heading(page, 'Simulate')).toBeFocused();
});

test('the theme follows the system until it is chosen, and the choice stays', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'light' });
  await page.goto('/');
  const theme = page.locator('html');
  await expect(theme).toHaveAttribute('data-theme', 'light');
  await page.emulateMedia({ colorScheme: 'dark' });
  await expect(theme).toHaveAttribute('data-theme', 'dark');
  await page.getByRole('button', { name: 'Light theme' }).click();
  await expect(theme).toHaveAttribute('data-theme', 'light');
  await page.reload();
  await expect(theme).toHaveAttribute('data-theme', 'light');
  await expect(page.getByRole('button', { name: 'Dark theme' })).toBeVisible();
});

test('motion is the two tokens, and none for those who ask for less', async ({ page, request }) => {
  await createProject(request, 'calm');
  await page.goto('/p/calm/runs');
  const times = async () => {
    await openMenu(page);
    const found = await page.evaluate(() =>
      ['.frame-menu', '.ui-rail li a', '.frame-documents'].map(
        (s) => getComputedStyle(document.querySelector(s)!).transitionDuration,
      ),
    );
    await page.keyboard.press('Escape');
    return [...new Set(found.join(', ').split(', '))];
  };
  expect(await times()).toEqual(['0.12s']);
  await page.emulateMedia({ reducedMotion: 'reduce' });
  expect(await times()).toEqual(['0s']);
});

for (const [width, height] of [
  [1440, 900],
  [1024, 768],
  [390, 844],
] as const) {
  test(`at ${width} px every stage is reachable and nothing scrolls sideways`, async ({
    page,
    request,
    server,
  }) => {
    const slug = `wide-${width}`;
    await flatProject(request, slug, 'A project with a rather long name indeed');
    await picture(request, server, slug);
    await page.setViewportSize({ width, height });
    const fits = async () => {
      const over = await page.evaluate(() =>
        ['html', '#main', '.frame-top', '.ui-rail'].filter((s) => {
          const e = document.querySelector(s);
          return e && e.scrollWidth > e.clientWidth;
        }),
      );
      // Today's image viewer and editor scroll within themselves on a phone.
      expect(over.filter((s) => s !== '#main')).toEqual([]);
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
        width,
      );
    };
    await page.goto('/');
    await expect(heading(page, 'Projects')).toBeVisible();
    await fits();
    await still(page, `55-start-${width}-dark`);
    await page.goto(`/p/${slug}/view3d`);
    // What says that each stage's page has arrived.
    const arrived = {
      'Set up': page.locator('canvas[data-detail="full"]'),
      Simulate: page.getByRole('heading', { name: 'Runs' }),
      Look: page.locator('.stage canvas'),
      Documents: page.getByRole('heading', { name: 'Choose a document' }),
    };
    for (const name of ['Set up', 'Simulate', 'Look', 'Documents'] as const) {
      await stage(page, name).click();
      await expect(heading(page, name)).toBeVisible();
      await expect(stage(page, name)).toBeInViewport({ ratio: 1 });
      await expect(arrived[name]).toBeVisible();
      await fits();
      await still(page, `56-${name.replace(' ', '')}-${width}-dark`);
    }
    const bar = (await rail(page).boundingBox())!;
    if (width < 600) expect(bar.y + bar.height).toBeCloseTo(height, 0);
    else expect(bar.x).toBe(0);
    await openMenu(page);
    const box = (await menu(page).boundingBox())!;
    expect(box.x).toBeGreaterThanOrEqual(0);
    expect(box.x + box.width).toBeLessThanOrEqual(width);
    // However many projects there are, the ways to start a new one are in sight.
    await expect(menu(page).getByRole('button', { name: 'New project' })).toBeInViewport();
    await still(page, `57-menu-${width}-dark`);
    await page.keyboard.press('Escape');
    await page.getByRole('button', { name: 'Light theme' }).click();
    await still(page, `58-Documents-${width}-light`);
    await stage(page, 'Set up').click();
    await expect(page.getByRole('button', { name: 'Simulate' })).toBeInViewport({ ratio: 1 });
    await page.waitForTimeout(1500);
    await fits();
    await still(page, `59-SetUp-${width}-light`);
    await page.goto('/');
    await expect(heading(page, 'Projects')).toBeVisible();
    await still(page, `60-start-${width}-light`);
  });
}

test('the frame shows few words', async ({ page, request }) => {
  await flatProject(request, 'words', 'Example');
  await page.goto('/p/words/view3d');
  await expect(page.getByRole('button', { name: 'Simulate' })).toBeVisible();
  // What the eye reads: visible text of the rail and the top bar, numbers left out.
  const words = await page.evaluate(() => {
    const found: string[] = [];
    for (const root of document.querySelectorAll('.frame-rail, .frame-top')) {
      const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      for (let node = walk.nextNode(); node; node = walk.nextNode()) {
        const holder = node.parentElement!;
        // Text clipped away (for screen readers) is one pixel wide.
        const clipped = holder.closest('.ui-sr') || holder.getBoundingClientRect().width <= 1;
        if (clipped || !holder.checkVisibility()) continue;
        found.push(...node.textContent!.split(/\s+/).filter((w) => /[a-z]/i.test(w)));
      }
    }
    return found;
  });
  console.log(`words in the frame: ${words.length}: ${words.join(' ')}`);
  expect(words.length).toBeLessThanOrEqual(8);
});
