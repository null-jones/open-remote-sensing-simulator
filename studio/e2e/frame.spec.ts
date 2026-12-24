// WP-2.4e-1: the frame of the Studio, on the real server.
import path from 'node:path';

import type { APIRequestContext, Page } from '@playwright/test';

import {
  createProject,
  expect,
  freePort,
  nextTheme,
  saveExample,
  Server,
  shot,
  test,
} from './server';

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
    // The stage's heading is the only one of its level, with a document open too.
    if (name === 'Documents')
      await expect(page.getByRole('heading', { level: 2, name: /flat_site/ })).toBeVisible();
    if (name !== 'Set up') await expect(page.getByRole('heading', { level: 1 })).toHaveCount(1);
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

test('a project address opens Set up with a run or with nothing, Documents otherwise', async ({
  page,
  request,
}) => {
  await createProject(request, 'bare-empty');
  await flatProject(request, 'bare-run');
  await createProject(request, 'bare-scene');
  await saveExample(request, 'bare-scene', 'scene', 'flat_site');
  await page.goto('/');
  await page.goto('/p/bare-run');
  await expect(page).toHaveURL(/\/p\/bare-run\/view3d$/);
  await expect(heading(page, 'Set up')).toBeVisible();
  // It took the bare address's place in the history, so Back leaves the project.
  await page.goBack();
  await expect(heading(page, 'Projects')).toBeVisible();
  await page.goto('/p/bare-empty');
  await expect(page).toHaveURL(/\/p\/bare-empty\/view3d$/);
  await expect(page.getByRole('button', { name: 'Car park' })).toBeVisible();
  await page.goto('/p/bare-scene');
  await expect(page.getByRole('heading', { name: 'Choose a document' })).toBeVisible();
  // A run written while Documents is shown does not take the page away.
  await saveExample(request, 'bare-scene', 'run', 'flat_site_sentinel2');
  await expect(page.getByRole('link', { name: 'flat_site_sentinel2' })).toBeVisible();
  await expect(page).toHaveURL(/\/p\/bare-scene$/);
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
  for (let i = 0; i < 2; i += 1) {
    const [old, ours] = await accents();
    expect(old).toBe(ours);
    await nextTheme(page);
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
  // An empty project opens Set up, which offers the scenes.
  await expect(page).toHaveURL(/\/p\/menu-b\/view3d$/);
  await expect(page.getByRole('button', { name: 'Project Menu B' })).toBeVisible();
  await expect(heading(page, 'Set up')).toBeFocused();

  await openMenu(page);
  await menu(page).getByRole('button', { name: 'New project' }).click();
  await page.getByLabel('Name', { exact: true }).fill('From the menu');
  await page.getByRole('button', { name: 'Create project' }).click();
  await expect(page).toHaveURL(/\/p\/from-the-menu\/view3d$/);
  await expect(page.getByRole('button', { name: 'Flat site', exact: true })).toBeVisible();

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

test('by keyboard alone: order, stages, menu, theme', async ({ page, playwright }) => {
  // With the real operations, so that Simulate is on and can be reached.
  const server = new Server(await freePort(), {}, false);
  await server.start();
  const request = await playwright.request.newContext({ baseURL: server.url });
  try {
    await byKeyboard(page, request, server.url);
  } finally {
    await request.dispose();
    await server.stop();
    server.dispose();
  }
});

async function byKeyboard(page: Page, request: APIRequestContext, url: string) {
  await flatProject(request, 'keys-a', 'Keys A');
  await createProject(request, 'keys-b', 'Keys B');
  await page.goto(`${url}/p/keys-a/runs`);
  await expect(page.getByRole('button', { name: 'Project Keys A' })).toBeVisible();
  const order = await tabTo(page, /^Theme:/);
  expect(order).toEqual([
    'Skip to content',
    'ORSS Studio, all projects',
    'Set up',
    'Simulate',
    'Look',
    'Datasets',
    'Documents',
    'Project Keys A',
    'About ORSS',
    expect.stringMatching(/^Theme:/),
  ]);
  const before = await page.locator('html').getAttribute('data-theme');
  await page.keyboard.press('Enter');
  await expect(page.locator('html')).not.toHaveAttribute('data-theme', before!);

  await page.keyboard.press('Shift+Tab');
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
  // A project with nothing in it opens Set up, where the scene cards are.
  await expect(heading(page, 'Set up')).toBeFocused();

  await page.goto(`${url}/p/keys-a/images`);
  await tabTo(page, /^Documents$/);
  await page.keyboard.press('Enter');
  await expect(heading(page, 'Documents')).toBeFocused();
  await page.keyboard.press('Shift+Tab');
  await page.goto(`${url}/p/keys-a/images`);
  await tabTo(page, /^Set up$/);
  await still(page, '54-keyboard-rail');
  await page.keyboard.press('Enter');
  await expect(heading(page, 'Set up')).toBeFocused();
  // The next step of Set up comes after the picture's tools, the light, the air and the quality.
  await expect(page.getByRole('button', { name: 'Simulate', exact: true })).toBeEnabled();
  await tabTo(page, /^Simulate$/);
}

test('focus reaches a stage whose code is still loading', async ({ page, request }) => {
  await createProject(request, 'slow-stage');
  await page.goto('/p/slow-stage/images');
  await page.route(/\/assets\/Runs-.*\.js$/, async (route) => {
    await new Promise((r) => setTimeout(r, 1500));
    await route.continue();
  });
  await stage(page, 'Simulate').click();
  await expect(heading(page, 'Simulate')).toBeFocused();
  await expect(page.getByText('Nothing simulated yet.')).toBeVisible();
  await expect(heading(page, 'Simulate')).toBeFocused();
});

test('the theme button goes round system and both themes, and the choice stays', async ({
  page,
}) => {
  await page.emulateMedia({ colorScheme: 'light' });
  await page.goto('/');
  const theme = page.locator('html');
  const button = page.getByRole('button', { name: /^Theme:/ });
  await expect(button).toHaveAccessibleName('Theme: system');
  await expect(button).toHaveAttribute('title', 'Theme: system');
  await expect(theme).toHaveAttribute('data-theme', 'light');
  // The first press shows what the system does not.
  await nextTheme(page);
  await expect(button).toHaveAttribute('title', 'Theme: dark');
  await expect(theme).toHaveAttribute('data-theme', 'dark');
  await page.reload();
  await expect(theme).toHaveAttribute('data-theme', 'dark');
  await nextTheme(page);
  await expect(button).toHaveAccessibleName('Theme: light');
  await expect(theme).toHaveAttribute('data-theme', 'light');
  await nextTheme(page);
  await expect(button).toHaveAccessibleName('Theme: system');
  await page.emulateMedia({ colorScheme: 'dark' });
  await expect(theme).toHaveAttribute('data-theme', 'dark');
  await page.reload();
  await expect(button).toHaveAccessibleName('Theme: system');
  await nextTheme(page);
  await expect(theme).toHaveAttribute('data-theme', 'light');

  // A full storage keeps nothing, and the button still works.
  await page.addInitScript(() => {
    localStorage.clear();
    Storage.prototype.setItem = () => {
      throw new DOMException('full', 'QuotaExceededError');
    };
  });
  await page.reload();
  await nextTheme(page);
  await expect(theme).toHaveAttribute('data-theme', 'light');
  await nextTheme(page);
  await expect(theme).toHaveAttribute('data-theme', 'dark');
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
    /** `within`: the page's own content may scroll sideways (today's viewer and editor on a phone). */
    const fits = async (within = false) => {
      const over = await page.evaluate(() =>
        ['html', '#main', '.frame-top', '.ui-rail'].filter((s) => {
          const e = document.querySelector(s);
          return e && e.scrollWidth > e.clientWidth;
        }),
      );
      expect(within ? over.filter((s) => s !== '#main') : over).toEqual([]);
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
      Simulate: page.locator('.simulate-bar'),
      Look: page.locator('.stage canvas'),
      Documents: page.getByRole('heading', { name: 'Choose a document' }),
    };
    for (const name of ['Set up', 'Simulate', 'Look', 'Documents'] as const) {
      await stage(page, name).click();
      await expect(heading(page, name)).toBeVisible();
      await expect(stage(page, name)).toBeInViewport({ ratio: 1 });
      await expect(arrived[name]).toBeVisible();
      // The frame's heading is the only one of its level on Simulate.
      if (name === 'Simulate') await expect(page.getByRole('heading', { level: 1 })).toHaveCount(1);
      await fits(width < 600 && (name === 'Look' || name === 'Documents'));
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
    await nextTheme(page);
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

/** Choose a project in the menu of the open one. */
async function choose(page: Page, name: RegExp) {
  await openMenu(page);
  await menu(page).getByRole('link', { name }).click();
}

test('choosing the open project in its own menu opens it at once', async ({
  page,
  request,
  server,
}) => {
  await flatProject(request, 'same', 'Same');
  await picture(request, server, 'same');
  for (let i = 0; i < 2; i += 1) {
    await page.goto('/p/same/images');
    await expect(page.locator('.stage canvas')).toBeVisible();
    await choose(page, /^Same ?same$/);
    // Without the fix this takes until the next poll, 3.5 to 4.7 s.
    await expect(heading(page, 'Set up')).toBeAttached({ timeout: 2_500 });
  }
});

test('a bare address decides from what is there now', async ({ page, request }) => {
  await createProject(request, 'later', 'Later');
  await createProject(request, 'other', 'Other');
  await saveExample(request, 'later', 'scene', 'flat_site');
  await page.goto('/p/later');
  await expect(page.getByRole('heading', { name: 'Choose a document' })).toBeVisible();
  await choose(page, /^Other/);
  await expect(page.getByRole('button', { name: 'Project Other' })).toBeVisible();
  await saveExample(request, 'later', 'run', 'flat_site_sentinel2');
  await choose(page, /^Later/);
  await expect(page).toHaveURL(/\/p\/later\/view3d$/);
  // The heading takes the focus and is not shown.
  await expect(heading(page, 'Set up')).toBeFocused();
  expect((await heading(page, 'Set up').boundingBox())!.width).toBeLessThanOrEqual(1);
  await page.goto('/p/later');
  await expect(page).toHaveURL(/\/view3d$/);
  await heading(page, 'Set up').focus();
  expect((await heading(page, 'Set up').boundingBox())!.width).toBeLessThanOrEqual(1);
});

test('going to another project never names Documents on the way', async ({ page, request }) => {
  await createProject(request, 'from', 'From');
  await flatProject(request, 'onto', 'Onto');
  await page.goto('/p/from/runs');
  await expect(heading(page, 'Simulate')).toBeAttached();
  await page.evaluate(() => {
    const seen = ((window as unknown as { seen: string[] }).seen = [] as string[]);
    new MutationObserver(() => {
      seen.push(document.title, document.querySelector('h1')?.textContent ?? '');
    }).observe(document.documentElement, { subtree: true, childList: true, characterData: true });
  });
  await choose(page, /^Onto/);
  await expect(heading(page, 'Set up')).toBeFocused();
  const seen = await page.evaluate(() => (window as unknown as { seen: string[] }).seen);
  expect(seen.filter((s) => s.includes('Documents'))).toEqual([]);
});

test('the figure is of the run under way, not of one that waits', async ({ page, request }) => {
  await createProject(request, 'queue');
  const long = { operation: 'test.sleep_count', parameters: { steps: 600, step_interval_s: 0.1 } };
  const jobs = [];
  for (let i = 0; i < 3; i += 1) jobs.push(await job(request, 'queue', long));
  await page.goto('/p/queue/documents');
  await expect(mark(page, 'Simulate')).toHaveText(/^[1-9]\d* %$/);
  for (const { job_id } of jobs) await request.post(`/api/v1/jobs/${job_id}/cancel`);
});

test('a comment on many revisions is no change', async ({ page, request, server }) => {
  await flatProject(request, 'long');
  await picture(request, server, 'long');
  for (let i = 0; i < 55; i += 1) await edit(request, 'long', (text) => `# ${i}\n${text}`);
  await page.goto('/p/long/documents');
  await told(page, 'Set up').toBe('done');
  await expect(mark(page, 'Set up')).toHaveCount(0);
});

test('a run written elsewhere is seen on a page that asks for no documents', async ({
  page,
  request,
}) => {
  await createProject(request, 'elsewhere');
  await page.goto('/p/elsewhere/images');
  await page.waitForLoadState('networkidle');
  await told(page, 'Set up').toBe('');
  await saveExample(request, 'elsewhere', 'scene', 'flat_site');
  await saveExample(request, 'elsewhere', 'run', 'flat_site_sentinel2');
  await told(page, 'Set up').toBe('done');
});

test('the end of a run is announced away from Simulate', async ({ page, request }) => {
  await createProject(request, 'news');
  await page.goto('/p/news/documents');
  await page.waitForLoadState('networkidle');
  const said = page.locator('.frame-rail [aria-live="polite"]');
  await expect(said).toHaveText('');
  await job(request, 'news', {
    operation: 'test.fail',
    parameters: { message: 'no' },
    label: 'Broken',
  });
  await expect(said).toHaveText('Broken: failed');
  await job(request, 'news', {
    operation: 'test.sleep_count',
    parameters: { steps: 1, step_interval_s: 0 },
    label: 'Count',
  });
  await expect(said).toHaveText('Count: finished');
});

for (const width of [390, 320]) {
  test(`at ${width} px a mark does not cover its icon`, async ({ page, request, server }) => {
    const slug = `marks-${width}`;
    await flatProject(request, slug);
    await picture(request, server, slug);
    await edit(request, slug, (text) =>
      text.replace('samples_per_pixel: 64', 'samples_per_pixel: 32'),
    );
    await job(request, slug, { operation: 'test.fail', parameters: { message: 'no' } });
    await page.setViewportSize({ width, height: 800 });
    await page.goto(`/p/${slug}/documents`);
    for (const name of ['Set up', 'Simulate']) {
      await expect(mark(page, name)).toHaveCount(1);
      const at = (await mark(page, name).boundingBox())!;
      const icon = (await stage(page, name).locator('svg').boundingBox())!;
      const label = await stage(page, name).evaluate((link) => {
        const text = [...link.childNodes].find((n) => n.nodeType === Node.TEXT_NODE)!;
        const range = document.createRange();
        range.selectNodeContents(text);
        const { x, y, width, height } = range.getBoundingClientRect();
        return { x, y, width, height };
      });
      for (const box of [icon, label])
        expect(
          at.x >= box.x + box.width ||
            at.x + at.width <= box.x ||
            at.y >= box.y + box.height ||
            at.y + at.height <= box.y,
          `${name}: mark ${JSON.stringify(at)} over ${JSON.stringify(box)}`,
        ).toBe(true);
    }
    await told(page, 'Set up').toBe('changed since the last picture');
    await told(page, 'Simulate').toBe('the last run failed');
    await still(page, `61-marks-${width}-dark`);
  });
}

test('in the menu: the pointer is answered, New comes first, then the newest', async ({
  page,
  request,
}) => {
  // Folder names in the other order than the ages.
  await createProject(request, 'z-old', 'Old');
  await createProject(request, 'm-open', 'Open one');
  await createProject(request, 'a-new', 'New');
  await page.emulateMedia({ colorScheme: 'light' });
  await page.goto('/p/m-open/documents');
  await openMenu(page);
  const projects = menu(page).getByRole('region', { name: 'Projects' }).getByRole('listitem');
  await expect(projects.first()).toContainText('m-open');
  const order = await projects.locator('.ui-label').allTextContents();
  expect(order.indexOf('a-new')).toBeLessThan(order.indexOf('z-old'));
  const create = menu(page).getByRole('button', { name: 'New project' });
  const first = projects.first().getByRole('link');
  expect((await create.boundingBox())!.y).toBeLessThan((await first.boundingBox())!.y);

  const link = projects.filter({ hasText: 'z-old' }).getByRole('link');
  const painted = () => link.evaluate((e) => getComputedStyle(e).backgroundColor);
  const under = () => menu(page).evaluate((e) => getComputedStyle(e).backgroundColor);
  await link.hover();
  await expect.poll(painted).not.toBe(await under());

  // What the examples are stands behind a mark, not in a title.
  await expect(menu(page).locator('button[title]')).toHaveCount(0);
  await menu(page).getByRole('button', { name: 'About Examples' }).click();
  await expect(menu(page)).toContainText('seen by a multispectral camera on a drone');
  // The note stands beside what it explains, not over it.
  const note = (await menu(page).getByRole('group', { name: 'Examples' }).boundingBox())!;
  const about = (await menu(page).getByRole('region', { name: 'New' }).boundingBox())!;
  expect(note.x >= about.x + about.width || note.y >= about.y + about.height).toBe(true);
  await still(page, '62-menu-light');
  await page.keyboard.press('Escape');
  await expect(menu(page)).toBeVisible();
});

test('forced colours mark Documents and the open project', async ({ page, request }) => {
  await createProject(request, 'contrast', 'Contrast');
  await page.emulateMedia({ forcedColors: 'active' });
  await page.goto('/p/contrast/documents');
  const outline = (e: Element) => getComputedStyle(e).outlineStyle;
  const documents = rail(page).locator('.frame-documents', { hasText: 'Documents' });
  await expect(documents).toHaveAttribute('aria-current', 'page');
  expect(await documents.evaluate(outline)).toBe('solid');
  await openMenu(page);
  expect(await menu(page).locator('a[aria-current]').evaluate(outline)).toBe('solid');
});

test('a project removed elsewhere is said, headed and titled', async ({
  page,
  request,
  server,
}) => {
  await createProject(request, 'doomed');
  await page.goto('/p/doomed/runs');
  await expect(heading(page, 'Simulate')).toBeAttached();
  server.remove('doomed');
  await expect(heading(page, 'This project is not there')).toBeFocused();
  await expect(page).toHaveTitle('No such project · doomed · ORSS Studio');
});

test('a name no project can have is a project that is not there', async ({ page }) => {
  let asked = 0;
  page.on('request', (r) => void (r.url().includes('/api/v1/projects/a%20b') && (asked += 1)));
  await page.goto('/p/a%20b');
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('This project is not there');
  await expect(rail(page)).toHaveCount(0);
  const before = asked;
  await page.waitForTimeout(5_000);
  expect(asked).toBe(before);
});

test('a name of spaces is refused out loud, and a taken folder is not suggested', async ({
  page,
  request,
}) => {
  await createProject(request, 'taken');
  await page.goto('/');
  await page.getByRole('button', { name: 'New project' }).click();
  const name = page.getByLabel('Name', { exact: true });
  await name.fill('   ');
  await page.getByRole('button', { name: 'Create project' }).click();
  expect(await name.evaluate((e: HTMLInputElement) => e.validationMessage)).toBe(
    'A name needs more than spaces.',
  );
  await name.fill('Taken');
  await expect(page.getByLabel('Folder name')).toHaveValue('taken-2');
});

test('Simulate is off without a server', async ({ page, playwright }) => {
  const real = new Server(await freePort(), {}, false);
  await real.start();
  try {
    const request = await playwright.request.newContext({ baseURL: real.url });
    await flatProject(request, 'off');
    await request.dispose();
    const simulate = page.getByRole('button', { name: 'Simulate' });
    await page.goto(`${real.url}/p/off/view3d`);
    await expect(simulate).toBeEnabled();
    await real.stop();
    await expect(
      page.getByRole('alert').filter({ hasText: 'ORSS isn’t answering.' }),
    ).toBeVisible();
    await expect(simulate).toBeDisabled();
  } finally {
    await real.stop();
    real.dispose();
  }
});

test('About gives the version and the licences, and cannot quit `orss serve`', async ({
  page,
  request,
}) => {
  await createProject(request, 'lic', 'Licences');
  await page.goto('/p/lic');
  await expect(rail(page).getByRole('link', { name: /Licences/ })).toHaveCount(0);
  await page.getByRole('button', { name: 'About ORSS' }).click();
  const about = page.getByRole('dialog', { name: 'ORSS Studio' });
  await expect(about).toContainText(/Version \d+\.\d+/);
  await expect(about.getByRole('button', { name: 'Quit ORSS' })).toHaveCount(0);
  const [notices] = await Promise.all([
    page.waitForEvent('popup'),
    about.getByRole('link', { name: 'Licences' }).click(),
  ]);
  await expect(notices.locator('body')).toContainText('react-dom');
  await expect(notices.locator('body')).toContainText('Source Sans 3');
  // WP-2.14n2: what comes with ORSS, and its terms, are named in the dialog and in the file.
  for (const title of [/material spectra/i, /solar spectrum/i, /gas absorption table/i])
    await expect(about.getByRole('listitem').filter({ hasText: title }).first()).toBeVisible();
  await expect(notices.locator('body')).toContainText('Data that comes with ORSS');
  await expect(notices.locator('body')).toContainText('TSIS-1 Hybrid Solar Reference Spectrum');
  await still(page, 'about-serve');
});
