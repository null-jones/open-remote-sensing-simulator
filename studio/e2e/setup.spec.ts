// WP-2.4d, first landing: Set up with the light, the air, the bands and Simulate.
import { appendFileSync } from 'node:fs';
import path from 'node:path';

import type { APIRequestContext, Page } from '@playwright/test';

import { createProject, expect, freePort, saveExample, Server, shot, test as base } from './server';

/** Set up's button needs a renderer, which the shared server's test operations replace. */
const test = base.extend<object, { server: Server }>({
  server: [
    async ({}, use) => {
      const server = new Server(await freePort(), {}, false);
      await server.start();
      await use(server);
      await server.stop();
      server.dispose();
    },
    { scope: 'worker', timeout: 180_000 },
  ],
});

const RUN = 'flat_site_sentinel2';

async function flat(request: APIRequestContext, slug: string) {
  await createProject(request, slug);
  await saveExample(request, slug, 'scene', 'flat_site');
  await saveExample(request, slug, 'run', RUN);
}

const document = async (request: APIRequestContext, slug: string, kind: string, name: string) =>
  (await request.get(`/api/v1/projects/${slug}/documents/${kind}/${name}`)).json();

const air = (page: Page, name: string) => page.getByRole('radio', { name });
/** A choice is radio buttons under what is seen: what is seen is clicked. */
const choose = (page: Page, name: string) =>
  page.locator('.ui-segmented label', { hasText: name }).click();
const toast = (page: Page) => page.locator('.ui-toast');
/** A scene's or a sensor's card, by the name of its file or preset. */
const card = (page: Page, file: string) => page.locator(`.setup-card[data-file="${file}"]`);
const simulate = (page: Page) => page.getByRole('button', { name: 'Simulate', exact: true });

/** The page at rest: the picture drawn, nothing loading or moving. */
async function still(page: Page, name: string) {
  await expect(page.locator('canvas[data-detail="full"]')).toBeAttached();
  await expect(page.getByText(/^Loading/)).toHaveCount(0);
  await page.evaluate(() =>
    Promise.all(
      window.document
        .getAnimations()
        .filter((a) => a.effect?.getTiming().iterations !== Infinity)
        .map((a) => a.finished.catch(() => undefined)),
    ),
  );
  await shot(page, name);
}

test('air is saved at once, comments kept, and Undo takes it back', async ({ page, request }) => {
  await flat(request, 'su-airs');
  await page.goto('/p/su-airs');
  await expect(air(page, 'Clear')).toBeChecked();
  const before = await document(request, 'su-airs', 'run', RUN);
  await choose(page, 'Hazy');
  await expect(toast(page)).toContainText('Saved');
  const after = await document(request, 'su-airs', 'run', RUN);
  expect(after.data.atmosphere).toMatchObject({ preset: 'midlatitude_summer_hazy' });
  expect(after.revision.number).toBe(before.revision.number + 1);
  expect(after.text).toContain('# The flat calibration site seen by Sentinel-2A');
  await toast(page).getByRole('button', { name: 'Undo' }).click();
  await expect(air(page, 'Clear')).toBeChecked();
  await expect
    .poll(async () => (await document(request, 'su-airs', 'run', RUN)).text)
    .toBe(before.text);
});

test('the sun by angles is saved in the scene, several changes in order', async ({
  page,
  request,
}) => {
  await flat(request, 'su-angles');
  await page.goto('/p/su-angles');
  const zenith = page.getByRole('textbox', { name: 'Zenith' });
  await expect(zenith).toHaveValue('35');
  // Faster than the saves: each is made from the one before, and none is a conflict.
  for (const value of ['36', '37', '38']) {
    await zenith.press('ArrowUp');
    await expect(zenith).toHaveValue(value);
  }
  await expect
    .poll(async () => (await document(request, 'su-angles', 'scene', 'flat_site')).data.sun)
    .toMatchObject({ solar_zenith_deg: 38, solar_azimuth_deg: 150 });
  await expect(toast(page).filter({ hasText: 'elsewhere' })).toHaveCount(0);
  const scene = await document(request, 'su-angles', 'scene', 'flat_site');
  expect(scene.text).toContain('# clockwise from north');
});

test('time and place are saved with the run', async ({ page, request }) => {
  await flat(request, 'su-timed');
  const run = await document(request, 'su-timed', 'run', RUN);
  await request.patch(`/api/v1/projects/su-timed/documents/run/${RUN}`, {
    data: {
      patch: {
        acquisition: {
          time_utc: '2024-06-21T10:30:00Z',
          place: { latitude_deg: 51.5, longitude_deg: -0.1 },
        },
      },
      patch_format: 'merge_patch',
      base_revision: run.revision.revision_id,
      author: 'test',
    },
  });
  await page.goto('/p/su-timed');
  const time = page.getByLabel('Time (UTC)');
  await expect(time).toHaveValue('10:30');
  const sunUp = page.getByRole('region', { name: 'Light', exact: true }).locator('.ui-panel-end');
  await expect(sunUp).toContainText('°');
  const noonish = await sunUp.textContent();
  await time.fill('18:00');
  await time.press('Enter');
  await expect
    .poll(async () => (await document(request, 'su-timed', 'run', RUN)).data.acquisition.time_utc)
    .toBe('2024-06-21T18:00:00Z');
  await expect(sunUp).not.toHaveText(noonish!);
  await expect(page.getByRole('img', { name: /^Sun \d+° above the horizon$/ })).toBeVisible();
  const light = page.getByRole('region', { name: 'Light', exact: true });
  await expect(light).toContainText('° W');
  await expect(page.getByRole('textbox', { name: 'Longitude' })).toHaveValue('0.1');
  await expect(light).not.toContainText('−');
  const latitude = page.getByRole('textbox', { name: 'Latitude' });
  await latitude.fill('10');
  await latitude.press('Enter');
  await expect
    .poll(async () => (await document(request, 'su-timed', 'run', RUN)).data.acquisition.place)
    .toMatchObject({ latitude_deg: 10, longitude_deg: -0.1 });
});

test('a change by somebody else is not written over', async ({ page, request }) => {
  await flat(request, 'su-clash');
  await page.goto('/p/su-clash');
  await expect(air(page, 'Clear')).toBeChecked();
  // Somebody else saves between what is shown here and this change arriving.
  await page.route(`**/documents/run/${RUN}`, async (route) => {
    if (route.request().method() === 'PATCH') {
      const now = await document(request, 'su-clash', 'run', RUN);
      await request.patch(`/api/v1/projects/su-clash/documents/run/${RUN}`, {
        data: {
          patch: { seed: 7 },
          patch_format: 'merge_patch',
          base_revision: now.revision.revision_id,
          author: 'someone',
        },
      });
    }
    await route.continue();
  });
  await choose(page, 'Hazy');
  await expect(toast(page)).toContainText('Changed elsewhere');
  await expect(air(page, 'Clear')).toBeChecked();
  const kept = await document(request, 'su-clash', 'run', RUN);
  expect(kept.data.seed).toBe(7);
  expect(kept.data.atmosphere).toMatchObject({ preset: 'midlatitude_summer_clear' });
});

test('an unsaved edit in the editor turns the controls off and leads there', async ({
  page,
  request,
}) => {
  await flat(request, 'su-drafty');
  await page.goto(`/p/su-drafty/documents/run/${RUN}`);
  await page.locator('.cm-line', { hasText: 'seed:' }).click();
  await page.keyboard.press('End');
  await page.keyboard.type('1');
  await page.getByRole('link', { name: 'Set up' }).click();
  await expect(air(page, 'Hazy')).toBeDisabled();
  await expect(simulate(page)).toBeDisabled();
  await page.getByRole('link', { name: `Unsaved edit in ${RUN}` }).click();
  await expect(page).toHaveURL(new RegExp(`/documents/run/${RUN}`));
});

test('Simulate is quick until there is a picture, then keeps the last choice', async ({
  page,
  playwright,
}) => {
  test.setTimeout(180_000);
  // With the real operations: the test server's stand-ins do not include render.run.
  const server = new Server(await freePort(), {}, false);
  await server.start();
  const request = await playwright.request.newContext({ baseURL: server.url });
  await flat(request, 'su-runs');
  await page.goto(`${server.url}/p/su-runs`);
  const quick = page.getByRole('radio', { name: /^Quick · \d+ (s|min)$/ });
  const full = page.getByRole('radio', { name: /^Full · \d+ (s|min)$/ });
  await expect(quick).toBeChecked();
  await expect(full).toBeVisible();
  await page.getByRole('button', { name: 'About Quality' }).click();
  await expect(page.locator('.ui-popup')).toContainText(/About \d+ (s|min): from .* to /);
  await page.keyboard.press('Escape');
  // The submitted job says what it will do: the run's 64 samples, or a quick run's 8.
  const submitted = async () => {
    const answered = page.waitForResponse(
      (r) => r.request().method() === 'POST' && r.url().endsWith('/jobs'),
    );
    await simulate(page).click();
    return (await (await answered).json()).cost_estimate.basis as string;
  };
  expect(await submitted()).toContain('at 8 samples');
  await expect(page).toHaveURL(/\/runs\/.+/);
  await expect(page.locator('.simulate-bar').getByRole('link', { name: 'Look' })).toBeVisible({
    timeout: 120_000,
  });
  await page.goto(`${server.url}/p/su-runs`);
  await choose(page, 'Full');
  await expect(full).toBeChecked();
  await page.reload();
  await expect(full).toBeChecked();
  expect(await submitted()).toContain('at 64 samples');
  await server.stop();
  server.dispose();
});

test('every band of the sensor stands on the strip', async ({ page, request }) => {
  await flat(request, 'su-bands');
  await page.goto('/p/su-bands');
  await expect(page.getByRole('img', { name: '13 bands from 442.7 to 2202.4 nm' })).toBeVisible();
  await expect(page.locator('.setup-bands rect')).toHaveCount(13);
  await expect(card(page, 'flat_site')).toHaveAttribute('aria-pressed', 'true');
  await expect(card(page, 'sentinel2a_msi')).toHaveAttribute('aria-pressed', 'true');
  await expect(card(page, 'sentinel2a_msi')).toContainText('10 m');
});

test('the air, the sun and Simulate by keyboard alone', async ({ page, request }) => {
  await flat(request, 'su-keyed');
  await page.goto('/p/su-keyed');
  await expect(simulate(page)).toBeEnabled();
  await air(page, 'Clear').focus();
  await page.keyboard.press('ArrowRight');
  await expect
    .poll(async () => (await document(request, 'su-keyed', 'run', RUN)).data.atmosphere.preset)
    .toBe('midlatitude_summer_hazy');
  await page.getByRole('textbox', { name: 'Azimuth' }).focus();
  await page.keyboard.press('ArrowUp');
  await expect
    .poll(
      async () =>
        (await document(request, 'su-keyed', 'scene', 'flat_site')).data.sun.solar_azimuth_deg,
    )
    .toBe(155);
  // Out of the text field, Ctrl+Z takes back the last choice.
  await page.keyboard.press('Tab');
  await page.keyboard.press('ControlOrMeta+z');
  await expect
    .poll(
      async () =>
        (await document(request, 'su-keyed', 'scene', 'flat_site')).data.sun.solar_azimuth_deg,
    )
    .toBe(150);
});

for (const [width, height] of [
  [1440, 900],
  [1024, 768],
  [390, 844],
] as const) {
  test(`Set up at ${width} px: nothing scrolls sideways, Simulate is in reach`, async ({
    page,
    request,
  }) => {
    await page.setViewportSize({ width, height });
    await flat(request, `su-wide-${width}`);
    await page.goto(`/p/su-wide-${width}`);
    await expect(simulate(page)).toBeEnabled();
    await still(page, `70-setup-${width}`);
    await expect(simulate(page)).toBeInViewport({ ratio: 1 });
    // Nothing hangs below the window: the page scrolls inside the frame.
    const overflow = () =>
      page.evaluate(() => [
        window.document.documentElement.scrollWidth - window.innerWidth,
        window.document.documentElement.scrollHeight - window.innerHeight,
      ]);
    expect(await overflow()).toEqual([0, 0]);
    if (width < 800) {
      // One row each, opening in place.
      for (const name of ['Scene', 'Sensor', 'Light', 'Air']) {
        const row = page.locator('.setup-fold > button', { hasText: name });
        await expect(row).toBeInViewport({ ratio: 1 });
        await expect(row).toHaveAttribute('aria-expanded', 'false');
      }
      await page.locator('.setup-fold > button', { hasText: 'Air' }).click();
      await expect(page.locator('.ui-segmented label', { hasText: 'Hazy' })).toBeVisible();
      await still(page, `72-air-open-${width}`);
    }
    await page.getByRole('button', { name: 'Details' }).click();
    await still(page, `71-details-${width}`);
    await expect(simulate(page)).toBeInViewport({ ratio: 1 });
    expect((await overflow())[0]).toBe(0);
  });
}

for (const [width, height] of [
  [1440, 900],
  [720, 450],
  [390, 844],
] as const) {
  test(`at ${width} px the news is one line, clear of the button`, async ({ page, request }) => {
    await page.setViewportSize({ width, height });
    await flat(request, `su-news-${width}`);
    await page.goto(`/p/su-news-${width}`);
    await expect(simulate(page)).toBeEnabled();
    if (width < 800) await page.locator('.setup-fold > button', { hasText: 'Air' }).click();
    await choose(page, 'Hazy');
    await expect(toast(page)).toContainText('Saved');
    await still(page, `80-news-${width}`);
    const news = (await toast(page).boundingBox())!;
    const button = (await simulate(page).boundingBox())!;
    expect(news.height).toBeLessThan(60);
    // Above the button or below it: never over it.
    expect(news.y + news.height <= button.y || news.y >= button.y + button.height).toBe(true);
    // Beside a wide window's strip too.
    if (width === 1440) {
      const strip = (await page.locator('.setup-strip').boundingBox())!;
      expect(news.y + news.height).toBeLessThanOrEqual(strip.y);
    }
  });
}

test('a sensor just chosen never shows the pixels of the one before', async ({ page, request }) => {
  await flat(request, 'su-stale');
  await page.goto('/p/su-stale');
  await expect(card(page, 'uav_multispectral')).toBeEnabled();
  await card(page, 'uav_multispectral').click();
  await expect(page.locator('.setup-strip')).toContainText('1 px = 33 cm');
  // The check and the estimate of the next change are held back: a large scene takes seconds.
  let release = () => {};
  const held = new Promise<void>((resolve) => (release = resolve));
  await page.route(/\/runs\/[^/]+\/(check|estimate)/, async (route) => {
    await held;
    await route.continue();
  });
  await card(page, 'sentinel2a_msi').click();
  await expect(card(page, 'sentinel2a_msi')).toHaveAttribute('aria-pressed', 'true');
  await expect(card(page, 'sentinel2a_msi')).toContainText('10 m');
  await expect(card(page, 'sentinel2a_msi').locator('canvas')).toHaveAttribute('width', '256');
  await expect(page.getByRole('region', { name: 'Sensor' }).locator('header')).not.toContainText(
    '33 cm',
  );
  await still(page, '81-held');
  release();
});

test('each sensor card shows the ground at its own pixel size', async ({ page, request }) => {
  await flat(request, 'su-cards');
  await page.goto('/p/su-cards');
  // Each card: its sensor's whole image at its own pixel size, at most the 420 the picture has.
  for (const [file, columns] of [
    ['uav_multispectral', 420],
    ['airborne_spectrometer', 420],
    ['sentinel2a_msi', 256],
    ['landsat8_oli', 256],
  ] as const)
    await expect(card(page, file).locator('canvas')).toHaveAttribute('width', `${columns}`);
  await expect(card(page, 'sentinel2a_msi').locator('canvas')).toHaveAttribute(
    'data-width-m',
    '2560',
  );
  await still(page, '73-cards');
  // That they are previews is said behind the information mark.
  await page.getByRole('button', { name: 'About Sensor' }).click();
  await expect(page.getByRole('group', { name: 'Sensor' })).toContainText('No air, blur or noise');
});

test('choosing a sensor copies it in, writes the run, and Undo takes it back', async ({
  page,
  request,
}) => {
  await flat(request, 'su-sensor');
  await page.goto('/p/su-sensor');
  const drone = card(page, 'uav_multispectral');
  await expect(drone).toBeEnabled();
  await drone.click();
  await expect(drone).toHaveAttribute('aria-pressed', 'true');
  await expect(toast(page)).toContainText('Saved');
  const run = async () => (await document(request, 'su-sensor', 'run', RUN)).data;
  expect((await run()).sensor).toMatchObject({ path: 'sensors/uav_multispectral.yaml' });
  expect((await document(request, 'su-sensor', 'sensor', 'uav_multispectral')).data.kind).toBe(
    'sensor',
  );
  // The statement is of the quality chosen: a quick picture's pixels are larger than the sensor's.
  await expect(drone).toContainText('8 cm');
  await expect(page.locator('.setup-strip')).toContainText('1 px = 33 cm');
  await choose(page, 'Full');
  // at Full the card's figure is the run's: nothing is said twice
  await expect(page.locator('.setup-strip')).not.toContainText('Quick:');
  await toast(page).getByRole('button', { name: 'Undo' }).click();
  await expect(card(page, 'sentinel2a_msi')).toHaveAttribute('aria-pressed', 'true');
  expect((await run()).sensor).toMatchObject({ preset: 'sentinel2a_msi' });
});

test('a sensor chosen again is flown as it was when left', async ({ page, request }) => {
  await flat(request, 'su-back');
  await saveExample(request, 'su-back', 'sensor', 'uav_multispectral');
  // The drone at 180 m, not its own 120 m.
  const patched = await request.patch(`/api/v1/projects/su-back/documents/run/${RUN}`, {
    data: {
      patch: {
        sensor: { path: 'sensors/uav_multispectral.yaml', preset: null },
        acquisition: { sensor_altitude_m: 180 },
      },
      patch_format: 'merge_patch',
      base_revision: (await document(request, 'su-back', 'run', RUN)).revision.revision_id,
      author: 'test',
      dry_run: false,
    },
  });
  expect(patched.ok()).toBe(true);
  await page.goto('/p/su-back');
  const drone = card(page, 'uav_multispectral');
  await expect(drone).toContainText('12 cm');
  await card(page, 'sentinel2a_msi').click();
  await expect(card(page, 'sentinel2a_msi')).toHaveAttribute('aria-pressed', 'true');
  // The card says what choosing it would give.
  await expect(drone).toContainText('12 cm');
  await drone.click();
  await expect(drone).toHaveAttribute('aria-pressed', 'true');
  await expect
    .poll(async () => (await document(request, 'su-back', 'run', RUN)).data.acquisition)
    .toMatchObject({ sensor_altitude_m: 180 });
});

test('choosing a scene by keyboard copies it in and shows it', async ({ page, request }) => {
  await flat(request, 'su-scenes');
  await page.goto('/p/su-scenes');
  const more = page.getByRole('button', { name: 'Other scenes' });
  await more.focus();
  await page.keyboard.press('Enter');
  const orchard = card(page, 'orchard');
  await expect(orchard).toBeEnabled();
  await expect(orchard.locator('img')).toHaveJSProperty('complete', true);
  await still(page, '74-scenes-open');
  await orchard.focus();
  await page.keyboard.press('Enter');
  await expect(orchard).toHaveAttribute('aria-pressed', 'true');
  await expect(toast(page)).toContainText('Saved');
  const run = await document(request, 'su-scenes', 'run', RUN);
  expect(run.data.scene).toMatchObject({ path: 'scenes/orchard.yaml' });
  // The picture and the check follow.
  await expect(page.locator('canvas[data-detail="full"]')).toBeAttached();
  await expect(page.locator('.setup-why')).toHaveCount(0);
});

test('WP-8.3a: the pool over sand is offered with its picture and copied in', async ({
  page,
  request,
}) => {
  await flat(request, 'su-pool');
  await page.goto('/p/su-pool');
  await page.getByRole('button', { name: 'Other scenes' }).click();
  const pool = card(page, 'pool');
  await expect(pool).toContainText('Pool over sand');
  await expect(pool.locator('img')).toHaveJSProperty('complete', true);
  await pool.click();
  await expect(pool).toHaveAttribute('aria-pressed', 'true');
  await expect(toast(page)).toContainText('Saved');
  const run = await document(request, 'su-pool', 'run', RUN);
  expect(run.data.scene).toMatchObject({ path: 'scenes/pool.yaml' });
  await expect(page.locator('canvas[data-detail="full"]')).toBeAttached();
  await expect(page.locator('.setup-why')).toHaveCount(0);
  await still(page, '84-pool-scene');
});

test('the view refits to its new width until the camera has been moved', async ({
  page,
  request,
}) => {
  await flat(request, 'su-refit');
  await page.goto('/p/su-refit');
  const canvas = page.locator('canvas[data-detail="full"]');
  await expect(canvas).toBeAttached();
  const camera = () =>
    canvas.evaluate((element) => {
      type Drawn = { orssStage: { camera: { position: { toArray(): number[] } } } };
      const at = (element as unknown as Drawn).orssStage.camera.position.toArray();
      return at.map((v) => Math.round(v)).join();
    });
  const details = page.getByRole('button', { name: 'Details' });
  const atFirst = await camera();
  await details.click();
  await expect.poll(camera).not.toBe(atFirst);
  await details.click();
  await expect.poll(camera).toBe(atFirst);
  // Turned by the reader: from now on the camera stays where it was put.
  await canvas.focus();
  await page.keyboard.press('ArrowLeft');
  await expect.poll(camera).not.toBe(atFirst);
  const turned = await camera();
  const width = (await canvas.boundingBox())!.width;
  await details.click();
  await expect.poll(async () => (await canvas.boundingBox())!.width).toBeLessThan(width);
  expect(await camera()).toBe(turned);
});

test('the sun is moved along its arc by keys or by dragging, saved once', async ({
  page,
  request,
}) => {
  await flat(request, 'su-dial');
  const before = await document(request, 'su-dial', 'run', RUN);
  await request.patch(`/api/v1/projects/su-dial/documents/run/${RUN}`, {
    data: {
      patch: {
        acquisition: {
          time_utc: '2024-06-21T10:30:00Z',
          place: { latitude_deg: 51.5, longitude_deg: -0.1 },
        },
      },
      patch_format: 'merge_patch',
      base_revision: before.revision.revision_id,
      author: 'test',
    },
  });
  await page.goto('/p/su-dial');
  const dial = page.getByRole('slider', { name: 'Time of day' });
  await expect(dial).toHaveAttribute('aria-valuetext', /^10:30 UTC, sun \d+° high$/);
  const stored = async () => document(request, 'su-dial', 'run', RUN);
  const start = (await stored()).revision.number;
  await dial.focus();
  await page.keyboard.press('ArrowRight');
  await expect.poll(async () => (await stored()).data.acquisition.time_utc).toContain('10:40');
  expect((await stored()).revision.number).toBe(start + 1);
  // Dragged: only where it is let go is saved.
  const box = (await dial.boundingBox())!;
  await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.3);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.8, box.y + box.height * 0.5, { steps: 8 });
  await expect(dial).toHaveAttribute('aria-valuenow', /\d+/);
  expect((await stored()).revision.number).toBe(start + 1);
  await page.mouse.up();
  await expect.poll(async () => (await stored()).revision.number).toBe(start + 2);
  expect(Number((await stored()).data.acquisition.time_utc.slice(11, 13))).toBeGreaterThan(13);
  await still(page, '75-dial');
  // On a phone the dial is in the Light row, and Simulate stays in reach.
  await page.setViewportSize({ width: 390, height: 844 });
  await page.locator('.setup-fold > button', { hasText: 'Light' }).click();
  await expect(dial).toBeVisible();
  await still(page, '76-dial-390');
  await expect(simulate(page)).toBeInViewport({ ratio: 1 });
});

test('the sensor’s pixels are drawn on the ground', async ({ page, request }) => {
  await flat(request, 'su-grid');
  await page.goto('/p/su-grid');
  const canvas = page.locator('canvas[data-detail="full"]');
  await expect(canvas).toBeAttached();
  // 10 m pixels over 2 km are too many lines: the 20 by 20 at the middle, so 21 lines each way.
  const ends = await canvas.evaluate((element) => {
    type Drawn = {
      orssStage: {
        footprint: {
          children: { geometry: { getAttribute(name: string): { count: number } } }[];
        };
      };
    };
    const lines = (element as unknown as Drawn).orssStage.footprint.children;
    return lines.map((line) => line.geometry.getAttribute('position').count);
  });
  expect(ends).toEqual([5, 84]);
});

test('a quality that cannot run is off, says why, and the other is chosen', async ({
  page,
  request,
}) => {
  await flat(request, 'su-large');
  // A 0.3 m satellite image of this size is more than one layer can hold at full quality.
  const sensor = [
    'kind: sensor',
    'schema_version: 0',
    'bands: {type: regular, start_nm: 450, stop_nm: 850, step_nm: 10, fwhm_nm: 12}',
    'camera: {type: gsd, gsd_m: 0.3, swath_m: 4915.2}',
    'platform: {altitude_m: 600000}',
    '',
  ].join('\n');
  const put = await request.put('/api/v1/projects/su-large/documents/sensor/big', {
    data: { content: sensor, author: 'test', dry_run: false, text_format: 'yaml' },
  });
  expect(put.ok()).toBe(true);
  // Full was chosen here last, and the project has no picture yet: Quick either way.
  const before = await document(request, 'su-large', 'run', RUN);
  const patched = await request.patch(`/api/v1/projects/su-large/documents/run/${RUN}`, {
    data: {
      patch: { sensor: { path: 'sensors/big.yaml', preset: null } },
      patch_format: 'merge_patch',
      base_revision: before.revision.revision_id,
      author: 'test',
      dry_run: false,
    },
  });
  expect(patched.ok()).toBe(true);
  await page.goto('/p/su-large');
  await expect(page.getByRole('radio', { name: /^Full/ })).toBeDisabled();
  await expect(page.getByRole('radio', { name: /^Quick/ })).toBeChecked();
  await expect(simulate(page)).toBeEnabled();
  await page.getByRole('button', { name: /About Quality/ }).click();
  await expect(page.locator('.ui-popup')).toContainText(/Full cannot run: .*for one layer/);
  await still(page, '77-too-large');
});

// 49, not 45: the crop line says what it is about and what the button does ("Scene ≈ …",
// "Crop to scene"), decided by the orchestrator for WP-2.18b.
test('Set up shows at most 49 words', async ({ page, request }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await flat(request, 'su-words');
  await page.goto('/p/su-words');
  await expect(page.getByRole('radio', { name: /^Full · / })).toBeAttached();
  // the model loaded, the run prepared and checked: progress text is not the page's words
  await still(page, 'su-words');
  await expect(page.getByText(/^(Preparing|Checking)/)).toHaveCount(0);
  const words = await page.evaluate(() => {
    const seen: string[] = [];
    const walk = window.document.createTreeWalker(window.document.body, NodeFilter.SHOW_TEXT);
    for (let node = walk.nextNode(); node; node = walk.nextNode()) {
      const holder = node.parentElement!;
      const box = holder.getBoundingClientRect();
      // Not what is hidden, or clipped to a pixel for readers only.
      if (!holder.checkVisibility() || box.width <= 1 || box.height <= 1) continue;
      if (holder.closest('option:not(:checked), [popover]:not(:popover-open)')) continue;
      seen.push(...(node.textContent!.match(/\p{L}{2,}[\p{L}’_-]*/gu) ?? []));
    }
    return seen;
  });
  console.log(`words on Set up: ${words.length}: ${words.join(' ')}`);
  expect(words.length).toBeLessThanOrEqual(49);
});

/** A run of the flat site lit by a time and a place. */
async function timed(request: APIRequestContext, slug: string, time_utc: string) {
  await flat(request, slug);
  const run = await document(request, slug, 'run', RUN);
  const patched = await request.patch(`/api/v1/projects/${slug}/documents/run/${RUN}`, {
    data: {
      patch: {
        acquisition: { time_utc, place: { latitude_deg: 51.5, longitude_deg: -0.1 } },
      },
      patch_format: 'merge_patch',
      base_revision: run.revision.revision_id,
      author: 'test',
    },
  });
  expect(patched.ok()).toBe(true);
}

test('Simulate waits for a change on its way, and stays if it fails (B1)', async ({
  page,
  request,
}) => {
  await flat(request, 'su-wait');
  let fail = false;
  await page.route(`**/documents/run/${RUN}`, async (route) => {
    if (route.request().method() !== 'PATCH') return route.continue();
    await new Promise((resolve) => setTimeout(resolve, 1200));
    return fail ? route.abort() : route.continue();
  });
  const jobs: string[] = [];
  await page.route('**/projects/su-wait/jobs', async (route) => {
    if (route.request().method() === 'POST') {
      const run = await document(request, 'su-wait', 'run', RUN);
      jobs.push(run.data.atmosphere.preset);
      return route.fulfill({ status: 500, json: { code: 'x', message: 'Not in this test' } });
    }
    return route.continue();
  });
  await page.goto('/p/su-wait');
  await expect(simulate(page)).toBeEnabled();
  fail = true;
  await choose(page, 'Winter');
  await simulate(page).click();
  await expect(toast(page)).toContainText('Save not confirmed');
  expect(jobs).toEqual([]);
  fail = false;
  await choose(page, 'Hazy');
  await simulate(page).click();
  await expect.poll(() => jobs).toEqual(['midlatitude_summer_hazy']);
});

test('at night Simulate is off and says why (B3)', async ({ page, request }) => {
  await timed(request, 'su-night', '2024-06-21T23:30:00Z');
  await page.goto('/p/su-night');
  await expect(page.getByText('The sun is down at this time')).toBeVisible();
  await expect(simulate(page)).toBeDisabled();
  // The dial holds the sun at an end of its arc, with no height of its own to contradict.
  const dial = page.getByRole('slider', { name: 'Time of day' });
  await expect(dial).toHaveAttribute('aria-valuetext', '23:30 UTC, sun down');
  await expect(dial.locator('text', { hasText: '°' })).toHaveCount(0);
  await expect(page.getByRole('textbox', { name: 'Longitude' })).toHaveAccessibleDescription(
    'A minus sign or the letter W or E sets the side.',
  );
  await still(page, '83-night');
});

/** The sun's height, degrees, by Cooper's declination and a short equation of time: an estimate
 * independent of the server's, good to about half a degree. */
function sunHeight(dayOfYear: number, hourUtc: number, latitude: number, longitude: number) {
  const rad = Math.PI / 180;
  const declination = 23.45 * Math.sin((360 / 365) * (284 + dayOfYear) * rad);
  const b = (360 / 364) * (dayOfYear - 81) * rad;
  const minutes = 9.87 * Math.sin(2 * b) - 7.53 * Math.cos(b) - 1.5 * Math.sin(b);
  const angle = 15 * (hourUtc + longitude / 15 + minutes / 60 - 12) * rad;
  const sine =
    Math.sin(latitude * rad) * Math.sin(declination * rad) +
    Math.cos(latitude * rad) * Math.cos(declination * rad) * Math.cos(angle);
  return Math.asin(sine) / rad;
}

test('values typed at the same instant are all saved', async ({ page, request }) => {
  await timed(request, 'su-both', '2024-06-21T10:30:00Z');
  await page.goto('/p/su-both');
  await expect(page.getByRole('textbox', { name: 'Latitude' })).toBeEnabled();
  // All in one turn of the page: nothing is drawn again between one value and the next.
  await page.evaluate(() => {
    const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!;
    const type = (label: string, value: string) => {
      const input = window.document.querySelector<HTMLInputElement>(
        `input[aria-label="${label}"]`,
      )!;
      input.focus();
      set.call(input, value);
      input.dispatchEvent(new Event('input', { bubbles: true }));
      input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
      input.blur();
    };
    type('Latitude', '-33.87');
    type('Longitude', '-75');
    type('Date', '2024-03-05');
    type('Time (UTC)', '16:45');
  });
  await expect
    .poll(async () => (await document(request, 'su-both', 'run', RUN)).data.acquisition)
    .toMatchObject({
      place: { latitude_deg: -33.87, longitude_deg: -75 },
      time_utc: '2024-03-05T16:45:00Z',
    });
});

test('a place in each quadrant is saved and lit as it is (B4)', async ({ page, request }) => {
  await timed(request, 'su-globe', '2024-06-21T10:30:00Z');
  await page.goto('/p/su-globe');
  const latitude = page.getByRole('textbox', { name: 'Latitude' });
  const longitude = page.getByRole('textbox', { name: 'Longitude' });
  const lit = page.getByRole('img', { name: /above the horizon$/ });
  const places = [
    ['51.5 N', '151.21 E', 51.5, 151.21],
    ['-33.87', '-75', -33.87, -75],
    ['33.87 S', '151.21 E', -33.87, 151.21],
    ['51.5 N', '75 W', 51.5, -75],
  ] as const;
  for (const [north, east, latitude_deg, longitude_deg] of places) {
    await latitude.fill(north);
    await latitude.press('Enter');
    await longitude.fill(east);
    await longitude.press('Enter');
    await expect
      .poll(async () => (await document(request, 'su-globe', 'run', RUN)).data.acquisition.place)
      .toMatchObject({ latitude_deg, longitude_deg });
    // 21 June 2024 is day 173.
    const height = sunHeight(173, 10.5, latitude_deg, longitude_deg);
    await expect
      .poll(async () => {
        const shown = /Sun (-?\d+)°/.exec((await lit.getAttribute('aria-label')) ?? '')?.[1];
        return Math.abs(Number(shown) - height);
      })
      .toBeLessThan(1.5);
  }
  await page.getByRole('button', { name: 'Longitude is W: switch' }).click();
  await expect
    .poll(async () => (await document(request, 'su-globe', 'run', RUN)).data.acquisition.place)
    .toMatchObject({ longitude_deg: 75 });
});

test('a time typed and left is saved', async ({ page, request }) => {
  await timed(request, 'su-left', '2024-06-21T10:30:00Z');
  await page.goto('/p/su-left');
  await page.getByLabel('Time (UTC)').fill('9:05');
  await page.getByLabel('Time (UTC)').press('Tab');
  await expect
    .poll(async () => (await document(request, 'su-left', 'run', RUN)).data.acquisition.time_utc)
    .toBe('2024-06-21T09:05:00Z');
});

test('an empty project starts from a scene card; a scene of its own shows itself', async ({
  page,
  request,
}) => {
  await createProject(request, 'su-empty');
  await page.goto('/p/su-empty/view3d');
  await page.getByRole('button', { name: 'Flat site' }).click();
  await expect(simulate(page)).toBeEnabled();
  const scene = await document(request, 'su-empty', 'scene', 'flat_site');
  const put = await request.put('/api/v1/projects/su-empty/documents/scene/mine', {
    data: { content: scene.text, author: 'test', dry_run: false, text_format: 'yaml' },
  });
  expect(put.ok()).toBe(true);
  const run = await document(request, 'su-empty', 'run', 'flat_site');
  await request.patch(`/api/v1/projects/su-empty/documents/run/flat_site`, {
    data: {
      patch: { scene: { path: 'scenes/mine.yaml' } },
      patch_format: 'merge_patch',
      base_revision: run.revision.revision_id,
      author: 'test',
    },
  });
  // Its card is not blank: the view from above has been drawn into it.
  await expect
    .poll(() =>
      card(page, 'mine')
        .locator('canvas')
        .evaluate((c: HTMLCanvasElement) => {
          const data = c.getContext('2d')!.getImageData(0, 0, c.width, c.height).data;
          return c.width > 1 && data.some((v, i) => i % 4 === 3 && v > 0);
        }),
    )
    .toBe(true);
});

test('without an asset library Set up says the cars are simple shapes', async ({
  page,
  request,
}) => {
  await createProject(request, 'su-shapes');
  await page.goto('/p/su-shapes');
  await page.getByRole('button', { name: 'Car park' }).click();
  const note = page.getByRole('note', { name: 'Vehicle models' });
  await expect(note).toContainText('Cars here are simple shapes.', { timeout: 60_000 });
  // Nothing to set: they come by need later.
  await expect(note).toHaveText('Cars here are simple shapes.');
  await still(page, '82-simple-shapes');
});

test('Undo never writes over somebody else’s later change', async ({ page, request }) => {
  await flat(request, 'su-later');
  await page.goto('/p/su-later');
  await choose(page, 'Hazy');
  await expect(toast(page)).toContainText('Saved');
  const now = await document(request, 'su-later', 'run', RUN);
  await request.patch(`/api/v1/projects/su-later/documents/run/${RUN}`, {
    data: {
      patch: { seed: 7 },
      patch_format: 'merge_patch',
      base_revision: now.revision.revision_id,
      author: 'someone',
    },
  });
  await toast(page).getByRole('button', { name: 'Undo' }).click();
  await expect(toast(page).filter({ hasText: 'elsewhere' })).toBeVisible();
  const after = await document(request, 'su-later', 'run', RUN);
  expect(after.data).toMatchObject({
    seed: 7,
    atmosphere: { preset: 'midlatitude_summer_hazy' },
  });
});

test('Undo is not offered in another project', async ({ page, request }) => {
  await flat(request, 'su-from');
  await flat(request, 'su-onto');
  await page.goto('/p/su-from');
  await choose(page, 'Hazy');
  await expect(toast(page).getByRole('button', { name: 'Undo' })).toBeVisible();
  await page.getByRole('button', { name: /^Project / }).click();
  await page
    .getByRole('group', { name: 'Project menu' })
    .getByRole('link', { name: /su-onto/ })
    .click();
  await expect(air(page, 'Clear')).toBeChecked();
  await expect(toast(page)).toHaveCount(0);
});

test('with a file edited by hand, Simulate stays in reach and a change says where to look', async ({
  page,
  request,
  server,
}) => {
  await flat(request, 'su-hand');
  await page.goto('/p/su-hand');
  await expect(simulate(page)).toBeEnabled();
  appendFileSync(path.join(server.workspace, `su-hand/documents/runs/${RUN}.yaml`), '# by hand\n');
  await expect(page.getByRole('region', { name: 'Files changed by hand' })).toBeVisible();
  await expect(simulate(page)).toBeInViewport({ ratio: 1 });
  await choose(page, 'Hazy');
  await expect(toast(page)).toContainText('Edited on disk: not saved');
  await still(page, '78-hand-edit');
  await toast(page).getByRole('button', { name: 'Review' }).click();
  await expect(page).toHaveURL(new RegExp(`/documents/run/${RUN}$`));
});

test('a typed value is applied by browser Back, and a reload is held while it saves', async ({
  page,
  request,
}) => {
  await flat(request, 'su-history');
  await page.goto('/p/su-history/images');
  await page.getByRole('link', { name: 'Set up', exact: true }).click();
  const zenith = page.getByRole('textbox', { name: 'Zenith' });
  await zenith.fill('44');
  await page.goBack();
  await expect
    .poll(async () => (await document(request, 'su-history', 'scene', 'flat_site')).data.sun)
    .toMatchObject({ solar_zenith_deg: 44 });

  await page.goForward();
  await expect(zenith).toHaveValue('44');
  const held = () =>
    page.evaluate(() => {
      const event = new Event('beforeunload', { cancelable: true });
      window.dispatchEvent(event);
      return event.defaultPrevented;
    });
  expect(await held()).toBe(false);
  await page.route(`**/documents/run/${RUN}`, async (route) => {
    if (route.request().method() === 'PATCH')
      await new Promise((resolve) => setTimeout(resolve, 1500));
    await route.continue();
  });
  await choose(page, 'Hazy');
  expect(await held()).toBe(true);
  await expect.poll(held).toBe(false);
});

test('nothing starts while a field is refused', async ({ page, request }) => {
  await flat(request, 'su-refused');
  const jobs: string[] = [];
  page.on('request', (r) => {
    if (r.method() === 'POST' && r.url().endsWith('/jobs')) jobs.push(r.url());
  });
  await page.goto('/p/su-refused');
  await expect(simulate(page)).toBeEnabled();
  const zenith = page.getByRole('textbox', { name: 'Zenith' });
  await zenith.fill('99');
  await zenith.press('Tab');
  await expect(simulate(page)).toBeDisabled();
  await expect(page.getByText('Check the zenith')).toBeVisible();
  await expect(zenith).toHaveAttribute('aria-invalid', 'true');
  await still(page, '79-refused');
  await expect(page).toHaveURL(/\/p\/su-refused(\/view3d)?$/);
  expect(jobs).toEqual([]);
});
