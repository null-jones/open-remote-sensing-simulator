// WP-2.18b: Set up without surprises.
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

const document = async (request: APIRequestContext, slug: string, name = RUN) =>
  (await request.get(`/api/v1/projects/${slug}/documents/run/${name}`)).json();

async function patch(request: APIRequestContext, slug: string, change: object) {
  const before = await document(request, slug);
  const done = await request.patch(`/api/v1/projects/${slug}/documents/run/${RUN}`, {
    data: {
      patch: change,
      patch_format: 'merge_patch',
      base_revision: before.revision.revision_id,
      author: 'test',
      dry_run: false,
    },
  });
  expect(done.ok()).toBe(true);
}

const card = (page: Page, file: string) => page.locator(`.setup-card[data-file="${file}"]`);
const simulate = (page: Page) => page.getByRole('button', { name: 'Simulate', exact: true });
const picker = (page: Page) => page.getByRole('dialog', { name: 'Sensors' });

async function still(page: Page, name: string) {
  await expect(page.locator('canvas[data-detail="full"]')).toBeAttached();
  await expect(page.getByText(/^(Loading|Preparing|Checking)/)).toHaveCount(0);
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

/** A dialog fades in: a picture taken before the end shows the page through it. */
const faded = (page: Page) =>
  page.evaluate(() =>
    Promise.all(window.document.getAnimations().map((a) => a.finished.catch(() => undefined))),
  );

const noSideScroll = async (page: Page) =>
  expect(
    await page.evaluate(() => {
      const root = window.document.scrollingElement!;
      return root.scrollWidth - root.clientWidth;
    }),
  ).toBeLessThanOrEqual(0);

test('a sensor is chosen by its name, by keyboard, and stays a card', async ({ page, request }) => {
  await flat(request, 'wp-picker');
  await page.goto('/p/wp-picker');
  const add = page.getByRole('button', { name: 'Add a sensor' });
  await expect(add).toBeEnabled();
  await add.focus();
  await page.keyboard.press('Enter');
  const search = picker(page).getByRole('searchbox', { name: 'Search sensors' });
  await expect(search).toBeFocused();
  for (const group of ['Drone', 'Aircraft', 'Satellite'])
    await expect(picker(page).getByRole('region', { name: group })).toBeVisible();
  const presets: { kind: string; id: string }[] = await (
    await request.get('/api/v1/presets')
  ).json();
  const listed = await (await request.get('/api/v1/sensors')).json();
  for (const preset of presets.filter((p) => p.kind === 'sensor'))
    expect(listed.map((e: { id: string }) => e.id)).toContain(preset.id);
  await expect(picker(page).locator('li')).toHaveCount(listed.length);
  await expect(picker(page)).toContainText('31 bands');
  await expect(picker(page).getByRole('link', { name: 'Write your own' })).toBeVisible();
  await faded(page);
  await shot(page, 'wp218b-picker');

  await search.fill('dragonette-003');
  await expect(picker(page).locator('li')).toHaveCount(1);
  await page.keyboard.press('Enter');
  await expect(picker(page)).toHaveCount(0);
  await expect(card(page, 'wyvern_dragonette_003')).toHaveAttribute('aria-pressed', 'true');
  await expect(card(page, 'wyvern_dragonette_003')).toContainText('Wyvern Dragonette-003');
  await expect
    .poll(async () => (await document(request, 'wp-picker')).data.sensor)
    .toMatchObject({ preset: 'wyvern_dragonette_003' });
  // It is still a card after another is chosen and the page is loaded again.
  await card(page, 'sentinel2a_msi').click();
  await expect(card(page, 'sentinel2a_msi')).toHaveAttribute('aria-pressed', 'true');
  await page.reload();
  await expect(card(page, 'wyvern_dragonette_003')).toBeVisible();

  // An example sensor is copied into the project; arrows move along the list.
  await add.click();
  await picker(page).getByRole('searchbox').fill('aerial');
  await page.keyboard.press('ArrowDown');
  await page.keyboard.press('Enter');
  await expect(card(page, 'aerial_rgbn')).toHaveAttribute('aria-pressed', 'true');
  await expect(card(page, 'aerial_rgbn')).toContainText('Aerial camera');
  // Escape closes without a change.
  await add.click();
  await page.keyboard.press('Escape');
  await expect(picker(page)).toHaveCount(0);
  await expect(add).toBeFocused();
});

test('a small scene is said before the run, and one button cuts the image to it', async ({
  page,
  request,
}) => {
  await flat(request, 'wp-small');
  await page.goto('/p/wp-small');
  const note = page.locator('[data-framing]');
  await expect(note).toContainText('Scene ≈ 10 × 2 px');
  // the card shows the whole image: 256 pixels of 10 m
  await expect(card(page, 'sentinel2a_msi')).toContainText('10 m · 2560 m');
  await expect(card(page, 'sentinel2a_msi').locator('canvas')).toHaveAttribute(
    'data-width-m',
    '2560',
  );
  await still(page, 'wp218b-small');
  await note.getByRole('button', { name: 'Crop to scene' }).focus();
  await page.keyboard.press('Enter');
  await expect(note).toContainText('Image cut to 32 × 32 px');
  await expect(card(page, 'sentinel2a_msi')).toContainText('10 m · 320 m');
  expect((await document(request, 'wp-small')).data.acquisition).toMatchObject({
    image_size_px: [32, 32],
  });
  await expect(simulate(page)).toBeEnabled();
  await still(page, 'wp218b-cropped');
  // Another sensor takes its whole image; back again, the cut is there.
  await card(page, 'landsat8_oli').click();
  await expect(note).toContainText('Scene ≈ 3 × 1 px');
  await card(page, 'sentinel2a_msi').click();
  await expect(note).toContainText('Image cut to 32 × 32 px');
  await note.getByRole('button', { name: 'Whole image' }).click();
  await expect(note).toContainText('Scene ≈ 10 × 2 px');
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(note.getByRole('button', { name: 'Crop to scene' })).toBeVisible();
  await noSideScroll(page);
  await shot(page, 'wp218b-small-390');
  await page.getByRole('button', { name: /^Sensor Sentinel/ }).click();
  await page.getByRole('button', { name: 'Add a sensor' }).click();
  await expect(picker(page)).toBeVisible();
  await expect(picker(page).getByRole('heading', { name: 'Sensors' })).toBeVisible();
  await noSideScroll(page);
  await faded(page);
  await shot(page, 'wp218b-picker-390');
});

test('objects smaller than a pixel are one quiet line', async ({ page, request }) => {
  await flat(request, 'wp-quiet');
  await patch(request, 'wp-quiet', { sensor: { preset: 'landsat8_oli' } });
  await page.goto('/p/wp-quiet');
  await expect(page.locator('canvas[data-detail="full"]')).toBeAttached();
  await expect(page.getByRole('button', { name: /flagged/ })).toHaveCount(0);
  await page.getByRole('button', { name: 'Details' }).click();
  const side = page.getByRole('complementary', { name: 'What is in the scene' });
  await expect(side).toContainText('3 smaller than a pixel');
  await expect(side).not.toContainText('flagged');
  await expect(side.locator('.bad')).toHaveCount(0);
  await still(page, 'wp218b-quiet');
});

test('a sun too low stops Simulate, says so in height, and offers a time', async ({
  page,
  request,
}) => {
  await flat(request, 'wp-sun');
  await patch(request, 'wp-sun', {
    acquisition: {
      time_utc: '2024-06-21T19:00:00Z',
      place: { latitude_deg: 51.5, longitude_deg: -0.1 },
    },
  });
  await page.goto('/p/wp-sun');
  await expect(page.getByText('The sun must be at least 20° high')).toBeVisible();
  await expect(simulate(page)).toBeDisabled();
  await still(page, 'wp218b-sun');
  const use = page.getByRole('button', { name: /^Use \d\d:\d\d$/ });
  const offered = (await use.textContent())!.slice(4);
  await use.focus();
  await page.keyboard.press('Enter');
  await expect(page.getByLabel('Time (UTC)')).toHaveValue(offered);
  await expect(simulate(page)).toBeEnabled();
  await expect(page.getByText('The sun must be at least 20° high')).toHaveCount(0);
});

test('a sun by angles is held to the same height', async ({ page, request }) => {
  await flat(request, 'wp-angles');
  await patch(request, 'wp-angles', {
    acquisition: { solar_zenith_deg: 80, solar_azimuth_deg: 100 },
  });
  await page.goto('/p/wp-angles');
  await expect(page.getByText('Zenith must be at most 70°')).toBeVisible();
  await expect(simulate(page)).toBeDisabled();
  await page.getByRole('button', { name: 'Use 70°' }).click();
  const zenith = page.getByRole('textbox', { name: 'Zenith' });
  await expect(zenith).toHaveValue('70');
  await expect(simulate(page)).toBeEnabled();
  await zenith.fill('99');
  await zenith.press('Tab');
  await expect(simulate(page)).toBeDisabled();
  await expect(page.getByText('Check the zenith')).toBeVisible();
  await shot(page, 'wp218b-bad-zenith');
});

test('a value a field cannot use is said at the field and stops Simulate', async ({
  page,
  request,
}) => {
  await flat(request, 'wp-fields');
  await patch(request, 'wp-fields', {
    acquisition: {
      time_utc: '2024-06-21T10:30:00Z',
      place: { latitude_deg: 51.5, longitude_deg: -0.1 },
    },
  });
  await page.goto('/p/wp-fields');
  await expect(simulate(page)).toBeEnabled();
  const bad = async (label: string, typed: string, message: string | RegExp) => {
    const field = page.getByRole('textbox', { name: label });
    await field.fill(typed);
    await field.press('Enter');
    const alert = page.getByRole('alert').filter({ hasText: message });
    await expect(alert).toBeVisible();
    // under the field it is about, not somewhere else on the page
    const [at, said] = [(await field.boundingBox())!, (await alert.boundingBox())!];
    expect(said.y).toBeGreaterThanOrEqual(at.y + at.height - 2);
    expect(said.y).toBeLessThan(at.y + at.height + 40);
    await expect(simulate(page)).toBeDisabled();
    await field.press('Escape');
    await expect(simulate(page)).toBeEnabled();
  };
  await bad('Time (UTC)', 'noon', 'Time as 14:30');
  await bad('Time (UTC)', '99:99', 'Time as 14:30');
  await bad('Latitude', 'north', /./);
  await bad('Longitude', '500', /./);
  const latitude = page.getByRole('textbox', { name: 'Latitude' });
  await latitude.fill('north');
  await latitude.press('Enter');
  await shot(page, 'wp218b-bad-latitude');
  await latitude.press('Escape');
  const date = page.getByLabel('Date', { exact: true });
  await date.fill('1800-01-01');
  await date.press('Enter');
  await expect(page.getByText('A date from 1900')).toBeVisible();
  await expect(simulate(page)).toBeDisabled();
  await date.press('Escape');
  const time = page.getByRole('textbox', { name: 'Time (UTC)' });
  await time.fill('99:99');
  await time.press('Tab');
  await expect(page.getByText('Check the time')).toBeVisible();
  await shot(page, 'wp218b-bad-time');
  await page.setViewportSize({ width: 390, height: 844 });
  await noSideScroll(page);
  await shot(page, 'wp218b-bad-time-390');
});

/** Types what a field cannot use: it says so under the field and Simulate stops; Escape, or the
 * value given back, frees it. */
async function refuses(page: Page, label: string, typed: string, message: string | RegExp) {
  const field = page.getByRole('textbox', { name: label, exact: true });
  const before = await field.inputValue();
  await field.fill(typed);
  await field.press('Enter');
  const alert = page.getByRole('alert').filter({ hasText: message });
  await expect(alert).toBeVisible();
  const [at, said] = [(await field.boundingBox())!, (await alert.boundingBox())!];
  expect(said.y).toBeGreaterThanOrEqual(at.y + at.height - 2);
  await expect(simulate(page)).toBeDisabled();
  await expect(page.getByText(/^Check the /)).toBeVisible();
  return async () => {
    await field.press('Escape');
    await expect(field).toHaveValue(before);
    await expect(simulate(page)).toBeEnabled();
  };
}

test('an azimuth out of range is said and stops Simulate', async ({ page, request }) => {
  await flat(request, 'wp-azimuth');
  await patch(request, 'wp-azimuth', {
    acquisition: { solar_zenith_deg: 35, solar_azimuth_deg: 100 },
  });
  await page.goto('/p/wp-azimuth');
  await expect(simulate(page)).toBeEnabled();
  for (const [typed, message] of [
    ['360', '0 to 359.9'],
    ['-5', '0 to 359.9'],
    ['south', 'Enter a number'],
  ] as const)
    await (
      await refuses(page, 'Azimuth', typed, message)
    )();
  await refuses(page, 'Azimuth', '400', '0 to 359.9');
  await shot(page, 'wp218b-bad-azimuth');
  const saved = (await document(request, 'wp-azimuth')).data.acquisition;
  expect(saved.solar_azimuth_deg).toBe(100);
});

test('a water depth or amount out of range is said and stops Simulate', async ({
  page,
  request,
}) => {
  await createProject(request, 'wp-water');
  // The pool with plain colours: its library spectra are not on a test server.
  const pool = await (await request.get('/api/v1/examples/scene/pool')).json();
  const saved = await request.put('/api/v1/projects/wp-water/documents/scene/pool', {
    data: {
      content: pool.text.replace(
        /reflectance:\n {6}type: class\n {6}class: [\w.]+\n {6}draw: per_scene/g,
        'reflectance: {type: constant, value: 0.3}',
      ),
      author: 'test',
    },
  });
  expect(saved.ok(), await saved.text()).toBe(true);
  await saveExample(request, 'wp-water', 'sensor', 'uav_multispectral');
  await saveExample(request, 'wp-water', 'run', 'pool');
  await page.goto('/p/wp-water');
  await expect(simulate(page)).toBeEnabled();
  for (const [typed, message] of [
    ['0', /0\.1 to 10/],
    ['5000', /0\.1 to 10/],
    ['deep', 'Enter a number'],
  ] as const)
    await (
      await refuses(page, 'Zone 1', typed, message)
    )();
  await (
    await refuses(page, 'Rest', '-1', /0\.1 to 1000/)
  )();
  await refuses(page, 'Zone 1', '50', /0\.1 to 10/);
  // Clear of the row below it, and the model has arrived behind.
  const said = (await page.getByRole('alert').filter({ hasText: '0.1 to 10' }).boundingBox())!;
  const below = (await page.getByRole('combobox', { name: 'Bottom' }).boundingBox())!;
  expect(below.y).toBeGreaterThanOrEqual(said.y + said.height);
  await expect(page.locator('canvas[data-detail="full"]')).toBeAttached();
  await shot(page, 'wp218b-bad-depth');
  await page.getByRole('textbox', { name: 'Zone 1' }).press('Escape');

  await page.getByRole('button', { name: 'Adjust' }).click();
  const amounts = page.getByRole('group', { name: 'Amounts in the water' });
  const first = amounts.getByRole('textbox').first();
  const before = await first.inputValue();
  for (const typed of ['-1', '1000000000', 'lots']) {
    await first.fill(typed);
    await first.press('Enter');
    await expect(amounts.locator('[role="alert"]').first()).not.toBeEmpty();
    await expect(first).toHaveAttribute('aria-invalid', 'true');
    await expect(simulate(page)).toBeDisabled();
  }
  await shot(page, 'wp218b-bad-amount');
  await first.fill(before);
  await first.press('Enter');
  await expect(first).not.toHaveAttribute('aria-invalid', 'true');
  await expect(simulate(page)).toBeEnabled();
});

test('a switch to a sensor keeps digital numbers, or drops them with a word', async ({
  page,
  request,
}) => {
  await flat(request, 'wp-dn');
  await patch(request, 'wp-dn', {
    sensor: { preset: 'landsat8_oli', path: null },
    outputs: ['radiance', 'dn'],
  });
  await page.goto('/p/wp-dn');
  await card(page, 'sentinel2a_msi').click();
  await expect(card(page, 'sentinel2a_msi')).toHaveAttribute('aria-pressed', 'true');
  await expect.poll(async () => (await document(request, 'wp-dn')).data.outputs).toContain('dn');
  await expect(page.getByText(/no digital numbers/)).toHaveCount(0);
  await page.getByRole('button', { name: 'Add a sensor' }).click();
  await picker(page).getByRole('searchbox').fill('legion');
  await page.keyboard.press('ArrowDown');
  await page.keyboard.press('Enter');
  await expect(page.locator('.ui-toast', { hasText: 'no digital numbers' })).toBeVisible();
  await expect
    .poll(async () => (await document(request, 'wp-dn')).data.outputs)
    .toEqual(['radiance']);
  await shot(page, 'wp218b-dn-dropped');
  await expect(simulate(page)).toBeEnabled();
});

test('the flat site example shows its panels', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('button', { name: 'Flat site example' }).click();
  await expect(page).toHaveURL(/\/view3d\/run\/flat_site$/);
  await expect(card(page, 'uav_multispectral')).toHaveAttribute('aria-pressed', 'true');
  await expect(page.locator('[data-framing]')).toHaveCount(0);
  await expect(simulate(page)).toBeEnabled();
  await still(page, 'wp218b-flat-example');
});

test('the drone comes back at the car park’s height, and the quick pixel is named', async ({
  page,
}) => {
  await page.goto('/');
  await page.getByRole('button', { name: 'Car park example' }).click();
  const drone = card(page, 'uav_multispectral');
  await expect(drone).toContainText('6 cm');
  await expect(page.getByRole('region', { name: 'Sensor' }).locator('header')).toContainText(
    'Quick: 1 car',
  );
  await card(page, 'sentinel2a_msi').click();
  await expect(card(page, 'sentinel2a_msi')).toHaveAttribute('aria-pressed', 'true');
  await page.reload();
  await expect(drone).toContainText('6 cm');
  await drone.click();
  await expect(drone).toHaveAttribute('aria-pressed', 'true');
  await expect(drone).toContainText('6 cm');
});
