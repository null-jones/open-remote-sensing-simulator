/** WP-2.10c7a: a place from a map file, by clicks, against the real server with real renders.
 * The maps are made up: e2e/maps/hamlet.osm, and a grid of houses written as the test runs. */
import { spawnSync } from 'node:child_process';
import {
  existsSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  truncateSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

import type { APIRequestContext, Locator, Page } from '@playwright/test';

import { createProject, expect, freePort, Server, shot, test as base } from './server';

const ROOT = path.resolve(import.meta.dirname, '../..');
const RELEASE = process.env['ORSS_OPENSPECLIB_DIR'] ?? path.join(ROOT, 'data/openspeclib/v0.3.0');
const CAN_RENDER =
  existsSync(RELEASE) &&
  spawnSync(path.join(ROOT, '.venv/bin/python'), ['-c', 'import mitsuba']).status === 0;
const HAMLET = path.join(import.meta.dirname, 'maps/hamlet.osm');
const LONG = 240_000;

async function served(env: Record<string, string> = {}) {
  const server = new Server(
    await freePort(),
    { ORSS_OPENSPECLIB_DIR: RELEASE, ...env },
    false, // the real operations
  );
  await server.start();
  return server;
}

const test = base.extend<object, { real: Server }>({
  real: [
    async ({}, use) => {
      const server = await served();
      await use(server);
      await server.stop();
      server.dispose();
    },
    { scope: 'worker', timeout: 180_000 },
  ],
});

/** A map of `columns` by `rows` houses, `apart` metres apart, round 52 N 5 E. */
function houses(columns: number, rows: number, apart: number, road = true): string {
  const nodes: string[] = [];
  const ways: string[] = [];
  let id = 0;
  const node = (x: number, y: number) => {
    id += 1;
    const lat = 52 + y / 111_267;
    const lon = 5 + x / 68_678;
    nodes.push(`<node id="${id}" lat="${lat.toFixed(7)}" lon="${lon.toFixed(7)}"/>`);
    return id;
  };
  const way = (ids: number[], key: string, value: string) =>
    ways.push(
      `<way id="${ways.length + 1}">${ids.map((n) => `<nd ref="${n}"/>`).join('')}` +
        `<tag k="${key}" v="${value}"/></way>`,
    );
  const side = apart * 0.6;
  for (let r = 0; r < rows; r += 1)
    for (let c = 0; c < columns; c += 1) {
      const x = (c - columns / 2) * apart;
      const y = (r - rows / 2) * apart;
      const first = node(x, y);
      way(
        [first, node(x + side, y), node(x + side, y + side), node(x, y + side), first],
        'building',
        'house',
      );
    }
  if (road)
    way(
      [node((-columns / 2) * apart, 0), node((columns / 2) * apart, 0)],
      'highway',
      'residential',
    );
  return `<osm version="0.6">${nodes.join('')}${ways.join('')}</osm>`;
}

const scratch = mkdtempSync(path.join(tmpdir(), 'orss-e2e-maps-'));
test.afterAll(() => rmSync(scratch, { recursive: true, force: true }));

function file(name: string, content: string): string {
  const full = path.join(scratch, name);
  writeFileSync(full, content);
  return full;
}

let made = 0;
async function emptyProject(request: APIRequestContext, server: Server) {
  made += 1;
  const slug = `place-${server.port}-${made}`;
  await createProject({ post: (url: string, o: object) => request.post(server.url + url, o) } as APIRequestContext, slug); // prettier-ignore
  return slug;
}

/** The page's own file button, as a person uses it. */
async function choose(page: Page, map: string, press: (button: Locator) => Promise<void>) {
  const button = page.getByRole('button', { name: /^Choose (a|another) file$/ });
  const chooser = page.waitForEvent('filechooser');
  await press(button);
  await (await chooser).setFiles(map);
}

const click = (button: Locator) => button.click();

async function openPlace(page: Page, server: Server, slug: string, map = HAMLET) {
  await page.goto(`${server.url}/p/${slug}/place`);
  await choose(page, map, click);
  await expect(page.locator('.place-plan')).toBeVisible({ timeout: LONG });
  await expect(page.locator('.place-side .ui-readings')).toBeVisible({ timeout: LONG });
}

const make = (page: Page) => page.getByRole('button', { name: 'Make scene' });
const side = (page: Page) => page.locator('.place-side');
const field = (page: Page, name: string) => side(page).getByRole('textbox', { name, exact: true });
const reading = (page: Page, name: string) =>
  side(page).locator(`.ui-readings dt:text-is("${name}") + dd`);
const spoken = (page: Page) => page.getByRole('status', { name: 'The box' });

async function type(page: Page, name: string, value: string) {
  await field(page, name).fill(value);
  await field(page, name).press('Enter');
}

/** The quick simulation that Set up offers, to its end. */
async function simulated(page: Page, press: (button: Locator) => Promise<void>) {
  await expect(page).toHaveURL(/\/view3d\/run\/place/, { timeout: LONG });
  const simulate = page.getByRole('button', { name: 'Simulate' });
  await expect(simulate).toBeEnabled({ timeout: LONG });
  await press(simulate);
  await expect(page.locator('.simulate-bar').getByRole('link', { name: 'Look' })).toBeVisible({
    timeout: LONG,
  });
}

async function tabTo(page: Page, target: Locator) {
  for (let i = 0; i < 80; i += 1) {
    if (await target.evaluate((e) => e === document.activeElement).catch(() => false)) return;
    await page.keyboard.press('Tab');
  }
  throw new Error('Tab never reached it');
}

test('wp210c7a.1 by mouse: from an empty project to a finished quick simulation', async ({
  page,
  real,
}) => {
  test.skip(!CAN_RENDER, 'needs the renderer and the OpenSpecLib release');
  test.setTimeout(3 * LONG);
  const slug = await emptyProject(page.request, real);
  await page.goto(`${real.url}/p/${slug}/view3d`);
  await page.getByRole('link', { name: 'A place' }).click();
  await choose(page, HAMLET, click);
  await expect(reading(page, 'Buildings')).toHaveText('6', { timeout: LONG });
  await expect(reading(page, 'Trees')).toHaveText('4');
  await expect(reading(page, 'Heights guessed')).toContainText('4');
  await expect(page.getByText('© OpenStreetMap contributors')).toBeVisible();
  // the box, moved and sized by the mouse
  const rect = page.locator('.place-box rect');
  const before = (await rect.boundingBox())!;
  await page.mouse.move(before.x + before.width / 2, before.y + before.height / 2);
  await page.mouse.down();
  await page.mouse.move(before.x + before.width / 2 + 30, before.y + before.height / 2);
  await page.mouse.up();
  await expect(field(page, 'East')).not.toHaveValue('0');
  const corner = (await page.locator('.place-box [data-corner="1,-1"]').boundingBox())!;
  await page.mouse.move(corner.x + corner.width / 2, corner.y + corner.height / 2);
  await page.mouse.down();
  await page.mouse.move(corner.x - 20, corner.y - 20);
  await page.mouse.up();
  await expect(field(page, 'Width')).not.toHaveValue('300');
  await expect(make(page)).toBeEnabled();
  await make(page).click();
  await simulated(page, click);
});

test('wp210c7a.2 by keyboard alone, with the box said aloud', async ({ page, real }) => {
  test.skip(!CAN_RENDER, 'needs the renderer and the OpenSpecLib release');
  test.setTimeout(3 * LONG);
  const slug = await emptyProject(page.request, real);
  const press = async (button: Locator) => {
    await tabTo(page, button);
    await page.keyboard.press('Enter');
  };
  await page.goto(`${real.url}/p/${slug}/view3d`);
  await press(page.getByRole('link', { name: 'A place' }));
  await choose(page, HAMLET, press);
  await expect(spoken(page)).toHaveText(
    'Box 300 by 300 m, 0 m east, 0 m north of the middle: 6 buildings, 0.22 km of road, 4 trees.',
    { timeout: LONG },
  );
  const box = page.getByRole('application', { name: /^Box on the map/ });
  await tabTo(page, box);
  for (const key of ['ArrowRight', 'ArrowRight', 'ArrowUp', '-']) await page.keyboard.press(key);
  await expect(spoken(page)).toContainText('Box 290 by 290 m, 20 m east, 10 m north');
  await page.keyboard.press('Shift+ArrowLeft');
  await expect(spoken(page)).toContainText('30 m west');
  await press(make(page));
  await simulated(page, press);
});

test('wp210c7a.3 a file that is no map, too large, or empty: the reason and a way out', async ({
  page,
  real,
}) => {
  test.setTimeout(LONG);
  const slug = await emptyProject(page.request, real);
  await page.goto(`${real.url}/p/${slug}/place`);
  const alert = page.locator('.place-bad');
  await choose(page, file('picture.osm', 'PNG, not a map'), click);
  await expect(alert).toContainText('Not used. the file');
  await shot(page, 'wp210c7a-not-a-map');
  const large = file('large.osm', '');
  truncateSync(large, 300 * 2 ** 20); // a file with a hole: no 300 MB are written
  await choose(page, large, click);
  await expect(alert).toContainText('more than the 256 MB');
  await choose(page, file('empty.osm', '<osm version="0.6"></osm>'), click);
  await expect(alert).toContainText('nothing is mapped in it');
  await choose(page, HAMLET, click);
  await expect(reading(page, 'Buildings')).toHaveText('6', { timeout: LONG });
});

test('wp210c7a.3 a box with nothing, no buildings, too large or too full', async ({
  page,
  real,
}) => {
  test.setTimeout(2 * LONG);
  const slug = await emptyProject(page.request, real);
  // a road far to the east of the houses, so that a box can hold no building and one nothing
  const town = houses(3, 3, 20).replace(
    '</osm>',
    '<node id="900" lat="52.0" lon="5.012"/><node id="901" lat="52.0" lon="5.014"/>' +
      '<way id="900"><nd ref="900"/><nd ref="901"/><tag k="highway" v="service"/></way></osm>',
  );
  await openPlace(page, real, slug, file('gap.osm', town));
  // the box starts on the houses, far to the west of the middle of the data
  await expect(reading(page, 'Buildings')).toHaveText('9');
  await expect(reading(page, 'Trees')).toHaveText('0 mapped');
  const housesEast = await field(page, 'East').inputValue();
  expect(Number(housesEast.replace('−', '-'))).toBeLessThan(-300);
  await type(page, 'East', '0');
  await expect(side(page)).toContainText('Nothing is mapped in this box.');
  await expect(make(page)).toBeDisabled();
  await shot(page, 'wp210c7a-nothing-in-box');
  await type(page, 'East', '400');
  await expect(side(page)).toContainText('No buildings in this box.');
  await page.getByRole('button', { name: 'Back to the middle' }).click();
  await expect(field(page, 'East')).toHaveValue(housesEast);

  await type(page, 'Width', '700');
  await expect(side(page)).toContainText('100 to 600');
  await field(page, 'Width').press('Escape');

  // more buildings than a scene holds
  await page.getByRole('button', { name: 'Other file' }).click();
  await choose(page, file('full.osm', houses(75, 75, 6, false)), click);
  await type(page, 'Width', '600');
  await type(page, 'Height', '600');
  await expect(side(page)).toContainText('Too much is mapped here.', { timeout: LONG });
  await expect(make(page)).toBeDisabled();
  await shot(page, 'wp210c7a-too-full');
  await page.getByRole('button', { name: 'Smaller box' }).click();
  await expect(field(page, 'Width')).toHaveValue('420');
});

test('wp210c7a.3+7 found again after a reload, stopped, and a name that is taken', async ({
  page,
  real,
}) => {
  test.setTimeout(3 * LONG);
  const slug = await emptyProject(page.request, real);
  const town = file('town.osm', houses(40, 40, 8));
  await openPlace(page, real, slug, town);
  await make(page).click();
  const bar = page.getByRole('progressbar', { name: 'Making the scene' });
  await expect(bar).toBeVisible();
  await page.reload();
  await expect(bar).toBeVisible();
  await expect(page.locator('.place-plan')).toBeVisible({ timeout: LONG });
  await shot(page, 'wp210c7a-building');
  await page.getByRole('button', { name: 'Stop' }).click();
  await expect(side(page)).toContainText('Stopped. Nothing was written.', { timeout: LONG });
  await page.getByRole('button', { name: 'Back to the box' }).click();
  await expect(make(page)).toBeEnabled({ timeout: LONG });
  // made and stopped without a reload: one click leaves the job, and it stays left
  await make(page).click();
  await page.getByRole('button', { name: 'Stop' }).click();
  await expect(side(page)).toContainText('Stopped.', { timeout: LONG });
  await page.getByRole('button', { name: 'Back to the box' }).click();
  await expect(make(page)).toBeVisible();
  await page.waitForTimeout(2_000);
  await expect(make(page)).toBeVisible();
  await expect(page).not.toHaveURL(/job=/);
  const documents = `${real.url}/api/v1/projects/${slug}/documents`;
  expect((await (await page.request.get(documents)).json()).documents).toEqual([]);

  // once made, and then asked again: the name is taken
  await openPlace(page, real, slug);
  await make(page).click();
  await expect(page).toHaveURL(/\/view3d\/run\/place$/, { timeout: LONG });
  await openPlace(page, real, slug);
  await make(page).click();
  await expect(side(page)).toContainText('A scene called “place” is already there.');
  await shot(page, 'wp210c7a-name-taken');
  await page.getByRole('button', { name: 'Keep both' }).click();
  await expect(page).toHaveURL(/\/view3d\/run\/place-2$/, { timeout: LONG });
});

test('wp210c7a.3 models that are not here are offered with their size', async ({ page }) => {
  test.skip(!CAN_RENDER, 'needs the OpenSpecLib release');
  test.setTimeout(2 * LONG);
  const server = await served({ ORSS_PUBLISHED_MODELS: 'on' });
  try {
    const slug = await emptyProject(page.request, server);
    await openPlace(page, server, slug);
    await make(page).click();
    await expect(page).toHaveURL(/\/view3d\/run\/place/, { timeout: LONG });
    await expect(page.getByRole('button', { name: /^Get .*MB/ }).first()).toBeVisible({
      timeout: LONG,
    });
  } finally {
    await server.stop();
    server.dispose();
  }
});

test('wp210c7a.3 a server that goes is said, and the page goes on when it is back', async ({
  page,
}) => {
  test.setTimeout(2 * LONG);
  const server = await served();
  try {
    const slug = await emptyProject(page.request, server);
    await openPlace(page, server, slug);
    await server.stop();
    await type(page, 'East', '30');
    await expect(page.getByText('ORSS isn’t answering.').first()).toBeVisible();
    await expect(make(page)).toBeDisabled();
    await server.start();
    await expect(make(page)).toBeEnabled({ timeout: LONG });
  } finally {
    await server.stop();
    server.dispose();
  }
});

test('wp210c7a.6 a plan of 5,000 outlines answers the keys', async ({ page, real }) => {
  test.setTimeout(2 * LONG);
  const slug = await emptyProject(page.request, real);
  await openPlace(page, real, slug, file('many.osm', houses(90, 90, 10)));
  await expect(side(page)).toContainText('Plan incomplete');
  const box = page.getByRole('application', { name: /^Box on the map/ });
  await box.focus();
  const started = Date.now();
  for (let i = 0; i < 20; i += 1) await page.keyboard.press('ArrowRight');
  await expect(field(page, 'East')).toHaveValue('200');
  expect(Date.now() - started).toBeLessThan(5_000);
  // drawn as one path for each kind, not one element for each outline
  expect(await page.locator('.place-outlines path').count()).toBeLessThan(12);
});

/** The words on the page's own part: no numbers, units or what is only read aloud. */
const words = (page: Page) =>
  page.locator('.place').evaluate((root) => {
    const found: string[] = [];
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      const element = node.parentElement!;
      if (element.closest('.ui-sr, .ui-popup')) continue;
      const box = element.getBoundingClientRect();
      if (!box.width || !box.height) continue;
      for (const word of (node.textContent ?? '').split(/\s+/))
        if (/^[A-Za-z]{2,}/.test(word) && !/^(MB|km|min)$/.test(word)) found.push(word);
    }
    return found;
  });

for (const scheme of ['dark', 'light'] as const)
  test(`wp210c7a.8 at most 45 words a step, ${scheme}, three widths`, async ({ page, real }) => {
    test.setTimeout(3 * LONG);
    await page.emulateMedia({ colorScheme: scheme });
    const look = async (step: string, width: number) => {
      const said = await words(page);
      expect(said.length, said.join(' ')).toBeLessThanOrEqual(45);
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
        width,
      );
      await shot(page, `wp210c7a-${step}-${scheme}-${width}`);
    };
    const town = file(`words-${scheme}.osm`, houses(30, 30, 9));
    for (const [width, height] of [
      [1280, 800],
      [390, 844],
      [1920, 1080],
    ] as const) {
      await page.setViewportSize({ width, height });
      const slug = await emptyProject(page.request, real);
      await page.goto(`${real.url}/p/${slug}/place`);
      await expect(page.getByRole('button', { name: 'Choose a file' })).toBeVisible();
      await look('1-file', width);
      await choose(page, town, click);
      await expect(page.locator('.place-side .ui-readings')).toBeVisible({ timeout: LONG });
      await expect(make(page)).toBeEnabled({ timeout: LONG });
      await look('2-box', width);
      // on a phone too, without scrolling to it
      await expect(make(page)).toBeInViewport({ ratio: 1 });
      await make(page).click();
      await expect(page.getByRole('progressbar')).toBeVisible();
      await look('3-building', width);
      await page.getByRole('button', { name: 'Stop' }).click();
      await expect(side(page)).toContainText('Stopped.', { timeout: LONG });
    }
  });

test('wp210c7a.1 the start page makes a project for a place', async ({ page }) => {
  const server = await served();
  try {
    await page.goto(server.url);
    await page.getByRole('button', { name: 'A place' }).click();
    await expect(page).toHaveURL(/\/p\/place\/place$/);
    await expect(page.getByRole('button', { name: 'Choose a file' })).toBeVisible();
  } finally {
    await server.stop();
    server.dispose();
  }
});

/** A file dropped on an element, as from a folder. */
async function drop(page: Page, target: Locator, map: string) {
  const dataTransfer = await page.evaluateHandle(
    ({ name, text }) => {
      const transfer = new DataTransfer();
      transfer.items.add(new File([text], name));
      return transfer;
    },
    { name: path.basename(map), text: readFileSync(map, 'utf8') },
  );
  await target.dispatchEvent('dragover', { dataTransfer });
  await target.dispatchEvent('drop', { dataTransfer });
}

test('wp210c7a.1 a file dropped on the card or on the page is taken', async ({ page, real }) => {
  const slug = await emptyProject(page.request, real);
  await page.goto(`${real.url}/p/${slug}/view3d`);
  await drop(page, page.locator('.place-card'), HAMLET);
  await expect(reading(page, 'Buildings')).toHaveText('6', { timeout: LONG });
  await page.getByRole('button', { name: 'Other file' }).click();
  await drop(page, page.getByRole('region', { name: 'Map file' }), HAMLET);
  await expect(reading(page, 'Buildings')).toHaveText('6', { timeout: LONG });
});

test('wp210c7a.2 north is up on the plan', async ({ page, real }) => {
  const slug = await emptyProject(page.request, real);
  // one house 100 m north of the only road
  const town = houses(1, 1, 20, false).replace(
    '</osm>',
    '<node id="80" lat="51.9991" lon="4.999"/><node id="81" lat="51.9991" lon="5.001"/>' +
      '<way id="80"><nd ref="80"/><nd ref="81"/><tag k="highway" v="service"/></way></osm>',
  );
  await openPlace(page, real, slug, file('north.osm', town));
  const house = (await page.locator('.place-outlines path[data-kind="building"]').boundingBox())!;
  const road = (await page.locator('.place-outlines path[data-kind="road"]').boundingBox())!;
  expect(house.y + house.height).toBeLessThan(road.y - 5);
});

test('wp210c7a.3 a name from the map is shown as text', async ({ page, real }) => {
  const slug = await emptyProject(page.request, real);
  const name = '<img src=x onerror="window.hit=1">';
  const town = streets().replace(
    'v="North Lane"',
    'v="&lt;img src=x onerror=&quot;window.hit=1&quot;&gt;"',
  );
  await openPlace(page, real, slug, file('markup.osm', town));
  await page.locator(`.place-names path[data-name^="<img"]`).dispatchEvent('pointerover');
  await expect(page.locator('.place-street')).toHaveText(name);
  await expect(page.locator('.place img')).toHaveCount(0);
});

test('wp210c7a.4 a stopped upload is told to the server', async ({ page, real }) => {
  const slug = await emptyProject(page.request, real);
  await page.goto(`${real.url}/p/${slug}/place`);
  // the piece is held back, so that Stop comes in the middle
  await page.route('**/pieces/*', () => undefined);
  await choose(page, HAMLET, click);
  const told = page.waitForRequest(
    (r) => r.method() === 'DELETE' && r.url().includes('/maps/uploads/'),
    { timeout: 10_000 },
  );
  await page.getByRole('button', { name: 'Stop' }).click();
  await told;
  await expect(page.getByRole('button', { name: 'Choose a file' })).toBeVisible();
});

test('wp210c7a.2 an answer about the box as it was is not said of the box as it is', async ({
  page,
  real,
}) => {
  const slug = await emptyProject(page.request, real);
  await openPlace(page, real, slug);
  await expect(spoken(page)).toContainText('6 buildings');
  await page.route('**/box', () => undefined); // the next answer never comes
  await type(page, 'Width', '100');
  await page.waitForTimeout(1_000);
  await expect(spoken(page)).toHaveText('');
  await expect(make(page)).toBeDisabled();
});

/** Two named streets across 3 km, houses only at the far end of one. */
function streets(): string {
  const town = houses(5, 5, 20, false);
  const at = (x: number, y: number) =>
    `lat="${(52 + y / 111_267).toFixed(7)}" lon="${(5 + x / 68_678).toFixed(7)}"`;
  const way = (id: number, name: string, ...points: [number, number][]) =>
    points.map(([x, y], i) => `<node id="${id + i}" ${at(x, y)}/>`).join('') +
    `<way id="${id}">${points.map((_, i) => `<nd ref="${id + i}"/>`).join('')}` +
    `<tag k="highway" v="residential"/><tag k="name" v="${name}"/></way>`;
  const long = way(9000, 'Long Street', [-1500, 0], [0, 0], [1500, 0]);
  const north = way(9100, 'North Lane', [-20, 900], [0, 900], [20, 900]);
  return town.replace('</osm>', `${long}${north}</osm>`);
}

test('wp210c7a.6 a large map: a street by name, zoom and pan by wheel, drag and keys', async ({
  page,
  real,
}) => {
  const slug = await emptyProject(page.request, real);
  await openPlace(page, real, slug, file('streets.osm', streets()));
  const plan = page.getByRole('application', { name: /^Map:/ });
  const seen = () => plan.getAttribute('viewBox');
  const street = page.getByLabel('Street');
  await street.fill('Nowhere');
  await street.press('Enter');
  await expect(side(page)).toContainText('No such street.');
  await street.fill('north');
  await street.press('Enter');
  // metres from the middle of the data, about 425 m up
  await expect(field(page, 'North')).toHaveValue('475');
  await expect(side(page)).not.toContainText('No such street.');
  // the name under the pointer
  const line = page.locator('.place-names path[data-name="North Lane"]');
  await line.dispatchEvent('pointerover');
  await expect(page.locator('.place-street')).toHaveText('North Lane');

  let before = await seen();
  const area = (await plan.boundingBox())!;
  await page.mouse.move(area.x + 40, area.y + 40);
  await page.mouse.wheel(0, 400);
  await expect.poll(seen).not.toBe(before);
  before = await seen();
  await page.mouse.down();
  await page.mouse.move(area.x + 140, area.y + 90);
  await page.mouse.up();
  await expect.poll(seen).not.toBe(before);
  before = await seen();
  await plan.press('ArrowLeft');
  await plan.press('-');
  await expect.poll(seen).not.toBe(before);
  await expect(field(page, 'North')).toHaveValue('475');
  await page.getByRole('button', { name: 'Whole map' }).click();
  await expect(page.getByText('Zoom in for buildings')).toBeVisible();
  await plan.press('Enter'); // the box comes to the middle of what is seen
  await expect(field(page, 'North')).not.toHaveValue('475');
});

test('wp210c7a.7 left while it is built, and told where it went', async ({ page, real }) => {
  test.setTimeout(2 * LONG);
  const slug = await emptyProject(page.request, real);
  await openPlace(page, real, slug);
  await make(page).click();
  await expect(page.getByRole('button', { name: 'Stop' })).toBeVisible();
  await page.goto(`${real.url}/p/${slug}/documents`);
  const jobs = `${real.url}/api/v1/projects/${slug}/jobs`;
  await expect
    .poll(async () => (await (await page.request.get(jobs)).json()).jobs[0].state, {
      timeout: LONG,
    })
    .toBe('succeeded');
  await page.goto(`${real.url}/p/${slug}/place`);
  await page.getByRole('link', { name: 'open it' }).click();
  await expect(page).toHaveURL(/\/view3d\/run\/place$/);
});
