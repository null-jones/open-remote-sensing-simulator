import { createProject, expect, nextTheme, shot, test } from './server';

test.beforeAll(async ({ playwright, server }) => {
  const request = await playwright.request.newContext({ baseURL: server.url });
  await createProject(request, 'look');
  server.sample('look');
  await request.dispose();
});

test('the page opens with three pixels already picked, each with a number and a shape', async ({
  page,
}) => {
  await page.goto('/p/look/images');
  const pins = page.locator('.look-pins li');
  await expect(pins).toHaveCount(3);
  await expect(page.locator('.chart g[data-curve]')).toHaveCount(3);
  const shapes = await page
    .locator('.look-pins .look-pin')
    .evaluateAll((all) => all.map((e) => e.getAttribute('data-shape')));
  expect(shapes).toEqual(['circle', 'square', 'diamond']);
  const names = await page.locator('.look-pins .look-name').allTextContents();
  expect(new Set(names).size).toBe(3);
  // The same pixels every time.
  const picked = await pins.locator('.ui-sr').allTextContents();
  await page.reload();
  await expect(pins).toHaveCount(3);
  expect(await pins.locator('.ui-sr').allTextContents()).toEqual(picked);
  await shot(page, '60-look-dark');
  await nextTheme(page);
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
  await shot(page, '60-look-light');
  // The surround of the picture stays dark in the light theme.
  const stage = await page
    .locator('.look-stage .stage')
    .evaluate((e) => getComputedStyle(e).backgroundColor);
  const [r, g, b] = stage.match(/\d+/g)!.map(Number);
  expect(Math.max(r!, g!, b!)).toBeLessThan(80);
});

test('at most forty words are on the screen', async ({ page }) => {
  await page.goto('/p/look/images');
  await expect(page.locator('.look-pins li')).toHaveCount(3);
  const words = await page.evaluate(() => {
    const out: string[] = [];
    const walk = document.createTreeWalker(document.querySelector('.look')!, NodeFilter.SHOW_TEXT);
    while (walk.nextNode()) {
      const element = walk.currentNode.parentElement!;
      if (element.closest('.ui-sr, option') || element.getBoundingClientRect().width <= 1) continue;
      if (!element.checkVisibility({ visibilityProperty: true })) continue;
      out.push(...walk.currentNode.textContent!.split(/\s+/).filter((t) => /[A-Za-z]{2,}/.test(t)));
    }
    return out;
  });
  expect(words.length, words.join(' ')).toBeLessThanOrEqual(40);
});

test('pins, colours, labels and the display are used by keyboard alone', async ({ page }) => {
  await page.goto('/p/look/images');
  const pins = page.locator('.look-pins li');
  await expect(pins).toHaveCount(3);
  const second = page.locator('.look-pin-row').nth(1);
  await second.focus();
  await page.keyboard.press('Enter');
  await expect(second).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByLabel('Picked pixel', { exact: true })).toContainText('Pixel');

  const colour = page.getByRole('radio', { name: 'True colour' });
  await colour.focus();
  await page.keyboard.press('ArrowRight');
  await expect(page.getByRole('radio', { name: 'Colour infrared' })).toBeChecked();

  await page.getByRole('radio', { name: 'None' }).focus();
  await page.keyboard.press('ArrowRight');
  await expect(page.getByLabel('Legend').locator('li').first()).toBeVisible();

  const display = page.getByRole('button', { name: 'Display' });
  await display.focus();
  await page.keyboard.press('Enter');
  await expect(display).toHaveAttribute('aria-expanded', 'true');
  await expect(page.getByRole('combobox', { name: 'Picture' })).toBeVisible();

  await page.getByRole('button', { name: 'Remove pixel 2', exact: false }).focus();
  await page.keyboard.press('Enter');
  await expect(pins).toHaveCount(2);
  await shot(page, '61-look-keyboard');
});

test('motion is none for those who ask for less', async ({ page }) => {
  await page.goto('/p/look/images');
  const arrow = page.locator('.look-disclosure svg');
  const time = () => arrow.evaluate((e) => getComputedStyle(e).transitionDuration);
  await expect(arrow).toBeVisible();
  expect(await time()).toBe('0.12s');
  await page.emulateMedia({ reducedMotion: 'reduce' });
  expect(await time()).toBe('0s');
});

for (const [width, height] of [
  [1440, 900],
  [1024, 768],
  [390, 844],
] as const) {
  test(`at ${width} px everything is there and nothing scrolls sideways`, async ({ page }) => {
    await page.setViewportSize({ width, height });
    await page.goto('/p/look/images');
    await expect(page.locator('.look-pins li')).toHaveCount(3);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    );
    await shot(page, `62-look-${width}`);
    for (const name of ['Display', 'Export CSV', 'Clear'])
      await page.getByRole('button', { name }).click({ trial: true });
    await page.getByRole('button', { name: 'Display' }).click();
    await expect(page.getByRole('combobox', { name: 'Picture' })).toBeVisible();
    await page.getByRole('slider', { name: /White/ }).scrollIntoViewIfNeeded();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    );
  });
}

test('the authors of a picture’s models and map data are behind one mark', async ({ page }) => {
  await page.goto('/p/look/images');
  await expect(page.locator('.look-pins li')).toHaveCount(3);
  // The sample product was made from nothing that asks for credit.
  await expect(page.getByRole('button', { name: 'About Credits' })).toHaveCount(0);
  // The same product, as one made with a library model and map data would say it.
  await page.route('**/api/v1/projects/look/products/demo~cube.zarr', async (route) => {
    const response = await route.fetch();
    const details = await response.json();
    Object.assign(details.provenance.extra, {
      scene_data: { source: 'OpenStreetMap', attribution: '© contributors', licence: 'ODbL' },
      assets: [
        {
          title: 'Street lamp',
          author: 'A. Maker',
          licence: 'CC-BY-4.0',
          licence_url: 'http://creativecommons.org/licenses/by/4.0/',
          source_url: 'javascript:alert(1)',
        },
      ],
    });
    await route.fulfill({ response, json: details });
  });
  await page.reload();
  const mark = page.getByRole('button', { name: 'About Credits' });
  await mark.focus();
  await page.keyboard.press('Enter');
  const list = page.getByRole('group', { name: 'Credits' });
  await expect(list).toContainText('Street lamp by A. Maker · CC-BY-4.0');
  await expect(list).toContainText('OpenStreetMap by © contributors · ODbL');
  // A web address is a link; anything else is only its title.
  await expect(list.getByRole('link')).toHaveText(['CC-BY-4.0']);
  await shot(page, '63-look-credits');
});
