import { readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';

import type { Locator, Page } from '@playwright/test';
import { createServer, type ViteDevServer } from 'vite';

import { expect, shot, test } from './server';

// The design system (src/ui) on its gallery page. That page exists only in development, so these
// journeys use Vite's development server; the last one checks the built Studio.
const STUDIO = path.resolve(import.meta.dirname, '..');
let vite: ViteDevServer;
let gallery: string;

test.beforeAll(async () => {
  vite = await createServer({
    root: STUDIO,
    configFile: path.join(STUDIO, 'vite.config.ts'),
    logLevel: 'error',
    server: { port: 0, host: '127.0.0.1' },
  });
  await vite.listen();
  const address = vite.httpServer!.address() as { port: number };
  gallery = `http://127.0.0.1:${address.port}/ui`;
});
test.afterAll(() => vite.close());

async function open(page: Page) {
  await page.goto(gallery);
  await expect(page.getByRole('heading', { name: 'Design system' })).toBeVisible();
  await page.evaluate(() => document.fonts.ready.then(() => undefined));
}
const note = (page: Page) => page.locator('.ui-popup');
/** A picture without a half-faded note in it. */
const still = async (page: Page, name: string) => {
  await page.evaluate(() => Promise.all(document.getAnimations().map((a) => a.finished)));
  await shot(page, name);
};
const view = (page: Page) => page.getByRole('button', { name: 'About View' });
const covers = async (a: Locator, b: Locator) => {
  const [p, q] = [(await a.boundingBox())!, (await b.boundingBox())!];
  const x = Math.min(p.x + p.width, q.x + q.width) - Math.max(p.x, q.x);
  const y = Math.min(p.y + p.height, q.y + q.height) - Math.max(p.y, q.y);
  return x > 0.5 && y > 0.5;
};

for (const colorScheme of ['dark', 'light'] as const)
  for (const [width, height] of [
    [1440, 900],
    [1024, 768],
    [390, 844],
  ] as const)
    test(`the gallery fits ${width} px in ${colorScheme}, with and without motion`, async ({
      page,
    }) => {
      const problems: string[] = [];
      page.on('pageerror', (e) => problems.push(e.message));
      page.on('console', (m) => m.type() === 'error' && problems.push(m.text()));
      await page.emulateMedia({ colorScheme, reducedMotion: 'reduce' });
      await page.setViewportSize({ width, height });
      await open(page);
      await expect(page.locator('html')).toHaveAttribute('data-theme', colorScheme);
      expect(await page.evaluate(() => document.fonts.check('14px "ORSS Bench Sans"'))).toBe(true);
      // Nothing makes the page scroll sideways, and no text is cut off.
      const wide = await page.evaluate(() =>
        [...document.querySelectorAll('html, .gallery main, .gallery main *')]
          .filter((e) => e.scrollWidth > e.clientWidth + 1 && e.clientWidth > 0)
          .filter(
            (e) => !e.closest('.ui-sr, svg, .ui-table') && getComputedStyle(e).display !== 'inline',
          )
          .map((e) => e.className || e.tagName),
      );
      expect(wide).toEqual([]);

      // With less motion asked for, nothing moves; without, it does, briefly.
      const moving = () => page.evaluate(() => document.getAnimations().length);
      const good = page.getByRole('button', { name: 'Good news' });
      const shown = page.locator('.ui-toast');
      await good.click();
      expect(await moving()).toBe(0);
      await shown.getByRole('button', { name: 'Dismiss' }).click();
      await page.emulateMedia({ colorScheme, reducedMotion: 'no-preference' });
      const longest = await good.evaluate(async (button) => {
        (button as HTMLElement).click();
        await new Promise((r) => requestAnimationFrame(r));
        return Math.max(
          0,
          ...document.getAnimations().map((a) => Number(a.effect!.getComputedTiming().endTime)),
        );
      });
      expect(longest).toBeGreaterThan(0);
      expect(longest).toBeLessThanOrEqual(250);
      await shown.getByRole('button', { name: 'Dismiss' }).click();

      await page.locator('.gallery main').evaluate((e) => e.scrollTo(0, 0));
      await page.mouse.move(0, 0);
      await still(page, `ui-${colorScheme}-${width}`);
      await view(page).scrollIntoViewIfNeeded();
      await page.locator('.gallery-bench').evaluate((e) => e.scrollIntoView({ block: 'center' }));
      await view(page).click();
      await expect(note(page)).toBeVisible();
      await still(page, `ui-${colorScheme}-${width}-note`);
      expect(problems).toEqual([]);
    });

test('a note opens by pointer, focus and click, and closes with Escape', async ({ page }) => {
  await open(page);
  await view(page).scrollIntoViewIfNeeded();
  await view(page).hover();
  await expect(note(page)).toBeVisible();
  await note(page).hover(); // One can move onto it to read or copy.
  await page.waitForTimeout(400);
  await expect(note(page)).toBeVisible();
  await page.mouse.move(300, 5);
  await expect(note(page)).toBeHidden();

  await view(page).click();
  await page.mouse.move(300, 5);
  await page.waitForTimeout(400);
  await expect(note(page)).toBeVisible(); // A click keeps it.
  await page.mouse.click(300, 5);
  await expect(note(page)).toBeHidden();

  // By keyboard alone: reaching the mark opens it, Escape closes it and the focus stays.
  await page.getByRole('combobox', { name: 'Document' }).focus();
  await page.keyboard.press('Tab');
  await expect(view(page)).toBeFocused();
  await expect(note(page)).toBeVisible();
  await expect(view(page)).toHaveAttribute('aria-expanded', 'true');
  await page.keyboard.press('Escape');
  await expect(note(page)).toBeHidden();
  await expect(view(page)).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(note(page)).toBeVisible();
  await page.keyboard.press('Tab');
  await expect(note(page)).toBeHidden();
});

for (const [width, height] of [
  [1440, 900],
  [1024, 768],
] as const)
  test(`a note covers neither the picture nor its subject at ${width} px`, async ({ page }) => {
    await page.setViewportSize({ width, height });
    await open(page);
    await page.locator('.gallery-bench').evaluate((e) => e.scrollIntoView({ block: 'center' }));
    for (const name of [/About View/, /2 caveats/]) {
      const mark = page.getByRole('button', { name });
      await mark.click();
      await expect(note(page)).toHaveCount(1);
      const subject = page.locator('[data-ui-about]').filter({ has: mark });
      expect(await covers(note(page), page.locator('[data-ui-picture]'))).toBe(false);
      expect(await covers(note(page), subject)).toBe(false);
    }
    // An item that opens makes the note taller; it still keeps off both.
    await note(page).getByText('Typed-in spectra').click();
    await expect(note(page).getByText(/typed in by hand/)).toBeVisible();
    expect(await covers(note(page), page.locator('[data-ui-picture]'))).toBe(false);
    await note(page).getByText('A synthetic sun').click();
    await expect(note(page).getByText(/typed in by hand/)).toBeHidden(); // One at a time.
  });

test.describe('on a phone', () => {
  test.use({ viewport: { width: 390, height: 844 }, hasTouch: true });
  test('a tap opens a note above the stages and beside neither picture nor mark', async ({
    page,
  }) => {
    await open(page);
    await view(page).scrollIntoViewIfNeeded();
    await view(page).tap();
    await expect(note(page)).toBeVisible();
    expect(await covers(note(page), view(page))).toBe(false);
    expect(await covers(note(page), page.locator('[data-ui-picture]'))).toBe(false);
    expect(await covers(note(page), page.locator('.ui-rail'))).toBe(false);
    await view(page).tap();
    await expect(note(page)).toBeHidden();
    await expect(page.getByRole('button', { name: /Set up/ })).toBeHidden();
    await page.getByRole('button', { name: 'Look', exact: true }).tap();
    await expect(page.getByRole('button', { name: 'Look', exact: true })).toHaveAttribute(
      'aria-current',
      'step',
    );
  });
});

test('choices work with the arrow keys and skip what is not offered', async ({ page }) => {
  await open(page);
  const card = (name: string) => page.getByRole('radio', { name });
  await card('Drone camera').focus();
  await page.keyboard.press('ArrowRight');
  await expect(card('Spectrometer')).toBeChecked();
  await page.keyboard.press('Tab');
  await expect(card('Clear')).toBeFocused(); // One tab stop for each group.
  await page.keyboard.press('ArrowLeft');
  await expect(card('None')).toBeChecked();
  await page.keyboard.press('ArrowLeft');
  await expect(card('Winter')).toBeChecked();
  await page.getByText('Landsat 8').click();
  await expect(card('Landsat 8')).toBeChecked();
});

test('a slider moves in steps and takes an exact number', async ({ page }) => {
  await open(page);
  const slider = page.getByRole('slider', { name: 'Tilt' });
  const field = page.getByRole('textbox', { name: 'Tilt, exact' });
  await slider.focus();
  await page.keyboard.press('ArrowRight');
  await expect(field).toHaveValue('13.0');
  await field.fill('12.345');
  await field.press('Enter');
  await expect(field).toHaveValue('12.345');
  await expect(slider).toHaveAttribute('aria-valuetext', '12.345°');
  await field.press('ArrowUp');
  await expect(field).toHaveValue('13.0');
  await field.press('Shift+ArrowUp');
  await expect(field).toHaveValue('18.0');
  // A value outside is refused, with the limits; Escape takes it back.
  await field.fill('75');
  await field.press('Enter');
  await expect(page.getByText('0 to 60')).toBeVisible();
  await expect(field).toHaveAttribute('aria-invalid', 'true');
  await expect(slider).toHaveAttribute('aria-valuetext', '18.0°');
  await field.press('Escape');
  await expect(field).toHaveValue('18.0');
  await expect(page.getByText('0 to 60')).toBeHidden();
});

test('a dialog keeps the focus, and Escape closes one thing at a time', async ({ page }) => {
  await open(page);
  const ask = page.getByRole('button', { name: 'Question' });
  await ask.click();
  const dialog = page.getByRole('dialog', { name: 'Stop this run?' });
  await expect(dialog.getByRole('button', { name: 'Keep running' })).toBeFocused();
  await dialog.getByRole('button', { name: 'About Stopping' }).click();
  await expect(note(page)).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(note(page)).toBeHidden();
  await expect(dialog).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();
  await expect(ask).toBeFocused();
});

test('bad news stays until it is dismissed', async ({ page }) => {
  await open(page);
  await page.getByRole('button', { name: 'Bad news' }).click();
  await page.getByRole('button', { name: 'Good news' }).click();
  await page.mouse.move(300, 5);
  await expect(page.getByText('Copied')).toBeHidden({ timeout: 10_000 });
  await expect(page.getByText('The disk is full. Nothing was saved.')).toBeVisible();
  await page.getByRole('button', { name: 'Dismiss' }).click();
  await expect(page.locator('.ui-toast')).toHaveCount(0);
});

test('the built Studio has no gallery', async ({ page }) => {
  await page.goto('/ui');
  await expect(page.getByText('There is nothing at this address')).toBeVisible();
  const assets = path.join(STUDIO, 'dist/assets');
  const traces = readdirSync(assets).filter(
    (f) => /\.(js|css)$/.test(f) && readFileSync(path.join(assets, f), 'utf8').includes('gallery-'),
  );
  expect(traces).toEqual([]);
});
