// Draws the brand PNGs from the SVGs that scripts/brand.py writes, with Google Chrome through the
// Studio's Playwright (`mise run studio-setup` first).  Usage: node scripts/brand_png.mjs
import { createRequire } from 'node:module';
import { readFileSync, rmSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const { chromium } = createRequire(`${root}studio/package.json`)('@playwright/test');
const out = `${root}docs/assets/brand/`;

// [source, target, width, height]
const PNGS = [
  ['favicon.svg', 'favicon-16.png', 16, 16],
  ['favicon.svg', 'favicon-32.png', 32, 32],
  ['favicon.svg', 'icon-180.png', 180, 180],
  ['favicon.svg', 'icon-512.png', 512, 512],
  ['logo-light.svg', 'logo-light.png', 986, 256],
  ['logo-dark.svg', 'logo-dark.png', 986, 256],
  ['social.svg', 'social.png', 1280, 640],
];

const browser = await chromium.launch({ channel: 'chrome' });
const page = await browser.newPage();
for (const [source, target, width, height] of PNGS) {
  const data = readFileSync(out + source).toString('base64');
  await page.setViewportSize({ width, height });
  await page.setContent(
    `<style>body{margin:0}img{display:block;width:${width}px;height:${height}px}</style>` +
      `<img src="data:image/svg+xml;base64,${data}">`,
  );
  await page.locator('img').evaluate((img) => img.decode());
  await page.screenshot({ path: out + target, omitBackground: true });
}
await browser.close();
// The social picture is used as a PNG only; its SVG holds a whole photograph-sized image.
rmSync(`${out}social.svg`);
