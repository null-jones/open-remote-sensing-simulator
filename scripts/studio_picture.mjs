// The screenshots of the Web Studio, of the car park example simulated as
// docs/guides/getting-started.md says: Car park example, Simulate (Quick), Look.  The first is what
// the reader then sees (light theme); the second has three pixels of its own, in the dark theme.
// Run by scripts/pictures.py against its own `orss serve`:
//   node scripts/studio_picture.mjs <server URL> <first-run.png> <look.png>
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const { chromium } = createRequire(`${root}studio/package.json`)('@playwright/test');
const [url, firstRun, look] = process.argv.slice(2);

const browser = await chromium.launch({ channel: 'chrome' });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, colorScheme: 'light' });
page.setDefaultTimeout(1_200_000);
await page.goto(url);
await page.getByRole('button', { name: 'Car park example' }).click();
await page.getByRole('button', { name: 'Simulate', exact: true }).click();
await page.locator('.simulate-bar').getByRole('link', { name: 'Look' }).click();
const image = page.getByRole('application');
await image.waitFor();
await page.mouse.move(0, 0);
await page.waitForTimeout(5000);
await page.screenshot({ path: firstRun });

await page.emulateMedia({ colorScheme: 'dark' });
await page.waitForTimeout(1500);
// three pixels: a car, the asphalt and the grass, as shares of the picture's width and height
const box = await image.boundingBox();
for (const [x, y] of [
  [0.34, 0.22],
  [0.2, 0.62],
  [0.06, 0.8],
]) {
  await image.click({ position: { x: x * box.width, y: y * box.height } });
  await page.waitForTimeout(1500);
}
await page.mouse.move(0, 0);
await page.waitForTimeout(1500);
await page.screenshot({ path: look });
await browser.close();
