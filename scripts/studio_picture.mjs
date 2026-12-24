// The screenshots of the Web Studio, of the car park example simulated as
// docs/guides/getting-started.md says: Car park example, Simulate (Quick), Look.  The first is what
// the reader then sees (light theme); the second is the dark theme with
// the picture in colour infrared.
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
// the same three pixels, with the picture in colour infrared
await page.locator('input[value="cir"]').check({ force: true, timeout: 30_000 });
await page.waitForTimeout(3000);
await page.mouse.move(0, 0);
await page.waitForTimeout(1500);
await page.screenshot({ path: look });
await browser.close();
