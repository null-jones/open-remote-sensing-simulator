/**
 * WP-2.14m: the Studio gets the data itself. The server is an installed ORSS on an empty
 * computer (e2e/data_server.py) and the downloads come from e2e/downloads.py on this computer.
 */
import {
  bar,
  CAN_RENDER,
  getData,
  HAS_DATA_V1,
  line,
  looks,
  ready,
  spectraNote,
  sunNote,
  withServer,
} from './computer';
import { expect, shot, test as base } from './server';

base('first start: one button, one bar, in every tab, across a reload', async ({ page }) => {
  await withServer({}, async (server) => {
    server.control = { '*': { rate: 700_000 } };
    await page.goto(server.url);
    await expect(line(page)).toContainText('Some data is not here yet.');
    await expect(getData(page)).toHaveText(/Get data · 7\.\d MB/);
    // WP-2.17f: the getting-started guide's example is the next step, and first.
    const examples = page.locator('.start-actions button');
    await expect(examples.first()).toHaveText('Car park example');
    await expect(page.getByRole('button', { name: 'Car park example' })).toHaveAttribute(
      'data-kind',
      'main',
    );
    await line(page).getByRole('button', { name: 'About Data' }).click();
    await expect(line(page)).toContainText('Material spectra');
    await expect(line(page)).toContainText('CC BY 4.0');
    await expect(line(page)).toContainText('Not included in this copy of ORSS');
    await looks(page, 'd1-start-info');
    await page.keyboard.press('Escape');
    await looks(page, 'd1-start');

    const other = await page.context().newPage();
    await other.goto(server.url);
    await expect(getData(other)).toBeVisible();

    // By keyboard.
    await getData(page).focus();
    await page.keyboard.press('Enter');
    await expect(bar(page)).toBeVisible();
    await expect(page.getByRole('region', { name: 'Data' })).toBeFocused();
    await expect(page.getByRole('region', { name: 'Data' })).toContainText(/ of 7\.\d MB/);
    await expect(getData(page)).toHaveCount(0);
    await expect(bar(other)).toBeVisible({ timeout: 15_000 });
    await expect(page.getByRole('region', { name: 'Data' })).toContainText('left', {
      timeout: 15_000,
    });
    await looks(page, 'd1-running');

    await page.reload();
    await expect(bar(page)).toBeVisible();
    await expect(page.getByRole('region', { name: 'Data' })).toContainText(/ of 7\.\d MB/);

    // Work goes on: the flat site needs nothing.
    await page.getByRole('button', { name: 'Flat site example' }).click();
    await expect(page).toHaveURL(/\/view3d\/run\/flat_site/);
    await expect(bar(page)).toBeVisible();

    await page.getByRole('button', { name: 'Cancel' }).click();
    await expect(bar(page)).toHaveCount(0);
    await expect(bar(other)).toHaveCount(0, { timeout: 15_000 });
    await page.goto(server.url);
    // What came stays: there is less to get.
    await expect(getData(page)).toBeVisible();
    await expect(page.getByRole('alert')).toHaveCount(0);

    server.control = { '*': { rate: 2_500_000 } };
    // The other tab learns first that the fetch has ended, and closes the plan both share.
    await page.route('**/api/v1/jobs/*', async (route) => {
      await new Promise((done) => setTimeout(done, 1_500));
      await route.continue();
    });
    await getData(page).click();
    await expect(ready(page)).toBeVisible({
      timeout: 30_000,
    });
    await looks(page, 'd1-ready');
    await expect(ready(page)).toHaveCount(0, { timeout: 15_000 });
    await expect(line(page)).toHaveCount(0);
    await expect(getData(other)).toHaveCount(0, { timeout: 15_000 });
    await other.close();
  });
});

for (const [what, how, said] of [
  ['offline', { '*': { mode: 'offline' } }, 'The site could not be reached.'],
  ['broken off', { '*': { mode: 'cut', after: 400_000 } }, 'The download broke off.'],
  ['a site that refuses', { '*': { mode: 'status' } }, 'The site could not be reached.'],
] as const)
  base(`failure: ${what}, then on from where it stopped`, async ({ page }) => {
    await withServer({}, async (server) => {
      server.control = how;
      await page.goto(server.url);
      await getData(page).click();
      const status = page.locator('.data-line').filter({ hasText: said });
      await expect(status).toBeVisible({ timeout: 60_000 });
      await looks(page, `d3-${what.replaceAll(' ', '-')}`);
      // Still said after a reload, with the same way on.
      await page.reload();
      await expect(status).toBeVisible();
      server.control = {};
      await status.getByRole('button', { name: 'Try again' }).click();
      await expect(ready(page)).toBeVisible({ timeout: 30_000 });
      await expect(getData(page)).toHaveCount(0);
      if (what === 'broken off')
        expect(server.requests.some((r) => r.endsWith('bytes=400000-'))).toBe(true);
    });
  });

base('failure: a full disk is said plainly', async ({ page }) => {
  await withServer({ huge: ['ecosis.parquet'] }, async (server) => {
    await page.goto(server.url);
    await getData(page).click();
    const status = page.locator('.data-line').filter({ hasText: 'The disk is full.' });
    await expect(status).toBeVisible({ timeout: 30_000 });
    await expect(status.getByRole('button', { name: 'Try again' })).toBeVisible();
    await looks(page, 'd3-disk-full');
  });
});

base('what is missing has the button where it is missing', async ({ page }) => {
  // With the real files, spectra that build, so that the colours can be seen to arrive.
  const real = HAS_DATA_V1;
  await withServer({ shipped: real }, async (server) => {
    await page.goto(server.url);
    await page.getByRole('button', { name: 'Car park example' }).click();
    await expect(spectraNote(page)).toContainText('This scene needs material spectra.');
    await expect(
      spectraNote(page).getByRole('button', { name: /^Get spectra · [\d.]+ MB$/ }),
    ).toBeVisible({ timeout: 15_000 });
    const models = page.getByRole('note', { name: 'Vehicle models' });
    await expect(models).toHaveText('Cars here are simple shapes.');
    // One button at a time: the 3D view keeps its mark and leaves the button to the notice.
    const view = page.locator('.view3d .toolbar').first();
    await expect(view.getByText('Colours missing')).toBeVisible({ timeout: 60_000 });
    for (const width of [390, 1280]) {
      await page.setViewportSize({ width, height: 844 });
      await expect(
        page.getByRole('button', { name: /^Get (data|spectra) · / }).filter({ visible: true }),
      ).toHaveCount(1);
      await expect(view.getByRole('button', { name: 'About the missing colours' })).toBeVisible();
    }
    // WP-2.17f: with their longer names both buttons stay inside the panel.
    await page.setViewportSize({ width: 1280, height: 800 });
    const box = (await spectraNote(page).boundingBox())!;
    for (const button of await spectraNote(page).locator('button').all()) {
      const at = (await button.boundingBox())!;
      expect(at.x + at.width).toBeLessThanOrEqual(box.x + box.width);
    }
    await looks(page, 'd2-setup');
    await spectraNote(page).getByRole('button', { name: 'About Data' }).click();
    await looks(page, 'd2-setup-info');
    await page.keyboard.press('Escape');
    await page.goto(`${server.url}/p/example/documents/run/car_park`);
    await expect(spectraNote(page).getByRole('button', { name: /^Get spectra · / })).toBeVisible();
    await looks(page, 'd2-run-check');

    // With the spectra there, the sun is what is left.
    await page.goto(`${server.url}/p/example/view3d/run/car_park`);
    server.control = { '*': { rate: 4_000_000 } };
    await spectraNote(page)
      .getByRole('button', { name: /^Get spectra · / })
      .click();
    await expect(spectraNote(page)).toContainText('Getting data…');
    // The page updates by itself.
    await expect(spectraNote(page)).toHaveCount(0, { timeout: 60_000 });
    if (real) await expect(view.getByText('Colours missing')).toHaveCount(0, { timeout: 90_000 });
    await expect(sunNote(page)).toContainText(real ? 'Sun and gas missing.' : 'No measured sun.');
    await expect(sunNote(page).getByRole('button', { name: /^Get data · / })).toBeVisible();
    await looks(page, 'd2-sun');
    await sunNote(page)
      .getByRole('button', { name: /^Get data · / })
      .click();
    await expect(sunNote(page)).toHaveCount(0, { timeout: 30_000 });
  });
});

base('About lists the data, with size, licence and source behind the mark', async ({ page }) => {
  await withServer({}, async (server) => {
    await page.goto(server.url);
    await page.getByRole('button', { name: 'About ORSS' }).click();
    const about = page.getByRole('dialog');
    await expect(about.getByRole('heading', { name: 'Data' })).toBeVisible();
    await expect(about.getByRole('listitem')).toHaveCount(3);
    await expect(about.getByRole('listitem').first()).toHaveText('Material spectra · not here');
    await looks(page, 'd4-about');
    const gas = about.getByRole('listitem').filter({ hasText: 'Gas absorption table' });
    await gas.getByRole('button', { name: 'About Gas absorption table' }).focus();
    await page.keyboard.press('Enter');
    await expect(gas).toContainText('Not included in this copy of ORSS');
    await expect(gas.getByRole('link', { name: 'Source' })).toHaveAttribute(
      'href',
      'https://example.invalid/gas',
    );
    await looks(page, 'd4-about-info');
    await page.keyboard.press('Escape');
    await expect(about).toBeVisible();

    // The same button under the list.
    server.control = { '*': { rate: 2_000_000 } };
    const get = about.getByRole('button', { name: /^Get data · / });
    await get.focus();
    await page.keyboard.press('Enter');
    await expect(about).toContainText('Getting data…');
    // The focus stays in the dialog, where the button was.
    await expect(about.locator(':focus')).toContainText('Getting data…');
    await expect(about.getByRole('listitem').first()).toHaveText('Material spectra', {
      timeout: 60_000,
    });
    await expect(get).toHaveCount(0);
    await looks(page, 'd4-about-got');
    // The next Tab goes on in the dialog.
    await page.keyboard.press('Tab');
    await expect(about.locator(':focus')).toHaveCount(1);
  });
});

base('from an empty computer to a simulated car park', async ({ page }) => {
  base.skip(!CAN_RENDER || !HAS_DATA_V1, 'needs Mitsuba and the data-v1 files');
  base.setTimeout(600_000);
  await withServer({ shipped: true }, async (server) => {
    await page.goto(server.url);
    // Spectra, sun and gas table; the extras are not counted.
    await expect(getData(page)).toHaveText('Get data · 22 MB');
    await looks(page, 'd6-shipped-start');
    await getData(page).click();
    await expect(ready(page)).toBeVisible({ timeout: 60_000 });
    await expect(line(page)).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'Car park example' })).toHaveAttribute(
      'data-kind',
      'main',
    );
    await page.getByRole('button', { name: 'Car park example' }).click();
    const simulate = page.getByRole('button', { name: 'Simulate' });
    await expect(simulate).toBeEnabled({ timeout: 120_000 });
    await expect(spectraNote(page)).toHaveCount(0);
    await expect(sunNote(page)).toHaveCount(0);
    await expect(page.getByRole('application')).toHaveAttribute('data-detail', 'full', {
      timeout: 120_000,
    });
    await expect(page.getByText('Colours missing')).toHaveCount(0);
    await shot(page, 'd5-car-park-set-up');
    await simulate.click();
    const look = page.locator('.simulate-bar').getByRole('link', { name: 'Look' });
    await expect(look).toBeVisible({ timeout: 300_000 });
    await look.click();
    await expect(page.locator('.look-pins tr')).toHaveCount(3, { timeout: 60_000 });
    await shot(page, 'd5-car-park-look');
    await page.getByRole('button', { name: /caveats?, worst/ }).click();
    await expect(page.getByText('No gas absorption')).toHaveCount(0);
    await expect(page.getByText('Synthetic sun')).toHaveCount(0);
  });
});

base('a picture made without them offers them for the next one', async ({ page }) => {
  base.skip(!CAN_RENDER, 'needs Mitsuba');
  base.setTimeout(400_000);
  await withServer({ gas: true }, async (server) => {
    await page.goto(server.url);
    await page.getByRole('button', { name: 'Flat site example' }).click();
    await page.getByRole('button', { name: 'Simulate' }).click({ timeout: 60_000 });
    const look = page.locator('.simulate-bar').getByRole('link', { name: 'Look' });
    await expect(look).toBeVisible({ timeout: 300_000 });
    await look.click();
    await page.getByRole('button', { name: /caveats?, worst/ }).click();
    await page.locator('summary', { hasText: 'Synthetic sun' }).click();
    const inside = page.locator('details[open]');
    await expect(inside.getByRole('button', { name: /^Get sun · / })).toBeVisible();
    await looks(page, 'd2-look-caveat');
    await inside.getByRole('button', { name: /^Get sun · / }).click();
    await expect(ready(page)).toBeVisible({ timeout: 60_000 });
  });
});

base('everything came with the application: nothing to get, and it is said', async ({ page }) => {
  base.skip(!CAN_RENDER || !HAS_DATA_V1, 'needs Mitsuba and the data-v1 files');
  base.setTimeout(400_000);
  await withServer({ included: true }, async (server) => {
    await page.goto(server.url);
    await expect(page.getByRole('button', { name: 'Car park example' })).toBeVisible();
    await expect(line(page)).toHaveCount(0);
    await expect(getData(page)).toHaveCount(0);
    await looks(page, 'd7-included-start');
    await page.getByRole('button', { name: 'Car park example' }).click();
    await expect(page.getByRole('button', { name: 'Simulate' })).toBeEnabled({
      timeout: 120_000,
    });
    // The view is drawn before anything is said to be missing from it, or not.
    await expect(page.getByRole('application')).toHaveAttribute('data-detail', 'full', {
      timeout: 120_000,
    });
    await expect(spectraNote(page)).toHaveCount(0);
    await expect(sunNote(page)).toHaveCount(0);
    await expect(page.getByText('Colours missing')).toHaveCount(0);
    await expect(getData(page)).toHaveCount(0);
    await looks(page, 'd7-included-set-up');

    await page.getByRole('button', { name: 'About ORSS' }).click();
    const about = page.getByRole('dialog');
    await expect(
      about.getByRole('button', { name: /^Get data · / }).filter({ visible: true }),
    ).toHaveCount(0);
    for (const [title, credit, licence] of [
      ['material spectra (starter pack)', 'spectra.NOTICE.txt', 'mixed, by file'],
      ['TSIS-1 HSRS measured solar spectrum', 'Coddington', 'CC BY 4.0'],
      ['gas absorption table', 'HITRAN2024', 'see the notice'],
    ]) {
      const entry = about.getByRole('listitem').filter({ hasText: title! });
      await expect(entry).toContainText('· included');
      await entry.getByRole('button', { name: new RegExp('^About ') }).click();
      await expect(entry).toContainText(credit!);
      await expect(entry).toContainText(licence!);
      await expect(entry.getByRole('link', { name: 'Source' })).toBeVisible();
      await page.keyboard.press('Escape');
    }
    await looks(page, 'd7-included-about');

    // What only experts need is folded away, each with a button of its own.
    const extra = about.locator('details li');
    await expect(extra.first()).toBeHidden();
    await about.getByText('Extras').click();
    await expect(extra).toHaveCount(2);
    for (const entry of await extra.all()) {
      await expect(entry).toContainText('· not here');
      await expect(entry.getByRole('button', { name: /^Get · / })).toBeVisible();
    }
    await looks(page, 'd7-included-extras');
    expect(server.requests).toEqual([]);
  });
});
