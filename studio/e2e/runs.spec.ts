import { createProject, expect, shot, test } from './server';

test('start a run, watch it, cancel it, read a failure, remove it', async ({ page, request }) => {
  await createProject(request, 'runs');
  await page.goto('/p/runs/runs');
  await expect(page.getByRole('heading', { name: 'Nothing has run yet' })).toBeVisible();

  await page.getByLabel('Operation').selectOption('test.sleep_count');
  await page.getByLabel(/^steps/).fill('600');
  await page.getByLabel(/^step_interval_s/).fill('0.1');
  await page.getByLabel(/^Label/).fill('Long count');
  await page.getByRole('button', { name: 'Start run' }).click();
  const long = page.getByTestId('job').filter({ hasText: 'Long count' });
  await expect(long).toContainText('running');
  await expect(long).toContainText(/step \d+ of 600/);
  const first = await long.locator('progress').getAttribute('value');
  await expect
    .poll(async () => Number(await long.locator('progress').getAttribute('value')))
    .toBeGreaterThan(Number(first));
  await shot(page, '09-run-progress');
  await long.getByRole('button', { name: 'Cancel' }).click();
  await expect(long.locator('.badge')).toHaveText('cancelled');

  await page.getByLabel('Operation').selectOption('test.fail');
  await page.getByLabel(/^message/).fill('the atmosphere table is missing');
  await page.getByRole('button', { name: 'Start run' }).click();
  const failed = page.getByTestId('job').filter({ hasText: 'test.fail' });
  await expect(failed.getByRole('alert')).toContainText('the atmosphere table is missing');
  await failed.locator('.job-title').click();
  await expect(failed).toContainText('Job id');
  await shot(page, '10-run-failed');

  await failed.getByRole('button', { name: 'Remove this run…' }).click();
  await page.getByRole('button', { name: 'Delete run and outputs' }).click();
  await expect(failed).toHaveCount(0);
});

test('a reload during a run keeps following it', async ({ page, request }) => {
  await createProject(request, 'reload');
  const job = await request.post('/api/v1/projects/reload/jobs', {
    data: { operation: 'test.sleep_count', parameters: { steps: 60, step_interval_s: 0.1 } },
  });
  expect(job.status()).toBe(202);
  await page.goto('/p/reload/runs');
  await expect(page.getByTestId('job')).toContainText('running');
  await page.reload();
  await expect(page.getByTestId('job').locator('.badge')).toHaveText('succeeded');
});
