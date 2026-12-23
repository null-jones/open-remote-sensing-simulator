import { createProject, expect, shot, test } from './server';

test('start a run, watch it, cancel it, read a failure, remove it', async ({ page, request }) => {
  await createProject(request, 'runs');
  await page.goto('/p/runs/runs');
  await expect(page.getByRole('heading', { name: 'Nothing has run yet' })).toBeVisible();

  await page.getByLabel('Operation').selectOption('test.sleep_count');
  // Short names; what they mean is behind the icon, and nothing shows an address of the API.
  await expect(page.locator('form')).not.toContainText('live');
  await page.getByRole('button', { name: 'About Step interval (s)' }).click();
  await expect(page.getByRole('group', { name: 'Step interval (s)' })).toContainText(/\w/);
  await page.keyboard.press('Escape');
  await page.getByLabel(/^Steps/).fill('600');
  await page.getByLabel(/^Step interval/).fill('0.1');
  await page.getByLabel(/^Label/).fill('Long count');
  // A double click starts one run.
  await page.getByRole('button', { name: 'Start run' }).dblclick();
  const long = page.getByTestId('job').filter({ hasText: 'Long count' });
  await expect(long).toContainText('running');
  await expect(page.getByTestId('job')).toHaveCount(1);
  await expect(long).toContainText(/step \d+ of 600/);
  const first = await long.locator('progress').getAttribute('value');
  await expect
    .poll(async () => Number(await long.locator('progress').getAttribute('value')))
    .toBeGreaterThan(Number(first));
  await shot(page, '09-run-progress');
  await long.getByRole('button', { name: 'Cancel' }).click();
  await expect(long.locator('.badge')).toHaveText('cancelled');
  // A cancelled run shows its log without a further click.
  await long.locator('.job-title').click();
  await expect(long.getByLabel('Log', { exact: true })).toBeVisible();

  await page.getByLabel('Operation').selectOption('test.fail');
  await page.getByLabel(/^Message/).fill('the atmosphere table is missing');
  await page.getByRole('button', { name: 'Start run' }).click();
  const failed = page.getByTestId('job').filter({ hasText: 'test.fail' });
  await expect(failed.getByRole('alert')).toContainText('the atmosphere table is missing');
  await failed.locator('.job-title').click();
  // So does a failed one.
  await expect(failed.getByRole('heading', { name: /log/i })).toBeVisible();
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

test('a finished run shows everything it logged', async ({ page, request }) => {
  await createProject(request, 'logs');
  const submitted = await request.post('/api/v1/projects/logs/jobs', {
    data: { operation: 'test.sleep_count', parameters: { steps: 60, step_interval_s: 0 } },
  });
  const job = (await submitted.json()) as { job_id: string };
  await expect
    .poll(async () => (await (await request.get(`/api/v1/jobs/${job.job_id}`)).json()).state)
    .toBe('succeeded');
  const logged: string[] = [];
  page.on('request', (r) => {
    if (r.url().includes(`/jobs/${job.job_id}/log`)) logged.push(r.url());
  });
  await page.goto(`/p/logs/runs/${job.job_id}`);
  // A finished run keeps its log one click away, and does not ask for it until then.
  await expect(page.getByText('Details', { exact: true })).toBeVisible();
  await expect(page.getByTestId('job').locator('.badge')).toHaveText('succeeded');
  await expect(page.getByLabel('Log', { exact: true })).toHaveCount(0);
  expect(logged).toEqual([]);
  await page.getByText('Details', { exact: true }).click();
  const log = page.getByLabel('Log', { exact: true });
  // The status carries only the last lines, the list none: all sixty come from the log route.
  await expect(log).toContainText('finished step 1\n');
  await expect(log).toContainText('finished step 60');
  await expect(page.getByRole('heading', { name: 'Log', exact: true })).toBeVisible();
  await shot(page, '25-finished-run-log');
});
