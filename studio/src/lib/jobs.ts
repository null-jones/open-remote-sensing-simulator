/** The project's jobs, and which of them wrote each image. */
import { useQuery } from '@tanstack/react-query';

import { api, unwrap, type Schema } from '../api/client';

type Job = Schema<'JobStatus'>;

export const jobsQuery = (slug: string) => ({
  queryKey: ['jobs', slug],
  queryFn: () =>
    unwrap(
      api.GET('/api/v1/projects/{slug}/jobs', {
        params: { path: { slug }, query: { limit: 100 } },
      }),
    ),
});

export const useJobs = (slug: string) => useQuery({ ...jobsQuery(slug), refetchInterval: 5_000 });

/** What a person calls a job: its label, else the run it simulated, else the operation. */
export const jobTitle = (job: Job) =>
  job.label || job.inputs.find((i) => i.kind === 'run')?.name || job.operation;

export const jobOf = (jobs: Job[], productPath: string) =>
  jobs.find((j) => j.output_path && productPath.startsWith(`${j.output_path}/`));
