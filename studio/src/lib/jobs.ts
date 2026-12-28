/** The project's jobs, and which of them wrote each image. */
import { useQuery } from '@tanstack/react-query';

import { api, unwrap, type Schema } from '../api/client';
import { FOLLOW } from './poll';

type Job = Schema<'JobStatus'>;

export const jobsQuery = (slug: string) => ({
  queryKey: ['jobs', slug],
  meta: FOLLOW,
  // A download of 3D models is not work of the project: the bar above the page shows it.
  queryFn: async () => {
    const listed = await unwrap(
      api.GET('/api/v1/projects/{slug}/jobs', {
        params: { path: { slug }, query: { limit: 100 } },
      }),
    );
    // A set's builds and previews are shown under Datasets, not as runs.
    return {
      ...listed,
      // A scene of a place is made on its own page.
      jobs: listed.jobs.filter(
        (j) =>
          !['models.fetch', 'scene.from_map', 'product.export'].includes(j.operation) &&
          !j.operation.startsWith('dataset.'),
      ),
    };
  },
});

export const useJobs = (slug: string) => useQuery(jobsQuery(slug));

/** What a person calls a job: its label, else the run it simulated, else the operation. */
export const jobTitle = (job: Job) =>
  job.label || job.inputs.find((i) => i.kind === 'run')?.name || job.operation;

export const jobOf = (jobs: Job[], productPath: string) =>
  jobs.find((j) => j.output_path && productPath.startsWith(`${j.output_path}/`));
