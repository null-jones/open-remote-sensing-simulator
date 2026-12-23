import { useMutation } from '@tanstack/react-query';

import { api, unwrap } from '../api/client';
import { projectHref } from '../components/ui';
import { useOnce } from '../lib/once';
import { navigate } from '../lib/router';
import { useRunReport, type Report } from './report';

export type Quality = 'preview' | 'full';

/** Whether the saved run can be simulated at `quality`, whatever the other one can. */
export const canRun = (report: Report | undefined, quality: Quality) =>
  !!report && !report.materials_problem && report.qualities[quality].can_run;

export const canPreview = (report: Report | undefined) => canRun(report, 'preview');

/** The one place that starts a simulation of the saved run, quick unless told otherwise, always
 * with the live picture. `before` runs first; false from it starts nothing. */
export function useSimulate(
  slug: string,
  name: string,
  stamp: string,
  dirty: boolean,
  enabled: boolean,
  quality: Quality = 'preview',
  before?: () => Promise<boolean>,
) {
  const report = useRunReport(slug, name, stamp, enabled);
  const once = useOnce();
  const start = useMutation({
    mutationFn: () =>
      unwrap(
        api.POST('/api/v1/projects/{slug}/jobs', {
          params: { path: { slug } },
          body: {
            operation: 'render.run',
            parameters: { preview: quality === 'preview', live_preview: true },
            run_name: name,
            inputs: [],
          },
        }),
      ),
    onSuccess: (job) => navigate(projectHref(slug, 'runs', job.job_id)),
    onSettled: once.done,
  });
  const ready = canRun(report.data, quality) && !report.error && !dirty;
  return {
    report: report.data,
    /** The run could not be checked at all. */
    unchecked: !!report.error && !report.data,
    disabled: !ready || start.isPending,
    pending: start.isPending,
    error: start.error,
    start: () =>
      once.start(
        () =>
          void (before ? before() : Promise.resolve(true)).then((go) =>
            go ? start.mutate() : once.done(),
          ),
      ),
  };
}
