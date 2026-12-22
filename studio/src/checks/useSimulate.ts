import { useMutation } from '@tanstack/react-query';

import { api, unwrap } from '../api/client';
import { projectHref } from '../components/ui';
import { useOnce } from '../lib/once';
import { navigate } from '../lib/router';
import { useRunReport, type Report } from './report';

/** Whether the saved run can be simulated as a preview, whatever its full quality can. */
export const canPreview = (report: Report | undefined) =>
  !!report && !report.materials_problem && report.qualities.preview.can_run;

/** The one button that starts a preview simulation of the saved run. */
export function useSimulate(
  slug: string,
  name: string,
  stamp: string,
  dirty: boolean,
  enabled: boolean,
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
            parameters: { preview: true },
            run_name: name,
            inputs: [],
          },
        }),
      ),
    onSuccess: (job) => navigate(projectHref(slug, 'runs', job.job_id)),
    onSettled: once.done,
  });
  const ready = canPreview(report.data) && !report.error && !dirty;
  return {
    disabled: !ready || start.isPending,
    error: start.error,
    start: () => once.start(() => start.mutate()),
  };
}
