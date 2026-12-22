/** The next step: simulate the run shown, at full quality or as a quick look. */
import { useMutation, useQuery } from '@tanstack/react-query';

import { api, unwrap } from '../api/client';
import { useRunReport } from '../checks/report';
import { MaterialsNotice } from '../components/MaterialsNotice';
import { Failure, projectHref } from '../components/ui';
import { useOnce } from '../lib/once';
import { navigate } from '../lib/router';
import { Button, icons } from '../ui';

const span = (seconds: number) =>
  seconds < 90 ? `${Math.max(1, Math.round(seconds))} s` : `${Math.round(seconds / 60)} min`;

export function Simulate(props: { slug: string; run: string; stamp: string; blocked: boolean }) {
  const { slug, run, stamp } = props;
  const report = useRunReport(slug, run, stamp);
  const times = useQuery({
    queryKey: ['run-estimate', slug, run, stamp],
    placeholderData: (before) => before,
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/runs/{name}/estimate', {
          params: { path: { slug, name: run } },
        }),
      ),
  });
  const once = useOnce();
  const start = useMutation({
    mutationFn: (preview: boolean) =>
      unwrap(
        api.POST('/api/v1/projects/{slug}/jobs', {
          params: { path: { slug } },
          body: {
            operation: 'render.run',
            parameters: { preview, live_preview: !preview },
            run_name: run,
            inputs: [],
          },
        }),
      ),
    onSuccess: (job) => navigate(projectHref(slug, 'runs', job.job_id)),
    onSettled: once.done,
  });
  const problem = report.data?.materials_problem;
  const off = !report.data || !!report.error || !!problem || props.blocked || start.isPending;
  const range = (t: { low_s: number; high_s: number }) => `${span(t.low_s)} to ${span(t.high_s)}`;
  return (
    <div className="setup-next">
      {problem && <MaterialsNotice problem={problem} />}
      {/* The picture says why, in full; this says that it is the reason here too. */}
      {report.error && (
        <p className="setup-why" role="note">
          The documents have errors.
        </p>
      )}
      {start.error && <Failure title="Not started." error={start.error} />}
      <Button
        kind="main"
        wide
        icon={<icons.PlayIcon />}
        disabled={off}
        aria-describedby="setup-time"
        onClick={() => once.start(() => start.mutate(false))}
      >
        Simulate
      </Button>
      <span className="setup-times">
        <span id="setup-time" className="ui-unit">
          {times.data ? range(times.data.full) : '–'}
        </span>
        <Button
          kind="quiet"
          disabled={off}
          title={times.data ? range(times.data.preview) : undefined}
          onClick={() => once.start(() => start.mutate(true))}
        >
          Quick look
        </Button>
      </span>
    </div>
  );
}
