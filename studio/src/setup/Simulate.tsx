/** The next step: simulate the run shown, quickly or at full quality. */
import { useMutation, useQuery } from '@tanstack/react-query';
import { useState } from 'react';

import { api, unwrap } from '../api/client';
import { useRunReport } from '../checks/report';
import { MaterialsNotice } from '../components/MaterialsNotice';
import { Failure, projectHref } from '../components/ui';
import { useWork } from '../frame/useWork';
import { useOnce } from '../lib/once';
import { navigate } from '../lib/router';
import { Button, icons, Info, Segmented } from '../ui';

type Quality = 'quick' | 'full';

/** One rounded figure: "15 s", "4 min". */
export const span = (seconds: number) => {
  if (seconds >= 90) return `${Math.round(seconds / 60)} min`;
  return `${seconds < 10 ? Math.max(1, Math.round(seconds)) : Math.round(seconds / 5) * 5} s`;
};

/** Quick until the project has its first picture; then whatever was chosen last there. */
function useQuality(slug: string, project: string) {
  const key = `orss.quality.${project}`;
  const hasPicture = useWork(slug).products.length > 0;
  const [chosen, setChosen] = useState<Quality>();
  const kept = localStorage.getItem(key);
  const quality: Quality = chosen ?? (hasPicture && kept === 'full' ? 'full' : 'quick');
  const choose = (value: Quality) => {
    setChosen(value);
    localStorage.setItem(key, value);
  };
  return [quality, choose] as const;
}

export function Simulate(props: {
  slug: string;
  project: string;
  run: string;
  stamp: string;
  blocked: boolean;
}) {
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
  const [wanted, choose] = useQuality(slug, props.project);
  // What cannot run is off, and the other quality is taken if that one can.
  const refused = (q: Quality) =>
    report.data?.qualities[q === 'quick' ? 'preview' : 'full'].can_run === false;
  const other = wanted === 'quick' ? 'full' : 'quick';
  const quality = refused(wanted) && !refused(other) ? other : wanted;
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
  const off =
    !report.data ||
    !!report.error ||
    !!problem ||
    refused(quality) ||
    props.blocked ||
    start.isPending;
  const each = { quick: times.data?.preview, full: times.data?.full };
  const label = (name: string, q: Quality) =>
    each[q] ? `${name} · ${span(each[q].typical_s)}` : name;
  const chosen = each[quality];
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
      <div className="setup-quality">
        <Segmented
          label="Quality"
          value={quality}
          onChange={choose}
          options={[
            { value: 'quick', label: label('Quick', 'quick'), disabled: refused('quick') },
            { value: 'full', label: label('Full', 'full'), disabled: refused('full') },
          ]}
        />
        <Info title="Quality" severity={refused('quick') || refused('full') ? 'caution' : 'note'}>
          {(['quick', 'full'] as const).filter(refused).map((q) => (
            <p key={q}>
              {q === 'quick' ? 'Quick' : 'Full'} cannot run:{' '}
              {report.data!.qualities[q === 'quick' ? 'preview' : 'full'].reason}
            </p>
          ))}
          <p>Quick is smaller and noisier. Full is the sensor’s own pixels and samples.</p>
          {chosen && (
            <p>
              About {span(chosen.typical_s)}: from {span(chosen.low_s)} on a quiet, fast machine to{' '}
              {span(chosen.high_s)} on a busy one.
            </p>
          )}
        </Info>
      </div>
      <Button
        kind="main"
        wide
        icon={<icons.PlayIcon />}
        disabled={off}
        onClick={() => once.start(() => start.mutate(quality === 'quick'))}
      >
        Simulate
      </Button>
    </div>
  );
}
