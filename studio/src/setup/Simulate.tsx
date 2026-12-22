/** The next step: simulate the run shown, quickly or at full quality. */
import { useMutation } from '@tanstack/react-query';

import { api, unwrap } from '../api/client';
import type { Report } from '../checks/report';
import { MaterialsNotice } from '../components/MaterialsNotice';
import { SimpleShapesNotice } from '../components/SimpleShapesNotice';
import { Failure, projectHref } from '../components/ui';
import { useCannotSimulate } from '../frame/useCannotSimulate';
import { useOnce } from '../lib/once';
import { navigate } from '../lib/router';
import { Button, icons, Info, Segmented } from '../ui';
import { saved } from './documents';
import { qualityLabel, refused, simulateState, span, type Quality, type useTimes } from './quality';

export function Simulate(props: {
  slug: string;
  run: string;
  report: Report | undefined;
  /** The check could not be made: the documents have errors. */
  broken: boolean;
  times: ReturnType<typeof useTimes>['data'];
  quality: Quality;
  onQuality: (quality: Quality) => void;
  blocked: boolean;
}) {
  const { slug, run, report, times, quality } = props;
  const once = useOnce();
  const { offline, reason } = useCannotSimulate();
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
  const problem = report?.materials_problem;
  const state = simulateState(report, quality, props.broken, props.blocked);
  const off = state.off || offline || !!reason || start.isPending;
  const each = { quick: times?.preview, full: times?.full };
  const chosen = each[quality];
  const unfit = (['quick', 'full'] as const).filter((q) => refused(report, q));
  // What was just changed goes first: the job takes the documents as they stand.
  const go = () =>
    once.start(() => {
      const bad = document.querySelector<HTMLElement>('.setup [aria-invalid="true"]');
      if (bad) {
        bad.focus();
        once.done();
        return;
      }
      void saved(slug).then((all) => {
        if (all) start.mutate(quality === 'quick');
        else once.done();
      });
    });
  return (
    <div className="setup-next">
      {problem && <MaterialsNotice problem={problem} />}
      {report?.simple_shapes && <SimpleShapesNotice />}
      {/* The picture says why, in full; this says that it is the reason here too. */}
      {(reason ?? state.why) && (
        <p className="setup-why" role="note">
          {reason ?? state.why}
        </p>
      )}
      {start.error && <Failure title="Not started." error={start.error} />}
      <div className="setup-quality">
        <Segmented
          label="Quality"
          value={quality}
          onChange={props.onQuality}
          options={[
            {
              value: 'quick',
              label: qualityLabel('Quick', each.quick),
              disabled: refused(report, 'quick'),
            },
            {
              value: 'full',
              label: qualityLabel('Full', each.full),
              disabled: refused(report, 'full'),
            },
          ]}
        />
        <Info title="Quality" severity={unfit.length ? 'caution' : 'note'}>
          {unfit.map((q) => (
            <p key={q}>
              {q === 'quick' ? 'Quick' : 'Full'} cannot run:{' '}
              {report!.qualities[q === 'quick' ? 'preview' : 'full'].reason}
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
      <Button kind="main" wide icon={<icons.PlayIcon />} disabled={off} onClick={go}>
        Simulate
      </Button>
    </div>
  );
}
