/** The next step: simulate the run shown, quickly or at full quality. */
import { useSyncExternalStore } from 'react';

import { connection } from '../api/client';
import type { Report } from '../checks/report';
import { useSimulate } from '../checks/useSimulate';
import { RendererNotice } from '../components/RendererNotice';
import { SimpleShapesNotice } from '../components/SimpleShapesNotice';
import { Failure } from '../components/ui';
import { useNeeded } from '../getdata/models';
import { SceneNotice } from '../getdata/SceneNotice';
import { useMissingRenderer } from '../lib/info';
import { Button, icons, Info, Segmented } from '../ui';
import { saved } from './documents';
import { qualityLabel, refused, simulateState, span, type Quality, type useTimes } from './quality';

export function Simulate(props: {
  slug: string;
  run: string;
  report: Report | undefined;
  /** The scene the run is of, once known. */
  scene: string | undefined;
  /** Of the documents the report is of. */
  stamp: string;
  /** The check could not be made: the documents have errors. */
  broken: boolean;
  /** The check of the documents as they are has not arrived. */
  checking: boolean;
  times: ReturnType<typeof useTimes>['data'];
  quality: Quality;
  onQuality: (quality: Quality) => void;
  blocked: boolean;
}) {
  const { slug, run, report, times, quality } = props;
  // The server's absence is already said by the line under the top bar.
  const offline = useSyncExternalStore(connection.subscribe, () => !connection.reachable);
  const renderer = useMissingRenderer();
  // What was just changed goes first: the job takes the documents as they stand.
  const before = async () => {
    const bad = document.querySelector<HTMLElement>('.setup [aria-invalid="true"]');
    if (!bad) return saved(slug);
    bad.focus();
    return false;
  };
  const start = useSimulate(
    slug,
    run,
    props.stamp,
    false,
    true,
    quality === 'quick' ? 'preview' : 'full',
    before,
  );
  // ``null`` once the check says there is no problem; ``undefined`` if it could not be made
  const problem = report && (report.materials_problem ?? null);
  const needed = useNeeded(slug, props.scene);
  const lacking = needed.lacking;
  const state = simulateState(report, quality, props.broken, props.blocked);
  const off = state.off || offline || !!renderer || start.pending;
  const each = { quick: times?.preview, full: times?.full };
  const chosen = each[quality];
  const unfit = (['quick', 'full'] as const).filter((q) => refused(report, q));
  return (
    <div className="setup-next">
      <SceneNotice problem={problem} checking={props.checking} needed={needed} />
      {report?.simple_shapes && <SimpleShapesNotice />}
      {/* The picture says why, in full; this says that it is the reason here too. */}
      {state.why && (
        <p className="setup-why" role="note">
          {state.why}
        </p>
      )}
      {renderer && <RendererNotice renderer={renderer} />}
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
              {lacking
                ? '3D models are not here.'
                : report!.qualities[q === 'quick' ? 'preview' : 'full'].reason}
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
      <Button kind="main" wide icon={<icons.PlayIcon />} disabled={off} onClick={start.start}>
        Simulate
      </Button>
    </div>
  );
}
