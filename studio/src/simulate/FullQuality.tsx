/** Beside a finished quick picture: the same saved run at full quality, with what it costs. */
import { useId } from 'react';

import { useSimulate } from '../checks/useSimulate';
import { Failure } from '../components/ui';
import { GetData } from '../getdata/GetData';
import { useNeeded } from '../getdata/models';
import { useMissingRenderer } from '../lib/info';
import { useTimes } from '../setup/quality';
import { Button, Info } from '../ui';
import { timeRange } from './state';

/** The server's reason as a sentence of its own. */
const sentence = (text: string) =>
  `${text.charAt(0).toUpperCase()}${text.slice(1)}${/[.!?]$/.test(text) ? '' : '.'}`;

export function FullQuality(props: { slug: string; run: string; stamp: string; main: boolean }) {
  const full = useSimulate(props.slug, props.run, props.stamp, false, true, 'full');
  const times = useTimes(props.slug, props.run, props.stamp).data?.full;
  const note = useId();
  const { report } = full;
  const { lacking } = useNeeded(
    props.slug,
    full.report?.inputs.find((i) => i.kind === 'scene')?.name ?? undefined,
  );
  // The page says why; the button only goes quiet.
  const off = !!useMissingRenderer() || full.disabled;
  // A run that can no longer be checked (its file is gone) offers nothing.
  if (full.unchecked) return null;
  const quality = report?.qualities.full;
  const needsSpectra = !!report?.materials_problem;
  const why = report
    ? (report.materials_problem ??
      (lacking ? '3D models are not here' : (quality?.reason ?? undefined)))
    : undefined;
  const refused = why && sentence(why);
  const cost =
    quality?.can_run && times
      ? `${times.columns} × ${times.rows} · ${timeRange(times.low_s, times.high_s)}`
      : undefined;
  return (
    <>
      {full.error && <Failure title="Not started." error={full.error} />}
      <Button
        kind={props.main && !refused && !off ? 'main' : undefined}
        aria-disabled={off || undefined}
        aria-describedby={refused ? note : undefined}
        onClick={() => {
          if (!off) full.start();
        }}
      >
        <span>Full quality</span> {cost && <span className="simulate-cost">{cost}</span>}
      </Button>
      {(needsSpectra || lacking) && (
        <GetData kinds={needsSpectra ? ['spectra'] : []} lacking={lacking} />
      )}
      {refused && (
        <>
          <span id={note} className="ui-sr">
            {refused}
          </span>
          <Info title="Full quality" severity="caution">
            <p>{refused}</p>
          </Info>
        </>
      )}
    </>
  );
}
