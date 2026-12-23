/** Beside a finished quick picture: the same saved run at full quality, with what it costs. */
import { useId } from 'react';

import { useSimulate } from '../checks/useSimulate';
import { Failure } from '../components/ui';
import { Button, Info } from '../ui';
import { timeRange } from './state';

/** The server's reason as a sentence of its own. */
const sentence = (text: string) =>
  `${text.charAt(0).toUpperCase()}${text.slice(1)}${/[.!?]$/.test(text) ? '' : '.'}`;

export function FullQuality(props: { slug: string; run: string; stamp: string; main: boolean }) {
  const full = useSimulate(props.slug, props.run, props.stamp, false, true, 'full');
  const note = useId();
  const { report } = full;
  // A run that can no longer be checked (its file is gone) offers nothing.
  if (full.unchecked) return null;
  const quality = report?.qualities.full;
  const why = report ? (report.materials_problem ?? quality?.reason ?? undefined) : undefined;
  const refused = why && sentence(why);
  const cost =
    quality?.can_run && quality.columns && quality.rows && quality.time_s && quality.time_max_s
      ? `${quality.columns} × ${quality.rows} · ${timeRange(quality.time_s, quality.time_max_s)}`
      : undefined;
  return (
    <>
      {full.error && <Failure title="Not started." error={full.error} />}
      <Button
        kind={props.main && !refused ? 'main' : undefined}
        aria-disabled={full.disabled || undefined}
        aria-describedby={refused ? note : undefined}
        onClick={() => {
          if (!full.disabled) full.start();
        }}
      >
        <span>Full quality</span> {cost && <span className="simulate-cost">{cost}</span>}
      </Button>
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
