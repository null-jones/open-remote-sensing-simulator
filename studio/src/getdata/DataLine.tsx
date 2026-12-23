/** The one bar of the page: the fetch at work, how it failed, or that it is done. */
import { useEffect, useRef, useState } from 'react';

import { span } from '../setup/quality';
import { Button, Progress } from '../ui';
import { megabytes } from './data';
import { useData } from './DataContext';
import './data.css';

/** Time left from how fast it has gone while watched; nothing until there is something to say. */
function useLeft(job: string | undefined, fraction: number | undefined) {
  const first = useRef<{ job: string; fraction: number; at: number }>(undefined);
  const [left, setLeft] = useState<number>();
  useEffect(() => {
    if (!job || fraction === undefined) {
      first.current = undefined;
      setLeft(undefined);
      return;
    }
    const now = performance.now();
    if (first.current?.job !== job) first.current = { job, fraction, at: now };
    const gone = fraction - first.current.fraction;
    const seconds = (now - first.current.at) / 1000;
    setLeft(gone > 0.005 && seconds >= 2 ? ((1 - fraction) / gone) * seconds : undefined);
  }, [job, fraction]);
  return left;
}

export function DataLine() {
  const data = useData();
  const fraction = data.job?.progress.fraction ?? undefined;
  const left = useLeft(data.job?.job_id, fraction);
  if (data.job) {
    const bytes = data.plan?.bytes;
    return (
      <section className="ui data-line" aria-label="Data">
        <div className="data-bar">
          <Progress label="Getting data" stages={['Getting data']} stage={0} done={fraction} />
        </div>
        <span className="ui-label">
          {[
            bytes && `${megabytes((fraction ?? 0) * bytes)} of ${megabytes(bytes)}`,
            !bytes && fraction !== undefined && `${Math.floor(fraction * 100)} %`,
            left !== undefined && `about ${span(left)} left`,
          ]
            .filter(Boolean)
            .join(' · ')}
        </span>
        <Button disabled={data.stopping} onClick={data.cancel}>
          {data.stopping ? 'Stopping…' : 'Cancel'}
        </Button>
      </section>
    );
  }
  // Empty when there is nothing to say, so that a screen reader hears what appears in it.
  return (
    <div
      className="ui data-line"
      role="status"
      data-empty={(!data.failure && !data.done) || undefined}
    >
      {data.failure && (
        <>
          <span>{data.failure}</span>
          <Button disabled={data.starting} onClick={data.retry}>
            Try again
          </Button>
        </>
      )}
      {data.done && <span>Data ready.</span>}
    </div>
  );
}
