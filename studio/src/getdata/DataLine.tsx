/** The one bar of the page: the fetch at work, how it failed, or that it is done. */
import { useEffect, useRef, useState } from 'react';

import { span } from '../setup/quality';
import { Button, Progress } from '../ui';
import { megabytes } from './data';
import { useData } from './DataContext';
import './data.css';

/** What the bar shows, for a screen reader. Always there, so that what appears in it is heard;
 * after the page's content, so that it is not the page's first status. */
export function DataSaid() {
  const data = useData();
  const said = data.job ? 'Getting data' : (data.failure ?? (data.done ? 'Data ready.' : ''));
  return (
    <div className="ui" role="status">
      <span className="ui-sr">{said}</span>
    </div>
  );
}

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
  const section = useRef<HTMLElement>(null);
  // The button that started it is gone: the focus goes to the bar, not to the page's start.
  const [started, setStarted] = useState(false);
  if (data.starting && !started) setStarted(true);
  useEffect(() => {
    if (!started || data.starting || !data.job) return;
    setStarted(false);
    if (document.activeElement === document.body) section.current?.focus();
  }, [started, data.starting, data.job]);
  const bytes = data.plan?.bytes;
  return (
    <>
      {data.job ? (
        <section ref={section} tabIndex={-1} className="ui data-line" aria-label="Data">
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
      ) : (
        (data.failure || data.done) && (
          <div className="ui data-line">
            <span aria-hidden={data.done || undefined}>{data.failure ?? 'Data ready.'}</span>
            {data.failure && (
              <Button disabled={data.starting} onClick={data.retry}>
                Try again
              </Button>
            )}
          </div>
        )
      )}
    </>
  );
}
