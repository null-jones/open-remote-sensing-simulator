import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useLayoutEffect, useRef } from 'react';

import { api, unwrap } from '../api/client';
import { describe } from '../components/ui';

/** More lines than this are not put on the page; the newest are kept. */
const SHOWN = 2000;

interface Read {
  lines: string[];
  next: number;
  complete: boolean;
  dropped: boolean;
}

/**
 * The whole log of a run, read piece by piece; a running job's log is followed. The job list
 * carries no log lines, and a status only its last few.
 */
export function JobLog({ job, ended, tail }: { job: string; ended: boolean; tail: string[] }) {
  const client = useQueryClient();
  const key = ['log', job, ended];
  const log = useQuery({
    queryKey: key,
    refetchInterval: (query) => (query.state.data?.complete ? false : 1_500),
    queryFn: async (): Promise<Read> => {
      let read = client.getQueryData<Read>(key) ?? {
        lines: [],
        next: 0,
        complete: false,
        dropped: false,
      };
      for (;;) {
        const piece = await unwrap(
          api.GET('/api/v1/jobs/{job_id}/log', {
            params: { path: { job_id: job }, query: { offset: read.next } },
          }),
        );
        const lines = [...read.lines, ...piece.lines];
        const moved = piece.next_offset > read.next;
        read = {
          lines: lines.slice(-SHOWN),
          next: piece.next_offset,
          complete: piece.complete,
          dropped: read.dropped || lines.length > SHOWN,
        };
        if (piece.complete || !moved) return read;
      }
    },
  });
  // If the whole log cannot be read, the last lines of the status are better than nothing.
  const fallback = !log.data && log.error !== null && tail.length > 0;
  const lines = log.data?.lines ?? (fallback ? tail : []);
  // The newest lines are shown, unless the reader has scrolled up to read older ones.
  const box = useRef<HTMLPreElement>(null);
  const follow = useRef(true);
  useLayoutEffect(() => {
    if (follow.current && box.current) box.current.scrollTop = box.current.scrollHeight;
  }, [log.data]);
  return (
    <>
      <h3>
        {fallback
          ? 'Last lines of the log'
          : log.data?.dropped
            ? `Log: the last ${SHOWN.toLocaleString()} lines`
            : 'Log'}
      </h3>
      {log.error && <p className="bad">The log could not be read. {describe(log.error)}</p>}
      <pre
        ref={box}
        className="log"
        tabIndex={0}
        aria-label="Log"
        onScroll={(e) => {
          const { scrollTop, clientHeight, scrollHeight } = e.currentTarget;
          follow.current = scrollHeight - scrollTop - clientHeight < 8;
        }}
      >
        {lines.join('\n') ||
          (log.data
            ? log.data.complete
              ? 'Nothing was logged.'
              : 'Nothing logged yet.'
            : log.error
              ? ''
              : 'Reading the log…')}
      </pre>
    </>
  );
}
