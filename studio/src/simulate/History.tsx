/** Earlier runs: a strip of small pictures; choosing one shows it, and it can be removed. */
import { useMutation, useQueries, useQueryClient } from '@tanstack/react-query';
import { useEffect, useRef, useState } from 'react';

import { api, unwrap, type Schema } from '../api/client';
import { Failure, Link, projectHref } from '../components/ui';
import { stageHref } from '../frame/stages';
import { jobOf, jobTitle } from '../lib/jobs';
import { navigate } from '../lib/router';
import { ACTIVE } from '../lib/states';
import { Button, Dialog, IconButton } from '../ui';
import { CloseIcon } from '../ui/icons';
import { apart, clockText, fullDate, settingsOf, stateWord } from './runs';
import { productQuery } from './queries';

type Job = Schema<'JobStatus'>;
type Product = Schema<'ProductSummary'>;

const STEP = 20;

export const madeBy = (job: Job, products: readonly Product[] | undefined) =>
  job.state === 'succeeded' ? products?.find((p) => jobOf([job], p.path) && !p.problem) : undefined;

export function History(props: {
  slug: string;
  jobs: readonly Job[];
  chosen?: string;
  products?: readonly Product[];
  /** The server has older runs than these. */
  more?: boolean;
}) {
  const { slug, jobs, chosen, products } = props;
  const client = useQueryClient();
  const [shown, setShown] = useState(STEP);
  const [asking, setAsking] = useState<Job>();
  const list = jobs.slice(0, Math.max(shown, jobs.findIndex((j) => j.job_id === chosen) + 1));
  const details = useQueries({
    queries: list.map((job) => {
      const made = madeBy(job, products);
      return { ...productQuery(slug, made?.product_id ?? ''), enabled: !!made };
    }),
  });
  const notes = apart(list.map((job, i) => settingsOf(job, details[i]?.data)));
  const strip = useRef<HTMLElement>(null);

  const length = list.length;
  useEffect(() => {
    strip.current
      ?.querySelector('[aria-current]')
      ?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }, [chosen, length]);

  // What was removed had the focus: it goes to the run shown instead.
  const removed = useRef<string>(undefined);
  useEffect(() => {
    // Not before it has left the list, or the focus would go to what is about to go.
    if (!removed.current || jobs.some((j) => j.job_id === removed.current)) return;
    const next = strip.current?.querySelector<HTMLElement>('[aria-current]');
    if (!next) return;
    removed.current = undefined;
    next.focus();
  });

  const remove = useMutation({
    mutationFn: (job: Job) =>
      unwrap(api.DELETE('/api/v1/jobs/{job_id}', { params: { path: { job_id: job.job_id } } })),
    onSuccess: async (_, job) => {
      removed.current = job.job_id;
      if (job.job_id === chosen) navigate(stageHref(slug, 'simulate'), { replace: true });
      await client.invalidateQueries({ queryKey: ['jobs', slug] });
    },
  });

  return (
    <nav ref={strip} className="simulate-runs" aria-label="Earlier runs">
      <ul>
        {list.map((job, i) => {
          const current = job.job_id === chosen;
          // A finished run whose picture is gone, or was never one, has a word too.
          const word = stateWord(job) ?? (madeBy(job, products) ? undefined : 'Finished');
          return (
            <li key={job.job_id}>
              <Link to={projectHref(slug, 'runs', job.job_id)} current={current}>
                <span className="simulate-thumb">
                  {word ?? (
                    <img
                      src={`/api/v1/projects/${encodeURIComponent(slug)}/jobs/${encodeURIComponent(job.job_id)}/preview.png`}
                      alt=""
                      loading="lazy"
                    />
                  )}
                </span>
                <time
                  className="simulate-when"
                  dateTime={job.submitted_utc}
                  title={fullDate(job.submitted_utc)}
                >
                  {clockText(job.submitted_utc)}
                </time>
                {notes[i]!.length > 0 && (
                  <span className="simulate-notes" title={notes[i]!.join(' · ')}>
                    {notes[i]!.join(' · ')}
                  </span>
                )}
              </Link>
              {current && !ACTIVE.has(job.state) && (
                <IconButton
                  label="Remove this run"
                  icon={<CloseIcon />}
                  onClick={() => setAsking(job)}
                />
              )}
            </li>
          );
        })}
        {jobs.length > list.length && (
          <li>
            <Button onClick={() => setShown(list.length + STEP)}>Older</Button>
          </li>
        )}
        {props.more && jobs.length === list.length && (
          <li className="simulate-more">Newest {jobs.length} only</li>
        )}
      </ul>
      {remove.error && <Failure title="Not removed." error={remove.error} />}
      {asking && (
        <Dialog
          title="Remove this run?"
          onClose={() => setAsking(undefined)}
          actions={
            <>
              <Button data-autofocus onClick={() => setAsking(undefined)}>
                Keep it
              </Button>
              <Button
                onClick={() => {
                  remove.mutate(asking);
                  setAsking(undefined);
                }}
              >
                Remove
              </Button>
            </>
          }
        >
          <p>
            {jobTitle(asking)}, {clockText(asking.submitted_utc)}. This cannot be undone.
            {madeBy(asking, products) ? ' Its files stay, and its picture stays in Look.' : ''}
          </p>
        </Dialog>
      )}
    </nav>
  );
}
