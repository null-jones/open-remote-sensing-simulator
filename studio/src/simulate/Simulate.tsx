/** The Simulate stage: the picture as it is made, a line of facts, and one next step. */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react';

import { api, ApiFailure, unwrap, type Schema } from '../api/client';
import { RendererNotice } from '../components/RendererNotice';
import { Failure, Link, Loading, projectHref } from '../components/ui';
import { GetData } from '../getdata/GetData';
import { stageHref } from '../frame/stages';
import { useMissingRenderer } from '../lib/info';
import { jobOf, jobsQuery } from '../lib/jobs';
import { POLL } from '../lib/poll';
import { ACTIVE } from '../lib/states';
import { Technical } from '../components/Technical';
import { JobLog } from '../pages/JobLog';
import { Button, formatNumber, Info, Progress, Value } from '../ui';
import { Canvas } from './Canvas';
import { FullQuality } from './FullQuality';
import type { Picture } from './follow';
import {
  chooseJob,
  factsOf,
  failureText,
  PHASE_WORDS,
  phaseOf,
  queueText,
  type Failed,
  type Phase,
} from './state';
import { History, madeBy } from './History';
import { wasOpened } from './opened';
import { settingsLine, settingsOf } from './runs';
import { productQuery } from './queries';
import { usePicture } from './usePicture';
import './simulate.css';

type Job = Schema<'JobStatus'>;

export function Simulate({ slug, job: asked }: { slug: string; job?: string }) {
  const jobs = useQuery(jobsQuery(slug));
  const products = useQuery({
    queryKey: ['products', slug],
    meta: POLL,
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/products', {
          params: { path: { slug }, query: { limit: 1000 } },
        }),
      ),
  });
  // Deleted elsewhere while this page was open: the frame asks again and says so.
  const client = useQueryClient();
  const projectGone = jobs.error instanceof ApiFailure && jobs.error.status === 404;
  useEffect(() => {
    if (projectGone) void client.invalidateQueries({ queryKey: ['project', slug] });
  }, [client, slug, projectGone]);
  const list = jobs.data?.jobs;
  const [held, setHeld] = useState<string>();
  const id = list && chooseJob(list, asked, held);
  if (!asked && id && id !== held) setHeld(id);
  const listed = list?.find((j) => j.job_id === id);
  // An address may name a run that is older than the list.
  const single = useQuery({
    queryKey: ['job', slug, id],
    enabled: !!list && !!id && !listed,
    retry: false,
    queryFn: async () => {
      const found = await unwrap(
        api.GET('/api/v1/jobs/{job_id}', { params: { path: { job_id: id! } } }),
      );
      return found.project === slug ? found : null;
    },
  });
  const job = listed ?? single.data ?? undefined;
  const history = list && list.length > 0 && (
    <History
      slug={slug}
      jobs={list}
      chosen={id}
      products={products.data?.products}
      more={!!jobs.data?.next_cursor}
    />
  );

  if (!list)
    return (
      <Page>
        <div className="simulate-stage">
          {jobs.error ? (
            <Failure error={jobs.error} retry={() => void jobs.refetch()} />
          ) : (
            <Loading what="runs" />
          )}
        </div>
      </Page>
    );
  if (!job) {
    // Only the server saying so makes a run gone; any other error says nothing about it.
    const gone =
      !!id &&
      !listed &&
      (single.data === null || (single.error instanceof ApiFailure && single.error.status === 404));
    if (id && !gone && single.error)
      return (
        <Page>
          <div className="simulate-stage">
            <div className="simulate-none">
              <p role="alert">The server had a problem.</p>
              <Button onClick={() => void single.refetch()}>Try again</Button>
            </div>
          </div>
          {history}
        </Page>
      );
    if (id && !gone)
      return (
        <Page>
          <div className="simulate-stage">
            <Loading what="the run" />
          </div>
        </Page>
      );
    return (
      <Page>
        <div className="simulate-stage">
          <div className="simulate-none">
            <p>{gone ? 'That run is no longer there.' : 'Nothing simulated yet.'}</p>
            <NoRenderer />
            <Link to={stageHref(slug, 'setup')} className="ui-button" button="main">
              Set up
            </Link>
          </div>
        </div>
        {history}
      </Page>
    );
  }
  return (
    <Page>
      {/* Not keyed by the run: the strip inside keeps its place, and the focus, when another is chosen. */}
      <Run
        slug={slug}
        job={job}
        products={products.data?.products}
        productsFailed={products.isError ? () => void products.refetch() : undefined}
        troubled={jobs.error instanceof ApiFailure ? () => void jobs.refetch() : undefined}
        beat={jobs.dataUpdatedAt + jobs.errorUpdatedAt}
        history={history}
      />
    </Page>
  );
}

function Page({ children }: { children: ReactNode }) {
  return <div className="ui simulate">{children}</div>;
}

/** What has been made can still be seen; this says why nothing new can be started. */
function NoRenderer() {
  const renderer = useMissingRenderer();
  return renderer ? <RendererNotice renderer={renderer} /> : null;
}

function Run(props: {
  slug: string;
  job: Job;
  products?: readonly Schema<'ProductSummary'>[];
  /** Set if the list of pictures, or of runs, could not be read: asks again. */
  productsFailed?: () => void;
  troubled?: () => void;
  beat: number;
  history: ReactNode;
}) {
  const { slug, job, products } = props;
  const client = useQueryClient();
  const picture = usePicture(slug, job.job_id, `${job.change_counter}/${job.state}`, props.beat);
  const stop = useMutation({
    mutationFn: (id: string) =>
      unwrap(api.POST('/api/v1/jobs/{job_id}/cancel', { params: { path: { job_id: id } } })),
    onSuccess: () => void client.invalidateQueries({ queryKey: ['jobs', slug] }),
  });
  // What was asked of another run says nothing about this one.
  const mine = stop.variables === job.job_id;
  const phase = phaseOf(job, mine && (stop.isPending || (stop.isSuccess && !stop.error)));
  const active = ACTIVE.has(job.state);
  const made = madeBy(job, products);
  // The picture names its product as soon as it is finished, before the list does.
  const unusable = products?.some((p) => p.problem && jobOf([job], p.path));
  const product =
    made?.product_id ?? (unusable ? undefined : (picture.status?.product_id ?? undefined));
  const details = useQuery({ ...productQuery(slug, product ?? ''), enabled: !!product });
  const settings = settingsOf(job, details.data);
  const line = product ? settingsLine(settings) : [];
  const quick = settings.quick ?? picture.quick;
  // A run that has just ended is not in the list of pictures yet.
  useEffect(() => {
    if (job.state === 'succeeded') void client.invalidateQueries({ queryKey: ['products', slug] });
  }, [client, slug, job.job_id, job.state]);
  const failed = phase === 'failed' ? failureText(job.error, job.inputs) : undefined;

  // The button that was used goes away: focus moves to what took its place.
  const action = useRef<HTMLDivElement>(null);
  const hadFocus = useRef(false);
  const none = !!products && picture.status?.job_state === 'succeeded';
  let next: 'look' | 'stop' | 'setup' | 'wait' = active ? 'stop' : 'setup';
  if (phase === 'done') next = product ? 'look' : none ? 'setup' : 'wait';
  const run = job.inputs.find((i) => i.kind === 'run')?.name;
  const full = next === 'look' && quick ? run : undefined;
  const fullFirst = !!full && wasOpened(slug, product!);
  useEffect(() => {
    if (hadFocus.current && !action.current?.contains(document.activeElement))
      action.current?.querySelector<HTMLElement>('.ui-button')?.focus();
  }, [next]);

  return (
    <>
      <Stage job={job} phase={phase} picture={picture} failed={failed} quick={quick} />
      {props.history}
      <div className="simulate-bar" data-phase={phase}>
        <Facts job={job} phase={phase} picture={picture} line={line} />
        <NoRenderer />
        {mine && stop.error && <Failure title="Not stopped." error={stop.error} />}
        {props.troubled && (
          <p className="simulate-trouble" role="alert">
            The server had a problem. <Button onClick={props.troubled}>Try again</Button>
          </p>
        )}
        {phase === 'done' && props.productsFailed && (
          <p className="simulate-trouble" role="alert">
            The list of pictures could not be read.{' '}
            <Button onClick={props.productsFailed}>Try again</Button>
          </p>
        )}
        <div
          ref={action}
          className="simulate-action"
          onFocus={() => (hadFocus.current = true)}
          onBlur={(e) => {
            // A button that is taken away blurs with nothing to go to: that is not leaving.
            if (e.relatedTarget) hadFocus.current = false;
          }}
        >
          <About job={job} picture={picture} />
          {next === 'stop' && (
            <Button
              aria-disabled={phase === 'stopping' || undefined}
              onClick={() => {
                if (phase !== 'stopping') stop.mutate(job.job_id);
              }}
            >
              Stop
            </Button>
          )}
          {full && <FullQuality slug={slug} run={full} stamp={job.job_id} main={fullFirst} />}
          {next === 'look' && (
            <Link
              to={projectHref(slug, 'images', product!)}
              className="ui-button"
              button={fullFirst ? 'plain' : 'main'}
            >
              Look
            </Link>
          )}
          {next === 'setup' &&
            (failed?.mend ? (
              <Link
                to={projectHref(slug, 'documents', failed.mend.kind, failed.mend.name)}
                className="ui-button"
                button="main"
              >
                Open {failed.mend.kind}
              </Link>
            ) : (
              <Link to={stageHref(slug, 'setup')} className="ui-button" button="main">
                Set up
              </Link>
            ))}
        </div>
      </div>
      {/* Changes of state only: a figure that moves every second is not read out. */}
      <p className="ui-sr" role="status">
        {PHASE_WORDS[phase]}
        {failed ? `. ${failed.what} ${failed.todo}` : ''}
      </p>
    </>
  );
}

function Stage(props: {
  job: Job;
  phase: Phase;
  picture: Picture<ImageBitmap>;
  failed?: Failed;
  quick?: boolean;
}) {
  const { job, phase, picture, failed, quick } = props;
  const { image } = picture;
  const final = picture.key === 'final';
  let message: ReactNode;
  if (failed)
    message = (
      <div role="alert">
        <p>{failed.what}</p>
        <p className="ui-label">{failed.todo}</p>
        {job.error?.field_errors?.some((f) => f.code === 'missing_spectra') && (
          <GetData kinds={['spectra']} />
        )}
      </div>
    );
  else if (!image)
    message =
      phase === 'queued' ? (
        <p>Queued{job.queue_position ? `, ${queueText(job.queue_position)}` : ''}.</p>
      ) : phase === 'stopped' ? (
        <p>Stopped. Nothing was saved.</p>
      ) : picture.broken ? (
        <p>The picture could not be loaded.</p>
      ) : phase === 'done' ? (
        <p>{picture.status ? (picture.status.message ?? 'No picture to show.') : 'Loading…'}</p>
      ) : picture.lost ? (
        <p>The live picture stopped. The simulation goes on.</p>
      ) : (
        // The server's own word for what it is doing, until there is a picture to see.
        <p>{sentence(job.progress.stage) || PHASE_WORDS[phase]}</p>
      );
  return (
    <div className="simulate-stage">
      {image && (
        <div
          className="simulate-picture"
          data-ui-picture
          style={{ '--ratio': image.width / image.height } as CSSProperties}
        >
          <Canvas
            image={image}
            version={picture.key!}
            label={final ? 'Simulated picture' : 'Picture so far'}
          />
          <span className="simulate-tags">
            {quick && <span>Quick</span>}
            {phase === 'stopped' && !final && <span>Not saved</span>}
            {!final && picture.status?.live?.stage === 'coarse' && phase === 'running' && (
              <span>First coarse picture</span>
            )}
          </span>
        </div>
      )}
      {message && <div className={image ? 'simulate-over' : 'simulate-none'}>{message}</div>}
    </div>
  );
}

const sentence = (text: string | null | undefined) =>
  text ? text[0]!.toUpperCase() + text.slice(1) : '';

function Facts(props: {
  job: Job;
  phase: Phase;
  picture: Picture<ImageBitmap>;
  /** What a finished picture was made with. */
  line: string[];
}) {
  const { job, phase, picture, line } = props;
  const working = phase === 'running' || phase === 'starting' || phase === 'stopping';
  const live = working ? picture.status?.live : undefined;
  const facts = factsOf(live);
  const word =
    live?.stage === 'finishing' && phase === 'running' ? 'Finishing' : PHASE_WORDS[phase];
  return (
    <div className="simulate-facts">
      {facts.left && (
        <p className="simulate-left">
          <strong>{facts.left.value}</strong> <span>{facts.left.unit} left</span>
        </p>
      )}
      <div className="simulate-progress">
        {working ? (
          <Progress label="Progress" stages={[word]} stage={0} done={job.progress.fraction} />
        ) : (
          <span>
            {word}
            {phase === 'queued' && job.queue_position ? `, ${queueText(job.queue_position)}` : ''}
          </span>
        )}
      </div>
      {line.length > 0 && <p className="simulate-settings">{line.join(' · ')}</p>}
      {facts.paths && (
        <div className="simulate-fact">
          <span className="ui-label">Light paths</span>{' '}
          <Value value={facts.paths.done} digits={facts.paths.done < 10 ? 1 : 0} />
          {' / '}
          <Value value={facts.paths.total} digits={0} />
          <Info title="Light paths">
            <p>
              Paths of light followed per pixel, averaged over the picture. More paths, less noise.
            </p>
            {live && (
              <p>
                {live.tiles_done} of {live.tiles_total} tiles finished. The rest is a rough first
                pass.
              </p>
            )}
            {live?.without_blur && (
              <p>The sensor’s blur is not shown here. The finished picture has it.</p>
            )}
          </Info>
        </div>
      )}
      {facts.noise && (
        <div className="simulate-fact">
          <span className="ui-label">Noise</span>{' '}
          <Value
            value={facts.noise.percent}
            digits={facts.noise.percent < 10 ? 1 : 0}
            unit="%"
            approx
          />
          <Info title="Noise">
            <p>
              An estimate of the standard error of the radiance at{' '}
              {formatNumber(facts.noise.wavelength_nm, 0)} nm: its root mean square over the
              finished tiles. One pixel can be far noisier or quieter.
            </p>
          </Info>
        </div>
      )}
    </div>
  );
}

/** Behind a mark: what the run is, by its ids and files, and everything it logged. */
function About({ job, picture }: { job: Job; picture: Picture<ImageBitmap> }) {
  const failed = job.state === 'failed';
  return (
    <Info title="This run" severity={failed ? 'bad' : 'note'}>
      {job.error && <p>{job.error.message}</p>}
      <dl className="simulate-about">
        {job.inputs.map((i) => (
          <InputRow key={i.kind + i.name} job={job} input={i} />
        ))}
        {picture.status?.message && (
          <>
            <dt>Picture</dt>
            <dd>{picture.status.message}</dd>
          </>
        )}
      </dl>
      <Technical>
        {job.error?.field_errors?.map((f) => (
          <p key={f.path}>
            <code>{f.path}</code> {f.message}
          </p>
        ))}
        <dl className="simulate-about">
          <dt>Job</dt>
          <dd>{job.job_id}</dd>
          <dt>Operation</dt>
          <dd>{job.operation}</dd>
          {job.output_path && (
            <>
              <dt>Output</dt>
              <dd>
                {job.output_path}
                {job.outputs_partial && ' (partial)'}
              </dd>
            </>
          )}
        </dl>
        {job.error?.detail && <pre className="log">{job.error.detail}</pre>}
        <JobLog job={job.job_id} ended={!ACTIVE.has(job.state)} tail={job.log_tail} />
      </Technical>
    </Info>
  );
}

function InputRow({ job, input }: { job: Job; input: Job['inputs'][number] }) {
  return (
    <>
      <dt>{input.kind[0]!.toUpperCase() + input.kind.slice(1)}</dt>
      <dd>
        <Link to={projectHref(job.project!, 'documents', input.kind, input.name)}>
          {input.name}
        </Link>
      </dd>
    </>
  );
}
