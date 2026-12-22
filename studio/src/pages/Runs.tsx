import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useId, useState, type FormEvent } from 'react';

import { api, connection, unwrap, type Schema } from '../api/client';
import { MaterialsNotice } from '../components/MaterialsNotice';
import { RendererNotice } from '../components/RendererNotice';
import { Dialog, Empty, Failure, Link, Loading, projectHref, when } from '../components/ui';
import { useMissingRenderer } from '../lib/info';
import { useOnce } from '../lib/once';
import { Info, Segmented } from '../ui';
import { jobOf, jobsQuery, jobTitle } from '../lib/jobs';
import { fieldHelp, fieldLabel } from '../lib/labels';
import { navigate } from '../lib/router';
import { ACTIVE } from '../lib/states';
import { useDocuments } from './Documents';
import { JobLog } from './JobLog';

type Job = Schema<'JobStatus'>;
type Listing = Schema<'JobListing'>;
type Operation = Schema<'OperationInfo'>;

/** Browsers allow about six connections to one host: leave some for everything else. */
const MAX_STREAMS = 3;

/** Follow a running job over server-sent events, writing each status into the listing. */
function useJobStreams(slug: string, jobs: Job[]) {
  const client = useQueryClient();
  const ids = jobs
    .filter((j) => j.state === 'running' || j.state === 'starting')
    .slice(0, MAX_STREAMS)
    .map((j) => j.job_id)
    .join(',');
  useEffect(() => {
    const sources = ids
      .split(',')
      .filter(Boolean)
      .map((id) => {
        const source = new EventSource(`/api/v1/jobs/${encodeURIComponent(id)}/events`);
        source.addEventListener('status', (event) => {
          const status = JSON.parse((event as MessageEvent<string>).data) as Job;
          connection.report(true);
          client.setQueryData<Listing>(['jobs', slug], (old) =>
            old
              ? { ...old, jobs: old.jobs.map((j) => (j.job_id === status.job_id ? status : j)) }
              : old,
          );
          if (!ACTIVE.has(status.state)) {
            source.close();
            void client.invalidateQueries({ queryKey: ['products', slug] });
          }
        });
        source.addEventListener('problem', () => source.close());
        return source;
      });
    return () => sources.forEach((s) => s.close());
  }, [ids, slug, client]);
}

export function Runs({ slug, job }: { slug: string; job?: string }) {
  const jobs = useQuery(jobsQuery(slug));
  const list = jobs.data?.jobs ?? [];
  useJobStreams(slug, list);
  return (
    <div className="split runs">
      <aside className="sidebar wide" aria-label="Start a run">
        <StartJob slug={slug} />
      </aside>
      <div className="page">
        <div className="page-head">
          <h2>Runs</h2>
          {list.some((j) => ACTIVE.has(j.state)) && (
            <span className="muted">{list.filter((j) => ACTIVE.has(j.state)).length} active</span>
          )}
        </div>
        {jobs.isPending && <Loading what="runs" />}
        {jobs.error && !jobs.data && (
          <Failure error={jobs.error} retry={() => void jobs.refetch()} />
        )}
        {jobs.data && list.length === 0 && (
          <Empty title="Nothing has run yet">
            <p>Choose an operation on the left. Progress appears here, live.</p>
          </Empty>
        )}
        {jobs.data?.problems.map((p) => (
          <div key={p.path + p.code} className="notice">
            <code>{p.path}</code>: {p.message}
          </div>
        ))}
        <ul className="jobs">
          {list.map((j) => (
            <JobRow key={j.job_id} slug={slug} job={j} open={job === j.job_id} />
          ))}
        </ul>
        {jobs.data?.has_more && <p className="muted">Only the newest 100 are shown.</p>}
      </div>
    </div>
  );
}

function duration(job: Job, now: number): string {
  if (!job.started_utc) return '';
  const end = job.finished_utc ? Date.parse(job.finished_utc) : now;
  const s = Math.max(0, (end - Date.parse(job.started_utc)) / 1000);
  if (s < 60) return `${s.toFixed(s < 10 ? 1 : 0)} s`;
  return `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
}

function JobRow({ slug, job, open }: { slug: string; job: Job; open: boolean }) {
  const client = useQueryClient();
  const active = ACTIVE.has(job.state);
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    if (!active) return;
    const timer = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(timer);
  }, [active]);
  const [confirming, setConfirming] = useState(false);
  // A run that did not finish shows its log at once; the choice is the user's after that.
  const [chosen, setChosen] = useState<boolean | null>(null);
  const details = chosen ?? (job.state === 'failed' || job.state === 'cancelled');
  const products = useQuery({
    queryKey: ['products', slug],
    enabled: job.state === 'succeeded' || (open && !active),
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/products', {
          params: { path: { slug }, query: { limit: 1000 } },
        }),
      ),
  });
  const made = products.data?.products.find((p) => jobOf([job], p.path));
  const refresh = () => void client.invalidateQueries({ queryKey: ['jobs', slug] });
  const cancel = useMutation({
    mutationFn: () =>
      unwrap(
        api.POST('/api/v1/jobs/{job_id}/cancel', { params: { path: { job_id: job.job_id } } }),
      ),
    onSuccess: refresh,
  });
  const remove = useMutation({
    mutationFn: () =>
      unwrap(api.DELETE('/api/v1/jobs/{job_id}', { params: { path: { job_id: job.job_id } } })),
    onSuccess: refresh,
  });
  const percent = Math.round(job.progress.fraction * 100);
  const title = jobTitle(job);
  const state = job.cancel_requested && active ? 'cancelling' : job.state;
  return (
    <li className={`job ${job.state}`} data-testid="job">
      <div className="job-head">
        <span className={`badge ${state}`}>{state}</span>
        <button
          type="button"
          className="job-title"
          aria-expanded={open}
          onClick={() => navigate(projectHref(slug, 'runs', ...(open ? [] : [job.job_id])))}
        >
          {title}
        </button>
        <span className="muted mono">{duration(job, now)}</span>
        <span className="muted">{when(job.submitted_utc)}</span>
        <span className="spacer" />
        {made && job.state === 'succeeded' && (
          <span className="ui">
            <Link
              to={projectHref(slug, 'images', made.product_id)}
              className="ui-button"
              button="main"
            >
              Open image
            </Link>
          </span>
        )}
        {active && (
          <button type="button" disabled={job.cancel_requested} onClick={() => cancel.mutate()}>
            {job.cancel_requested ? 'Cancelling…' : 'Cancel'}
          </button>
        )}
      </div>
      {active && (
        <div className="progress-line">
          <progress max={1} value={job.progress.fraction} aria-label={`${title} progress`} />
          <span className="mono">{percent}%</span>
          <span className="muted ellipsis">
            {job.queue_position
              ? `waiting, number ${job.queue_position} in the queue`
              : job.progress.stage}
          </span>
        </div>
      )}
      {job.state === 'failed' && job.error && (
        <p className="job-error" role="alert">
          {job.error.message}
          {job.error.exit_code != null && ` (exit status ${job.error.exit_code})`}
          {job.error.signal && ` (signal ${job.error.signal})`}
        </p>
      )}
      {cancel.error && <Failure error={cancel.error} />}
      {remove.error && <Failure error={remove.error} />}
      {open && (
        <div className="job-detail">
          {job.error?.field_errors?.length ? (
            <ul>
              {job.error.field_errors.map((f) => (
                <li key={f.path}>
                  <code>{f.path}</code> {f.message}
                </li>
              ))}
            </ul>
          ) : null}
          <details
            open={details}
            onToggle={(e) => {
              if (e.target === e.currentTarget) setChosen(e.currentTarget.open);
            }}
          >
            <summary>Details</summary>
            <dl>
              <dt>Operation</dt>
              <dd className="mono">{job.operation}</dd>
              <dt>Job id</dt>
              <dd className="mono">{job.job_id}</dd>
              {job.inputs.length > 0 && (
                <>
                  <dt>Pinned inputs</dt>
                  <dd>
                    {job.inputs.map((i) => (
                      <Link
                        key={i.kind + i.name}
                        to={projectHref(slug, 'documents', i.kind, i.name)}
                        className="chip"
                      >
                        {i.kind}/{i.name}
                      </Link>
                    ))}
                  </dd>
                </>
              )}
              {job.output_path && (
                <>
                  <dt>Output</dt>
                  <dd>
                    <span className="mono">{job.output_path}</span>
                    {job.outputs_partial && <span className="caution"> (partial)</span>}
                  </dd>
                </>
              )}
            </dl>
            {job.error?.detail && (
              <details>
                <summary>Technical detail</summary>
                <pre className="log">{job.error.detail}</pre>
              </details>
            )}
            {/* Mounted only when shown: the log is not asked for while nobody reads it. */}
            {details && <JobLog job={job.job_id} ended={!active} tail={job.log_tail} />}
          </details>
          {!active && (
            <button type="button" onClick={() => setConfirming(true)}>
              Remove this run…
            </button>
          )}
        </div>
      )}
      {confirming && (
        <Dialog title="Remove this run?" onClose={() => setConfirming(false)}>
          <p>
            The record of “{title}” and everything it wrote under{' '}
            <code>{job.output_path ?? 'its output folder'}</code> are deleted for good.
          </p>
          <footer>
            <button type="button" onClick={() => setConfirming(false)} data-autofocus>
              Keep it
            </button>
            <button
              type="button"
              className="danger"
              disabled={remove.isPending}
              onClick={() => {
                setConfirming(false);
                remove.mutate();
              }}
            >
              Delete run and outputs
            </button>
          </footer>
        </Dialog>
      )}
    </li>
  );
}

interface Parameter {
  name: string;
  type: string;
  choices?: string[];
  initial: string;
  required: boolean;
  help?: string;
  min?: number;
  max?: number;
}

/** Parameters sent at their default and not asked for: the Studio has no use for a choice yet. */
const UNSHOWN = new Set(['live_preview']);

/** A time estimate in words: the range, where the server gives one. */
function about(seconds: number, most: number | null | undefined) {
  // the units of the server's own line (orss.services.run.estimate)
  const unit = (s: number) => (s < 90 ? 's' : s < 5400 ? 'min' : 'h');
  const value = (s: number, u: string) =>
    u === 's'
      ? String(Math.max(1, Math.round(s)))
      : u === 'min'
        ? String(Math.max(1, Math.round(s / 60)))
        : (s / 3600).toFixed(1);
  const text = (s: number) => `${value(s, unit(s))} ${unit(s)}`;
  if (most == null || text(most) === text(seconds)) return `About ${text(seconds)}`;
  const from = unit(seconds) === unit(most) ? value(seconds, unit(most)) : text(seconds);
  return `${from} to ${text(most)}`;
}

function parameters(operation: Operation): Parameter[] {
  const schema = operation.parameters_schema as {
    properties?: Record<string, Record<string, unknown>>;
    required?: string[];
  };
  return Object.entries(schema.properties ?? {}).map(([name, p]) => ({
    name,
    type: String(p['type'] ?? 'string'),
    choices: p['enum'] as string[] | undefined,
    initial: p['default'] === undefined ? '' : String(p['default']),
    required: schema.required?.includes(name) ?? false,
    help: p['description'] as string | undefined,
    min: (p['minimum'] ?? p['exclusiveMinimum']) as number | undefined,
    max: p['maximum'] as number | undefined,
  }));
}

/** One field made from an operation's schema: a short label, its description behind the icon. */
function Field(props: { parameter: Parameter; value: string; onChange: (value: string) => void }) {
  const { parameter: f, value, onChange } = props;
  const id = useId();
  const quality = f.name === 'preview' && f.type === 'boolean';
  const label = quality ? 'Quality' : fieldLabel(f.name);
  return (
    <div className="field">
      <span className="field-head">
        {quality ? <span>{label}</span> : <label htmlFor={id}>{label}</label>}
        {f.help && (
          <span className="ui">
            <Info title={label}>
              <p>{fieldHelp(f.help)}</p>
            </Info>
          </span>
        )}
      </span>
      {quality ? (
        <span className="ui">
          <Segmented
            label={label}
            value={value}
            onChange={onChange}
            options={[
              { value: 'true', label: 'Preview' },
              { value: 'false', label: 'Full' },
            ]}
          />
        </span>
      ) : f.choices || f.type === 'boolean' ? (
        <select
          id={id}
          value={value}
          required={f.required}
          onChange={(e) => onChange(e.target.value)}
        >
          {f.required && !f.initial && <option value="">Choose…</option>}
          {(f.choices ?? ['true', 'false']).map((c) => (
            <option key={c}>{c}</option>
          ))}
        </select>
      ) : (
        <input
          id={id}
          type={f.type === 'integer' || f.type === 'number' ? 'number' : 'text'}
          step={f.type === 'integer' ? 1 : 'any'}
          min={f.min}
          max={f.max}
          required={f.required}
          value={value}
          onChange={(e) => onChange(e.target.value)}
        />
      )}
    </div>
  );
}

function StartJob({ slug }: { slug: string }) {
  const client = useQueryClient();
  const [chosen, setChosen] = useState('');
  const [values, setValues] = useState<Record<string, string>>({});
  const [run, setRun] = useState('');
  const [label, setLabel] = useState('');
  const operations = useQuery({
    queryKey: ['operations'],
    queryFn: () => unwrap(api.GET('/api/v1/operations')),
  });
  const documents = useDocuments(slug);
  const runs = documents.data?.documents.filter((d) => d.kind === 'run') ?? [];
  const operation =
    operations.data?.find((o) => o.name === chosen) ??
    operations.data?.find((o) => o.name === 'render.run') ??
    operations.data?.[0];
  // A simulation is of one run, and a preview unless the person asks for the full picture.
  const needsRun = !!operation?.needs_run;
  const missingRenderer = useMissingRenderer();
  const renderer = operation?.name === 'render.run' ? missingRenderer : undefined;
  const runName = run || (needsRun ? (runs[0]?.name ?? '') : '');
  const fields = operation
    ? parameters(operation).map((f) => (f.name === 'preview' ? { ...f, initial: 'true' } : f))
    : [];
  const check = useQuery({
    queryKey: ['run-check', slug, runName],
    enabled: needsRun && !!runName,
    retry: false,
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/runs/{name}/check', {
          params: { path: { slug, name: runName } },
        }),
      ),
  });
  const body = () =>
    Object.fromEntries(
      fields.flatMap((f) => {
        const raw = values[f.name] ?? f.initial;
        if (raw === '') return [];
        const value =
          f.type === 'integer' || f.type === 'number'
            ? Number(raw)
            : f.type === 'boolean'
              ? raw === 'true'
              : raw;
        return [[f.name, value]];
      }),
    );
  const params = body();
  const estimate = useQuery({
    queryKey: ['estimate', operation?.name, JSON.stringify(params), slug, runName, check.data?.key],
    enabled: !!operation?.has_cost_estimate,
    retry: false,
    queryFn: () => {
      const body = { operation: operation!.name, parameters: params };
      // Of the chosen run; with none to name, only an order of magnitude.
      return unwrap(
        needsRun && runName
          ? api.POST('/api/v1/projects/{slug}/runs/{name}/estimate', {
              params: { path: { slug, name: runName } },
              body,
            })
          : api.POST('/api/v1/jobs/estimate', { body }),
      );
    },
  });
  const once = useOnce();
  const submit = useMutation({
    mutationFn: () =>
      unwrap(
        api.POST('/api/v1/projects/{slug}/jobs', {
          params: { path: { slug } },
          body: {
            operation: operation!.name,
            parameters: params,
            run_name: runName || null,
            label: label || null,
            inputs: [],
          },
        }),
      ),
    onSuccess: () => {
      setLabel('');
      void client.invalidateQueries({ queryKey: ['jobs', slug] });
    },
    onSettled: once.done,
  });
  const send = (event: FormEvent) => {
    event.preventDefault();
    once.start(() => submit.mutate());
  };

  if (operations.isPending) return <Loading what="operations" />;
  if (operations.error) return <Failure error={operations.error} />;
  if (!operation)
    return (
      <div className="notice">
        This installation offers no operations yet. Rendering arrives with the renderer.
      </div>
    );
  return (
    <form onSubmit={send}>
      <h2>Start a run</h2>
      {operations.data.length > 1 && (
        <label className="field">
          Operation
          <select
            value={operation.name}
            onChange={(e) => {
              setChosen(e.target.value);
              setValues({});
              submit.reset();
            }}
          >
            {operations.data.map((o) => (
              <option key={o.name}>{o.name}</option>
            ))}
          </select>
        </label>
      )}
      {fields
        .filter((f) => !UNSHOWN.has(f.name))
        .map((f) => (
          <Field
            key={`${operation.name}.${f.name}`}
            parameter={f}
            value={values[f.name] ?? f.initial}
            onChange={(value) => setValues((all) => ({ ...all, [f.name]: value }))}
          />
        ))}
      {(runs.length > 0 || needsRun) && (
        <label className="field">
          <span>
            {needsRun ? (
              'Run'
            ) : (
              <>
                Pin a run document <span className="muted">(optional)</span>
              </>
            )}
          </span>
          <select value={runName} required={needsRun} onChange={(e) => setRun(e.target.value)}>
            {!needsRun && <option value="">None</option>}
            {runs.map((r) => (
              <option key={r.name}>{r.name}</option>
            ))}
          </select>
          {!needsRun && <small>Records exactly which revisions this job used.</small>}
        </label>
      )}
      {renderer && <RendererNotice renderer={renderer} />}
      {check.data?.materials_problem && <MaterialsNotice problem={check.data.materials_problem} />}
      <label className="field">
        <span>
          Label <span className="muted">(optional)</span>
        </span>
        <input value={label} maxLength={100} onChange={(e) => setLabel(e.target.value)} />
      </label>
      {estimate.data?.time_s != null && (
        <p className="muted" role="status">
          {about(estimate.data.time_s, estimate.data.time_max_s)}
        </p>
      )}
      {submit.error && <Failure title="Not started." error={submit.error} />}
      <button
        type="submit"
        className="primary wide"
        disabled={submit.isPending || !!renderer || !!(needsRun && check.data?.materials_problem)}
      >
        {submit.isPending ? 'Starting…' : 'Start run'}
      </button>
    </form>
  );
}
