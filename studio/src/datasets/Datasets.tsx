/** Datasets: choose a scene, look at four of its images, make the set. */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useRef, useState } from 'react';

import { api, unwrap, type Schema } from '../api/client';
import { Failure, Loading, projectHref } from '../components/ui';
import { useData } from '../getdata/DataContext';
import { dataQuery, megabytes, nameOf, remaining, wanted } from '../getdata/data';
import { navigate } from '../lib/router';
import { ACTIVE } from '../lib/states';
import { forget, storedQuery, undoLast, useSave, useStored } from '../setup/documents';
import {
  Button,
  Caveats,
  Cards,
  Dialog,
  Info,
  NumberField,
  Progress,
  Segmented,
  Select,
  Toasts,
  Value,
} from '../ui';
import {
  duration,
  forPage,
  patchAt,
  size,
  span,
  valueAt,
  type Control,
  type Value as Val,
} from './format';
import { FRAMES, Frames } from './Frames';
import { Objects } from './Objects';
import {
  listKey,
  useChips,
  useJob,
  useObjects,
  usePlan,
  useSets,
  kindsQuery,
  type Kind,
} from './queries';
import { Varies } from './Varies';
import './datasets.css';

type Summary = Schema<'DatasetSummary'>;

const COUNTS = ['20', '100', '500'] as const;

const pictures = import.meta.glob<string>('./pictures/*.webp', {
  eager: true,
  import: 'default',
});
const pictureOf = (kind: string) => pictures[`./pictures/${kind}.webp`];

/** Whether the focus is where Ctrl+Z means the text. */
const typing = (element: Element | null) =>
  element instanceof HTMLTextAreaElement ||
  (element instanceof HTMLInputElement && !['radio', 'checkbox', 'range'].includes(element.type));

const newest = (sets: readonly Summary[]) =>
  [...sets].sort((a, b) => b.updated_utc.localeCompare(a.updated_utc))[0];

export function Datasets(props: { slug: string; name?: string; kind?: string }) {
  const { slug } = props;
  const kinds = useQuery(kindsQuery);
  const sets = useSets(slug);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const undo = (e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === 'z';
      if (undo && !typing(document.activeElement) && undoLast()) e.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('keydown', onKey);
      forget();
    };
  }, []);

  const failed = kinds.error ?? sets.error;
  if (!kinds.data || !sets.data)
    return (
      <div className="page">
        {failed ? (
          <Failure
            error={failed}
            retry={() => {
              void kinds.refetch();
              void sets.refetch();
            }}
          />
        ) : (
          <Loading what="datasets" />
        )}
      </div>
    );
  const all = sets.data.datasets;
  const named = props.name ? all.find((s) => s.name === props.name) : undefined;
  const set =
    named ?? (props.kind ? newest(all.filter((s) => s.kind === props.kind)) : newest(all));
  const kind = kinds.data.find((k) => k.id === (set?.kind ?? props.kind)) ?? kinds.data[0]!;
  return <Page key={kind.id} slug={slug} kinds={kinds.data} kind={kind} sets={all} set={set} />;
}

function Page(props: {
  slug: string;
  kinds: readonly Kind[];
  kind: Kind;
  sets: readonly Summary[];
  set?: Summary;
}) {
  const { slug, kind, sets, set } = props;
  const client = useQueryClient();
  const data = useData();
  const name = set?.name;
  const stored = useStored(slug, 'dataset', name);
  const revision = name ? stored.data?.revision.revision_id : undefined;
  const save = useSave(slug);
  const plan = usePlan(slug, name, `${revision ?? ''}/${set?.made ?? 0}/${data.busy ?? ''}`);
  const objects = useObjects(slug, name, revision);
  // The list says whether the preview and the build are of what the document says now.
  useEffect(() => {
    if (revision) void client.invalidateQueries({ queryKey: listKey(slug) });
  }, [client, slug, revision]);

  const [layer, setLayer] = useState('none');
  const [asked, setAsked] = useState<{ name: string; id: string }>();
  const previewId = asked && asked.name === name ? asked.id : set?.preview_job_id;
  const preview = useJob(previewId);
  const chips = useChips(previewId, `${preview.data?.state}/${preview.data?.change_counter}`);
  const previewing = !!preview.data && ACTIVE.has(preview.data.state);
  const made = chips.data?.chips ?? [];
  const current = !!previewId && made.length > 0 && !set?.preview_changed;

  const build = useJob(set?.job_id);

  /** The set the choices are written to; written itself on the first choice or press. */
  const creating = useRef<Promise<string>>(undefined);
  const ensure = () => {
    if (name) return Promise.resolve(name);
    creating.current ??= unwrap(
      api.POST('/api/v1/projects/{slug}/datasets', {
        params: { path: { slug } },
        body: { kind: kind.id },
      }),
    ).then(async (summary) => {
      await client.fetchQuery(storedQuery(slug, 'dataset', summary.name));
      await client.invalidateQueries({ queryKey: listKey(slug) });
      void client.invalidateQueries({ queryKey: ['documents', slug] });
      navigate(projectHref(slug, 'datasets', summary.name), { replace: true });
      return summary.name;
    });
    return creating.current;
  };

  const [problem, setProblem] = useState<unknown>();
  const change = (patch: Record<string, unknown>) => {
    setProblem(undefined);
    if (typeof patch['count'] === 'number') setPicked(patch['count']);
    ensure()
      .then(async (n) => {
        await client.ensureQueryData(storedQuery(slug, 'dataset', n));
        save('dataset', n, patch);
      })
      .catch(setProblem);
  };

  const submit = useMutation({
    mutationFn: async (job: { operation: string; more?: Record<string, unknown> }) => {
      const dataset = await ensure();
      const status = await unwrap(
        api.POST('/api/v1/projects/{slug}/jobs', {
          params: { path: { slug } },
          body: {
            operation: job.operation,
            parameters: { dataset, ...job.more } as never,
            inputs: [],
          },
        }),
      );
      return { dataset, job: status.job_id, operation: job.operation };
    },
    onMutate: () => setProblem(undefined),
    onSuccess: (done) => {
      if (done.operation === 'dataset.preview') setAsked({ name: done.dataset, id: done.job });
      void client.invalidateQueries({ queryKey: listKey(slug) });
    },
    onError: setProblem,
  });
  const getData = useMutation({
    mutationFn: async () => {
      const dataset = await ensure();
      await unwrap(
        api.POST('/api/v1/projects/{slug}/datasets/{name}/get-data', {
          params: { path: { slug, name: dataset } },
        }),
      );
    },
    onMutate: () => setProblem(undefined),
    onSuccess: () => void client.invalidateQueries({ queryKey: dataQuery.queryKey }),
    onError: setProblem,
  });
  const act = useMutation({
    mutationFn: (what: 'cancel' | 'resume') => {
      const path = { job_id: set!.job_id! };
      return what === 'cancel'
        ? unwrap(api.POST('/api/v1/jobs/{job_id}/cancel', { params: { path } }))
        : unwrap(api.POST('/api/v1/jobs/{job_id}/dataset/resume', { params: { path } }));
    },
    onMutate: () => setProblem(undefined),
    onSuccess: () => void client.invalidateQueries({ queryKey: listKey(slug) }),
    onError: setProblem,
  });

  const document = stored.data?.data;
  // A count chosen before the set is written shows at once.
  const [picked, setPicked] = useState<number>();
  const count = (document?.['count'] as number | undefined) ?? picked ?? kind.first.count;
  const value = (control: Control) =>
    (valueAt(document, control.path) ?? kind.first.values?.[control.id]) as Val;
  const disabled = !!name && !document;

  const info = name ? plan.data : undefined;
  const lacking = info?.needs.filter((n) => n.required) ?? [];
  // Before the set exists only the server's own list says what is missing.
  const unwritten = name ? [] : wanted(data.items, ['spectra']);
  const needBytes = lacking.length
    ? info!.needs.reduce((a, n) => a + n.bytes, 0)
    : remaining(unwritten);
  const needs = lacking.length > 0 || unwritten.length > 0;
  const time = info?.time ?? (name ? undefined : kind.first.time);
  const disk = info?.estimated_disk_bytes ?? (name ? undefined : kind.first.bytes);
  const full = !!info && info.estimated_disk_bytes > info.free_disk_bytes;

  const [confirm, setConfirm] = useState(false);
  const countField = useRef<HTMLDivElement>(null);
  const make = () => {
    if (info?.needs_confirm_long) setConfirm(true);
    else submit.mutate({ operation: 'dataset.build' });
  };

  const state = set?.state ?? 'draft';
  const building = state === 'queued' || state === 'running';
  const stopped = state === 'paused' || state === 'failed';
  const ready = state === 'ready' && !set?.changed;
  const busy = submit.isPending || act.isPending;
  const layers = [{ id: 'none', title: 'None' }, ...kind.layers];

  const caveats = (info?.warnings ?? [])
    .map(forPage)
    .filter(Boolean)
    .map((w) => ({
      title: w.length > 60 ? `${w.slice(0, 57)}…` : w,
      severity: 'caution' as const,
      detail: <p>{w}</p>,
    }));

  return (
    <div className="ui datasets">
      <section className="datasets-stage" aria-label="Preview">
        <div className="datasets-bar">
          {made.length > 0 || previewing ? (
            <>
              <Segmented
                label="Labels shown"
                value={layer}
                onChange={setLayer}
                options={layers.map((l) => ({ value: l.id, label: l.title }))}
              />
              <span className="datasets-word">
                Preview
                <Info title="The preview">
                  <p>
                    The first images of the set at a sixth of its samples: the same scenes and
                    labels, with more noise. They are not part of the set.
                  </p>
                </Info>
              </span>
              {set?.preview_changed && <strong className="datasets-changed">changed</strong>}
              {previewing && (
                <span className="datasets-count" role="status">
                  {made.length} of {Math.min(FRAMES, count)}
                </span>
              )}
            </>
          ) : (
            <span className="datasets-word">
              Preview
              <Info title="The preview">
                <p>
                  Four images of the set, at a sixth of its samples: the same scenes and labels,
                  with more noise. They are not part of the set.
                </p>
              </Info>
            </span>
          )}
        </div>
        <Frames job={previewId ?? undefined} chips={made} layer={layer} working={previewing} />
        {preview.data?.state === 'failed' && (
          <p role="alert" className="datasets-problem">
            The preview failed. {forPage(preview.data.error?.message ?? '')}
          </p>
        )}
        <div className="datasets-choices">
          <div>
            <h2 className="ui-label">Scene</h2>
            <Cards
              label="Scene"
              value={kind.id}
              onChange={(id) => {
                const other = newest(sets.filter((s) => s.kind === id));
                navigate(
                  other
                    ? projectHref(slug, 'datasets', other.name)
                    : `${projectHref(slug, 'datasets')}?kind=${encodeURIComponent(id)}`,
                );
              }}
              cards={props.kinds.map((k) => ({
                value: k.id,
                name: k.title,
                picture: pictureOf(k.id) ? <img src={pictureOf(k.id)} alt="" /> : <span />,
              }))}
            />
          </div>
          <div>
            <h2 className="ui-label">Sensor</h2>
            <p className="datasets-sensor">
              <b>{kind.sensors[0]!.title}</b>
              <span>
                {Math.round(kind.sensors[0]!.gsd_m.min * 100)}–
                {Math.round(kind.sensors[0]!.gsd_m.max * 100)} cm
              </span>
              <Info title="The sensor">
                <p>
                  A frame camera of {kind.sensors[0]!.bands} bands. A set uses one sensor; others
                  are not offered yet.
                </p>
              </Info>
            </p>
          </div>
        </div>
      </section>

      <aside className="datasets-side" aria-label="The set">
        {sets.length > 1 && (
          <div className="datasets-part">
            <Select
              label="Dataset"
              value={name ?? ''}
              onChange={(n) => navigate(projectHref(slug, 'datasets', n))}
              options={[
                ...(name ? [] : [{ value: '', label: 'New' }]),
                ...sets.map((s) => ({ value: s.name, label: s.title })),
              ]}
            />
          </div>
        )}
        <section className="datasets-part" aria-labelledby="datasets-images" ref={countField}>
          <div className="datasets-head">
            <h2 id="datasets-images">Images</h2>
          </div>
          <div className="datasets-images">
            <Segmented
              label="How many images"
              value={String(count) as (typeof COUNTS)[number]}
              onChange={(n) => change({ count: Number(n) })}
              options={COUNTS.map((n) => ({ value: n, label: n, disabled }))}
            />
            <NumberField
              label="Number of images"
              hideLabel
              value={count}
              min={1}
              max={100000}
              step={1}
              disabled={disabled}
              onChange={(n) => change({ count: Math.round(n) })}
            />
          </div>
        </section>
        <Varies
          controls={kind.controls}
          values={value}
          disabled={disabled}
          onChange={(control, v) => change(patchAt(control.path, v))}
        />
        <Objects
          kind={kind}
          classes={name ? objects.data?.classes : undefined}
          disabled={disabled}
          onUse={(n) => change({ count: n })}
        />

        <div className="datasets-next">
          <div className="datasets-cost">
            <span>
              {time ? (
                <b>
                  {!time.measured_here && <span className="ui-approx">≈ </span>}
                  {time.high_s <= 0 ? 'made' : span(time.low_s, time.high_s)}
                </b>
              ) : (
                <b>–</b>
              )}
              {disk != null && <span>{size(disk)}</span>}
            </span>
            <Info title="Time and disk">
              <p>
                {time?.measured_here
                  ? 'Time from images made on this computer.'
                  : 'A guess until a preview has run: measured on another computer.'}{' '}
                Disk is the images and the cache a build keeps, so that it can go on after a stop.
              </p>
            </Info>
            <Caveats items={caveats} />
          </div>
          {info?.waits_for && <p className="ui-label">after {info.waits_for.dataset}</p>}
          {full && (
            <p role="alert" className="datasets-problem">
              Needs {size(info.estimated_disk_bytes)}, {size(info.free_disk_bytes)} free
            </p>
          )}
          {problem != null && <Problem error={problem} />}

          {needs ? (
            data.busy ? (
              <p role="status">Getting {data.busy}…</p>
            ) : (
              <div className="datasets-buttons">
                <Button
                  kind="main"
                  wide
                  disabled={getData.isPending}
                  onClick={() => getData.mutate()}
                >
                  {`Get ${nameOf(data.items, wanted(data.items), !!info?.needs.some((n) => n.what === 'models'))} · ${megabytes(needBytes)}`}
                </Button>
                <Info title="Data">
                  {info?.needs.map((n) => (
                    <p key={n.title}>
                      <strong>{n.title}</strong>
                      <br />
                      {megabytes(n.bytes)} · {n.licence}
                    </p>
                  ))}
                  {!info &&
                    unwritten.map((i) => (
                      <p key={i.name}>
                        {i.title} · {i.licence}
                      </p>
                    ))}
                </Info>
              </div>
            )
          ) : (
            <>
              {(building || stopped) && (
                <div role="status" className="datasets-progress">
                  <Progress
                    label="Images made"
                    stages={[
                      state === 'queued'
                        ? 'Waiting'
                        : state === 'paused'
                          ? 'Paused'
                          : state === 'failed'
                            ? 'Failed'
                            : 'Making',
                    ]}
                    stage={0}
                    done={set!.count ? set!.made / set!.count : 0}
                  />
                  <span>
                    <Value value={set!.made} digits={0} /> of {set!.count}
                    {state === 'running' &&
                      set!.left_s != null &&
                      ` · ${duration(set!.left_s)} left`}
                  </span>
                  {state === 'failed' && build.data?.error && (
                    <span className="datasets-problem">{forPage(build.data.error.message)}</span>
                  )}
                </div>
              )}
              {ready && (
                <p role="status" className="datasets-ready">
                  <b>Ready</b> · {set!.made} images
                </p>
              )}
              <div className="datasets-buttons">
                {building ? (
                  <Button wide disabled={busy} onClick={() => act.mutate('cancel')}>
                    Pause
                  </Button>
                ) : (
                  <>
                    {stopped && (
                      <Button kind="main" wide disabled={busy} onClick={() => act.mutate('resume')}>
                        Resume
                      </Button>
                    )}
                    <Button
                      kind={!current && !stopped && !ready ? 'main' : 'plain'}
                      wide
                      disabled={busy || previewing || disabled}
                      onClick={() => submit.mutate({ operation: 'dataset.preview' })}
                    >
                      {previewing ? 'Previewing…' : 'Preview'}
                    </Button>
                    {!ready && (!stopped || set?.changed) && (
                      <Button
                        kind={current && !stopped ? 'main' : 'plain'}
                        wide
                        disabled={busy || full || disabled}
                        onClick={make}
                      >
                        Make {count} images
                      </Button>
                    )}
                  </>
                )}
              </div>
            </>
          )}
        </div>
      </aside>

      {confirm && info && (
        <Dialog
          title="A long build"
          onClose={() => setConfirm(false)}
          actions={
            <>
              <Button
                data-autofocus
                onClick={() => {
                  setConfirm(false);
                  countField.current?.querySelector<HTMLInputElement>('input[inputmode]')?.focus();
                }}
              >
                Fewer images
              </Button>
              <Button
                kind="main"
                onClick={() => {
                  setConfirm(false);
                  submit.mutate({ operation: 'dataset.build', more: { confirm_long: true } });
                }}
              >
                Start
              </Button>
            </>
          }
        >
          <p>
            {info.time && span(info.time.low_s, info.time.high_s)} ·{' '}
            {size(info.estimated_disk_bytes)} of {size(info.free_disk_bytes)} free
          </p>
        </Dialog>
      )}
      <Toasts />
    </div>
  );
}

/** Why a press did nothing, without words about a terminal. */
function Problem({ error }: { error: unknown }) {
  const text = forPage(error instanceof Error ? error.message : String(error));
  return (
    <p role="alert" className="datasets-problem">
      {text || 'That did not work.'}
    </p>
  );
}
