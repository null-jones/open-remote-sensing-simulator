/** Datasets: choose a scene, look at four of its images, make the set and watch it. */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useRef, useState } from 'react';

import { api, ApiFailure, Unreachable, unwrap, type Schema } from '../api/client';
import { Failure, Loading, projectHref } from '../components/ui';
import { useData } from '../getdata/DataContext';
import { dataQuery, megabytes, nameOf, wanted } from '../getdata/data';
import { DiskUseDialog } from '../diskuse/DiskUse';
import { navigate } from '../lib/router';
import { ACTIVE } from '../lib/states';
import {
  forget,
  saved,
  storedQuery,
  track,
  undoLast,
  useSave,
  useStored,
} from '../setup/documents';
import {
  Button,
  Caveats,
  Cards,
  Dialog,
  Info,
  NumberField,
  Progress,
  Segmented,
  Toasts,
  Value,
} from '../ui';
import { Build } from './Build';
import {
  duration,
  forPage,
  patchAt,
  size,
  span,
  valueAt,
  why,
  type Control,
  type Value as Val,
} from './format';
import { FRAMES, Frames, pictureOf } from './Frames';
import { Objects } from './Objects';
import {
  listKey,
  useChips,
  useJob,
  useKindNeeds,
  useObjects,
  usePlan,
  useSets,
  kindsQuery,
  type Kind,
} from './queries';
import { Legend } from './Legend';
import { Sets } from './Sets';
import { Varies } from './Varies';
import './datasets.css';

type Summary = Schema<'DatasetSummary'>;

const COUNTS = ['20', '100', '500'] as const;
const SIZES = ['256', '512', '640', '1024'] as const;
const QUALITIES = [
  { value: 'quick', label: 'Quick' },
  { value: 'full', label: 'Full' },
] as const;

type Quality = 'quick' | 'full';

/** Which quality a document's samples are; none for other numbers. */
export function qualityOf(kind: Kind, samples: unknown): Quality | undefined {
  const same = (q: Quality) =>
    Object.entries(kind.quality![q]).every(
      ([recipe, n]) => (samples as Record<string, number> | undefined)?.[recipe] === n,
    );
  return same('full') ? 'full' : same('quick') ? 'quick' : undefined;
}

/** Whether the focus is where Ctrl+Z means the text. */
const typing = (element: Element | null) =>
  element instanceof HTMLTextAreaElement ||
  (element instanceof HTMLInputElement && !['radio', 'checkbox', 'range'].includes(element.type));

const newest = (sets: readonly Summary[]) =>
  [...sets].sort((a, b) => b.updated_utc.localeCompare(a.updated_utc))[0];

export function Datasets(props: { slug: string; name?: string; kind?: string; fresh?: boolean }) {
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
  if (!props.name && !props.kind && !props.fresh && all.length > 0)
    return <Sets slug={slug} sets={all} />;
  const named = props.name ? all.find((s) => s.name === props.name) : undefined;
  if (props.name && !named) {
    // It may just have been written; a list that is being read again will know.
    if (sets.isFetching) return <Loading what="datasets" />;
    const broken = sets.data.problems?.find((p) => p.startsWith(`${props.name}:`));
    return (
      <div className="page">
        <p role="alert">{broken ? forPage(broken) : `There is no dataset “${props.name}” here.`}</p>
        <a href={projectHref(slug, 'datasets')}>Datasets</a>
      </div>
    );
  }
  const set = props.fresh
    ? undefined
    : (named ?? (props.kind ? newest(all.filter((s) => s.kind === props.kind)) : undefined));
  const kind = kinds.data.find((k) => k.id === (set?.kind ?? props.kind)) ?? kinds.data[0]!;
  return (
    <Page
      key={kind.id}
      slug={slug}
      kinds={kinds.data}
      kind={kind}
      sets={all}
      set={set}
      free={sets.data.free_disk_bytes}
      listedAt={sets.dataUpdatedAt}
    />
  );
}

function Page(props: {
  slug: string;
  kinds: readonly Kind[];
  kind: Kind;
  sets: readonly Summary[];
  set?: Summary;
  /** Free where the project lies. */
  free?: number;
  /** When the list was last read from the server. */
  listedAt: number;
}) {
  const { slug, kind, sets, set } = props;
  const client = useQueryClient();
  const data = useData();
  const name = set?.name;
  const stored = useStored(slug, 'dataset', name);
  const revision = name ? stored.data?.revision.revision_id : undefined;
  const save = useSave(slug);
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
  const current = !!previewId && made.some((c) => c.state !== 'failed') && !set?.preview_changed;
  // A preview that ended without one image says why.
  const previewFailed =
    !!preview.data &&
    !previewing &&
    !!chips.data &&
    !made.some((c) => c.state !== 'failed') &&
    preview.data.state !== 'cancelled';
  // The figures are asked for again when the document, the images or the preview change them.
  const stamp = revision && `${revision}/${set?.made}/${data.busy ?? ''}/${preview.data?.state}`;
  const plan = usePlan(slug, name, stamp ?? '');
  // Figures of an older document are not shown beside the new choices.
  const [saving, setSaving] = useState(0);
  const planOf = useRef<string>(undefined);
  if (plan.data && !plan.isPlaceholderData) planOf.current = revision;
  const stale = saving > 0 || (plan.isPlaceholderData && planOf.current !== revision);

  const build = useJob(set?.job_id);

  /** The set the choices are written to; written itself on the first choice or press. */
  const creating = useRef<Promise<string>>(undefined);
  useEffect(() => {
    if (name) creating.current = undefined;
  }, [name]);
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
    const chosen = patch as {
      count?: number;
      sensor?: { chip_px?: number };
      samples_per_pixel?: unknown;
    };
    setPicked((before) => ({
      count: chosen.count ?? before.count,
      px: chosen.sensor?.chip_px ?? before.px,
      quality: chosen.samples_per_pixel
        ? qualityOf(kind, chosen.samples_per_pixel)
        : before.quality,
    }));
    const work = ensure().then(async (n) => {
      await client.ensureQueryData(storedQuery(slug, 'dataset', n));
      save('dataset', n, patch);
    });
    work.catch(setProblem);
    setSaving((n) => n + 1);
    void work.then(() => saved(slug)).finally(() => setSaving((n) => n - 1));
    track(
      slug,
      work.then(
        () => true,
        () => false,
      ),
    );
  };

  /** A build asked for that the list does not have yet. */
  const [awaited, setAwaited] = useState<string>();
  const submit = useMutation({
    mutationFn: async (job: { operation: string; more?: Record<string, unknown> }) => {
      const dataset = await ensure();
      // What was typed or dragged is written first; a choice that is refused starts nothing.
      if (!(await saved(slug))) throw new Error('Not started: a choice was not saved');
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
      else {
        setChoosing(undefined);
        setAwaited(done.job);
      }
      void client.invalidateQueries({ queryKey: listKey(slug) });
    },
    onError: (error) => {
      // pressed before the figures were there: the question comes now
      if (
        error instanceof ApiFailure &&
        error.info.field_errors.some((f) => f.path === 'confirm_long')
      )
        setConfirm(true);
      else setProblem(error);
    },
  });
  const stopPreview = useMutation({
    mutationFn: (id: string) =>
      unwrap(api.POST('/api/v1/jobs/{job_id}/cancel', { params: { path: { job_id: id } } })),
    onSettled: () => void client.invalidateQueries({ queryKey: ['dataset-job', previewId] }),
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
    mutationFn: (what: 'cancel' | 'resume' | 'finish') => {
      const path = { job_id: set!.job_id! };
      return what === 'cancel'
        ? unwrap(api.POST('/api/v1/jobs/{job_id}/cancel', { params: { path } }))
        : unwrap(
            api.POST('/api/v1/jobs/{job_id}/dataset/resume', {
              params: { path },
              body: { made_only: what === 'finish' },
            }),
          );
    },
    onMutate: () => setProblem(undefined),
    onSuccess: (job, what) => {
      if (what !== 'cancel') {
        setChoosing(undefined);
        setAwaited(job.job_id);
      }
      void client.invalidateQueries({ queryKey: listKey(slug) });
    },
    onError: setProblem,
  });

  // An error is about the moment it happened in: the next state of the set, or the server
  // answering again, ends it.
  useEffect(() => setProblem(undefined), [set?.state, set?.job_id]);
  useEffect(
    () => setProblem((p: unknown) => (p instanceof Unreachable ? undefined : p)),
    [props.listedAt],
  );

  const document = stored.data?.data;
  // What is chosen shows at once: before the set is written, and while it is being written.
  const [picked, setPicked] = useState<{ count?: number; px?: number; quality?: Quality }>({});
  if (document && !saving && Object.keys(picked).length > 0) setPicked({});
  const held = saving > 0 || !document ? picked : {};
  const count = held.count ?? (document?.['count'] as number | undefined) ?? kind.first.count;
  const quality =
    held.quality ??
    (document ? qualityOf(kind, document['samples_per_pixel']) : name ? undefined : 'quick');
  const px = held.px ?? (document?.['sensor'] as { chip_px?: number } | undefined)?.chip_px ?? 256;
  const gsd =
    (document?.['view'] as { gsd_m?: { min: number; max: number } } | undefined)?.gsd_m ??
    kind.sensors[0]!.gsd_m;
  const value = (control: Control) =>
    (valueAt(document, control.path) ?? kind.first.values?.[control.id]) as Val;
  const disabled = !!name && !document;

  const info = name && !stale ? plan.data : undefined;
  // What is missing does not change with a choice of numbers: kept while the figures are new.
  const known = name ? plan.data : undefined;
  // Before the set exists, and where its plan is refused, the server says it for the kind.
  const kindNeeds = useKindNeeds(
    kind.id,
    !name || plan.isError,
    data.items.map((i) => `${i.name}:${i.state}`).join(),
  );
  // What a click on the button downloads: all of it, whether a build needs it or not.
  const wantedNow = known?.needs ?? kindNeeds.data ?? [];
  const needs = wantedNow.some((n) => n.required);
  const needBytes = wantedNow.reduce((a, n) => a + n.bytes, 0);
  const time = info?.time ?? (name ? undefined : kind.first.time);
  const disk = info?.estimated_disk_bytes ?? (name ? undefined : kind.first.bytes);
  const free = info?.free_disk_bytes ?? props.free;
  const full = disk != null && free != null && disk > free;
  const [diskUse, setDiskUse] = useState(false);
  // how many of each the set holds, where it has more than one kind of scene
  const mix = info && mixOf(info.recipes);

  const [fraction, setFraction] = useState(false);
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
  // A press shows until the state it asked for is there.
  if (awaited && set?.job_id === awaited) setAwaited(undefined);
  const starting =
    (submit.isPending && submit.variables?.operation === 'dataset.build') ||
    (!!awaited && set?.job_id !== awaited) ||
    (act.variables === 'resume' && act.isPending);
  const pausing = act.variables === 'cancel' && (act.isPending || (act.isSuccess && building));
  const layers = [{ id: 'none', title: 'None' }, ...kind.layers];

  /** A set with a build is shown as its images; the choices are one press away. */
  const [choosing, setChoosing] = useState<string>();
  const built = !!set?.job_id && state !== 'draft';

  const caveats = (info?.warnings ?? [])
    .map(forPage)
    .filter(Boolean)
    .map((w) => ({
      title: w.length > 60 ? `${w.slice(0, 57)}…` : w,
      severity: 'caution' as const,
      detail: <p>{w}</p>,
    }));

  const waits = known?.waits_for;
  const waitsFor = waits
    ? waits.project !== slug
      ? `${waits.dataset} in ${waits.project}`
      : (sets.find((s) => s.name === waits.dataset)?.title ?? waits.dataset)
    : undefined;
  const samples = (document?.['samples_per_pixel'] as Record<string, number> | undefined)?.[
    kind.id === 'lawns' ? 'lawn' : kind.id === 'terminals' ? 'terminal' : 'car_park'
  ];

  const getButton = needs ? (
    data.busy ? (
      <p role="status">Getting {data.busy}…</p>
    ) : (
      <div className="datasets-buttons">
        <Button kind="main" wide disabled={getData.isPending} onClick={() => getData.mutate()}>
          {`Get ${nameOf(
            data.items,
            wanted(data.items),
            wantedNow.some((n) => n.what === 'models'),
          )} · ${megabytes(needBytes)}`}
        </Button>
        <Info title="Data">
          {wantedNow.map((n) => (
            <p key={n.title}>
              <strong>{n.title}</strong>
              <br />
              {megabytes(n.bytes)} · {n.licence}
            </p>
          ))}
        </Info>
      </div>
    )
  ) : undefined;
  const onSets = sets.length > 1 ? () => navigate(projectHref(slug, 'datasets')) : undefined;

  if (built && choosing !== name)
    return (
      <>
        <Build
          set={set!}
          kind={kind}
          data={getButton}
          busy={busy}
          problem={(problem ?? plan.error) != null && <Problem error={problem ?? plan.error} />}
          waitsFor={waitsFor}
          pausing={pausing}
          starting={starting}
          samples={samples}
          onDocument={() => navigate(projectHref(slug, 'documents', 'dataset', set!.name))}
          onFull={() => {
            change({ samples_per_pixel: kind.quality!.full });
            setChoosing(name);
          }}
          disk={
            info
              ? `It needs ${size(info.estimated_disk_bytes)}; ${size(info.free_disk_bytes)} is free.`
              : undefined
          }
          onPause={() => act.mutate('cancel')}
          onResume={() => act.mutate('resume')}
          onFinish={() => act.mutate('finish')}
          onChoices={() => setChoosing(name)}
          onSets={onSets}
        />
        <Toasts />
      </>
    );

  return (
    <div className="ui datasets">
      <section className="datasets-stage" aria-label="Preview">
        <div className="datasets-bar">
          {onSets && (
            <Button kind="quiet" onClick={onSets}>
              Sets
            </Button>
          )}
          {built && (
            <Button kind="quiet" onClick={() => setChoosing(undefined)}>
              Images
            </Button>
          )}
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
              {layer === 'objects' && <Legend grouped={kind.id === 'terminals'} />}
              {previewing && (
                <>
                  <span className="datasets-count">
                    {made.length} of {Math.min(FRAMES, count)}
                    {set?.preview_left_s != null &&
                      set.preview_left_s >= 1 &&
                      ` · about ${duration(set.preview_left_s)} left in preview`}
                  </span>
                  <Button
                    kind="quiet"
                    disabled={stopPreview.isPending || preview.data?.cancel_requested}
                    onClick={() => stopPreview.mutate(previewId!)}
                  >
                    {preview.data?.cancel_requested ? 'Cancelling…' : 'Cancel preview'}
                  </Button>
                </>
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
        <Frames
          job={previewId ?? undefined}
          chips={made}
          layer={layer}
          working={previewing}
          ghost={pictureOf(kind.id)}
        />
        {kind.id !== 'lawns' && made.some((c) => c.recipe === 'lawn') && (
          <p className="datasets-why">
            Lawns, with no vehicles: {made.filter((c) => c.recipe === 'lawn').length} of{' '}
            {made.length}
            <Info title="Lawns in the set">
              <p>
                Some images of a set are lawns on purpose: they teach a model what is not a vehicle.
              </p>
            </Info>
          </p>
        )}
        {previewFailed && (
          <p role="alert" className="datasets-problem">
            The preview failed. {why(preview.data?.error?.message ?? made[0]?.error ?? '')}
          </p>
        )}
        <div className="datasets-choices">
          <div>
            <h2 className="ui-label">Scene</h2>
            <Cards
              label="Scene"
              value={kind.id}
              onChange={(id) => {
                const fresh = `${projectHref(slug, 'datasets')}?new&kind=${encodeURIComponent(id)}`;
                // a set that is not written yet stays a new one, whatever its scene
                if (!set) return navigate(fresh);
                const other = newest(sets.filter((s) => s.kind === id));
                navigate(other ? projectHref(slug, 'datasets', other.name) : fresh);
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
              problem={fraction ? 'Whole numbers only' : undefined}
              onChange={(n) => {
                setFraction(!Number.isInteger(n));
                if (Number.isInteger(n)) change({ count: n });
              }}
            />
          </div>
          <div className="datasets-images">
            <Segmented
              label="Image size in pixels"
              value={String(px) as (typeof SIZES)[number]}
              onChange={(n) => change({ sensor: { chip_px: Number(n) } })}
              options={SIZES.map((n) => ({ value: n, label: n, disabled }))}
            />
            <span className="ui-label">
              {px} px · {Math.round(px * gsd.min)}–{Math.round(px * gsd.max)} m wide
            </span>
          </div>
          <div className="datasets-images">
            <Segmented
              label="Quality"
              value={(quality ?? '') as Quality}
              onChange={(q) => change({ samples_per_pixel: kind.quality![q] })}
              options={QUALITIES.map((q) => ({ ...q, disabled }))}
            />
            <Info title="Quality">
              <p>
                Quick, the default, is for seeing what a set holds. Full meets the noise rule for a
                release in most images and takes several times as long. A preview is quick.
              </p>
              {name && !quality && !!document && (
                <p>This set has other numbers, chosen in its document.</p>
              )}
            </Info>
          </div>
        </section>
        <Varies
          controls={kind.controls}
          values={value}
          disabled={disabled}
          onChange={(control, v) => change(patchAt(control.path, v))}
          hold={(work) => track(slug, work)}
        />
        <Objects
          kind={kind}
          classes={
            name && !saving && !objects.isPlaceholderData ? objects.data?.classes : undefined
          }
          disabled={disabled}
          onUse={(n) => change({ count: n })}
        />

        <div className="datasets-next">
          {mix && <p className="ui-label datasets-mix">{mix}</p>}
          <div className="datasets-cost">
            <span>
              {/* which time this is: a preview's time left stands on the same screen */}
              <span>{count} images</span>
              {time ? (
                <b>
                  {time.basis !== 'images' && <span className="ui-approx">≈ </span>}
                  {time.high_s <= 0 ? 'made' : span(time.low_s, time.high_s)}
                </b>
              ) : (
                <b>–</b>
              )}
              {disk != null && (
                <span>
                  {size(disk)}
                  {free != null && ` of ${size(free)} free`}
                </span>
              )}
            </span>
            <Info title="Time and disk">
              <p>
                {time?.basis === 'images'
                  ? 'Timed on images made on this computer.'
                  : time?.basis === 'preview'
                    ? 'Timed on preview images made on this computer. They have fewer samples, so the range is wide; it narrows with the first images.'
                    : 'A guess until a preview has run: measured on another computer.'}{' '}
                Disk is the images and the cache a build keeps, so that it can go on after a stop;
                delete old ones under About, Disk use.
              </p>
            </Info>
            <Caveats items={caveats} />
          </div>
          {waitsFor && <p className="ui-label">after {waitsFor}</p>}
          {full && (
            <div className="datasets-full">
              <p role="alert" className="datasets-problem">
                Will not fit: {size(disk)} needed
              </p>
              {!!info?.fits_count && info.fits_count < count && (
                <Button onClick={() => change({ count: info.fits_count })}>
                  Use {info.fits_count} images
                </Button>
              )}
              <Button kind="quiet" onClick={() => setDiskUse(true)}>
                Disk use
              </Button>
            </div>
          )}
          {problem != null && <Problem error={problem} />}
          {plan.error != null && (
            <div className="datasets-refused">
              <Problem error={plan.error} />
              <Button onClick={() => navigate(projectHref(slug, 'documents', 'dataset', name!))}>
                Open the document
              </Button>
              <Button kind="quiet" onClick={() => void plan.refetch()}>
                Try again
              </Button>
            </div>
          )}

          <span className="ui-sr" role="status">
            {previewing ? 'Previewing' : building || stopped || ready ? state : ''}
          </span>
          {needs ? (
            getButton
          ) : (
            <>
              {(building || stopped) && (
                <div className="datasets-progress">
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
                <p className="datasets-ready">
                  <b>Ready</b> · {set!.made} images
                </p>
              )}
              <div className="datasets-buttons">
                {building ? (
                  <Button wide disabled={busy || pausing} onClick={() => act.mutate('cancel')}>
                    {pausing ? 'Pausing…' : 'Pause'}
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
                        disabled={busy || starting || full || disabled}
                        onClick={make}
                      >
                        {starting ? 'Starting…' : `Make ${count} images`}
                      </Button>
                    )}
                  </>
                )}
              </div>
            </>
          )}
        </div>
      </aside>

      {diskUse && <DiskUseDialog onClose={() => setDiskUse(false)} />}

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
                  // after the dialog has given the focus back
                  requestAnimationFrame(() =>
                    countField.current
                      ?.querySelector<HTMLInputElement>('input[inputmode]')
                      ?.focus(),
                  );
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
const MIXED = { car_park: 'car parks', lawn: 'lawns', terminal: 'terminals' } as const;

/** "17 car parks · 3 lawns", or nothing where every image is of one kind of scene. */
function mixOf(recipes: Record<string, number>) {
  const some = Object.entries(recipes).filter(([, n]) => n > 0);
  if (some.length < 2) return undefined;
  return some
    .map(([recipe, n]) => `${n} ${MIXED[recipe as keyof typeof MIXED] ?? recipe}`)
    .join(' · ');
}

function Problem({ error }: { error: unknown }) {
  const text = forPage(error instanceof Error ? error.message : String(error));
  return (
    <p role="alert" className="datasets-problem">
      {text || 'That did not work.'}
    </p>
  );
}
