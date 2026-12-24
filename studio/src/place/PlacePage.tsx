/** "A place": a map file of one's own becomes a scene, in three steps on one page: the file, the
 * box on its plan, the building. The server reads the map and judges the box; nothing here
 * does. The address holds the map, the box and the job, so a reload finds them again. */
import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useCallback, useEffect, useRef, useState, type DragEvent } from 'react';

import { api, ApiFailure, Unreachable, unwrap, type Schema } from '../api/client';
import { Failure, Loading, projectHref } from '../components/ui';
import { documentsQuery } from '../lib/documents';
import { freeSlug } from '../lib/example';
import { FOLLOW } from '../lib/poll';
import { navigate, useLocation } from '../lib/router';
import { ACTIVE } from '../lib/states';
import { Button, icons, Info, NumberField, Progress, Readings, Value } from '../ui';
import { clampBox, spoken, STEP_M, type Box, type Limits } from './box';
import { takeDropped } from './PlaceCard';
import { PlanDrawing } from './PlanDrawing';
import { sendMap } from './upload';
import { DETAIL_SPAN_M, following, windowFor, zoomed, type View } from './view';
import './place.css';

type Summary = Schema<'BoxSummary'>;

const CREDIT = '© OpenStreetMap contributors';
/** The job of this page; the scene and run are named after it. */
const OPERATION = 'scene.from_map';
const NAME = 'place';

/** A refusal in the server's words, without the name of the field it starts with. */
const said = (error: unknown) =>
  error instanceof Unreachable
    ? 'ORSS isn’t answering.'
    : error instanceof Error
      ? error.message.replace(/^(map|box|size_bytes|data|name|the file): /, '')
      : String(error);

/** A box of the address, if all four of its numbers are there. */
function boxOf(query: URLSearchParams): Box | undefined {
  const found = ['east', 'north', 'width', 'height'].map((key) => Number(query.get(key) ?? NaN));
  const [east, north, width, height] = found as [number, number, number, number];
  return found.every(Number.isFinite) ? { east, north, width, height } : undefined;
}

function useAddress(slug: string) {
  const location = useLocation();
  const query = new URLSearchParams(location.split('?')[1]);
  const set = useCallback(
    (values: Record<string, string | number | undefined>) => {
      const next = new URLSearchParams(window.location.search);
      for (const [key, value] of Object.entries(values))
        if (value === undefined) next.delete(key);
        else next.set(key, String(value));
      const text = next.toString();
      navigate(projectHref(slug, 'place') + (text ? `?${text}` : ''), { replace: true });
    },
    [slug],
  );
  return { query, set };
}

export function PlacePage({ slug }: { slug: string }) {
  const { query, set } = useAddress(slug);
  const map = query.get('map') ?? undefined;
  const job = query.get('job') ?? undefined;

  // A job under way is found again, also from an address that does not name it.
  const jobs = useQuery({
    queryKey: ['jobs', slug, 'places'],
    enabled: !job,
    meta: FOLLOW,
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/jobs', {
          params: { path: { slug }, query: { limit: 20 } },
        }),
      ),
  });
  const places = jobs.data?.jobs.filter((j) => j.operation === OPERATION);
  const running = places?.find((j) => ACTIVE.has(j.state));
  const last = places?.[0];
  // Only on arrival: "Back to the box" leaves a job that the list may still call running.
  const had = useRef(false);
  useEffect(() => {
    if (job) had.current = true;
    else if (!had.current && running) set({ job: running.job_id });
  }, [job, running, set]);

  return (
    <div className="ui place">
      <h2 className="place-title">A place</h2>
      {map ? (
        <Chosen key={map} slug={slug} map={map} job={job} />
      ) : job ? (
        <aside className="place-side">
          <Making slug={slug} job={job} />
        </aside>
      ) : (
        <Choose slug={slug} last={last && !ACTIVE.has(last.state) ? last : undefined} />
      )}
    </div>
  );
}

/** What became of the last build, for one who left while it ran. */
function Last({ slug, job }: { slug: string; job: Schema<'JobStatus'> }) {
  const outcome = useQuery({
    queryKey: ['jobs', slug, job.job_id, 'result'],
    enabled: job.state === 'succeeded',
    queryFn: () =>
      unwrap(api.GET('/api/v1/jobs/{job_id}/result', { params: { path: { job_id: job.job_id } } })),
  });
  const run = outcome.data?.result?.['run'];
  if (job.state === 'failed') return <p>The last scene was not made. {job.error?.message}</p>;
  if (typeof run !== 'string') return null;
  return (
    <p>
      Last scene made: <a href={projectHref(slug, 'view3d', 'run', run)}>open it</a>
    </p>
  );
}

/** Step 1: the file. */
function Choose({ slug, last }: { slug: string; last?: Schema<'JobStatus'> }) {
  const { set } = useAddress(slug);
  const [over, setOver] = useState(false);
  const [sending, setSending] = useState<{ file: File; part: number }>();
  const [failed, setFailed] = useState<{ file: File; error: unknown }>();
  const stop = useRef<AbortController>(undefined);
  const input = useRef<HTMLInputElement>(null);

  const send = useCallback(
    async (file: File) => {
      stop.current?.abort();
      const control = (stop.current = new AbortController());
      setFailed(undefined);
      setSending({ file, part: 0 });
      try {
        const kept = await sendMap(slug, file, control.signal, (part) =>
          setSending({ file, part }),
        );
        if (!control.signal.aborted) set({ map: kept.name });
      } catch (error) {
        if (control.signal.aborted) return;
        setSending(undefined);
        setFailed({ file, error });
      }
    },
    [slug, set],
  );
  // taken once, and sent again if React runs the effect twice
  const [dropped] = useState(takeDropped);
  useEffect(() => {
    if (dropped) void send(dropped);
    return () => stop.current?.abort();
  }, [send, dropped]);

  const drop = (event: DragEvent) => {
    event.preventDefault();
    setOver(false);
    const file = event.dataTransfer.files[0];
    if (file) void send(file);
  };

  return (
    <section
      className="place-drop"
      data-over={over || undefined}
      aria-label="Map file"
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={drop}
    >
      <input
        ref={input}
        type="file"
        hidden
        accept=".osm,.pbf,.json,.xml"
        onChange={(e) => {
          const file = e.target.files?.[0];
          e.target.value = '';
          if (file) void send(file);
        }}
      />
      {sending ? (
        <>
          <Sending size={sending.file.size} part={sending.part} />
          <Button
            onClick={() => {
              stop.current?.abort();
              setSending(undefined);
            }}
          >
            Stop
          </Button>
        </>
      ) : (
        <>
          {failed && (
            <p className="place-bad" role="alert">
              <strong>Not used.</strong> {said(failed.error)}
            </p>
          )}
          {last && !failed && <Last slug={slug} job={last} />}
          <p>Drop a map file here</p>
          <span className="ui-row">
            <Button kind="main" onClick={() => input.current?.click()}>
              {failed ? 'Choose another file' : 'Choose a file'}
            </Button>
            {failed?.error instanceof Unreachable && (
              <Button onClick={() => void send(failed.file)}>Try again</Button>
            )}
            <Info title="Map files">
              <p>A map file you have: OSM XML, PBF or Overpass-style JSON, up to 256 MB.</p>
              <p>ORSS asks no other service: the place is made from the file alone.</p>
            </Info>
          </span>
        </>
      )}
      <p className="place-credit">{CREDIT}</p>
    </section>
  );
}

/** The file on its way, then being read, which a large one takes a while. */
function Sending({ size, part }: { size: number; part: number }) {
  const reading = part >= 1;
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    if (!reading) return;
    const timer = setInterval(() => setSeconds((s) => s + 1), 1000);
    return () => clearInterval(timer);
  }, [reading]);
  const mb = (bytes: number) => Math.max(1, Math.round(bytes / 2 ** 20));
  return (
    <>
      <Progress
        label="The file"
        stages={[reading ? 'Reading the map' : 'Sending']}
        stage={0}
        done={reading ? undefined : part}
      />
      <p>{reading ? `${seconds} s` : `${mb(part * size)} of ${mb(size)} MB`}</p>
    </>
  );
}

/** A value that settles before it is used: a dragged box is not asked about at every step. */
function useSettled<T>(value: T, ms: number): T {
  const [settled, setSettled] = useState(value);
  const key = JSON.stringify(value);
  useEffect(() => {
    const timer = setTimeout(() => setSettled(value), ms);
    return () => clearTimeout(timer);
    // the value by what it holds
  }, [key, ms]); // eslint-disable-line react-hooks/exhaustive-deps
  return settled;
}

/** Steps 2 and 3: the plan with the box, and beside it what the box holds or the building. */
function Chosen({ slug, map, job }: { slug: string; map: string; job?: string }) {
  const { query, set } = useAddress(slug);
  const [chosen, setBox] = useState<Box | undefined>(() => boxOf(query));
  const box = chosen ?? { east: 0, north: 0, width: 300, height: 300 };
  const settled = useSettled(chosen, 150);
  useEffect(() => {
    if (settled) set(settled);
  }, [settled, set]);

  // What is seen: round the box until the person looks elsewhere.
  const [seen, setSeen] = useState<View>();
  const [first, setFirst] = useState({ east: box.east, north: box.north });
  const asked = useSettled(seen, 200);
  const centre = windowFor(asked ?? { ...first, span: DETAIL_SPAN_M });
  const plan = useQuery({
    queryKey: ['map-plan', slug, map, centre.east_m, centre.north_m, centre.span_m],
    queryFn: ({ signal }) =>
      // the schema's tuples come back from the client as plain arrays
      unwrap(
        api.GET('/api/v1/projects/{slug}/maps/{name}/plan', {
          params: { path: { slug, name: map }, query: centre },
          signal,
        }),
      ) as Promise<Schema<'MapPlan'>>,
    placeholderData: keepPreviousData,
    staleTime: Infinity,
    retry: (count, error) => error instanceof Unreachable && count < 30,
  });
  const summary = useQuery({
    queryKey: ['map-box', slug, map, settled],
    enabled: !!settled,
    queryFn: ({ signal }) =>
      unwrap(
        api.POST('/api/v1/projects/{slug}/maps/{name}/box', {
          params: { path: { slug, name: map } },
          body: {
            east_m: settled!.east,
            north_m: settled!.north,
            width_m: settled!.width,
            height_m: settled!.height,
          },
          signal,
        }),
      ) as Promise<Summary>,
    placeholderData: keepPreviousData,
    staleTime: Infinity,
    retry: (count, error) => error instanceof Unreachable && count < 30,
  });

  // Where the box starts: the server says where the most buildings are.
  const start = plan.data && {
    east: plan.data.start_east_m ?? 0,
    north: plan.data.start_north_m ?? 0,
  };
  useEffect(() => {
    if (chosen || !plan.data) return;
    const at = { east: plan.data.start_east_m ?? 0, north: plan.data.start_north_m ?? 0 };
    setBox({ ...at, width: 300, height: 300 });
    setFirst(at);
  }, [chosen, plan.data]);

  const limits: Limits | undefined = plan.data && {
    data: plan.data.data_m,
    min: plan.data.min_side_m,
    max: plan.data.max_side_m,
  };
  // What is shown of the box is of the box as it is now, or nothing.
  const current =
    JSON.stringify(box) === JSON.stringify(settled) && !summary.isPlaceholderData
      ? summary.data
      : undefined;
  const streets = useQuery({
    queryKey: ['map-streets', slug, map],
    enabled: !!plan.data,
    staleTime: Infinity,
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/maps/{name}/streets', {
          params: { path: { slug, name: map } },
        }),
      ),
  });
  const another = () => set({ map: undefined, job: undefined, east: undefined, north: undefined, width: undefined, height: undefined }); // prettier-ignore

  if (plan.error && !plan.data)
    return (
      <section className="place-drop">
        <p className="place-bad" role="alert">
          <strong>Not used.</strong> {said(plan.error)}
        </p>
        <Button kind="main" onClick={another}>
          Choose another file
        </Button>
      </section>
    );
  if (!plan.data || !limits)
    return (
      <section className="place-drop">
        <Loading what="the map" />
      </section>
    );

  const [west, south, east, north] = plan.data.window_m as [number, number, number, number];
  const [w, s, e, n] = limits.data as [number, number, number, number];
  const widest = Math.max(e - w, n - s) + 60;
  const view = seen ?? { ...first, span: Math.min(DETAIL_SPAN_M, east - west, north - south) };
  /** The box put somewhere by a key, a field or a button: the view follows it. */
  const place = (next: Box) => {
    setBox(next);
    setSeen(following(view, next.east, next.north));
  };
  const middle = () => place({ ...box, ...start! });
  const goTo = (at: Schema<'Street'>) => {
    const next = clampBox({ ...box, east: at.east_m, north: at.north_m }, limits);
    setBox(next);
    setSeen({ east: next.east, north: next.north, span: Math.min(DETAIL_SPAN_M, widest) });
  };

  return (
    <>
      <div className="place-picture">
        <PlanDrawing
          plan={plan.data}
          box={box}
          limits={limits}
          view={view}
          widest={widest}
          onView={setSeen}
          describedBy="place-said"
          onDrag={job ? undefined : setBox}
          onBox={job ? undefined : place}
        />
        <div className="place-zoom">
          <Button aria-label="Zoom in" onClick={() => setSeen(zoomed(view, 1 / 1.5, widest))}>
            +
          </Button>
          <Button aria-label="Zoom out" onClick={() => setSeen(zoomed(view, 1.5, widest))}>
            −
          </Button>
          <Button onClick={() => setSeen({ east: (w + e) / 2, north: (s + n) / 2, span: widest })}>
            Whole map
          </Button>
        </div>
        {plan.data.overview && <p className="place-hint">Zoom in for buildings</p>}
        <p className="place-credit">{CREDIT}</p>
      </div>
      <p id="place-said" className="ui-sr" role="status" aria-label="The box">
        {current ? spoken(box, current) : ''}
      </p>
      <aside className="place-side" aria-label="The box">
        {job ? (
          <Making slug={slug} job={job} />
        ) : (
          <Choice
            slug={slug}
            map={map}
            box={box}
            limits={limits}
            onBox={place}
            streets={streets.data?.streets ?? []}
            onStreet={goTo}
            found={current}
            shown={summary.data}
            error={summary.error}
            middle={middle}
            again={() => place({ ...start!, width: 300, height: 300 })}
            another={another}
            cut={plan.data.outlines_cut}
            nothing={plan.data.outlines.length === 0}
          />
        )}
      </aside>
    </>
  );
}

const span = (seconds: number) =>
  seconds < 90 ? `${Math.round(seconds)}` : `${Math.round(seconds / 60)} min`;

function Choice(props: {
  slug: string;
  map: string;
  box: Box;
  limits: Limits;
  onBox: (box: Box) => void;
  streets: readonly Schema<'Street'>[];
  onStreet: (street: Schema<'Street'>) => void;
  /** Of the box as it is. */
  found: Summary | undefined;
  /** The last answer, shown while the next is on its way. */
  shown: Summary | undefined;
  error: unknown;
  middle: () => void;
  again: () => void;
  another: () => void;
  cut: boolean;
  nothing: boolean;
}) {
  const { slug, box, limits, found, shown, onBox } = props;
  const { set } = useAddress(slug);
  const documents = useQuery(documentsQuery(slug));
  const client = useQueryClient();
  const taken = (documents.data?.documents ?? [])
    .filter((d) => d.kind === 'scene' || d.kind === 'run')
    .map((d) => d.name);

  const make = useMutation({
    mutationFn: ({ name, replace }: { name: string; replace: boolean }) =>
      unwrap(
        api.POST('/api/v1/projects/{slug}/jobs', {
          params: { path: { slug } },
          body: {
            operation: OPERATION,
            parameters: { map: props.map, box: found!.box, name, replace },
            label: 'Scene of a place',
            inputs: [],
          },
        }),
      ),
    onSuccess: (job) => {
      void client.invalidateQueries({ queryKey: ['jobs', slug] });
      set({ job: job.job_id });
    },
  });
  const nameTaken =
    make.error instanceof ApiFailure &&
    make.error.info.field_errors.some((f) => f.path.endsWith('name'));
  const tooMuch = found?.too_much;
  const empty = !!found?.empty;

  const field = (label: string, key: keyof Box, min: number, max: number) => (
    <NumberField
      label={label}
      value={box[key]}
      unit="m"
      min={min}
      max={max}
      step={STEP_M}
      digits={0}
      onChange={(value) => onBox(clampBox({ ...box, [key]: value }, limits))}
    />
  );
  const [west, south, east, north] = limits.data as [number, number, number, number];

  return (
    <>
      {props.streets.length > 0 && <Streets streets={props.streets} onStreet={props.onStreet} />}
      <div className="place-fields">
        {field('East', 'east', Math.floor(west), Math.ceil(east))}
        {field('North', 'north', Math.floor(south), Math.ceil(north))}
        {field('Width', 'width', limits.min, limits.max)}
        {field('Height', 'height', limits.min, limits.max)}
      </div>
      {shown && (
        <Readings
          items={[
            ['Buildings', <Value key="b" value={shown.buildings} />],
            ['Roads', <Value key="r" value={shown.road_km} digits={1} unit="km" />],
            [
              'Trees',
              shown.trees ? <Value key="t" value={shown.trees} /> : <span key="t">0 mapped</span>,
            ],
            [
              'Heights guessed',
              <span key="h" className="ui-row">
                <Value value={shown.heights_guessed} approx={shown.heights_guessed > 0} />
                <Info title="Guessed heights">
                  <p>
                    The map gives these buildings neither a height nor levels, so each height is
                    assumed from its kind of building.
                  </p>
                </Info>
              </span>,
            ],
            [
              'Time to build',
              <span key="s" className="ui-row">
                <span>
                  {span(shown.time.low_s)}–{span(shown.time.high_s)}
                  {shown.time.high_s < 90 && <span className="ui-unit">{' s'}</span>}
                </span>
                {shown.time.warning && (
                  <Info title="Time to build" severity="caution">
                    <p>{shown.time.warning}</p>
                  </Info>
                )}
              </span>,
            ],
          ]}
        />
      )}
      {props.cut && (
        <p className="ui-row">
          <span>Plan incomplete</span>
          <Info title="Plan" severity="caution">
            <p>There is too much to draw, so some outlines are not shown. The scene has them.</p>
          </Info>
        </p>
      )}
      {!!props.error && (
        <div className="place-state" role="alert">
          <p>{said(props.error)}</p>
          <Button onClick={props.again}>Start the box again</Button>
        </div>
      )}
      {props.nothing ? (
        <div className="place-state" role="alert">
          <p>Nothing is mapped in this file.</p>
          <Button onClick={props.another}>Choose another file</Button>
        </div>
      ) : (
        (empty || found?.buildings === 0) && (
          <div className="place-state" role="note">
            <p>{empty ? 'Nothing is mapped in this box.' : 'No buildings in this box.'}</p>
            <Button onClick={props.middle}>Back to the middle</Button>
          </div>
        )
      )}
      {tooMuch && (
        <div className="place-state" role="alert">
          <p className="ui-row">
            <span>Too much is mapped here.</span>
            <Info title="Too much" severity="caution">
              <p>{tooMuch}</p>
            </Info>
          </p>
          {found.smaller && (
            <Button
              onClick={() =>
                onBox({ ...box, width: found.smaller![0]!, height: found.smaller![1]! })
              }
            >
              Smaller box
            </Button>
          )}
        </div>
      )}
      {nameTaken ? (
        <div className="place-state" role="alert">
          <p>A scene called “{make.variables?.name}” is already there.</p>
          <span className="ui-row">
            <Button
              disabled={!found || make.isPending}
              onClick={() => make.mutate({ name: freeSlug(NAME, taken), replace: false })}
            >
              Keep both
            </Button>
            <Button
              disabled={!found || make.isPending}
              onClick={() => make.mutate({ name: make.variables!.name, replace: true })}
            >
              Replace it
            </Button>
          </span>
        </div>
      ) : (
        make.error && <Failure title="Not started." error={make.error} />
      )}
      <div className="place-make">
        <Button
          kind="main"
          wide
          icon={<icons.PlayIcon />}
          disabled={
            !found || empty || !!tooMuch || props.nothing || make.isPending || !!props.error
          }
          onClick={() => make.mutate({ name: NAME, replace: false })}
        >
          Make scene
        </Button>
      </div>
      <Button kind="quiet" onClick={props.another}>
        Other file
      </Button>
    </>
  );
}

/** A street of the map by its name: the box goes there. */
function Streets({
  streets,
  onStreet,
}: {
  streets: readonly Schema<'Street'>[];
  onStreet: (street: Schema<'Street'>) => void;
}) {
  const [text, setText] = useState('');
  const [unknown, setUnknown] = useState(false);
  const find = (typed: string, whole: boolean) => {
    const low = typed.trim().toLowerCase();
    const names = (test: (name: string) => boolean) =>
      streets.find((s) => test(s.name.toLowerCase()));
    if (!low) return;
    return (
      names((name) => name === low) ??
      (whole ? undefined : (names((n) => n.startsWith(low)) ?? names((n) => n.includes(low))))
    );
  };
  return (
    <label className="place-search">
      <span>Street</span>
      <input
        type="search"
        list="place-streets"
        value={text}
        onChange={(e) => {
          setText(e.target.value);
          setUnknown(false);
          const found = find(e.target.value, true);
          if (found) onStreet(found);
        }}
        onKeyDown={(e) => {
          if (e.key !== 'Enter') return;
          const found = find(text, false);
          setUnknown(!found && !!text.trim());
          if (found) {
            setText(found.name);
            onStreet(found);
          }
        }}
      />
      <datalist id="place-streets">
        {streets.map((s) => (
          <option key={s.name} value={s.name} />
        ))}
      </datalist>
      {unknown && <span role="status">No such street.</span>}
    </label>
  );
}

/** Step 3: the building, with a way to stop it; then Set up, on the new scene and run. */
function Making({ slug, job }: { slug: string; job: string }) {
  const { set } = useAddress(slug);
  const client = useQueryClient();
  const status = useQuery({
    queryKey: ['jobs', slug, job],
    meta: FOLLOW,
    refetchInterval: (q) => (q.state.data && !ACTIVE.has(q.state.data.state) ? false : 700),
    queryFn: () => unwrap(api.GET('/api/v1/jobs/{job_id}', { params: { path: { job_id: job } } })),
  });
  const state = status.data?.state;
  const done = state === 'succeeded';
  useEffect(() => {
    if (!done) return;
    let gone = false;
    void (async () => {
      const outcome = await unwrap(
        api.GET('/api/v1/jobs/{job_id}/result', { params: { path: { job_id: job } } }),
      );
      await client.invalidateQueries({ queryKey: ['documents', slug] });
      const run = outcome.result?.['run'];
      if (!gone && typeof run === 'string')
        navigate(projectHref(slug, 'view3d', 'run', run), { replace: true });
    })();
    return () => void (gone = true);
  }, [done, job, slug, client]);
  const stop = useMutation({
    mutationFn: () =>
      unwrap(api.POST('/api/v1/jobs/{job_id}/cancel', { params: { path: { job_id: job } } })),
    onSettled: () => void status.refetch(),
  });
  const back = () => set({ job: undefined });

  if (status.error && !status.data)
    return (
      <div className="place-state" role="alert">
        <p>{said(status.error)}</p>
        <Button onClick={back}>Back to the box</Button>
      </div>
    );
  if (state === 'failed' || state === 'cancelled') {
    const error = status.data!.error;
    return (
      <div className="place-state" role="alert">
        <p>
          <strong>{state === 'cancelled' ? 'Stopped.' : 'Not made.'}</strong>{' '}
          {state === 'cancelled' ? 'Nothing was written.' : error?.message}
        </p>
        <Button kind="main" onClick={back}>
          Back to the box
        </Button>
      </div>
    );
  }
  const progress = status.data?.progress;
  return (
    <div className="place-state">
      {state === 'queued' ? (
        <p role="status">Waiting: another job is running first.</p>
      ) : (
        <Progress
          label="Making the scene"
          stages={[progress?.stage || 'Starting']}
          stage={0}
          done={progress?.fraction}
        />
      )}
      <Button
        disabled={done || stop.isPending || status.data?.cancel_requested}
        onClick={() => stop.mutate()}
      >
        Stop
      </Button>
    </div>
  );
}
