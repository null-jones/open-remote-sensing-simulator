// The 3D view of a scene or run: a quick preview to check by eye that the scene is what was meant.
import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from 'react';

import { POLL } from '../lib/poll';
import { api, ApiFailure, failure, send, unwrap } from '../api/client';
import { describe, Empty, Failure, Link, Loading, projectHref } from '../components/ui';
import { DataInfo, GetData } from '../getdata/GetData';
import { useNeeded, useRunScene } from '../getdata/models';
import { documentsQuery } from '../lib/documents';
import { navigate } from '../lib/router';
import { defaultSource } from '../lib/sources';
import { About } from './About';
import {
  formatLength,
  legend,
  metres,
  niceLength,
  place,
  type Info,
  type Vec3,
  type ViewObject,
} from './geometry';
import { PATCH_M } from './patch';
import { Simulated } from './Simulated';
import { legendNames, Stage, WATER, type Mode, type Overlay, type View } from './stage';
import './view3d.css';

type Source = { kind: 'scene' | 'run'; name: string };

const LIST_LIMIT = 200;
const SCALE_PX = 120;

/** The scene seen from straight above, and what stands in it. */
export type TopView = {
  picture: HTMLCanvasElement;
  /** The same for another width of ground, metres. */
  at: (widthM: number) => HTMLCanvasElement | undefined;
  classes: string[];
};

export function View3D(props: {
  slug: string;
  kind?: string;
  name?: string;
  /** Called with each picture from above, once the scene is drawn. */
  onTopView?: (view: TopView) => void;
}) {
  const { slug, kind, name } = props;
  const documents = useQuery(documentsQuery(slug));
  const found = (documents.data?.documents ?? []).filter(
    (d) => d.kind === 'scene' || d.kind === 'run',
  );
  const first = defaultSource(found);
  const source: Source | undefined =
    (kind === 'scene' || kind === 'run') && name
      ? { kind, name }
      : first && ({ kind: first.kind, name: first.name } as Source);

  if (documents.isPending)
    return (
      <div className="page">
        <Loading what="the project" />
      </div>
    );
  if (documents.error && !documents.data)
    return (
      <div className="page">
        <Failure error={documents.error} retry={() => void documents.refetch()} />
      </div>
    );
  if (!source)
    return (
      <div className="page">
        <Empty title="Nothing to show yet">
          <p>
            The 3D view draws a saved <b>scene</b>, or a <b>run</b> with its sensor’s camera.
          </p>
          <p>
            <Link to={projectHref(slug, 'documents')}>Go to the documents</Link>
          </p>
        </Empty>
      </div>
    );
  return (
    <Scene3D
      key={slug}
      slug={slug}
      source={source}
      choices={found.map((d) => `${d.kind}/${d.name}`)}
      onTopView={props.onTopView}
    />
  );
}

function Scene3D({
  slug,
  source,
  choices,
  onTopView,
}: {
  slug: string;
  source: Source;
  choices: string[];
  onTopView?: (view: TopView) => void;
}) {
  const query = { [source.kind]: source.name } as { scene?: string; run?: string };
  const ask = async (detail: 'first' | 'full') =>
    (await unwrap(
      api.GET('/api/v1/projects/{slug}/view3d', {
        params: { path: { slug }, query: { ...query, detail } },
      }),
    )) as Info;
  // `first` comes back quickly, with coarse surfaces if the full view is not ready yet.
  const first = useQuery({
    queryKey: ['view3d', slug, source.kind, source.name],
    queryFn: () => ask('first'),
    // Saving the document (here or elsewhere) changes the revision, and the picture follows.
    meta: POLL,
    retry: false,
  });
  const [shownCoarse, setShownCoarse] = useState<string>();
  const sharp = useQuery({
    queryKey: ['view3d-full', slug, source.kind, source.name, first.data?.revision],
    // Asked for once the coarse picture is on screen.
    enabled: !!first.data?.coarse && shownCoarse === first.data.revision,
    staleTime: Infinity,
    gcTime: 30_000,
    retry: 1,
    queryFn: () => ask('full'),
  });
  const full = sharp.data?.revision === first.data?.revision ? sharp.data : undefined;
  const info = { data: full ?? first.data, error: first.error, refetch: first.refetch };
  const revision = info.data?.revision;
  const coarse = info.data?.coarse ?? false;
  const model = useQuery({
    queryKey: ['view3d-model', slug, source.kind, source.name, revision, coarse],
    enabled: !!revision,
    staleTime: Infinity,
    gcTime: 30_000,
    placeholderData: keepPreviousData,
    retry: false,
    queryFn: async () => {
      const params = new URLSearchParams({ ...query, detail: coarse ? 'first' : 'full' });
      const response = await send(
        `/api/v1/projects/${encodeURIComponent(slug)}/view3d/model.glb?${params}`,
      );
      if (!response.ok) throw await failure(response);
      return { data: await response.arrayBuffer(), revision: revision!, coarse };
    },
  });

  const [mode, setMode] = useState<Mode>('natural');
  const [exposure, setExposure] = useState(0);
  const [view, setView] = useState<View>('orbit');
  const [selected, setSelected] = useState<string | undefined>(
    () => new URLSearchParams(window.location.search).get('select') ?? undefined,
  );
  // The objects of the check chosen in the list, outlined together.
  const [framed, setFramed] = useState<string[]>();
  // The tools and the list of objects are behind "Details", so that the picture has the room.
  const [wanted, setWanted] = useState(false);
  const [overlay, setOverlay] = useState<Overlay>();
  const [noWebGL, setNoWebGL] = useState<string>();
  const [drawn, setDrawn] = useState<string>();
  const [broken, setBroken] = useState<unknown>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const holder = useRef<HTMLDivElement>(null);
  const stage = useRef<Stage>(null);
  // The source the picture on screen is of; another one starts with a fresh view.
  const shownFor = useRef<string>(undefined);
  const [shownLabel, setShownLabel] = useState<string>();
  const id = `${source.kind}/${source.name}`;
  const [asked, setAsked] = useState(id);
  if (asked !== id) {
    setAsked(id);
    setSelected(new URLSearchParams(window.location.search).get('select') ?? undefined);
    setView('orbit');
    setBroken(undefined);
    setDrawn(undefined);
  }
  const [room, setRoom] = useState<{ width: number; height: number }>();
  /** Where on terrain the ground was last clicked. */
  const [spot, setSpot] = useState<Vec3>();

  useEffect(() => {
    const element = canvas.current!;
    try {
      const made = new Stage(element, {
        pick: (id, at) => {
          setSelected(id);
          setSpot(at);
        },
        overlay: setOverlay,
      });
      stage.current = made;
      // For tests, which check where points of the scene land on the screen.
      (element as HTMLCanvasElement & { orssStage?: Stage }).orssStage = made;
    } catch (error) {
      setNoWebGL(describe(error));
    }
    return () => {
      stage.current?.dispose();
      stage.current = null;
    };
  }, []);

  useEffect(() => {
    const element = holder.current!;
    const observer = new ResizeObserver(() =>
      setRoom({ width: element.clientWidth, height: element.clientHeight }),
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  // In the sensor view the canvas has the shape of the image, so that its corners are the
  // image's corners.
  const camera = info.data?.camera;
  const shape = useMemo(() => {
    if (!room || view !== 'sensor' || !camera) return { width: '100%', height: '100%' };
    const scale = Math.min(room.width / camera.columns, room.height / camera.rows);
    return { width: `${camera.columns * scale}px`, height: `${camera.rows * scale}px` };
  }, [room, view, camera]);
  useEffect(() => stage.current?.resize(), [shape, room]);

  useEffect(() => {
    const data = model.data;
    const described = info.data;
    if (!stage.current || !data || !described || data.revision !== described.revision) return;
    if (data.coarse !== described.coarse) return;
    stage.current
      .load(data.data.slice(0), described, shownFor.current === id)
      .then(() => {
        shownFor.current = id;
        setShownLabel(`${source.kind} ${source.name}`);
        setBroken(undefined);
        setDrawn(`${data.revision}${data.coarse ? ' coarse' : ''}`);
        if (data.coarse) setShownCoarse(data.revision);
      })
      .catch((error: unknown) => setBroken(error));
    // The description of one revision does not change, so the revision is what matters.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model.data, revision, coarse]);

  useEffect(() => stage.current?.setMode(mode), [mode, drawn]);
  useEffect(() => stage.current?.setExposure(exposure), [exposure, drawn]);
  useEffect(() => stage.current?.setSelected(selected), [selected, drawn]);
  useEffect(() => stage.current?.setView(view, true), [view, drawn, shape]);
  // After the effects above, so that it is of what is now on screen.
  useEffect(() => {
    if (!drawn || !onTopView || !info.data) return;
    const picture = stage.current?.topView(PATCH_M, 420, 252);
    const made = new Map<number, HTMLCanvasElement | undefined>();
    /** The same view of `widthM` metres of ground, drawn when first asked for. */
    const at = (widthM: number) => {
      if (!made.has(widthM)) made.set(widthM, stage.current?.topView(widthM, 420, 252));
      return made.get(widthM);
    };
    if (picture)
      onTopView({ picture, at, classes: info.data.objects.map((o) => o.semantic_class) });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [drawn]);
  const select = (chosen: string | undefined) => {
    setFramed(undefined);
    setSelected(chosen);
  };
  const show = (check: Check) => {
    const named = new Set(check.objects);
    const ids = (info.data?.objects ?? [])
      .filter((o) => named.has(o.id) || (o.group !== null && named.has(o.group)))
      .map((o) => o.id);
    // One object also gets its card.
    setSelected(ids.length === 1 ? ids[0] : undefined);
    setFramed(ids);
    if (view === 'sensor') setView('orbit');
  };
  // After the view and the selection are in place.
  useEffect(() => {
    if (framed) stage.current?.frameObjects(framed);
  }, [framed]);

  const keys = (event: KeyboardEvent) => {
    const s = stage.current;
    if (!s || event.metaKey || event.ctrlKey || event.altKey) return;
    const turn = 0.1;
    const arrows: Record<string, [number, number]> = {
      ArrowLeft: [-1, 0],
      ArrowRight: [1, 0],
      ArrowUp: [0, 1],
      ArrowDown: [0, -1],
    };
    const arrow = arrows[event.key];
    if (arrow) {
      if (event.shiftKey || view === 'top') s.pan(arrow[0] * 0.1, arrow[1] * 0.1);
      else s.orbit(arrow[0] * turn, -arrow[1] * turn);
    } else if (event.key === '+' || event.key === '=') s.zoom(0.8);
    else if (event.key === '-') s.zoom(1.25);
    else if (event.key === 'r') reset();
    else if (event.key === 't') setView('top');
    else if (event.key === 's' && camera) setView('sensor');
    else if (event.key === 'Escape') setSelected(undefined);
    else if (event.key === '[' || event.key === ']') {
      const list = info.data?.objects ?? [];
      if (!list.length) return;
      const now = list.findIndex((o) => o.id === selected);
      const step = event.key === ']' ? 1 : -1;
      const next = now < 0 ? (step > 0 ? 0 : list.length - 1) : now + step;
      setSelected(list[(next + list.length) % list.length]!.id);
    } else return;
    event.preventDefault();
  };
  const reset = () => {
    setView('orbit');
    stage.current?.setView('orbit');
  };

  // Only the server knows why a first answer takes long.
  const library = useQuery({
    queryKey: ['material-library'],
    enabled: !info.data && !info.error,
    refetchInterval: 1_000,
    queryFn: () => unwrap(api.GET('/api/v1/material-library')),
  });

  const data = info.data;
  const ofRun = useRunScene(slug, source.kind === 'run' ? source.name : undefined);
  const { lacking } = useNeeded(slug, source.kind === 'run' ? ofRun : source.name);
  const boxes = data?.objects.filter((o) => o.simplified).length ?? 0;
  const error = broken ?? info.error ?? model.error;
  const loading = !noWebGL && !error && (!data || drawn?.split(' ')[0] !== data.revision);
  const [kindLabel, label] = [source.kind, source.name];
  const old = shownLabel && shownLabel !== `${kindLabel} ${label}` ? shownLabel : undefined;
  const step = !data
    ? library.data?.building
      ? `Building the material library (only the first time)${
          library.data.share == null ? '' : `: ${Math.round(library.data.share * 100)}%`
        }`
      : `Preparing ${kindLabel} ${label}`
    : !model.data || model.data.revision !== data.revision
      ? `Loading the model (${(data.glb_bytes / 1e6).toFixed(1)} MB)`
      : 'Drawing';

  const runs = choices.filter((c) => c.startsWith('run/')).length;
  const flagged = data?.objects.filter((o) => o.problems.length).length ?? 0;
  // Something selected has its card, and without a picture the list is all there is.
  const open = wanted || selected !== undefined || !!framed || !!noWebGL;
  const details = (
    <button
      type="button"
      aria-expanded={open}
      onClick={() => {
        setWanted(!open);
        if (open) select(undefined);
      }}
    >
      Details
    </button>
  );

  return (
    <div className="view3d">
      <div className="toolbar">
        <div role="group" aria-label="View" className="segmented">
          <button type="button" aria-pressed={view !== 'sensor'} onClick={reset}>
            3D
          </button>
          <button
            type="button"
            aria-pressed={view === 'sensor'}
            disabled={!camera}
            onClick={() => setView('sensor')}
            title={
              camera ? 'What the camera sees (S)' : 'Choose a run: a scene alone has no camera'
            }
          >
            Sensor
          </button>
        </div>
        <span className="view3d-mark">
          Preview
          <About label="About this preview">
            <p>
              A quick preview, not a simulated image: simple lighting (sun and soft sky light), no
              atmosphere and no sensor.
            </p>
            {data && <AboutScene info={data} />}
          </About>
        </span>
        {boxes > 0 && (
          <span className="view3d-mark warning">
            {boxes} as boxes
            <About label="About the boxes">
              <p>
                This scene has more triangles than the view draws quickly, so the smallest and
                farthest objects are boxes of their size. The simulation uses their full shapes.
              </p>
            </About>
          </span>
        )}
        {lacking && (
          <span className="view3d-mark warning">
            Models missing
            <span className="ui">
              <DataInfo kinds={[]} lacking={lacking} />
            </span>
          </span>
        )}
        {data?.material_notice && (
          <>
            <span className="view3d-mark warning">
              Colours missing
              <About label="About the missing colours">
                <p>{data.material_notice}</p>
              </About>
            </span>
          </>
        )}
        {(data?.material_notice || lacking) && (
          <span className="ui view3d-get">
            <GetData kinds={data?.material_notice ? ['spectra'] : []} lacking={lacking} />
          </span>
        )}
        {flagged > 0 && !open && (
          <button type="button" className="view3d-mark warning" onClick={() => setWanted(true)}>
            {flagged} flagged
          </button>
        )}
        <span className="spacer" />
        {details}
      </div>
      {open && (
        <div className="toolbar">
          {(source.kind === 'scene' ? choices.length > 1 : runs > 1) && (
            <label className="view3d-source">
              <span className="sr">Scene or run shown</span>
              <select
                value={`${kindLabel}/${label}`}
                onChange={(e) =>
                  navigate(projectHref(slug, 'view3d', ...e.target.value.split('/')))
                }
              >
                {!choices.includes(`${kindLabel}/${label}`) && (
                  <option value={`${kindLabel}/${label}`}>
                    {kindLabel} {label}
                  </option>
                )}
                {choices.map((c) => (
                  <option key={c} value={c}>
                    {c.replace('/', ': ')}
                  </option>
                ))}
              </select>
            </label>
          )}
          <div role="group" aria-label="Colour by" className="segmented">
            {(
              [
                ['natural', 'Natural colour'],
                ['class', 'By class'],
                ['material', 'By material'],
              ] as const
            ).map(([value, text]) => (
              <button
                key={value}
                type="button"
                aria-pressed={mode === value}
                onClick={() => setMode(value)}
              >
                {text}
              </button>
            ))}
          </div>
          <div role="group" aria-label="Camera" className="segmented">
            <button type="button" onClick={reset} title="Reset the view (R)">
              Reset
            </button>
            <button
              type="button"
              aria-pressed={view === 'top'}
              onClick={() => setView('top')}
              title="From above, north up (T)"
            >
              Top
            </button>
          </div>
          <label className="view3d-exposure">
            Exposure
            <input
              type="range"
              min={-2}
              max={3}
              step={0.25}
              value={exposure}
              aria-valuetext={`${exposure} stops`}
              onChange={(e) => setExposure(Number(e.target.value))}
            />
            <output>{exposure > 0 ? `+${exposure}` : exposure} EV</output>
          </label>
          {exposure !== 0 && (
            <button type="button" onClick={() => setExposure(0)}>
              Reset exposure
            </button>
          )}
        </div>
      )}

      <div className="view3d-body">
        <div className="view3d-stage" ref={holder}>
          {/* On the picture, not in the toolbar: a mark coming and going there would move it. */}
          {coarse && !sharp.error && drawn?.endsWith('coarse') && (
            <p className="view3d-sharpening" role="status">
              Sharpening…
            </p>
          )}
          <canvas
            ref={canvas}
            style={shape}
            data-detail={drawn?.endsWith('coarse') ? 'first' : drawn && 'full'}
            tabIndex={0}
            role="application"
            aria-label={`3D view of ${kindLabel} ${label}.${waterSentence(info.data)} Arrows turn, Shift with arrows moves, plus and minus zoom, R resets, T looks from above, S looks from the sensor, brackets step through the objects. Details lists what is there.`}
            onKeyDown={keys}
          />
          {overlay && data && !error && !noWebGL && <Compass overlay={overlay} view={view} />}
          {loading && (
            <p className="view3d-progress" role="status">
              {step}…{old && ` Showing ${old}.`}
            </p>
          )}
          {noWebGL && (
            <div className="view3d-over">
              <div className="notice error" role="alert">
                <strong>This browser cannot draw 3D (WebGL is not available).</strong>
                <p>
                  Turn on hardware acceleration, or use a current browser. The list beside this
                  panel still says what is in the scene, where and how large.
                </p>
                <p className="muted small">{noWebGL}</p>
              </div>
            </div>
          )}
          {!!error && (
            <div className="view3d-over">
              <Problem
                error={error}
                slug={slug}
                source={source}
                retry={() => void info.refetch()}
              />
            </div>
          )}
        </div>
        {open && (
          <Side
            slug={slug}
            source={source}
            info={data}
            mode={mode}
            selected={selected}
            spot={spot}
            onSelect={select}
            onShow={show}
          />
        )}
      </div>
    </div>
  );
}

function Problem(props: { error: unknown; slug: string; source: Source; retry: () => void }) {
  const info = props.error instanceof ApiFailure ? props.error.info : undefined;
  const title =
    info?.code === 'view_too_large'
      ? 'This scene is too large to draw here'
      : info?.code === 'spec_validation'
        ? 'The documents have errors, so there is nothing to draw'
        : 'The view could not be made';
  return (
    <div className="notice error" role="alert">
      <strong>{title}</strong>
      <p className="view3d-why">{describe(props.error)}</p>
      <p className="row">
        <Link to={projectHref(props.slug, 'documents', props.source.kind, props.source.name)}>
          Open the document
        </Link>
        <button type="button" onClick={props.retry}>
          Try again
        </button>
      </p>
    </div>
  );
}

function Compass({ overlay, view }: { overlay: Overlay; view: View }) {
  const turn = (overlay.north * Math.PI) / 180;
  const length = niceLength(overlay.metresPerPixel * SCALE_PX);
  return (
    <>
      <div className="view3d-north" aria-hidden="true">
        {/* The arrow points north and the N, always upright, stands at its tip. */}
        <svg viewBox="-20 -20 40 40">
          <path d="M0 -7 L6 12 L0 8 L-6 12 Z" transform={`rotate(${overlay.north})`} />
          <text x={13 * Math.sin(turn)} y={-13 * Math.cos(turn)}>
            N
          </text>
        </svg>
      </div>
      <div
        className="view3d-scale"
        aria-label="Scale"
        title={view === 'top' ? undefined : 'True at the middle of the picture'}
      >
        <span style={{ width: `${length / overlay.metresPerPixel}px` }} />
        {formatLength(length)}
      </div>
    </>
  );
}

type Check = Info['checks'][number];

/** The findings that name an object; one line standing for them if none has its name. */
function namingChecks(info: Info, o: Info['objects'][number]): Check[] {
  const own = info.checks.filter(
    (c) => c.objects.includes(o.id) || (o.group !== null && c.objects.includes(o.group)),
  );
  if (own.length) return own;
  return [
    { text: 'fails a geometry check', objects: [o.id], advice: o.problems.join(' '), more: 0 },
  ];
}

function Checks({ checks, onShow }: { checks: Check[]; onShow: (check: Check) => void }) {
  return (
    <ul className="view3d-checks">
      {checks.map((c) => (
        <li key={`${c.text} ${c.objects.join()}`}>
          {c.objects.length ? (
            <button type="button" onClick={() => onShow(c)}>
              {c.text}
            </button>
          ) : (
            <span>{c.text}</span>
          )}
          {c.more > 0 && <span className="small">+{c.more} more</span>}
          <About label={`About: ${c.text}`}>{c.advice}</About>
        </li>
      ))}
    </ul>
  );
}

function Details(props: {
  slug: string;
  source: Source;
  info: Info;
  selected: string;
  onShow: (check: Check) => void;
  spot?: Vec3;
}) {
  const { slug, info, selected } = props;
  const scene = info.scene;
  const open = (object: string) =>
    `${projectHref(slug, 'documents', 'scene', scene)}?object=${encodeURIComponent(object)}`;
  if (selected.startsWith(`${WATER}:`) && info.water) {
    const depth = Number(selected.slice(WATER.length + 1));
    const zone = info.water.zones.find((z) => z.depth_m === depth) ?? info.water.zones[0]!;
    return (
      <section aria-label="Selected" className="view3d-selected">
        <h2>Water, {depth} m deep</h2>
        <dl>
          <dt>Bottom</dt>
          <dd>{zone.material}</dd>
          <dt>Colour</dt>
          <dd>
            <Swatch colour={zone.colour} reason={zone.no_colour} />
          </dd>
        </dl>
        <Link to={projectHref(slug, 'documents', 'scene', scene)}>Show in document</Link>
      </section>
    );
  }
  if (selected === 'ground')
    return (
      <section aria-label="Selected" className="view3d-selected">
        <h2>Ground</h2>
        <dl>
          {info.terrain && props.spot && (
            <>
              <dt>Place</dt>
              <dd>
                {place(props.spot[0], props.spot[1])}, {metres(props.spot[2])} m up
              </dd>
            </>
          )}
          <dt>Class</dt>
          <dd>{info.ground.semantic_class}</dd>
          <dt>Material</dt>
          <dd>{info.ground.material}</dd>
          <dt>Colour</dt>
          <dd>
            <Swatch colour={info.ground.colour} reason={info.ground.no_colour} />
          </dd>
        </dl>
        <Link to={open('ground')}>Show in document</Link>
      </section>
    );
  const o = info.objects.find((x) => x.id === selected);
  if (!o)
    return (
      <p className="notice">
        There is no object <code>{selected}</code> in this scene.
      </p>
    );
  return (
    <section aria-label="Selected" className="view3d-selected">
      <h2>{o.id}</h2>
      <dl>
        <dt>Class</dt>
        <dd>{o.semantic_class}</dd>
        <dt>Material</dt>
        <dd>
          {o.material.split(', ').map((m) => (
            <div key={m}>{m}</div>
          ))}
        </dd>
        {o.group && (
          <>
            <dt>Group</dt>
            <dd>{o.group}</dd>
          </>
        )}
        {o.floating && (
          <>
            <dt>
              Floating{' '}
              <About label="About floating">
                Water stays out of its hull. The run says so if a hull lets water in.
              </About>
            </dt>
            <dd>yes</dd>
          </>
        )}
        <dt>Instance</dt>
        <dd>{o.instance_id}</dd>
        <dt>Shape</dt>
        <dd>{o.shape}</dd>
        <dt>Size (own x, y, z)</dt>
        <dd>{o.size_m ? `${o.size_m.map(metres).join(' × ')} m` : 'unknown'}</dd>
        <dt>Height</dt>
        <dd>
          {o.height_m === null
            ? 'unknown'
            : `${metres(o.height_m)} m, base at ${metres(o.base_m)} m`}
        </dd>
        <dt>{o.drawn ? 'Centre' : 'Place'}</dt>
        <dd>
          {place(o.center_m[0], o.center_m[1])}
          {o.drawn && `, ${metres(o.center_m[2])} m up`}
        </dd>
        <dt>Heading</dt>
        <dd>{o.heading_deg.toFixed(1)}° counter-clockwise</dd>
        {o.drawn && (
          <>
            <dt>Colour</dt>
            <dd>
              {o.textured ? (
                `layered surface, baked at ${info.textures
                  .filter((t) => t.target === o.id)
                  .map(texel)
                  .join()}`
              ) : (
                <Swatch colour={o.colour} reason={o.no_colour} />
              )}
            </dd>
          </>
        )}
      </dl>
      {o.note && <p className="caution">{o.note}</p>}
      {o.problems.length > 0 && <Checks checks={namingChecks(info, o)} onShow={props.onShow} />}
      <Link to={open(o.scatter ?? o.id)}>
        Show in document{o.scatter ? ` (scatter ${o.scatter})` : ''}
      </Link>
    </section>
  );
}

function texel(t: Info['textures'][number]) {
  return `${t.texel_cm.toPrecision(2)} cm per texel (${t.width} × ${t.height})`;
}

/** What the preview button tells about this scene, beyond what it is. */
/** The water, for those who cannot see it. */
function waterSentence(info: Info | undefined): string {
  if (!info?.water) return '';
  const depths = [...new Set(info.water.zones.map((z) => z.depth_m))].sort((a, b) => a - b);
  const where = info.water.outline ? 'inside its outline' : 'everywhere';
  return ` Water ${where}, ${depths.join(', ')} m deep.`;
}

function AboutScene({ info }: { info: Info }) {
  const { sun, ground } = info;
  return (
    <>
      <p>
        {sun
          ? `Sun from ${sun.source}: zenith ${sun.zenith_deg.toFixed(1)}°, azimuth ${sun.azimuth_deg.toFixed(1)}° from north.`
          : 'There is no sun here, so nothing casts a shadow.'}
      </p>
      <p>
        Colours are those of each reflectance in daylight. Exposure 0 is about as bright as the
        simulated picture: a level surface of reflectance 0.4 in full sun is white. One stop up
        doubles the light and clips what is brightest. The two differ where the picture is mostly
        much brighter than that, whose own exposure is then lower, and under haze, which the preview
        does not draw.
      </p>
      <p>
        The ground is drawn {formatLength(ground.extent_m[2] - ground.extent_m[0])} by{' '}
        {formatLength(ground.extent_m[3] - ground.extent_m[1])}
        {info.terrain ? ', from the elevation file.' : '; in the simulation it has no end.'}
      </p>
      <Textures textures={info.textures} />
      {info.notes.map((n) => (
        <p key={n}>{n}</p>
      ))}
    </>
  );
}

/** The ground's textures one by one; those of objects, however many, in one line. */
function Textures({ textures }: { textures: Info['textures'] }) {
  const own = textures.filter((t) => !t.target.startsWith('ground'));
  const sizes = own.map((t) => t.texel_cm);
  const range = [...new Set([Math.min(...sizes), Math.max(...sizes)].map((v) => v.toPrecision(2)))];
  return (
    <>
      {textures
        .filter((t) => t.target.startsWith('ground'))
        .map((t) => (
          <p key={t.target}>
            {t.target}: layered surface baked at {texel(t)}.
          </p>
        ))}
      {own.length > 0 && (
        <p>
          {own.length === 1 ? '1 object' : `${own.length} objects`}: layered surfaces baked at{' '}
          {range.join(' to ')} cm per texel.
        </p>
      )}
    </>
  );
}

function Swatch({ colour, reason }: { colour: string | null; reason: string | null }) {
  if (colour)
    return (
      <>
        <span className="view3d-swatch" style={{ background: colour }} aria-hidden="true" />{' '}
        <code>{colour}</code>
        {reason && <span className="muted"> ({reason})</span>}
      </>
    );
  return (
    <>
      <span className="view3d-swatch none" aria-hidden="true" /> No colour: {reason}
    </>
  );
}

function Side(props: {
  slug: string;
  source: Source;
  info: Info | undefined;
  mode: Mode;
  selected: string | undefined;
  onSelect: (id: string | undefined) => void;
  onShow: (check: Check) => void;
  spot?: Vec3;
}) {
  const { info, mode, selected } = props;
  const [filter, setFilter] = useState('');
  const objects = info?.objects ?? [];
  const wanted = filter.toLowerCase();
  const matches = objects.filter((o) =>
    `${o.id} ${o.semantic_class} ${o.material}`.toLowerCase().includes(wanted),
  );
  const colours = info && mode !== 'natural' ? legend(legendNames(info, mode)) : undefined;
  const flagged = objects.filter((o) => o.problems.length).length;
  return (
    <aside className="view3d-side" aria-label="What is in the scene">
      <Link to={projectHref(props.slug, 'documents', props.source.kind, props.source.name)}>
        Open document
      </Link>
      {colours && (
        <section aria-label="Legend">
          <h2>{mode === 'class' ? 'Classes' : 'Materials'}</h2>
          <ul className="view3d-legend">
            {[...colours].map(([name, colour]) => (
              <li key={name}>
                <span className="view3d-swatch" style={{ background: colour }} aria-hidden="true" />{' '}
                {name}
              </li>
            ))}
          </ul>
        </section>
      )}
      {info && selected && (
        <Details
          slug={props.slug}
          source={props.source}
          info={info}
          selected={selected}
          spot={props.spot}
          onShow={props.onShow}
        />
      )}
      {info && (
        <>
          <h2>
            {objects.length} object{objects.length === 1 ? '' : 's'}
            {flagged > 0 && <span className="bad"> · {flagged} flagged</span>}
          </h2>
          {objects.length > 10 && (
            <input
              type="search"
              aria-label="Filter objects"
              placeholder="Filter by id, class or material…"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
            />
          )}
          <ObjectList
            ground={`${info.ground.semantic_class}`}
            objects={matches}
            selected={selected}
            filtered={wanted !== ''}
            onSelect={props.onSelect}
          />
          {info.too_small > 0 && (
            <p className="view3d-small muted">
              {info.too_small} smaller than a pixel
              <About label="About objects smaller than a pixel">
                <p>
                  This sensor’s pixels are larger than these objects, so they show only as part of
                  mixed pixels. Nothing is wrong with the scene.
                </p>
              </About>
            </p>
          )}
          {info.checks.length > 0 && (
            <section aria-label="Geometry checks">
              <h2>Geometry checks</h2>
              <Checks checks={info.checks} onShow={props.onShow} />
            </section>
          )}
          {props.source.kind === 'run' && <Simulated slug={props.slug} run={props.source.name} />}
        </>
      )}
    </aside>
  );
}

/** Past this many objects, those of one class are folded together. */
const GROUP_ABOVE = 10;

function ObjectList(props: {
  ground: string;
  objects: ViewObject[];
  selected: string | undefined;
  filtered: boolean;
  onSelect: (id: string) => void;
}) {
  const { objects, selected } = props;
  const [opened, setOpened] = useState<Record<string, boolean>>({});
  // By the scene's own group where it names one, else by class.
  const groups = new Map<string, ViewObject[]>();
  for (const o of objects) {
    const key = o.group ?? o.semantic_class;
    const found = groups.get(key);
    if (found) found.push(o);
    else groups.set(key, [o]);
  }
  const fold = objects.length > GROUP_ABOVE && !props.filtered;
  const item = (o: ViewObject) => (
    <li key={o.id}>
      <ObjectButton
        current={selected === o.id}
        onClick={() => props.onSelect(o.id)}
        name={o.id}
        detail={describeObject(o)}
        flag={
          o.problems.length > 0
            ? 'fails a geometry check'
            : !o.drawn
              ? 'not drawn'
              : o.placeholder
                ? 'box stands in'
                : o.simplified
                  ? 'shown as a box'
                  : ''
        }
      />
    </li>
  );
  const rows: ReactNode[] = [];
  let left = LIST_LIMIT;
  for (const [name, members] of groups) {
    if (!fold || members.length < 3) {
      for (const o of members.slice(0, left)) rows.push(item(o));
      left -= Math.min(left, members.length);
      continue;
    }
    // The one selected keeps its group open.
    const chosen = members.find((o) => o.id === selected);
    const open = opened[name] ?? !!chosen;
    const bad = members.filter((o) => o.problems.length || !o.drawn).length;
    const shown = members.slice(0, LIST_LIMIT);
    if (chosen && !shown.includes(chosen)) shown.push(chosen);
    rows.push(
      <li key={`group ${name}`}>
        <button
          type="button"
          className="view3d-group"
          aria-expanded={open}
          onClick={() => setOpened({ ...opened, [name]: !open })}
        >
          <span aria-hidden="true">{open ? '▾' : '▸'}</span> {name}, {members.length}
          {bad > 0 && <span className="bad"> ! {bad} flagged or not drawn</span>}
        </button>
        {open && <ul className="view3d-list">{shown.map(item)}</ul>}
      </li>,
    );
  }
  return (
    <>
      <ul className="view3d-list">
        <li>
          <ObjectButton
            current={selected === 'ground'}
            onClick={() => props.onSelect('ground')}
            name="ground"
            detail={props.ground}
          />
        </li>
        {rows}
      </ul>
      {left === 0 && (
        <p className="muted small">The first {LIST_LIMIT} are listed; filter to find the others.</p>
      )}
    </>
  );
}

const describeObject = (o: ViewObject) =>
  `${o.semantic_class}, ${o.height_m === null ? 'height unknown' : `${metres(o.height_m)} m high`}`;

function ObjectButton(props: {
  name: string;
  detail: string;
  current: boolean;
  flag?: string;
  onClick: () => void;
}) {
  return (
    <button type="button" aria-current={props.current} onClick={props.onClick}>
      <span>
        {props.name}
        {props.flag && <span className="bad"> ! {props.flag}</span>}
      </span>
      <small className="muted">{props.detail}</small>
    </button>
  );
}
