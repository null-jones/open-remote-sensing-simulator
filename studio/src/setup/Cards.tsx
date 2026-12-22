/** The scene and the sensor as cards: what the run names, and what it can be turned to. */
import { useQueries, useQuery } from '@tanstack/react-query';
import { useEffect, useRef, useState, type ReactNode } from 'react';

import { api, unwrap, type Kind } from '../api/client';
import { Link, projectHref } from '../components/ui';
import { copyExample } from '../lib/example';
import { useLastPicture } from '../scene3d/Simulated';
import { PATCH_M } from '../scene3d/patch';
import type { TopView } from '../scene3d/View3D';
import { icons, Info, toasts } from '../ui';
import {
  chosen,
  dropsView,
  fittedOf,
  givesNumbers,
  inPixels,
  restorable,
  SCENES,
  SENSORS,
  sensorPatch,
  sizeText,
  type Fitted,
  type RunSensor,
  type SensorChoice,
} from './choices';
import { merged, saveFailure, track } from './documents';
import { Fold } from './Fold';
import { fileStem, sceneTitle, sensorTitle } from './names';
import { pictureOf } from './pictures';
import { coarse } from './pixels';

type RunData = Parameters<typeof sensorPatch>[0] & {
  scene: { path: string };
  sensor: RunSensor;
};

type Named = { metadata?: { name?: string | null } | null };

type SensorData = Named & {
  camera?: { gsd_m?: number; pixel_pitch_um?: number; focal_length_mm?: number };
  platform?: { altitude_m?: number };
};

/** A stored sensor's pixel straight down, as the server works it out. */
function gsdOf({ camera, platform }: SensorData): number | undefined {
  if (camera?.gsd_m) return camera.gsd_m;
  const { pixel_pitch_um: pitch, focal_length_mm: focal } = camera ?? {};
  const altitude = platform?.altitude_m;
  return pitch && focal && altitude ? (altitude * pitch) / (focal * 1000) : undefined;
}

/** For a frame camera, the altitude its own pixel size is for. */
const altitudeOf = ({ camera, platform }: SensorData) =>
  camera?.pixel_pitch_um ? platform?.altitude_m : undefined;

/** What a run's sensor had when it was left, and what the last switch wrote into the run; both
 * kept while the tab is open. */
const memory = (slug: string, run: string, { preset, path }: RunSensor) =>
  `orss.fitted.${slug}.${run}.${preset ?? path}`;
const written = (slug: string, run: string) => `orss.switched.${slug}.${run}`;

const refOf = (choice: SensorChoice): RunSensor =>
  'preset' in choice ? { preset: choice.preset } : { path: `sensors/${choice.document}.yaml` };

function recall(key: string): Fitted | undefined {
  const kept = sessionStorage.getItem(key);
  return kept ? (JSON.parse(kept) as Fitted) : undefined;
}

async function sensorFacts(slug: string, choice: SensorChoice, inProject: boolean) {
  if ('preset' in choice) {
    const found = await unwrap(
      api.GET('/api/v1/presets/{kind}/{preset_id}', {
        params: { path: { kind: 'sensor', preset_id: choice.preset } },
      }),
    );
    return { gsd: found.nadir_gsd_m ?? undefined, numbers: false, name: choice.label };
  }
  if (!inProject) {
    const found = await unwrap(
      api.GET('/api/v1/examples/{kind}/{name}', {
        params: { path: { kind: 'sensor', name: choice.document } },
      }),
    );
    const numbers = /^optics:/m.test(found.text) && /^detector:/m.test(found.text);
    const framing = /^ +pixel_pitch_um:/m.test(found.text);
    const altitude = framing
      ? Number(/^ +altitude_m: *([\d.]+)/m.exec(found.text)?.[1])
      : undefined;
    return { gsd: found.nadir_gsd_m ?? undefined, altitude, numbers, name: choice.label };
  }
  const stored = await unwrap(
    api.GET('/api/v1/projects/{slug}/documents/{kind}/{name}', {
      params: { path: { slug, kind: 'sensor', name: choice.document } },
    }),
  );
  const data = stored.data as SensorData;
  const name = data.metadata?.name;
  return {
    gsd: gsdOf(data),
    altitude: altitudeOf(data),
    numbers: givesNumbers(data),
    name: choice.shipped || !name ? choice.label : sensorTitle(name),
  };
}

function Card(props: {
  label: string;
  figure?: string;
  title: string;
  chosen: boolean;
  disabled: boolean;
  onChoose: () => void;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      className="setup-card"
      title={props.label}
      data-file={props.title}
      aria-pressed={props.chosen}
      disabled={props.disabled}
      onClick={() => !props.chosen && props.onChoose()}
    >
      {props.children}
      <span>
        {props.label}
        {props.figure && <i>{props.figure}</i>}
      </span>
      {props.chosen && (
        <b aria-hidden="true">
          <icons.TickIcon />
        </b>
      )}
    </button>
  );
}

/** The patch of ground as this sensor's pixels would see it. */
function Coarse({ view, gsdM }: { view?: TopView; gsdM?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || !view || gsdM === undefined) return;
    const { width, height } = view.picture;
    const source = view.picture.getContext('2d')!.getImageData(0, 0, width, height);
    const small = coarse(source, PATCH_M, gsdM);
    Object.assign(canvas, { width: small.columns, height: small.rows });
    const image = new ImageData(small.columns, small.rows);
    image.data.set(small.data);
    canvas.getContext('2d')!.putImageData(image, 0, 0);
  }, [view, gsdM]);
  return <canvas ref={ref} width={1} height={1} />;
}

/** A scene of the user's own: its last finished picture, or the view from above while shown. */
function Own(props: { slug: string; name: string; view?: TopView }) {
  const last = useLastPicture(props.slug, 'scene', props.name);
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || !props.view) return;
    const { picture } = props.view;
    Object.assign(canvas, { width: picture.width, height: picture.height });
    canvas.getContext('2d')!.drawImage(picture, 0, 0);
  }, [props.view, last.data]);
  return last.data ? <img src={last.data.url} alt="" /> : <canvas ref={ref} />;
}

export function Cards(props: {
  slug: string;
  run: string;
  data: RunData;
  /** The ground size of the run's own pixel, from the check. */
  gsdM?: number;
  /** The same at the quality chosen: a quick picture has larger pixels. */
  shownGsdM?: number;
  view?: TopView;
  disabled: boolean;
  save: (kind: Kind, name: string, patch: Record<string, unknown>, news?: string) => void;
}) {
  const { slug, data } = props;
  const [more, setMore] = useState(false);
  const [busy, setBusy] = useState(false);
  // The card just chosen is off while its change is on the way, which drops the focus.
  const chosenCard = useRef<string>(undefined);
  useEffect(() => {
    if (busy || !chosenCard.current) return;
    const card = document.querySelector<HTMLElement>(
      `.setup-card[data-file="${chosenCard.current}"]`,
    );
    if (document.activeElement === document.body) card?.focus();
    if (document.activeElement === card) chosenCard.current = undefined;
  });
  const documents = useQuery({
    queryKey: ['documents', slug],
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/documents', {
          params: { path: { slug }, query: { limit: 1000 } },
        }),
      ),
  });
  const names = (kind: Kind) =>
    (documents.data?.documents ?? []).filter((d) => d.kind === kind).map((d) => d.name);

  // The sensors: the shipped ones, the project's own, and whatever else the run names.
  const own: SensorChoice[] = names('sensor')
    .filter((n) => !SENSORS.some((s) => 'document' in s && s.document === n))
    .map((n) => ({ key: `own-${n}`, label: n, document: n, shipped: false }));
  const preset = data.sensor.preset;
  const other: SensorChoice[] =
    preset && !SENSORS.some((s) => chosen(s, data.sensor))
      ? [{ key: preset, label: preset, preset }]
      : [];
  const sensors = [...SENSORS, ...own, ...other];
  const facts = useQueries({
    queries: sensors.map((choice) => {
      const inProject = 'document' in choice && names('sensor').includes(choice.document);
      return {
        queryKey: ['sensor-card', slug, choice.key, inProject],
        enabled: !!documents.data,
        staleTime: inProject ? 0 : Infinity,
        refetchInterval: inProject ? 5_000 : (false as const),
        queryFn: () => sensorFacts(slug, choice, inProject),
      };
    }),
  });

  const sceneFile = fileStem(data.scene.path);
  // The view from above is of the scene it was drawn for, until the next one arrives.
  const [seen, setSeen] = useState({ view: props.view, sceneFile });
  if (seen.view !== props.view) setSeen({ view: props.view, sceneFile });
  const fresh = seen.view === props.view && seen.sceneFile === sceneFile;
  const disabled = props.disabled || busy || !documents.data;
  const change = (kind: Kind, name: string | undefined, patch: object, news?: string) =>
    track(slug, copyAndSave(kind, name, patch, news));
  const copyAndSave = async (
    kind: Kind,
    name: string | undefined,
    patch: object,
    news?: string,
  ) => {
    setBusy(true);
    let arrived = true;
    try {
      // A shipped example is copied in the first time it is chosen.
      if (name && !names(kind).includes(name)) {
        await copyExample(slug, kind, name);
        await documents.refetch();
      }
      props.save('run', props.run, patch as Record<string, unknown>, news);
    } catch (error) {
      toasts.show(saveFailure(error), { bad: true });
      arrived = false;
    }
    setBusy(false);
    return arrived;
  };

  // The scenes: the one in use first, the rest behind the arrow.
  const scenes = [
    ...SCENES.map((s) => ({ ...s, shipped: true })),
    ...names('scene')
      .filter((n) => !SCENES.some((s) => s.name === n))
      .map((n) => ({ name: n, label: n, shipped: false })),
  ];
  const titles = useQueries({
    queries: scenes.map((s) => ({
      queryKey: ['scene-title', slug, s.name],
      enabled: !s.shipped,
      queryFn: async () => {
        const stored = await unwrap(
          api.GET('/api/v1/projects/{slug}/documents/{kind}/{name}', {
            params: { path: { slug, kind: 'scene', name: s.name } },
          }),
        );
        const name = (stored.data as Named).metadata?.name;
        return name ? sceneTitle(name) : s.name;
      },
    })),
  });
  const sceneCards = scenes.map((scene, i) => {
    const current = scene.name === sceneFile;
    const label = titles[i]?.data ?? scene.label;
    return {
      current,
      label,
      card: (
        <Card
          key={scene.name}
          label={label}
          title={scene.name}
          chosen={current}
          disabled={disabled}
          onChoose={() => {
            chosenCard.current = scene.name;
            setMore(false);
            change('scene', scene.shipped ? scene.name : undefined, {
              scene: { path: `scenes/${scene.name}.yaml` },
            });
          }}
        >
          {scene.shipped ? (
            <img src={pictureOf(scene.name)} alt="" />
          ) : (
            <Own slug={slug} name={scene.name} view={current ? props.view : undefined} />
          )}
        </Card>
      ),
    };
  });
  const inUse = sceneCards.find((c) => c.current);

  const at = sensors.findIndex((s) => chosen(s, data.sensor));
  const gsd = props.gsdM ?? facts[at]?.data?.gsd;

  return (
    <div className="ui setup-strip">
      <Fold title="Scene" summary={inUse?.label ?? sceneFile}>
        <section aria-label="Scene">
          <header>
            <h2>Scene</h2>
            <Info title="Scene">
              <p>
                The run uses {sceneFile}.{' '}
                <Link to={projectHref(slug, 'documents', 'scene', sceneFile)}>Open it</Link>
              </p>
              <p>A shipped scene is copied into the project when first chosen.</p>
            </Info>
          </header>
          <div className="setup-cards">
            {inUse?.card}
            {more && sceneCards.filter((c) => !c.current).map((c) => c.card)}
            <button
              type="button"
              className="setup-more"
              aria-label="Other scenes"
              aria-expanded={more}
              onClick={() => setMore(!more)}
            >
              <icons.DownIcon />
            </button>
          </div>
        </section>
      </Fold>
      <Fold
        title="Sensor"
        summary={
          <>
            {facts[at]?.data?.name}
            {gsd !== undefined && <span className="ui-unit">{sizeText(gsd)}</span>}
          </>
        }
      >
        <section aria-label="Sensor">
          <header>
            <h2>Sensor</h2>
            <Info title="Sensor">
              <p>
                Preview: the ground from above, {PATCH_M} m wide, averaged to each sensor’s pixel.
                No air, blur or noise.
              </p>
              <p>
                Choosing one flies it at its own altitude.{' '}
                <Link to={projectHref(slug, 'documents', 'run', props.run)}>Open the run</Link>
              </p>
            </Info>
            {gsd !== undefined && (
              <span>{inPixels(props.shownGsdM ?? gsd, (fresh && props.view?.classes) || [])}</span>
            )}
            <span className="setup-preview">Preview</span>
          </header>
          <div className="setup-cards">
            {sensors.map((choice, i) => {
              const fact = facts[i]?.data;
              // What choosing it would give: at the altitude it was left at, if it was.
              const before = restorable(
                data,
                recall(memory(slug, props.run, refOf(choice))),
                recall(written(slug, props.run)),
              );
              const altitude = before?.sensor_altitude_m;
              const scale = altitude && fact?.altitude ? altitude / fact.altitude : 1;
              const size = i === at ? gsd : fact?.gsd === undefined ? undefined : fact.gsd * scale;
              return (
                <Card
                  key={choice.key}
                  label={fact?.name ?? choice.label}
                  figure={size === undefined ? undefined : sizeText(size)}
                  title={'preset' in choice ? choice.preset : choice.document}
                  chosen={i === at}
                  disabled={disabled || !fact}
                  onChoose={() => {
                    chosenCard.current = 'preset' in choice ? choice.preset : choice.document;
                    const patch = sensorPatch(data, choice, !!fact?.numbers, before);
                    sessionStorage.setItem(
                      memory(slug, props.run, data.sensor),
                      JSON.stringify(fittedOf(data)),
                    );
                    sessionStorage.setItem(
                      written(slug, props.run),
                      JSON.stringify(fittedOf(merged(data, patch) as RunData)),
                    );
                    change(
                      'sensor',
                      'document' in choice && choice.shipped ? choice.document : undefined,
                      patch,
                      dropsView(data, choice) ? 'Saved: view straight down' : undefined,
                    );
                  }}
                >
                  <Coarse view={props.view} gsdM={size} />
                </Card>
              );
            })}
            <Link
              to={projectHref(slug, 'documents')}
              className="setup-more"
              label="Add a sensor"
              title="Add a sensor"
            >
              <icons.PlusIcon />
            </Link>
          </div>
        </section>
      </Fold>
    </div>
  );
}
