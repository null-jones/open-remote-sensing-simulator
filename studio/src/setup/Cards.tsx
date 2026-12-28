/** The scene and the sensor as cards: what the run names, and what it can be turned to. */
import { useQueries, useQuery } from '@tanstack/react-query';
import { useEffect, useRef, useState, type ReactNode } from 'react';

import { api, unwrap, type Kind } from '../api/client';
import { Link, projectHref } from '../components/ui';
import { documentsQuery } from '../lib/documents';
import { copyExample, writeCarPark } from '../lib/example';
import { POLL } from '../lib/poll';
import { PlaceCard } from '../place/PlaceCard';
import { useLastPicture } from '../scene3d/Simulated';
import { PATCH_M } from '../scene3d/patch';
import type { TopView } from '../scene3d/View3D';
import { icons, Info, toasts } from '../ui';
import {
  chosen,
  dropsView,
  forgetCuts,
  givesNumbers,
  inPixels,
  readMemory,
  remember,
  restorable,
  SCENES,
  SENSORS,
  sensorPatch,
  sizeText,
  writeMemory,
  type Memory,
  type RunSensor,
  type SensorChoice,
} from './choices';
import { merged, saveFailure, track } from './documents';
import { Fold } from './Fold';
import { fileStem, sceneTitle, sensorTitle } from './names';
import { pictureOf } from './pictures';
import { Picker, type SensorEntry } from './Picker';
import { coarse } from './pixels';

type RunData = Parameters<typeof sensorPatch>[0] & {
  scene: { path: string };
  sensor: RunSensor;
};

type Named = { metadata?: { name?: string | null } | null };

type SensorData = Named & {
  camera?: {
    gsd_m?: number;
    pixel_pitch_um?: number;
    focal_length_mm?: number;
    columns?: number;
    swath_m?: number;
  };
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

/** How many pixels across its image is. */
const columnsOf = ({ camera }: SensorData) =>
  camera?.columns ??
  (camera?.swath_m && camera.gsd_m ? Math.round(camera.swath_m / camera.gsd_m) : undefined);

const SWITCHES = 'orss.switches.';

/** What the switches of each run remember, kept in the browser. */
const memoryOf = (key: string): Memory => readMemory(localStorage.getItem(SWITCHES + key));
const keepMemory = (key: string, memory: Memory) =>
  localStorage.setItem(SWITCHES + key, writeMemory(memory));

/** The sensors chosen by name, which stay as cards: `preset:id` or `example:name`. */
function readAdded(project: string): string[] {
  try {
    const found: unknown = JSON.parse(localStorage.getItem(`orss.sensors.${project}`) ?? '[]');
    return Array.isArray(found) ? found.filter((f) => typeof f === 'string') : [];
  } catch {
    return [];
  }
}

const keyOf = ({ preset, path }: RunSensor) => (preset ?? path)!;

const refOf = (choice: SensorChoice): RunSensor =>
  'preset' in choice ? { preset: choice.preset } : { path: `sensors/${choice.document}.yaml` };

const choiceOf = (entry: SensorEntry): SensorChoice =>
  SENSORS.find((s) =>
    'preset' in s
      ? entry.kind === 'preset' && s.preset === entry.id
      : entry.kind === 'example' && s.document === entry.id,
  ) ??
  (entry.kind === 'preset'
    ? { key: entry.id, label: entry.name, preset: entry.id }
    : { key: `example-${entry.id}`, label: entry.name, document: entry.id, shipped: true });

type Fact = {
  gsd?: number;
  altitude?: number;
  columns?: number;
  numbers: boolean;
  name: string;
};

async function sensorFacts(
  slug: string,
  choice: SensorChoice,
  inProject: boolean,
  catalogue: readonly SensorEntry[],
): Promise<Fact> {
  const [kind, id] =
    'preset' in choice
      ? (['preset', choice.preset] as const)
      : (['example', choice.document] as const);
  if (!inProject) {
    const entry = catalogue.find((e) => e.kind === kind && e.id === id);
    return {
      gsd: entry?.gsd_m,
      altitude: entry?.frame ? entry.altitude_m : undefined,
      columns: entry?.columns,
      // A preset is asked for no digital numbers.
      numbers: kind === 'example' && !!entry?.numbers,
      name: choice.label,
    };
  }
  const stored = await unwrap(
    api.GET('/api/v1/projects/{slug}/documents/{kind}/{name}', {
      params: { path: { slug, kind: 'sensor', name: id } },
    }),
  );
  const data = stored.data as SensorData;
  const name = data.metadata?.name;
  const shipped = 'shipped' in choice && choice.shipped;
  return {
    gsd: gsdOf(data),
    altitude: altitudeOf(data),
    columns: columnsOf(data),
    numbers: givesNumbers(data),
    name: shipped || !name ? choice.label : sensorTitle(name),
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

/** What this sensor's image would cover, `widthM` of ground, in its pixels. */
function Coarse({ view, gsdM, widthM }: { view?: TopView; gsdM?: number; widthM?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || !view || gsdM === undefined) return;
    const across = widthM ?? PATCH_M;
    const picture = view.at(across) ?? view.picture;
    const { width, height } = picture;
    const source = picture.getContext('2d')!.getImageData(0, 0, width, height);
    const small = coarse(source, across, gsdM);
    Object.assign(canvas, { width: small.columns, height: small.rows });
    const image = new ImageData(small.columns, small.rows);
    image.data.set(small.data);
    canvas.getContext('2d')!.putImageData(image, 0, 0);
  }, [view, gsdM, widthM]);
  return <canvas ref={ref} width={1} height={1} data-width-m={widthM && Math.round(widthM)} />;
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
  /** Names what is kept in the browser. */
  project: string;
  run: string;
  data: RunData;
  /** The ground size of the run's own pixel, from the check. */
  gsdM?: number;
  /** The same at the quality chosen: a quick picture has larger pixels. */
  shownGsdM?: number;
  /** How many pixels across the run's image is, from the check. */
  imageColumns?: number;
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
  const documents = useQuery(documentsQuery(slug));
  const names = (kind: Kind) =>
    (documents.data?.documents ?? []).filter((d) => d.kind === kind).map((d) => d.name);

  // The sensors: the shipped ones, the project's own, and whatever else the run names.
  const catalogue = useQuery({
    queryKey: ['sensors'],
    staleTime: Infinity,
    queryFn: () => unwrap(api.GET('/api/v1/sensors')),
  });
  const entries = catalogue.data ?? [];
  const [added, setAdded] = useState(() => readAdded(props.project));
  const [picking, setPicking] = useState(false);
  const chosenByName = entries
    .filter((e) => added.includes(`${e.kind}:${e.id}`))
    .map(choiceOf)
    .filter((c) => !SENSORS.includes(c));
  const known = [...SENSORS, ...chosenByName];
  const own: SensorChoice[] = names('sensor')
    .filter((n) => !known.some((s) => 'document' in s && s.document === n))
    .map((n) => ({ key: `own-${n}`, label: n, document: n, shipped: false }));
  const preset = data.sensor.preset;
  const other: SensorChoice[] =
    preset && !known.some((s) => chosen(s, data.sensor))
      ? [
          {
            key: preset,
            label: entries.find((e) => e.kind === 'preset' && e.id === preset)?.name ?? preset,
            preset,
          },
        ]
      : [];
  const sensors = [...known, ...own, ...other];
  const facts = useQueries({
    queries: sensors.map((choice) => {
      const inProject = 'document' in choice && names('sensor').includes(choice.document);
      return {
        queryKey: ['sensor-card', slug, choice.key, inProject],
        enabled: !!documents.data && !!catalogue.data,
        staleTime: inProject ? 0 : Infinity,
        meta: inProject ? POLL : undefined,
        queryFn: () => sensorFacts(slug, choice, inProject, entries),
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
        if (kind === 'scene' && name === 'car_park') await writeCarPark(slug, true);
        else await copyExample(slug, kind, name);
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
            const memory = memoryOf(memoryKey);
            forgetCuts(memory);
            keepMemory(memoryKey, memory);
            void change('scene', scene.shipped ? scene.name : undefined, {
              scene: { path: `scenes/${scene.name}.yaml` },
              ...(data.acquisition?.image_size_px ? { acquisition: { image_size_px: null } } : {}),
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

  const memoryKey = `${props.project}/${props.run}`;
  const chooseSensor = (choice: SensorChoice, numbers: boolean) => {
    chosenCard.current = 'preset' in choice ? choice.preset : choice.document;
    const memory = memoryOf(memoryKey);
    const before = restorable(memory, data, keyOf(refOf(choice)));
    const patch = sensorPatch(data, choice, numbers, before);
    remember(memory, keyOf(data.sensor), data, merged(data, patch) as RunData);
    keepMemory(memoryKey, memory);
    void change(
      'sensor',
      'document' in choice && choice.shipped ? choice.document : undefined,
      patch,
      dropsView(patch) ? 'Saved: view straight down' : undefined,
    );
  };
  const pick = (entry: SensorEntry) => {
    setPicking(false);
    const choice = choiceOf(entry);
    if (!SENSORS.includes(choice)) {
      const next = [...new Set([...added, `${entry.kind}:${entry.id}`])];
      setAdded(next);
      localStorage.setItem(`orss.sensors.${props.project}`, JSON.stringify(next));
    }
    if (chosen(choice, data.sensor)) return;
    chooseSensor(choice, entry.kind === 'example' && entry.numbers);
  };

  const at = sensors.findIndex((s) => chosen(s, data.sensor));
  // Until the check of the saved run arrives, the sensor's own figure at the run's altitude.
  const sensorGsd = facts[at]?.data?.gsd;
  const sensorAltitude = facts[at]?.data?.altitude;
  const flown = data.acquisition?.sensor_altitude_m;
  const gsd =
    props.gsdM ??
    (sensorGsd !== undefined && flown && sensorAltitude
      ? (sensorGsd * flown) / sensorAltitude
      : sensorGsd);
  // The card says the sensor's pixel; the header only what differs from it.
  const quick =
    gsd !== undefined &&
    props.shownGsdM !== undefined &&
    sizeText(props.shownGsdM) !== sizeText(gsd);
  const measure =
    gsd === undefined
      ? undefined
      : inPixels(props.shownGsdM ?? gsd, (fresh && props.view?.classes) || []);
  const header = quick ? `Quick: ${measure}` : measure?.startsWith('1 car') ? measure : undefined;

  return (
    <>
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
              {more && <PlaceCard slug={slug} />}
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
                  Each card: what that sensor’s whole image covers, averaged to its pixels. The
                  figures are the pixel and the width. No air, blur or noise.
                </p>
                <p>
                  Choosing one flies it at its own altitude.{' '}
                  <Link to={projectHref(slug, 'documents', 'run', props.run)}>Open the run</Link>
                </p>
              </Info>
              {/* Said only where it adds to the card's own figure: a quick picture's larger
               * pixels, or how many a car takes. */}
              {header && <span>{header}</span>}
            </header>
            <div className="setup-cards">
              {sensors.map((choice, i) => {
                const fact = facts[i]?.data;
                // What choosing it would give: at the altitude it was left at, if it was.
                const memory = memoryOf(memoryKey);
                const before = restorable(memory, data, keyOf(refOf(choice)));
                const altitude = before?.sensor_altitude_m as number | null | undefined;
                const scale = altitude && fact?.altitude ? altitude / fact.altitude : 1;
                const size =
                  i === at ? gsd : fact?.gsd === undefined ? undefined : fact.gsd * scale;
                const cut =
                  i === at
                    ? data.acquisition?.image_size_px
                    : (before?.image_size_px as [number, number] | null | undefined);
                // Until the check of the saved run arrives, the sensor's own figure.
                const columns = (i === at && props.imageColumns) || (cut?.[1] ?? fact?.columns);
                const widthM = size && columns ? size * columns : undefined;
                return (
                  <Card
                    key={choice.key}
                    label={fact?.name ?? choice.label}
                    figure={
                      size === undefined
                        ? undefined
                        : widthM
                          ? `${sizeText(size)} · ${sizeText(widthM)}`
                          : sizeText(size)
                    }
                    title={'preset' in choice ? choice.preset : choice.document}
                    chosen={i === at}
                    disabled={disabled || !fact}
                    onChoose={() => chooseSensor(choice, !!fact?.numbers)}
                  >
                    <Coarse view={props.view} gsdM={size} widthM={widthM} />
                  </Card>
                );
              })}
              <button
                type="button"
                className="setup-more"
                aria-label="Add a sensor"
                title="Add a sensor"
                aria-haspopup="dialog"
                disabled={disabled || !catalogue.data}
                onClick={() => setPicking(true)}
              >
                <icons.PlusIcon />
              </button>
            </div>
          </section>
        </Fold>
      </div>
      {/* Outside the strip, whose narrow layout hides headings. */}
      {picking && (
        <div className="ui setup-over">
          <Picker slug={slug} entries={entries} onPick={pick} onClose={() => setPicking(false)} />
        </div>
      )}
    </>
  );
}
