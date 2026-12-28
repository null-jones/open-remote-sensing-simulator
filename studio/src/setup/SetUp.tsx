/** Set up: the scene as the main picture, and beside it what the run shown says about the light,
 * the air and the sensor. A change is written to the documents at once. */
import { useQuery } from '@tanstack/react-query';
import { lazy, useEffect, useState } from 'react';

import { onlyModels, useRunReport } from '../checks/report';
import { Failure, Link, projectHref } from '../components/ui';
import { useDraftList } from '../editor/drafts';
import { documentsQuery } from '../lib/documents';
import { defaultSource } from '../lib/sources';
import type { TopView } from '../scene3d/View3D';
import { Toasts } from '../ui';
import { Air, airName, type AirRef } from './Air';
import { Bands } from './Bands';
import { Cards } from './Cards';
import { SCENES } from './choices';
import { forget, undoLast, useStoredNow, useSave, useStored } from './documents';
import { Fold } from './Fold';
import { Light, lightInShort, SunHeight } from './Light';
import { fileStem, sceneTitle } from './names';
import { useQuality, useTimes } from './quality';
import { Simulate } from './Simulate';
import { Start } from './Start';
import { sunOf, type Change } from './sun';
import type { Water as Body } from './waterBody';
import { Water, WaterSummary } from './Water';
import './setup.css';

// three.js comes with this chunk, so it is loaded only when Set up is opened.
const View3D = lazy(() => import('../scene3d/View3D').then((m) => ({ default: m.View3D })));

type RunData = {
  scene: { path: string };
  sensor: { preset?: string | null; path?: string | null };
  atmosphere: AirRef;
  acquisition?: Parameters<typeof sunOf>[0]['acquisition'] & {
    sensor_altitude_m?: number | null;
  };
};

type SceneData = {
  water?: Body;
  materials: Record<string, unknown>;
  ground: { material: string };
};

/** Whether the focus is where Ctrl+Z means the text. */
const typing = (element: Element | null) =>
  element instanceof HTMLTextAreaElement ||
  (element instanceof HTMLInputElement && !['radio', 'checkbox', 'range'].includes(element.type)) ||
  !!(element as HTMLElement | null)?.isContentEditable;

/** The run Set up is about: the one in the address, or the one it opens with. */
function useShownRun(slug: string, kind?: string, name?: string) {
  const documents = useQuery(documentsQuery(slug));
  const all = documents.data?.documents ?? [];
  const shown = kind && name ? { kind, name } : defaultSource(all);
  const run =
    shown?.kind === 'run' && all.some((d) => d.kind === 'run' && d.name === shown.name)
      ? shown.name
      : undefined;
  // Nothing to show and nothing to run: the example scenes are the way in.
  const empty = !!documents.data && !shown;
  return { run, shown, empty, stamp: all.map((d) => d.current?.revision_id).join() };
}

export function SetUp(props: { slug: string; project: string; kind?: string; name?: string }) {
  const { slug, kind, name } = props;
  const { run, shown, stamp, empty } = useShownRun(slug, kind, name);
  const [view, setView] = useState<TopView>();
  useEffect(() => forget, [slug, run]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const undo = (e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === 'z';
      // In a text field the browser's own undo is meant.
      if (undo && !typing(document.activeElement) && undoLast()) e.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);
  if (empty)
    return (
      <div className="setup setup-empty">
        <Start slug={slug} />
      </div>
    );
  return (
    <div className="setup">
      <div className="setup-view">
        <View3D slug={slug} kind={kind} name={name} onTopView={setView} />
      </div>
      {run ? (
        <Controls
          key={run}
          slug={slug}
          project={props.project}
          run={run}
          stamp={stamp}
          view={view}
        />
      ) : (
        shown && (
          <aside className="ui setup-side" aria-label="Run">
            <p className="setup-none">
              <Link to={projectHref(slug, 'documents')}>Make a run to simulate</Link>
            </p>
          </aside>
        )
      )}
      <div className="ui">
        <Toasts />
      </div>
    </div>
  );
}

function Controls(props: {
  slug: string;
  project: string;
  run: string;
  stamp: string;
  view?: TopView;
}) {
  const { slug, run, stamp } = props;
  const stored = useStored(slug, 'run', run);
  const data = stored.data?.data as RunData | undefined;
  const sceneName = data && fileStem(data.scene.path);
  const scene = useStored(slug, 'scene', sceneName);
  const report = useRunReport(slug, run, stamp);
  const save = useSave(slug);
  const latest = useStoredNow(slug);
  const times = useTimes(slug, run, stamp);
  const [quality, setQuality] = useQuality(slug, props.project, report.data);
  // A pixel size of the documents before the last change would be shown under the sensor after it.
  const estimate = times.isPlaceholderData ? undefined : times.data;
  const shownGsdM = quality === 'quick' ? estimate?.preview_gsd_m : estimate?.full_gsd_m;
  const drafts = useDraftList(props.project);

  const sunNow = (ofRun?: object, ofScene?: object) =>
    ofRun && ofScene ? sunOf(ofRun, ofScene as Parameters<typeof sunOf>[1]) : undefined;
  const sun = sunNow(data, scene.data?.data);
  const wet = scene.data?.data as SceneData | undefined;
  // Unsaved text in the editor would be left behind by a change here.
  const unsaved = [`run/${run}`, sun?.in === 'scene' || wet?.water ? `scene/${sceneName}` : '']
    .filter((d) => drafts.includes(d))
    .map((d) => d.split('/') as [string, string]);
  const disabled = unsaved.length > 0;
  const sceneNamed = (scene.data?.data as { metadata?: { name?: string | null } } | undefined)
    ?.metadata?.name;
  const sceneLabel =
    SCENES.find((s) => s.name === sceneName)?.label ??
    (sceneNamed ? sceneTitle(sceneNamed) : (sceneName ?? 'Scene'));
  /** A change of the sun, made from the sun as it is by then. */
  const sunChange = (make: (now: NonNullable<typeof sun>) => Change | undefined) => {
    const now = sunNow(latest('run', run), latest('scene', sceneName!));
    const change = now && make(now);
    if (change) save(change.in, change.in === 'run' ? run : sceneName!, change.patch);
  };

  return (
    <>
      {data && (
        <Cards
          slug={slug}
          project={props.project}
          run={run}
          data={data}
          imageColumns={report.isPlaceholderData ? undefined : report.data?.summary.image.columns}
          gsdM={report.isPlaceholderData ? undefined : report.data?.summary.pixel.nadir_gsd_m}
          shownGsdM={shownGsdM}
          view={props.view}
          disabled={disabled}
          save={save}
        />
      )}
      <aside className="ui setup-side" aria-label="Light, air and bands">
        {stored.error && <Failure error={stored.error} />}
        {unsaved.map(([docKind, docName]) => (
          <p key={docKind} className="setup-draft" role="note">
            <Link to={projectHref(slug, 'documents', docKind, docName)}>
              Unsaved edit in {docName}
            </Link>
          </p>
        ))}
        {sun && (
          <Fold
            title="Light"
            summary={
              <>
                {lightInShort(sun)}
                <SunHeight zenithDeg={report.data?.summary.sun?.solar_zenith_deg} />
              </>
            }
          >
            <Light
              sun={sun}
              zenithDeg={report.data?.summary.sun?.solar_zenith_deg}
              disabled={disabled}
              onChange={sunChange}
            />
          </Fold>
        )}
        {data && (
          <Fold title="Air" summary={airName(data.atmosphere)}>
            <Air
              air={data.atmosphere}
              disabled={disabled}
              onChange={(preset) => save('run', run, { atmosphere: { preset, path: null } })}
            />
          </Fold>
        )}
        {wet?.water && (
          <Fold title="Water" summary={<WaterSummary water={wet.water} />}>
            <Water
              water={wet.water}
              materials={Object.keys(wet.materials)}
              ground={wet.ground.material}
              sunZenithDeg={report.data?.summary.sun?.solar_zenith_deg}
              disabled={disabled}
              onChange={(make) => {
                const now = latest('scene', sceneName!) as SceneData | undefined;
                if (now?.water) save('scene', sceneName!, make(now.water));
              }}
            />
          </Fold>
        )}
        <Fold title="Bands" summary={report.data?.summary.bands.count}>
          <Bands slug={slug} run={run} stamp={stamp} />
        </Fold>
        <Simulate
          stamp={stamp}
          slug={slug}
          run={run}
          report={report.data}
          scene={sceneName}
          broken={!!report.error && !onlyModels(report.error)}
          checking={report.isPending || report.isPlaceholderData}
          times={times.data}
          quality={quality}
          onQuality={setQuality}
          blocked={disabled}
          sceneLabel={sceneLabel}
          angles={sun?.mode === 'angles'}
          onTime={(time) =>
            sunChange((now) => (now.mode === 'time' ? now.setTime(time) : undefined))
          }
          onZenith={(solar_zenith_deg) =>
            sunChange((now) => (now.mode === 'angles' ? now.set({ solar_zenith_deg }) : undefined))
          }
          onCrop={(size) => save('run', run, { acquisition: { image_size_px: size } })}
        />
      </aside>
    </>
  );
}
