/** Set up: the scene as the main picture, and beside it what the run shown says about the light,
 * the air and the sensor. A change is written to the documents at once. */
import { useQuery } from '@tanstack/react-query';
import { lazy, useState } from 'react';

import { api, unwrap } from '../api/client';
import { useRunReport } from '../checks/report';
import { Failure, Link, projectHref } from '../components/ui';
import { useDraftList } from '../editor/drafts';
import { defaultSource } from '../lib/sources';
import type { TopView } from '../scene3d/View3D';
import { Toasts } from '../ui';
import { Air, airName, type AirRef } from './Air';
import { Bands } from './Bands';
import { Cards } from './Cards';
import { useSave, useStored } from './documents';
import { Fold } from './Fold';
import { Light, lightInShort, SunHeight } from './Light';
import { fileStem } from './names';
import { Simulate } from './Simulate';
import { sunOf } from './sun';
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

/** The run Set up is about: the one in the address, or the one it opens with. */
function useShownRun(slug: string, kind?: string, name?: string) {
  const documents = useQuery({
    queryKey: ['documents', slug],
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/documents', {
          params: { path: { slug }, query: { limit: 1000 } },
        }),
      ),
  });
  const all = documents.data?.documents ?? [];
  const shown = kind && name ? { kind, name } : defaultSource(all);
  const run =
    shown?.kind === 'run' && all.some((d) => d.kind === 'run' && d.name === shown.name)
      ? shown.name
      : undefined;
  return { run, shown, stamp: all.map((d) => d.current?.revision_id).join() };
}

export function SetUp(props: { slug: string; project: string; kind?: string; name?: string }) {
  const { slug, kind, name } = props;
  const { run, shown, stamp } = useShownRun(slug, kind, name);
  const [view, setView] = useState<TopView>();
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
  const drafts = useDraftList(props.project);

  const sun =
    data && scene.data
      ? sunOf(data, scene.data.data as unknown as Parameters<typeof sunOf>[1])
      : undefined;
  // Unsaved text in the editor would be left behind by a change here.
  const unsaved = [`run/${run}`, sun?.in === 'scene' ? `scene/${sceneName}` : '']
    .filter((d) => drafts.includes(d))
    .map((d) => d.split('/') as [string, string]);
  const disabled = unsaved.length > 0;

  return (
    <>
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
              onChange={(change) =>
                save(change.in, change.in === 'run' ? run : sceneName!, change.patch)
              }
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
        <Fold title="Bands" summary={report.data?.summary.bands.count}>
          <Bands slug={slug} run={run} stamp={stamp} />
        </Fold>
        <Simulate slug={slug} project={props.project} run={run} stamp={stamp} blocked={disabled} />
      </aside>
      {data && (
        <Cards
          slug={slug}
          run={run}
          data={data}
          gsdM={report.data?.summary.pixel.nadir_gsd_m}
          view={props.view}
          disabled={disabled}
          save={save}
        />
      )}
    </>
  );
}
