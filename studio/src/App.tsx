import { useQuery, useQueryClient } from '@tanstack/react-query';
import { lazy, Suspense, useEffect, useRef, useState } from 'react';

import { api, ApiFailure, connection, unwrap } from './api/client';
import { HandEdits } from './checks/HandEdits';
import { ErrorBoundary } from './components/ErrorBoundary';
import { Empty, Failure, Link, Loading } from './components/ui';
import { DataLine, DataSaid } from './getdata/DataLine';
import { ProjectMenu } from './frame/ProjectMenu';
import { Rail } from './frame/Rail';
import { focusTaken } from './frame/arrival';
import { STAGE_NAMES, stageHref, stageOf, type StageId } from './frame/stages';
import { About } from './frame/About';
import { ThemeButton, useTheme } from './frame/theme';
import { documentsQuery } from './lib/documents';
import { infoQuery } from './lib/info';
import { POLL, startPolling } from './lib/poll';
import { followConnection } from './lib/reconnect';
import { navigate, parseRoute, useLocation } from './lib/router';
import { Projects } from './pages/Projects';
import './ui';
import './frame/frame.css';

// The editor is by far the largest part, so each section is loaded when first opened.
const Datasets = lazy(() => import('./datasets/Datasets').then((m) => ({ default: m.Datasets })));
const Documents = lazy(() => import('./pages/Documents').then((m) => ({ default: m.Documents })));
const Images = lazy(() => import('./pages/Images').then((m) => ({ default: m.Images })));
const PlacePage = lazy(() => import('./place/PlacePage').then((m) => ({ default: m.PlacePage })));
const Runs = lazy(() => import('./pages/Runs').then((m) => ({ default: m.Runs })));
const SetUp = lazy(() => import('./setup/SetUp').then((m) => ({ default: m.SetUp })));

/** A renderer is installed from a terminal: coming back to the window asks the server again.
 * (The query library only hears a tab being hidden and shown.) */
function useAskOnFocus() {
  const client = useQueryClient();
  useEffect(() => {
    const ask = () =>
      void client.refetchQueries({ queryKey: ['info'], type: 'active' }, { cancelRefetch: false });
    window.addEventListener('focus', ask);
    return () => window.removeEventListener('focus', ask);
  }, [client]);
}

/** True while the server cannot be reached; asks again until it can, then refreshes. */
function useOffline() {
  const [offline, setOffline] = useState(!connection.reachable);
  const client = useQueryClient();
  useEffect(() => followConnection(connection, client, setOffline), [client]);
  useEffect(() => {
    if (!offline) return;
    const timer = setInterval(() => void api.GET('/api/v1/info').catch(() => undefined), 1500);
    return () => clearInterval(timer);
  }, [offline]);
  return offline;
}

const impossible = (error: unknown) => error instanceof ApiFailure && error.status === 422;

/** The open project; asked again now and then, because it can be removed while it is shown. */
function useProject(slug: string | undefined) {
  return useQuery({
    queryKey: ['project', slug],
    enabled: !!slug,
    // Every 10 s, except for a name no project can have: that answer (422) is final.
    meta: { ...POLL, final: 422 },
    queryFn: () =>
      unwrap(api.GET('/api/v1/projects/{slug}', { params: { path: { slug: slug! } } })),
  });
}

/** A project's own address opens Set up once it has a run, else Documents. True while unknown. */
function useBareAddress(slug: string | null) {
  const documents = useQuery({
    ...documentsQuery(slug!),
    enabled: !!slug,
    // Decided from what is there now, not from what was there when last looked: asked again on
    // arriving, also when another part has just asked (else it waits for that part's next turn).
    refetchOnMount: 'always',
    staleTime: 0,
  });
  // Decided once an arrival: a run written while Documents is shown must not take the page away.
  const [stayed, setStayed] = useState<string | null>(null);
  if (stayed !== null && stayed !== slug) setStayed(null);
  const known = !!slug && documents.isFetchedAfterMount && !documents.isError;
  // With a run there is something to set up, and an empty project is offered scenes there.
  const found = documents.data?.documents;
  const setUp = !!found && (found.length === 0 || found.some((d) => d.kind === 'run'));
  useEffect(() => {
    if (!slug || stayed === slug || !known) return;
    if (setUp) navigate(stageHref(slug, 'setup'), { replace: true });
    else setStayed(slug);
  }, [slug, stayed, known, setUp]);
  return !!slug && stayed !== slug && !documents.isError;
}

/**
 * On a new stage or project, focus goes to its heading; within one, when the clicked thing went.
 * While it is not yet known which stage opens, nothing moves.
 */
function useArrival(stage: string, within: string, ready: boolean) {
  const last = useRef({ stage, within });
  useEffect(() => {
    if (!ready) return;
    const before = last.current;
    if (before.stage === stage && before.within === within) return;
    last.current = { stage, within };
    const scope = before.stage === stage ? 'body' : '#main';
    if (focusTaken(document.activeElement, document.body, scope)) return;
    document.querySelector<HTMLElement>('[data-stage-heading]')?.focus();
  }, [stage, within, ready]);
}

/** What to do about a server that is gone, by the command that started it, if known. */
function StartAgain({ studio }: { studio: boolean | undefined }) {
  if (studio === undefined) return <>Start it again.</>;
  return studio ? (
    <>
      Run <code>orss studio</code> again.
    </>
  ) : (
    <>
      Start <code>orss serve</code> again.
    </>
  );
}

export function App() {
  const location = useLocation();
  const route = parseRoute(location);
  const theme = useTheme();
  const offline = useOffline();
  // Kept from while the server answered: it says which command started it.
  const canQuit = useQuery(infoQuery).data?.can_quit;
  useAskOnFocus();
  const client = useQueryClient();
  useEffect(() => startPolling(client), [client]);
  const slug = 'slug' in route ? route.slug : undefined;
  const project = useProject(slug);
  const gone =
    impossible(project.error) ||
    (project.error instanceof ApiFailure && project.error.status === 404);
  const projectId = project.data?.manifest.project_id;
  const name = project.data?.manifest.name ?? slug;
  const deciding = useBareAddress(route.page === 'documents' && route.bare ? route.slug : null);
  const framed = slug !== undefined && !gone && stageOf(route) !== undefined;
  // A bare address has no stage until the documents have said which one.
  const stage = deciding ? undefined : stageOf(route);
  const heading = gone ? 'No such project' : stage && STAGE_NAMES[stage];

  useEffect(() => {
    document.title = [heading, name, 'ORSS Studio'].filter(Boolean).join(' · ');
  }, [heading, name]);

  useArrival(
    [route.page, slug, gone].join('/'),
    'name' in route ? String(route.name) : '',
    !deciding || gone,
  );
  const [quit, setQuit] = useState(false);
  const corner = (
    <>
      <About onQuit={() => setQuit(true)} />
      <ThemeButton {...theme} />
    </>
  );

  if (quit) {
    return (
      <main className="ui frame-quit" role="status">
        <h1>ORSS has quit.</h1>
        <p>You can close this tab.</p>
      </main>
    );
  }

  return (
    <div className="app">
      <a className="skip" href="#main">
        Skip to content
      </a>
      {framed && <Rail slug={slug} current={stage} />}
      <div className="frame-column">
        {framed ? (
          <Stage key={slug} slug={slug} name={name!} stage={stage} corner={corner} />
        ) : (
          <header className="ui frame-top">
            <div className="frame-end">{corner}</div>
          </header>
        )}
        {offline && (
          <div className="offline" role="alert">
            <strong>ORSS isn’t answering.</strong> <StartAgain studio={canQuit} /> Your unsaved
            edits are kept in this browser. Retrying…
          </div>
        )}
        <DataLine />
        <main id="main" tabIndex={-1}>
          <Suspense
            fallback={
              <div className="page">
                <Loading what="the page" />
              </div>
            }
          >
            <ErrorBoundary resetKey={location}>
              {slug && !gone && projectId && <HandEdits key={slug} slug={slug} />}
              {route.page === 'projects' && <Projects />}
              {slug && gone && (
                <div className="empty">
                  <h1 data-stage-heading tabIndex={-1}>
                    This project is not there
                  </h1>
                  <p>
                    There is no project called <code>{slug}</code>. It may have been removed or
                    renamed while it was open. Unsaved edits are still kept in this browser.
                  </p>
                  <Link to="/">Go to the projects</Link>
                </div>
              )}
              {route.page === 'documents' && !gone && projectId && !deciding && (
                <Documents
                  key={route.slug}
                  slug={route.slug}
                  project={projectId}
                  kind={route.kind}
                  name={route.name}
                  line={route.line}
                />
              )}
              {route.page === 'documents' && !gone && (!projectId || deciding) && (
                <div className="page">
                  {project.error ? (
                    <Failure error={project.error} retry={() => void project.refetch()} />
                  ) : (
                    <Loading what="the project" />
                  )}
                </div>
              )}
              {route.page === 'datasets' && !gone && projectId && (
                <Datasets
                  key={route.slug}
                  slug={route.slug}
                  name={route.name}
                  kind={route.kind}
                  fresh={route.fresh}
                />
              )}
              {route.page === 'place' && !gone && projectId && (
                <PlacePage key={route.slug} slug={route.slug} />
              )}
              {route.page === 'runs' && !gone && (
                <Runs key={route.slug} slug={route.slug} job={route.job} />
              )}
              {route.page === 'images' && !gone && (
                <Images
                  key={route.slug}
                  slug={route.slug}
                  product={route.product}
                  against={route.against}
                />
              )}
              {route.page === 'view3d' && !gone && projectId && (
                <SetUp
                  key={route.slug}
                  slug={route.slug}
                  project={projectId}
                  kind={route.kind}
                  name={route.name}
                />
              )}
              {route.page === 'missing' && (
                <Empty title="There is nothing at this address">
                  <Link to="/">Go to the projects</Link>
                </Empty>
              )}
            </ErrorBoundary>
          </Suspense>
        </main>
        <DataSaid />
      </div>
    </div>
  );
}

/** The top bar of a project: its menu and the stage's heading. */
function Stage(props: {
  slug: string;
  name: string;
  stage: StageId | undefined;
  corner: React.ReactNode;
}) {
  const { slug, stage } = props;
  return (
    <header className="ui frame-top">
      <ProjectMenu slug={slug} name={props.name} />
      {stage && (
        <h1 data-stage-heading tabIndex={-1}>
          {STAGE_NAMES[stage]}
        </h1>
      )}
      <div className="frame-end">{props.corner}</div>
    </header>
  );
}
