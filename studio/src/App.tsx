import { useQuery, useQueryClient } from '@tanstack/react-query';
import { lazy, Suspense, useEffect, useRef, useState } from 'react';

import { api, ApiFailure, connection, unwrap } from './api/client';
import { HandEdits } from './checks/HandEdits';
import { POLL, startPolling } from './lib/poll';
import { ErrorBoundary } from './components/ErrorBoundary';
import { Empty, Failure, Link, Loading } from './components/ui';
import { ProjectMenu } from './frame/ProjectMenu';
import { Rail } from './frame/Rail';
import { Refusal, SimulateButton, useSetUpRun, useShownRun } from './frame/SetUpRun';
import { STAGE_NAMES, stageHref, stageOf, type StageId } from './frame/stages';
import { ThemeButton, useTheme } from './frame/theme';
import { navigate, parseRoute, useLocation, type Route } from './lib/router';
import { Projects } from './pages/Projects';
import './ui';
import './frame/frame.css';

// The editor is by far the largest part, so each section is loaded when first opened.
const Documents = lazy(() => import('./pages/Documents').then((m) => ({ default: m.Documents })));
const Images = lazy(() => import('./pages/Images').then((m) => ({ default: m.Images })));
const Runs = lazy(() => import('./pages/Runs').then((m) => ({ default: m.Runs })));
// three.js comes with this chunk, so it is loaded only when the 3D page is opened.
const View3D = lazy(() => import('./scene3d/View3D').then((m) => ({ default: m.View3D })));

/** True while the server cannot be reached; asks again until it can, then refreshes. */
function useOffline() {
  const [offline, setOffline] = useState(!connection.reachable);
  const client = useQueryClient();
  useEffect(
    () =>
      connection.subscribe((reachable) => {
        setOffline(!reachable);
        if (reachable) void client.invalidateQueries();
      }),
    [client],
  );
  useEffect(() => {
    if (!offline) return;
    const timer = setInterval(() => void api.GET('/api/v1/info').catch(() => undefined), 1500);
    return () => clearInterval(timer);
  }, [offline]);
  return offline;
}

/** The open project; asked again now and then, because it can be removed while it is shown. */
function useProject(slug: string | undefined) {
  return useQuery({
    queryKey: ['project', slug],
    enabled: !!slug,
    meta: POLL,
    queryFn: () =>
      unwrap(api.GET('/api/v1/projects/{slug}', { params: { path: { slug: slug! } } })),
  });
}

/** A project's own address opens Set up once it has a run, else Documents. True while unknown. */
function useBareAddress(slug: string | null) {
  const documents = useQuery({
    queryKey: ['documents', slug],
    enabled: !!slug,
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/documents', {
          params: { path: { slug: slug! }, query: { limit: 1000 } },
        }),
      ),
    // Decided from what is there now, not from what was there when last looked.
    refetchOnMount: 'always',
  });
  // Decided once an arrival: a run written while Documents is shown must not take the page away.
  const [stayed, setStayed] = useState<string | null>(null);
  if (stayed !== null && stayed !== slug) setStayed(null);
  const known = !!slug && documents.isFetchedAfterMount && !documents.isError;
  const run = !!documents.data?.documents.some((d) => d.kind === 'run');
  useEffect(() => {
    if (!slug || stayed === slug || !known) return;
    if (run) navigate(stageHref(slug, 'setup'), { replace: true });
    else setStayed(slug);
  }, [slug, stayed, known, run]);
  return !!slug && stayed !== slug && !documents.isError;
}

/** On a new stage or project, focus goes to its heading; within one, when the clicked thing went. */
function useArrival(stage: string, within: string) {
  const last = useRef({ stage, within });
  useEffect(() => {
    const before = last.current;
    if (before.stage === stage && before.within === within) return;
    last.current = { stage, within };
    const held = document.activeElement;
    // What the new page focused itself is left alone.
    const taken =
      held instanceof HTMLElement &&
      held !== document.body &&
      held.getClientRects().length > 0 &&
      !!held.closest(before.stage === stage ? 'body' : '#main');
    if (taken) return;
    document.querySelector<HTMLElement>('[data-stage-heading]')?.focus();
  }, [stage, within]);
}

export function App() {
  const location = useLocation();
  const route = parseRoute(location);
  const [theme, toggleTheme] = useTheme();
  const offline = useOffline();
  const client = useQueryClient();
  useEffect(() => startPolling(client), [client]);
  const slug = 'slug' in route ? route.slug : undefined;
  const project = useProject(slug);
  const gone = project.error instanceof ApiFailure && project.error.status === 404;
  const projectId = project.data?.manifest.project_id;
  const name = project.data?.manifest.name ?? slug;
  const stage = stageOf(route);
  const framed = slug !== undefined && !gone && stage !== undefined;

  useEffect(() => {
    document.title = [stage && STAGE_NAMES[stage], name, 'ORSS Studio'].filter(Boolean).join(' · ');
  }, [stage, name]);

  const deciding = useBareAddress(route.page === 'documents' && route.bare ? route.slug : null);

  useArrival([route.page, slug].join('/'), 'name' in route ? String(route.name) : '');

  return (
    <div className="app">
      <a className="skip" href="#main">
        Skip to content
      </a>
      {framed && <Rail slug={slug} current={stage} />}
      <div className="frame-column">
        {framed ? (
          <Stage
            key={slug}
            slug={slug}
            name={name!}
            stage={stage}
            route={route}
            theme={<ThemeButton theme={theme} onToggle={toggleTheme} />}
          />
        ) : (
          <header className="ui frame-top">
            <div className="frame-end">
              <ThemeButton theme={theme} onToggle={toggleTheme} />
            </div>
          </header>
        )}
        {offline && (
          <div className="offline" role="alert">
            <strong>Server not reachable.</strong> Your unsaved edits are kept in this browser.
            Retrying… (is <code>orss serve</code> running?)
          </div>
        )}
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
                <Empty title="This project is not there">
                  <p>
                    There is no project called <code>{slug}</code>. It may have been removed or
                    renamed while it was open. Unsaved edits are still kept in this browser.
                  </p>
                  <Link to="/">Go to the projects</Link>
                </Empty>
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
              {route.page === 'runs' && !gone && (
                <Runs key={route.slug} slug={route.slug} job={route.job} />
              )}
              {route.page === 'images' && !gone && (
                <Images key={route.slug} slug={route.slug} product={route.product} />
              )}
              {route.page === 'view3d' && !gone && (
                <View3D key={route.slug} slug={route.slug} kind={route.kind} name={route.name} />
              )}
              {route.page === 'missing' && (
                <Empty title="There is nothing at this address">
                  <Link to="/">Go to the projects</Link>
                </Empty>
              )}
            </ErrorBoundary>
          </Suspense>
        </main>
      </div>
    </div>
  );
}

/** The top bar of a project: its menu, the stage's heading, and on Set up the next step. */
function Stage(props: {
  slug: string;
  name: string;
  stage: StageId;
  route: Route;
  theme: React.ReactNode;
}) {
  const { slug, stage, route } = props;
  const view = route.page === 'view3d' ? route : undefined;
  const shown = useShownRun(slug, view?.kind, view?.name);
  const run = stage === 'setup' ? shown : undefined;
  const next = useSetUpRun(slug, run);
  return (
    <>
      <header className="ui frame-top">
        <ProjectMenu slug={slug} name={props.name} />
        <h1 data-stage-heading tabIndex={-1}>
          {STAGE_NAMES[stage]}
        </h1>
        <div className="frame-end">
          {run && <SimulateButton run={next} />}
          {props.theme}
        </div>
      </header>
      {run && <Refusal run={next} />}
    </>
  );
}
