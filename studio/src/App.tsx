import { useQuery, useQueryClient } from '@tanstack/react-query';
import { lazy, Suspense, useEffect, useRef, useState } from 'react';

import { api, ApiFailure, connection, unwrap } from './api/client';
import { HandEdits } from './checks/HandEdits';
import { POLL, startPolling } from './lib/poll';
import { ErrorBoundary } from './components/ErrorBoundary';
import { Empty, Failure, Link, Loading, projectHref } from './components/ui';
import { parseRoute, useLocation } from './lib/router';
import { Projects } from './pages/Projects';

// The editor is by far the largest part, so each section is loaded when first opened.
const Documents = lazy(() => import('./pages/Documents').then((m) => ({ default: m.Documents })));
const Images = lazy(() => import('./pages/Images').then((m) => ({ default: m.Images })));
const Runs = lazy(() => import('./pages/Runs').then((m) => ({ default: m.Runs })));
// three.js comes with this chunk, so it is loaded only when the 3D page is opened.
const View3D = lazy(() => import('./scene3d/View3D').then((m) => ({ default: m.View3D })));

type Theme = 'system' | 'dark' | 'light';

function useTheme() {
  const [theme, setTheme] = useState<Theme>(
    () => (localStorage.getItem('orss.theme') as Theme) || 'system',
  );
  useEffect(() => {
    localStorage.setItem('orss.theme', theme);
    const media = window.matchMedia('(prefers-color-scheme: light)');
    const apply = () => {
      document.documentElement.dataset['theme'] =
        theme === 'system' ? (media.matches ? 'light' : 'dark') : theme;
    };
    apply();
    media.addEventListener('change', apply);
    return () => media.removeEventListener('change', apply);
  }, [theme]);
  return [theme, setTheme] as const;
}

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

const SECTIONS = [
  ['documents', 'Documents'],
  ['runs', 'Runs'],
  ['images', 'Images'],
  ['view3d', '3D view'],
] as const;

/** After going somewhere new with the clicked thing gone, focus goes to the page's heading. */
function useArrival(where: string) {
  const first = useRef(true);
  useEffect(() => {
    if (first.current) {
      first.current = false;
      return;
    }
    const main = document.getElementById('main')!;
    const arrive = () => {
      // Shown: while a page's code loads, the one left behind is still there, hidden.
      const heading = [...main.querySelectorAll('h1')].find((h) => h.getClientRects().length > 0);
      if (!heading) return false;
      if (document.activeElement === document.body) {
        heading.tabIndex = -1;
        heading.focus();
      }
      return true;
    };
    if (arrive()) return;
    const watch = new MutationObserver(() => arrive() && watch.disconnect());
    watch.observe(main, { childList: true, subtree: true });
    return () => watch.disconnect();
  }, [where]);
}

export function App() {
  const location = useLocation();
  const route = parseRoute(location);
  const [theme, setTheme] = useTheme();
  const offline = useOffline();
  const client = useQueryClient();
  useEffect(() => startPolling(client), [client]);
  const slug = 'slug' in route ? route.slug : undefined;
  const project = useProject(slug);
  const gone = project.error instanceof ApiFailure && project.error.status === 404;
  const projectId = project.data?.manifest.project_id;

  useEffect(() => {
    const section = SECTIONS.find(([id]) => id === route.page)?.[1];
    document.title = [section, slug, 'ORSS Studio'].filter(Boolean).join(' · ');
  }, [route.page, slug]);

  const where = [route.page, slug, 'name' in route ? route.name : ''].join('/');
  useArrival(where);

  return (
    <div className="app">
      <a className="skip" href="#main">
        Skip to content
      </a>
      <header className="topbar">
        <Link to="/" className="brand">
          ORSS <span>Studio</span>
        </Link>
        {slug && (
          <>
            <span className="crumb" aria-hidden="true">
              /
            </span>
            <Link to={projectHref(slug)} className="project-name">
              {slug}
            </Link>
            <nav aria-label="Project">
              {SECTIONS.map(([id, label]) => (
                <Link key={id} to={projectHref(slug, id)} current={route.page === id}>
                  {label}
                </Link>
              ))}
            </nav>
          </>
        )}
        <span className="spacer" />
        <label className="theme">
          <span>Theme</span>
          <select value={theme} onChange={(e) => setTheme(e.target.value as Theme)}>
            <option value="system">System</option>
            <option value="dark">Dark</option>
            <option value="light">Light</option>
          </select>
        </label>
      </header>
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
            {route.page === 'documents' && !gone && projectId && (
              <Documents
                key={route.slug}
                slug={route.slug}
                project={projectId}
                kind={route.kind}
                name={route.name}
                line={route.line}
              />
            )}
            {route.page === 'documents' && !gone && !projectId && (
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
  );
}
