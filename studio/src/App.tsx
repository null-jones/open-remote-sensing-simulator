import { useQueryClient } from '@tanstack/react-query';
import { lazy, Suspense, useEffect, useState } from 'react';

import { api, connection } from './api/client';
import { Empty, Link, Loading, projectHref } from './components/ui';
import { parseRoute, useLocation } from './lib/router';
import { Projects } from './pages/Projects';

// The editor is by far the largest part, so each section is loaded when first opened.
const Documents = lazy(() => import('./pages/Documents').then((m) => ({ default: m.Documents })));
const Images = lazy(() => import('./pages/Images').then((m) => ({ default: m.Images })));
const Runs = lazy(() => import('./pages/Runs').then((m) => ({ default: m.Runs })));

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

const SECTIONS = [
  ['documents', 'Documents'],
  ['runs', 'Runs'],
  ['images', 'Images'],
] as const;

export function App() {
  const route = parseRoute(useLocation());
  const [theme, setTheme] = useTheme();
  const offline = useOffline();
  const slug = 'slug' in route ? route.slug : undefined;

  useEffect(() => {
    const section = SECTIONS.find(([id]) => id === route.page)?.[1];
    document.title = [section, slug, 'ORSS Studio'].filter(Boolean).join(' · ');
  }, [route.page, slug]);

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
          {route.page === 'projects' && <Projects />}
          {route.page === 'documents' && (
            <Documents key={route.slug} slug={route.slug} kind={route.kind} name={route.name} />
          )}
          {route.page === 'runs' && <Runs key={route.slug} slug={route.slug} job={route.job} />}
          {route.page === 'images' && (
            <Images key={route.slug} slug={route.slug} product={route.product} />
          )}
          {route.page === 'missing' && (
            <Empty title="There is nothing at this address">
              <Link to="/">Go to the projects</Link>
            </Empty>
          )}
        </Suspense>
      </main>
    </div>
  );
}
