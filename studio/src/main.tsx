import { QueryCache, QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { lazy, StrictMode, Suspense } from 'react';
import { createRoot } from 'react-dom/client';

import { ApiFailure } from './api/client';
import { App } from './App';
import { ErrorBoundary } from './components/ErrorBoundary';
import { DataProvider } from './getdata/DataContext';
import { claimDrafts } from './editor/drafts';
import './styles.css';

// The design system's gallery, for people working on the Studio. A production build has no trace of
// it: the condition is a constant there, so the import is dropped.
const Gallery =
  import.meta.env.DEV && window.location.pathname === '/ui'
    ? lazy(() => import('./ui/Gallery').then((m) => ({ default: m.Gallery })))
    : undefined;

const client = new QueryClient({
  queryCache: new QueryCache(),
  defaultOptions: {
    queries: {
      // A refusal will not change by asking again; an unreachable server might.
      retry: (count, error) => !(error instanceof ApiFailure) && count < 1,
      staleTime: 2_000,
      networkMode: 'always',
    },
    mutations: { networkMode: 'always' },
  },
});

// Drafts written before a reload are taken back before anything reads them.
void claimDrafts().finally(() =>
  createRoot(document.getElementById('root')!).render(
    <StrictMode>
      <ErrorBoundary>
        <QueryClientProvider client={client}>
          {Gallery ? (
            <Suspense>
              <Gallery />
            </Suspense>
          ) : (
            <DataProvider>
              <App />
            </DataProvider>
          )}
        </QueryClientProvider>
      </ErrorBoundary>
    </StrictMode>,
  ),
);
