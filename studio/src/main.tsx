import { QueryCache, QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';

import { ApiFailure } from './api/client';
import { App } from './App';
import { ErrorBoundary } from './components/ErrorBoundary';
import { claimDrafts } from './editor/drafts';
import './styles.css';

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
          <App />
        </QueryClientProvider>
      </ErrorBoundary>
    </StrictMode>,
  ),
);
