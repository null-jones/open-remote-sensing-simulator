import { useSyncExternalStore } from 'react';

const listeners = new Set<() => void>();
const notify = () => listeners.forEach((l) => l());

if (typeof window !== 'undefined') window.addEventListener('popstate', notify);

export function navigate(to: string, { replace = false } = {}) {
  if (to === window.location.pathname + window.location.search) return;
  window.history[replace ? 'replaceState' : 'pushState'](null, '', to);
  notify();
}

export function useLocation(): string {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => void listeners.delete(listener);
    },
    () => window.location.pathname + window.location.search,
  );
}

export type Route =
  | { page: 'projects' }
  /** `bare`: the address names the project only, which stage to open is still open. */
  | { page: 'documents'; slug: string; kind?: string; name?: string; line?: number; bare?: boolean }
  | { page: 'runs'; slug: string; job?: string }
  /** `against`: a second picture to compare with. */
  | { page: 'images'; slug: string; product?: string; against?: string }
  | { page: 'view3d'; slug: string; kind?: string; name?: string }
  /** `kind`: the scene chosen for a set that is not written yet; `fresh`: a new one. */
  | { page: 'datasets'; slug: string; name?: string; kind?: string; fresh?: boolean }
  /** A scene made from a map file; its state is in the query. */
  | { page: 'place'; slug: string }
  | { page: 'missing' };

export function parseRoute(location: string): Route {
  const [path = '', query] = location.split('?');
  let parts: string[];
  try {
    parts = path.split('/').filter(Boolean).map(decodeURIComponent);
  } catch {
    return { page: 'missing' }; // A stray % is not a valid address.
  }
  if (parts.length === 0) return { page: 'projects' };
  const [p, slug, section, a, b] = parts;
  if (p !== 'p' || !slug) return { page: 'missing' };
  if (section === 'runs') return { page: 'runs', slug, job: a };
  if (section === 'images')
    return {
      page: 'images',
      slug,
      product: a,
      against: new URLSearchParams(query).get('with') ?? undefined,
    };
  if (section === 'datasets')
    return {
      page: 'datasets',
      slug,
      name: a,
      kind: new URLSearchParams(query).get('kind') ?? undefined,
      fresh: new URLSearchParams(query).has('new') || undefined,
    };
  if (section === 'place') return { page: 'place', slug };
  if (section === 'view3d') return { page: 'view3d', slug, kind: a, name: b };
  if (section === undefined || section === 'documents')
    return {
      page: 'documents',
      slug,
      kind: a,
      name: b,
      line: Number(new URLSearchParams(query).get('line')) || undefined,
      bare: section === undefined,
    };
  return { page: 'missing' };
}

export const href = (...parts: string[]) => '/' + parts.map(encodeURIComponent).join('/');
