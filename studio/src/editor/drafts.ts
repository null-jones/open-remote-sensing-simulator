import { useSyncExternalStore } from 'react';

import type { Kind } from '../api/client';

export interface Draft {
  text: string;
  /** The revision the edit started from; null for a document that does not exist yet. */
  base: { id: string; number: number; text: string } | null;
}

const PREFIX = 'orss.draft.';
const listeners = new Set<() => void>();
const changed = () => listeners.forEach((l) => l());
const key = (slug: string, kind: Kind, name: string) => `${PREFIX}${slug}/${kind}/${name}`;

export const drafts = {
  read(slug: string, kind: Kind, name: string): Draft | null {
    const stored = localStorage.getItem(key(slug, kind, name));
    if (!stored) return null;
    try {
      return JSON.parse(stored) as Draft;
    } catch {
      return null;
    }
  },
  write(slug: string, kind: Kind, name: string, draft: Draft) {
    try {
      localStorage.setItem(key(slug, kind, name), JSON.stringify(draft));
    } catch {
      // A full store only means the draft is not kept across a reload.
    }
    changed();
  },
  remove(slug: string, kind: Kind, name: string) {
    localStorage.removeItem(key(slug, kind, name));
    changed();
  },
};

let listed = { raw: '', value: [] as string[] };
const snapshot = (slug: string) => () => {
  const prefix = `${PREFIX}${slug}/`;
  const found = Object.keys(localStorage)
    .filter((k) => k.startsWith(prefix))
    .map((k) => k.slice(prefix.length))
    .sort();
  const raw = `${slug}:${found.join()}`;
  if (raw !== listed.raw) listed = { raw, value: found };
  return listed.value;
};

/** `kind/name` of every document of a project with unsaved edits in this browser. */
export function useDraftList(slug: string): string[] {
  return useSyncExternalStore((l) => {
    listeners.add(l);
    return () => void listeners.delete(l);
  }, snapshot(slug));
}
