/**
 * Unsaved text, kept in localStorage so that it survives a reload, a crash or a stopped server.
 *
 * Every tab writes under its own key, and only ever changes or removes that key. Another tab's
 * draft is touched only when the user asks for it, after that tab has been found to be closed.
 */
import { useEffect, useState, useSyncExternalStore } from 'react';

import type { Kind } from '../api/client';

export interface Draft {
  text: string;
  /** The revision the edit started from; null for a document that does not exist yet. */
  base: { id: string; number: number; text: string } | null;
  /** When it was last written, in milliseconds since 1970. */
  at: number;
}

/** A draft another tab wrote. `open` is undefined until that tab has been asked. */
export interface OtherDraft {
  owner: string;
  draft: Draft;
  open: boolean | undefined;
}

/** Where a document lives. `project` is the project's own id, which no other project shares. */
export interface Where {
  project: string;
  kind: Kind;
  name: string;
}

const PREFIX = 'orss.draft.';
const CHANNEL = 'orss.tabs';
// Not crypto.randomUUID: that is missing on a plain http address other than this machine.
const TAB = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;

const stem = (w: Where) => `${PREFIX}${w.project}/${w.kind}/${w.name}/`;
const mine = (w: Where) => stem(w) + TAB;

const listeners = new Set<() => void>();
let version = 0;
const changed = () => {
  version += 1;
  listeners.forEach((l) => l());
};
const subscribe = (listener: () => void) => {
  listeners.add(listener);
  return () => void listeners.delete(listener);
};

/** This tab's drafts; the source of truth even when the browser's store is full. */
const held = new Map<string, Draft>();

function parse(raw: string | null): Draft | null {
  if (!raw) return null;
  try {
    return JSON.parse(raw) as Draft;
  } catch {
    return null;
  }
}

function persist(key: string, draft: Draft) {
  try {
    localStorage.setItem(key, JSON.stringify(draft));
  } catch {
    // A full store only means the draft is not kept across a reload.
  }
}

export const drafts = {
  own: (w: Where): Draft | null => held.get(mine(w)) ?? null,
  write(w: Where, draft: Omit<Draft, 'at'>) {
    const full = { ...draft, at: Date.now() };
    held.set(mine(w), full);
    persist(mine(w), full);
    changed();
  },
  remove(w: Where) {
    if (!held.delete(mine(w))) return;
    localStorage.removeItem(mine(w));
    changed();
  },
  /** Take over the draft of a closed tab, at the user's request. */
  restore(w: Where, owner: string) {
    const draft = parse(localStorage.getItem(stem(w) + owner));
    if (!draft) return;
    drafts.write(w, draft);
    localStorage.removeItem(stem(w) + owner);
    changed();
  },
  /** Delete the draft of a closed tab, at the user's request. */
  discard(w: Where, owner: string) {
    localStorage.removeItem(stem(w) + owner);
    changed();
  },
};

if (typeof window !== 'undefined')
  window.addEventListener('storage', (event) => {
    // If another tab removed what this one still holds, put it back.
    const ours = event.key ? held.get(event.key) : undefined;
    if (ours && event.newValue === null) persist(event.key!, ours);
    changed();
  });

/** Ask whether the tab that calls itself `owner` is open: it answers on a broadcast channel. */
export function isOpen(owner: string, wait = 400): Promise<boolean> {
  return new Promise((resolve) => {
    const channel = new BroadcastChannel(CHANNEL);
    const done = (open: boolean) => {
      clearTimeout(timer);
      channel.close();
      resolve(open);
    };
    const timer = setTimeout(() => done(false), wait);
    channel.onmessage = (event: MessageEvent<{ here?: string }>) => {
      if (event.data.here === owner) done(true);
    };
    channel.postMessage({ who: owner });
  });
}

/**
 * Answer other tabs, and take back the drafts this tab wrote before a reload. A duplicated tab
 * finds the original still open and leaves its drafts alone.
 */
export async function claimDrafts(): Promise<void> {
  const answering = new BroadcastChannel(CHANNEL);
  answering.onmessage = (event: MessageEvent<{ who?: string }>) => {
    if (event.data.who === TAB) answering.postMessage({ here: TAB });
  };
  const before = sessionStorage.getItem('orss.tab');
  sessionStorage.setItem('orss.tab', TAB);
  if (!before || (await isOpen(before, 250))) return;
  for (const key of Object.keys(localStorage)) {
    if (!key.startsWith(PREFIX) || !key.endsWith(`/${before}`)) continue;
    const draft = parse(localStorage.getItem(key));
    if (!draft) continue;
    const taken = key.slice(0, -before.length) + TAB;
    held.set(taken, draft);
    persist(taken, draft);
    localStorage.removeItem(key);
  }
}

const cache = new Map<string, { version: number; value: unknown }>();
function useStore<T>(id: string, read: () => T): T {
  return useSyncExternalStore(subscribe, () => {
    const hit = cache.get(id);
    if (hit?.version === version) return hit.value as T;
    const value = read();
    cache.set(id, { version, value });
    return value;
  });
}

export const useDraft = (w: Where): Draft | null => useStore(`own:${mine(w)}`, () => drafts.own(w));

/** The drafts of this document that other tabs wrote, each marked as from an open tab or not. */
export function useOtherDrafts(w: Where): OtherDraft[] {
  const found = useStore(`others:${stem(w)}`, () =>
    Object.keys(localStorage)
      .filter((k) => k.startsWith(stem(w)) && k !== mine(w))
      .flatMap((k) => {
        const draft = parse(localStorage.getItem(k));
        return draft ? [{ owner: k.slice(stem(w).length), draft }] : [];
      })
      .sort((a, b) => b.draft.at - a.draft.at),
  );
  const [open, setOpen] = useState<Record<string, boolean>>({});
  const owners = found.map((f) => f.owner).join();
  useEffect(() => {
    let live = true;
    const ask = () =>
      owners
        .split(',')
        .filter(Boolean)
        .forEach((owner) => {
          void isOpen(owner).then((is) => {
            if (live) setOpen((o) => (o[owner] === is ? o : { ...o, [owner]: is }));
          });
        });
    ask();
    // A tab can be closed at any moment, and says nothing when it is.
    const timer = setInterval(ask, 2_000);
    return () => {
      live = false;
      clearInterval(timer);
    };
  }, [owners]);
  return found.map((f) => ({ ...f, open: open[f.owner] }));
}

/** `kind/name` of every document of a project with unsaved edits in this browser. */
export function useDraftList(project: string): string[] {
  return useStore(`list:${project}`, () => {
    const prefix = `${PREFIX}${project}/`;
    const names = Object.keys(localStorage)
      .filter((k) => k.startsWith(prefix))
      .map((k) => k.slice(prefix.length, k.lastIndexOf('/')));
    return [...new Set(names)].sort();
  });
}
