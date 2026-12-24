/** The documents behind Set up: read at their head, and changed one value at a time. */
import { useQuery, useQueryClient } from '@tanstack/react-query';

import { api, ApiFailure, Unreachable, unwrap, type Kind } from '../api/client';
import { projectHref } from '../components/ui';
import { POLL } from '../lib/poll';
import { navigate } from '../lib/router';
import { toasts } from '../ui';

export type Stored = {
  data: Record<string, unknown>;
  revision: { revision_id: string };
};

const key = (slug: string, kind: Kind, name: string) => ['setup-document', slug, kind, name];

/** Changes on their way, by document: until the last has arrived, what is shown is ahead of
 * the server and must not be read back over. */
const pending = new Map<string, number>();

/** Work on its way to each project's documents; true when it arrived. */
const under = new Map<string, Set<Promise<boolean>>>();

const leaving = (event: BeforeUnloadEvent) => event.preventDefault();

/** Holds the page open, and a simulation back, until `work` has ended. */
export function track(slug: string, work: Promise<boolean>): void {
  const set = under.get(slug) ?? new Set();
  under.set(slug, set.add(work));
  if (typeof window !== 'undefined') window.addEventListener('beforeunload', leaving);
  void work.finally(() => {
    set.delete(work);
    if (![...under.values()].some((w) => w.size))
      if (typeof window !== 'undefined') window.removeEventListener('beforeunload', leaving);
  });
}

/** Waits for everything on its way; false if any of it did not arrive. */
export async function saved(slug: string): Promise<boolean> {
  let all = true;
  for (let set = under.get(slug); set?.size; set = under.get(slug))
    all = (await Promise.all(set)).every(Boolean) && all;
  return all;
}

/** Why a change did not arrive, in a few words. */
export function saveFailure(error: unknown): string {
  if (error instanceof Unreachable) return 'Save not confirmed: check the value';
  if (error instanceof ApiFailure) {
    if (error.info.code === 'document_edited') return 'Edited on disk: not saved';
    if (error.status === 409) return 'Changed elsewhere: reloaded';
  }
  return `Not saved: ${error instanceof Error ? error.message : String(error)}`;
}

/** Saves run one after another, whichever part of the page asked. */
let chain = Promise.resolve();
/** Our own saves: which revision followed which. */
const followed = new Map<string, string>();
/** Takes back the last saved choice, once. */
let takeBack: (() => void) | undefined;

export function undoLast(): boolean {
  const run = takeBack;
  takeBack = undefined;
  run?.();
  return !!run;
}

/** News and Undo belong to the project and run they were made in. */
export function forget(): void {
  takeBack = undefined;
  toasts.clear();
}

/** Puts `revision` back, unless somebody has changed the document since `after`. */
export function restore(
  path: { slug: string; kind: Kind; name: string },
  revision: string,
  after: string,
) {
  return unwrap(
    api.POST('/api/v1/projects/{slug}/documents/{kind}/{name}/restore', {
      params: { path },
      body: { revision, base_revision: after, author: 'studio', message: 'Undo' },
    }),
  );
}

/** The query of one document at its head, to read it before it is changed. */
export const storedQuery = (slug: string, kind: Kind, name: string) => ({
  queryKey: key(slug, kind, name),
  queryFn: async () =>
    (await unwrap(
      api.GET('/api/v1/projects/{slug}/documents/{kind}/{name}', {
        params: { path: { slug, kind, name } },
      }),
    )) as unknown as Stored,
});

export function useStored(slug: string, kind: Kind, name: string | undefined) {
  return useQuery({
    ...storedQuery(slug, kind, name ?? ''),
    enabled: !!name,
    meta: pending.get(`${slug}/${kind}/${name}`) ? undefined : POLL,
  });
}

/** What a document says now, changes on their way included: ahead of what is on the screen. */
export function useStoredNow(slug: string) {
  const client = useQueryClient();
  return (kind: Kind, name: string) => client.getQueryData<Stored>(key(slug, kind, name))?.data;
}

/** A JSON merge patch (RFC 7386) applied to plain data, to show a change before it is saved. */
export function merged(target: unknown, patch: unknown): unknown {
  if (patch === null || typeof patch !== 'object' || Array.isArray(patch)) return patch;
  const out: Record<string, unknown> =
    target && typeof target === 'object' && !Array.isArray(target) ? { ...target } : {};
  for (const [name, value] of Object.entries(patch)) {
    if (value === null) delete out[name];
    else out[name] = merged(out[name], value);
  }
  return out;
}

/**
 * Saves at once, in order, and offers to take it back. Each change is made against the revision
 * the reader was looking at (or the one an earlier change of theirs made from it), so a change by
 * somebody else is never written over: the values are read again and that is said.
 */
export function useSave(slug: string) {
  const client = useQueryClient();

  const refresh = (kind: Kind, name: string) =>
    Promise.all([
      client.invalidateQueries({ queryKey: key(slug, kind, name) }),
      client.invalidateQueries({ queryKey: ['documents', slug] }),
    ]);

  const failed = (error: unknown, kind: Kind, name: string) => {
    const edited = error instanceof ApiFailure && error.info.code === 'document_edited';
    toasts.show(saveFailure(error), {
      bad: true,
      action: edited
        ? {
            label: 'Review',
            run: () => navigate(projectHref(slug, 'documents', kind, name)),
          }
        : undefined,
    });
  };

  const queue = (work: () => Promise<boolean>) => {
    const done = chain.then(work);
    chain = done.then(() => undefined);
    track(slug, done);
  };

  return (kind: Kind, name: string, patch: Record<string, unknown>, news = 'Saved') => {
    const queryKey = key(slug, kind, name);
    const seen = client.getQueryData<Stored>(queryKey);
    if (!seen) return;
    // Without `revert: false` a poll that is cancelled puts the old value back over this one.
    void client.cancelQueries({ queryKey }, { revert: false });
    client.setQueryData<Stored>(queryKey, {
      ...seen,
      data: merged(seen.data, patch) as Stored['data'],
    });
    const path = { slug, kind, name };
    const id = `${slug}/${kind}/${name}`;
    pending.set(id, (pending.get(id) ?? 0) + 1);
    queue(async () => {
      let base = seen.revision.revision_id;
      for (let next; (next = followed.get(base));) base = next;
      let arrived = true;
      try {
        const saved = await unwrap(
          api.PATCH('/api/v1/projects/{slug}/documents/{kind}/{name}', {
            params: { path },
            body: {
              patch: patch as never,
              patch_format: 'merge_patch',
              base_revision: base,
              author: 'studio',
              message: 'Set up',
              dry_run: false,
            },
          }),
        );
        const after = saved.revision!.revision_id;
        if (after !== base) {
          followed.set(base, after);
          const lost = saved.issues.find((i) => i.code.startsWith('comments_'));
          const undo = () =>
            queue(async () => {
              let back = true;
              try {
                const restored = await restore(path, base, after);
                followed.set(after, restored.revision!.revision_id);
              } catch (error) {
                failed(error, kind, name);
                back = false;
              }
              await refresh(kind, name);
              return back;
            });
          takeBack = undo;
          toasts.show(lost ? `${news}. ${lost.message}` : news, {
            action: { label: 'Undo', run: () => void (takeBack === undo ? undoLast() : undo()) },
          });
        }
      } catch (error) {
        failed(error, kind, name);
        arrived = false;
      }
      pending.set(id, pending.get(id)! - 1);
      if (!pending.get(id)) await refresh(kind, name);
      return arrived;
    });
  };
}
