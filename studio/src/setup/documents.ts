/** The documents behind Set up: read at their head, and changed one value at a time. */
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useRef } from 'react';

import { api, ApiFailure, unwrap, type Kind } from '../api/client';
import { toasts } from '../ui';

export type Stored = {
  data: Record<string, unknown>;
  revision: { revision_id: string };
};

const key = (slug: string, kind: Kind, name: string) => ['setup-document', slug, kind, name];

/** Changes on their way, by document: until the last has arrived, what is shown is ahead of
 * the server and must not be read back over. */
const pending = new Map<string, number>();

export function useStored(slug: string, kind: Kind, name: string | undefined) {
  return useQuery({
    queryKey: key(slug, kind, name ?? ''),
    enabled: !!name,
    refetchInterval: () => (pending.get(`${slug}/${kind}/${name}`) ? false : 2_500),
    queryFn: async () =>
      (await unwrap(
        api.GET('/api/v1/projects/{slug}/documents/{kind}/{name}', {
          params: { path: { slug, kind, name: name! } },
        }),
      )) as unknown as Stored,
  });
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
  const chain = useRef(Promise.resolve());
  // Our own saves: which revision followed which.
  const followed = useRef(new Map<string, string>());

  const refresh = (kind: Kind, name: string) =>
    Promise.all([
      client.invalidateQueries({ queryKey: key(slug, kind, name) }),
      client.invalidateQueries({ queryKey: ['documents', slug] }),
    ]);

  const failed = (error: unknown) => {
    const conflict = error instanceof ApiFailure && error.status === 409;
    toasts.show(
      conflict
        ? 'Changed elsewhere: reloaded'
        : `Not saved: ${error instanceof Error ? error.message : String(error)}`,
      { bad: true },
    );
  };

  const queue = (work: () => Promise<void>) => {
    chain.current = chain.current.then(work);
  };

  return (kind: Kind, name: string, patch: Record<string, unknown>) => {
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
      for (let next; (next = followed.current.get(base));) base = next;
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
          followed.current.set(base, after);
          const lost = saved.issues.find((i) => i.code.startsWith('comments_'));
          toasts.show(lost ? `Saved. ${lost.message}` : 'Saved', {
            action: {
              label: 'Undo',
              run: () =>
                queue(async () => {
                  try {
                    const back = await unwrap(
                      api.POST('/api/v1/projects/{slug}/documents/{kind}/{name}/restore', {
                        params: { path },
                        body: {
                          revision: base,
                          base_revision: after,
                          author: 'studio',
                          message: 'Undo',
                        },
                      }),
                    );
                    followed.current.set(after, back.revision!.revision_id);
                  } catch (error) {
                    failed(error);
                  }
                  await refresh(kind, name);
                }),
            },
          });
        }
      } catch (error) {
        failed(error);
      }
      pending.set(id, pending.get(id)! - 1);
      if (!pending.get(id)) await refresh(kind, name);
    });
  };
}
