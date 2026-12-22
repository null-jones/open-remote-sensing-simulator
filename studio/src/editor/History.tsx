import { useInfiniteQuery, useMutation, useQuery } from '@tanstack/react-query';
import { useState } from 'react';

import { api, unwrap, type Kind, type Schema } from '../api/client';
import { Failure, Loading, when } from '../components/ui';
import { Diff } from './Diff';

export function History(props: {
  slug: string;
  kind: Kind;
  name: string;
  head: Schema<'RevisionInfo'>;
  dirty: boolean;
  onRestored: (revision: Schema<'RevisionInfo'>) => void;
}) {
  const { slug, kind, name, head } = props;
  const path = { slug, kind, name };
  const [picked, setPicked] = useState<number>();
  const revisions = useInfiniteQuery({
    queryKey: ['history', slug, kind, name, head.revision_id],
    initialPageParam: undefined as string | undefined,
    queryFn: ({ pageParam }) =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/documents/{kind}/{name}/history', {
          params: { path, query: { limit: 30, cursor: pageParam } },
        }),
      ),
    getNextPageParam: (page) => page.next_cursor ?? undefined,
  });
  const diff = useQuery({
    queryKey: ['diff', slug, kind, name, picked, head.revision_id],
    enabled: picked !== undefined && picked !== head.number,
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/documents/{kind}/{name}/diff', {
          params: { path, query: { from: String(picked), to: head.revision_id } },
        }),
      ),
  });
  const restore = useMutation({
    mutationFn: (revision: number) =>
      unwrap(
        api.POST('/api/v1/projects/{slug}/documents/{kind}/{name}/restore', {
          params: { path },
          body: {
            revision,
            base_revision: head.revision_id,
            author: 'studio',
            message: `Restored revision ${revision}`,
          },
        }),
      ),
    onSuccess: (result) => {
      setPicked(undefined);
      props.onRestored(result.revision!);
    },
  });
  return (
    <aside className="history" aria-label="History">
      <h2>History</h2>
      {revisions.isPending && <Loading what="history" />}
      {revisions.error && <Failure error={revisions.error} />}
      <ol>
        {revisions.data?.pages
          .flatMap((p) => p.revisions)
          .map((r) => (
            <li key={r.revision_id}>
              <button
                type="button"
                aria-expanded={picked === r.number}
                onClick={() => setPicked(picked === r.number ? undefined : r.number)}
              >
                <span>
                  <b>r{r.number}</b> {r.author}
                </span>
                <span className="muted">{when(r.timestamp_utc)}</span>
                {r.message && <span className="muted msg">{r.message}</span>}
              </button>
              {picked === r.number && (
                <div className="revision">
                  {r.number === head.number ? (
                    <p className="muted">This is the current revision.</p>
                  ) : (
                    <>
                      <p className="muted">
                        Changes from r{r.number} to the current r{head.number}:
                      </p>
                      {diff.data && (
                        <Diff
                          label={`Changes since revision ${r.number}`}
                          text={diff.data.unified_diff || 'No differences.'}
                        />
                      )}
                      {diff.error && <Failure error={diff.error} />}
                      <button
                        type="button"
                        disabled={props.dirty || restore.isPending}
                        onClick={() => restore.mutate(r.number)}
                      >
                        Restore r{r.number}
                      </button>
                      <p className="muted small">
                        {props.dirty
                          ? 'Save or discard your edits first.'
                          : 'Restoring adds a new revision; nothing is removed.'}
                      </p>
                      {restore.error && <Failure error={restore.error} />}
                    </>
                  )}
                </div>
              )}
            </li>
          ))}
      </ol>
      {revisions.hasNextPage && (
        <button type="button" onClick={() => void revisions.fetchNextPage()}>
          Older revisions
        </button>
      )}
    </aside>
  );
}
