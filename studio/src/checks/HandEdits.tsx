/** Files under documents/ changed by another program: show the difference, then take in or discard. */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';

import { POLL } from '../lib/poll';
import { api, unwrap, type Schema } from '../api/client';
import { Dialog, Failure, Loading } from '../components/ui';
import { Diff } from '../editor/Diff';

type FileEdit = Schema<'FileEdit'>;

export function HandEdits({ slug }: { slug: string }) {
  const edits = useQuery({
    queryKey: ['file-edits', slug],
    meta: POLL,
    queryFn: () =>
      unwrap(api.GET('/api/v1/projects/{slug}/file-edits', { params: { path: { slug } } })),
  });
  const [open, setOpen] = useState<FileEdit>();
  const [done, setDone] = useState<string>();
  const list = edits.data ?? [];

  return (
    <>
      {done && (
        <div className="banner" role="status">
          <span>{done}</span>
          <button
            type="button"
            className="ghost small"
            aria-label="Dismiss"
            onClick={() => setDone(undefined)}
          >
            ✕
          </button>
        </div>
      )}
      {/* Always there, so that a change is announced when it appears. */}
      <p className="sr" aria-live="polite">
        {list.length > 0 &&
          `${list.length} file${list.length > 1 ? 's' : ''} changed outside the Studio.`}
      </p>
      {list.length > 0 && (
        <div className="hand-edits" role="region" aria-label="Files changed by hand">
          {list.map((e) => (
            <div className="banner warn" key={e.path}>
              <span>
                <code>{e.path}</code> was changed outside the Studio. The change has no effect yet.
              </span>
              <button
                type="button"
                onClick={() => setOpen(e)}
                aria-label={`Review the change to ${e.path}`}
              >
                Review
              </button>
            </div>
          ))}
        </div>
      )}
      {open && (
        <Review
          slug={slug}
          edit={open}
          onClose={() => setOpen(undefined)}
          onDone={(message) => {
            setOpen(undefined);
            setDone(message);
          }}
        />
      )}
    </>
  );
}

function Review(props: {
  slug: string;
  edit: FileEdit;
  onClose: () => void;
  onDone: (message: string) => void;
}) {
  const { slug, edit } = props;
  const client = useQueryClient();
  const path = { slug, kind: edit.kind, name: edit.name };
  const seen = useQuery({
    queryKey: ['file-edit', slug, edit.kind, edit.name],
    // The file can change again while this is open; what is acted on is what is shown.
    meta: POLL,
    queryFn: () =>
      unwrap(api.GET('/api/v1/projects/{slug}/documents/{kind}/{name}/file', { params: { path } })),
  });
  const settled = async (message: string) => {
    await client.invalidateQueries();
    props.onDone(message);
  };
  const takeIn = useMutation({
    mutationFn: () =>
      unwrap(
        api.POST('/api/v1/projects/{slug}/documents/{kind}/{name}/file/take-in', {
          params: { path },
          body: { author: 'studio', message: '' },
        }),
      ),
    onSuccess: (result) => settled(result.message),
  });
  const discard = useMutation({
    mutationFn: (digest: string) =>
      unwrap(
        api.POST('/api/v1/projects/{slug}/documents/{kind}/{name}/file/discard', {
          params: { path },
          body: { digest, author: 'studio' },
        }),
      ),
    onSuccess: (result) => settled(result.message),
  });
  const data = seen.data;
  const busy = takeIn.isPending || discard.isPending;

  return (
    <Dialog title={`Change to ${edit.path}`} onClose={props.onClose} wide>
      <div className="dialog-body">
        {seen.isPending && <Loading what="the difference" />}
        {seen.error && <Failure error={seen.error} />}
        {data && (
          <>
            <Diff
              label="Difference from the saved revision"
              text={data.diff || 'No differences.'}
            />
            {!data.can_take_in && <p className="bad">It cannot be taken in as it is:</p>}
            {data.issues.length > 0 && (
              <ul aria-label="Problems in the file">
                {data.issues.map((i, n) => (
                  <li key={n}>
                    {i.line != null && !i.message.startsWith('line ') && (
                      <span className="mono muted">line {i.line} </span>
                    )}
                    {i.message}
                  </li>
                ))}
              </ul>
            )}
            <p>
              <b>Take it in</b> saves the file as a new revision, as it is written.
            </p>
            <p className={data.recovery === 'history' ? '' : 'caution'} id="discard-note">
              <b>Discard</b>{' '}
              {data.can_discard ? 'puts the saved revision back in the file.' : 'is not offered.'}{' '}
              {data.recovery_note}
            </p>
          </>
        )}
        {takeIn.error && <Failure title="Not taken in." error={takeIn.error} />}
        {discard.error && <Failure title="Not discarded." error={discard.error} />}
      </div>
      <footer>
        <button type="button" onClick={props.onClose} data-autofocus>
          Decide later
        </button>
        <span className="spacer" />
        <button
          type="button"
          className="danger"
          aria-describedby="discard-note"
          disabled={!data?.can_discard || busy}
          onClick={() => discard.mutate(data!.digest)}
        >
          {data?.can_discard && data.recovery !== 'history'
            ? 'Discard (not kept in history)'
            : 'Discard the change'}
        </button>
        <button
          type="button"
          className="primary"
          disabled={!data?.can_take_in || busy}
          onClick={() => takeIn.mutate()}
        >
          Take it in
        </button>
      </footer>
    </Dialog>
  );
}
