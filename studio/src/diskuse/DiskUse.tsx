/** What runs, exports and data sets take on disk, largest first, and removing one. */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';

import { api, unwrap, type Schema } from '../api/client';
import { Failure, Loading } from '../components/ui';
import { size } from '../datasets/format';
import { Button, Dialog, IconButton } from '../ui';
import './diskuse.css';

type Item = Schema<'DiskItem'>;

const KINDS = { run: 'Run', export: 'Export', dataset: 'Data set', cache: 'Images' } as const;

const BIN = (
  <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
    <path
      d="M3 4.5h10M6.5 4V2.5h3V4M4.5 4.5l.7 9h5.6l.7-9"
      stroke="currentColor"
      strokeWidth="1.3"
      strokeLinecap="round"
    />
  </svg>
);

const keyOf = (i: Item) => `${i.project}/${i.kind}/${i.name}`;

export function DiskUseDialog({ onClose }: { onClose: () => void }) {
  const client = useQueryClient();
  const [asked, setAsked] = useState<string>();
  const used = useQuery({
    queryKey: ['disk-use'],
    queryFn: () => unwrap(api.GET('/api/v1/disk-use')),
    staleTime: 0,
  });
  const remove = useMutation({
    mutationFn: (item: Item) =>
      unwrap(
        api.DELETE('/api/v1/projects/{slug}/disk-use/{kind}/{name}', {
          params: { path: { slug: item.project, kind: item.kind, name: item.name } },
        }),
      ),
    // what was listed, and everything that showed it
    onSettled: () => client.invalidateQueries(),
    onSuccess: () => setAsked(undefined),
  });
  return (
    <Dialog title="Disk use" onClose={onClose}>
      <div className="disk-use">
        {used.error && <Failure error={used.error} retry={() => void used.refetch()} />}
        {!used.data && !used.error && <Loading what="sizes" />}
        {used.data && (
          <>
            <p className="ui-label">
              {size(used.data.total_bytes)} used · {size(used.data.free_bytes)} free
            </p>
            {remove.error && <Failure error={remove.error} />}
            {used.data.items.length === 0 && <p>Nothing made yet.</p>}
            <ul aria-label="Disk use">
              {used.data.items.map((item) => (
                <li key={keyOf(item)} aria-label={`${KINDS[item.kind]} ${item.title}`}>
                  {asked === keyOf(item) ? (
                    <div className="disk-ask">
                      <span role="alert">
                        <span className="disk-title">{item.title}</span>
                        {item.holds}: {size(item.bytes)}. Deleted for good.
                      </span>
                      <Button autoFocus onClick={() => setAsked(undefined)}>
                        Keep
                      </Button>
                      <Button disabled={remove.isPending} onClick={() => remove.mutate(item)}>
                        Delete
                      </Button>
                    </div>
                  ) : (
                    <>
                      <span className="disk-what">
                        <span className="disk-title">{item.title}</span>
                        <span className="ui-label">
                          {KINDS[item.kind]} · {item.project}
                          {item.busy && ' · in use'}
                        </span>
                      </span>
                      <span>{size(item.bytes)}</span>
                      <IconButton
                        label={`Delete ${KINDS[item.kind].toLowerCase()} ${item.title}`}
                        icon={BIN}
                        disabled={item.busy}
                        onClick={() => {
                          remove.reset();
                          setAsked(keyOf(item));
                        }}
                      />
                    </>
                  )}
                </li>
              ))}
            </ul>
            {used.data.more > 0 && <p className="ui-label">and {used.data.more} smaller</p>}
          </>
        )}
      </div>
    </Dialog>
  );
}
