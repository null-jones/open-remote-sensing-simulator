import { useMutation, useQuery } from '@tanstack/react-query';
import { useState } from 'react';

import { api, unwrap } from '../api/client';
import { Failure } from '../components/ui';
import { DataList } from '../getdata/DataList';
import { DiskUseDialog } from '../diskuse/DiskUse';
import { infoQuery } from '../lib/info';
import { Button, Dialog, IconButton, icons } from '../ui';

/** The version, the licences and, when `orss studio` started the server, Quit. */
export function About({ onQuit }: { onQuit: () => void }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <IconButton label="About ORSS" icon={<icons.InfoIcon />} onClick={() => setOpen(true)} />
      {open && <AboutDialog onClose={() => setOpen(false)} onQuit={onQuit} />}
    </>
  );
}

function AboutDialog({ onClose, onQuit }: { onClose: () => void; onQuit: () => void }) {
  const info = useQuery(infoQuery).data;
  // The jobs in the way of quitting; null if the server cannot tell, undefined if not asked.
  const [running, setRunning] = useState<number | null>();
  const quit = useMutation({
    mutationFn: (jobs: 'stop' | 'keep' | null) =>
      unwrap(api.POST('/api/v1/studio/quit', { body: { jobs } })),
    onSuccess: (result) => (result.quit ? onQuit() : setRunning(result.running_jobs)),
  });
  const failed = quit.error && <Failure error={quit.error} />;
  const [disk, setDisk] = useState(false);
  // its own window in place of this one: one question at a time
  if (disk) return <DiskUseDialog onClose={onClose} />;

  if (running !== undefined) {
    const one = running === 1;
    const title =
      running === null
        ? 'Stop any running jobs too?'
        : one
          ? 'Stop the running job too?'
          : `Stop the ${running} running jobs too?`;
    return (
      // Its own key, so that it opens anew and the focus goes to the safe answer.
      <Dialog
        key="jobs"
        title={title}
        onClose={onClose}
        actions={
          <>
            <Button data-autofocus disabled={quit.isPending} onClick={() => quit.mutate('keep')}>
              {one ? 'Keep it running' : 'Keep them running'}
            </Button>
            <Button disabled={quit.isPending} onClick={() => quit.mutate('stop')}>
              {one ? 'Stop it' : 'Stop them'}
            </Button>
          </>
        }
      >
        {failed}
      </Dialog>
    );
  }
  return (
    <Dialog
      key="about"
      title="ORSS Studio"
      onClose={onClose}
      actions={
        info?.can_quit && (
          <Button disabled={quit.isPending} onClick={() => quit.mutate(null)}>
            Quit ORSS
          </Button>
        )
      }
    >
      <div className="about">
        <p>{info && `Version ${info.orss_version}`}</p>
        <DataList />
        <p>
          <Button onClick={() => setDisk(true)}>Disk use</Button>
        </p>
        {/* written by the build (scripts/notices.py); not a page of the app */}
        <p>
          <a href="/THIRD-PARTY-NOTICES.txt" target="_blank" rel="noreferrer">
            Licences
          </a>
        </p>
        {failed}
      </div>
    </Dialog>
  );
}
