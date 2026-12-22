/** The next step on Set up, until that stage has its own panel: simulate the run it shows. */
import { useQuery } from '@tanstack/react-query';

import { api, unwrap } from '../api/client';
import { useRunReport } from '../checks/report';
import { useSimulate } from '../checks/useSimulate';
import { MaterialsNotice } from '../components/MaterialsNotice';
import { Failure } from '../components/ui';
import { defaultSource } from '../lib/sources';
import { Button, icons } from '../ui';

/** The run Set up shows: the one in the address, or the one it opens with. */
export function useShownRun(slug: string, kind?: string, name?: string) {
  const documents = useQuery({
    queryKey: ['documents', slug],
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/documents', {
          params: { path: { slug }, query: { limit: 1000 } },
        }),
      ),
  });
  const all = documents.data?.documents ?? [];
  const shown = kind && name ? { kind, name } : defaultSource(all);
  if (shown?.kind !== 'run') return undefined;
  if (!all.some((d) => d.kind === 'run' && d.name === shown.name)) return undefined;
  return { name: shown.name, stamp: all.map((d) => d.current?.revision_id).join() };
}

/** Starting a preview of that run; idle while no run is shown. */
export function useSetUpRun(slug: string, run?: { name: string; stamp: string }) {
  const name = run?.name ?? '';
  const report = useRunReport(slug, name, run?.stamp ?? '', !!run);
  const simulate = useSimulate(slug, name, run?.stamp ?? '', false, !!run);
  return { ...simulate, problem: report.data?.materials_problem };
}

export function SimulateButton({ run }: { run: ReturnType<typeof useSetUpRun> }) {
  return (
    <Button kind="main" icon={<icons.PlayIcon />} disabled={run.disabled} onClick={run.start}>
      Simulate
    </Button>
  );
}

/** Why the step is refused, and the way out. */
export function Refusal({ run }: { run: ReturnType<typeof useSetUpRun> }) {
  return (
    <>
      {run.problem && <MaterialsNotice problem={run.problem} />}
      {run.error && <Failure title="Not started." error={run.error} />}
    </>
  );
}
