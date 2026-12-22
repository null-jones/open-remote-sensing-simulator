/** How far the work of a project is, from what the server says: nothing here is guessed. */
import type { Schema } from '../api/client';
import { jobOf } from '../lib/jobs';

type Job = Schema<'JobStatus'>;
type Product = Schema<'ProductSummary'>;
type Document = Schema<'DocumentSummary'>;
type Pin = Job['inputs'][number];

export const ACTIVE = new Set(['queued', 'starting', 'running']);

export interface Work {
  hasRun: boolean;
  /** The newest job that has not ended. */
  running?: Job;
  /** The newest job ended badly, and nothing newer is running or done. */
  failed: boolean;
  /** There is an image to look at. */
  hasImage: boolean;
  /** The pinned documents of the newest picture that have a newer revision, or are gone. */
  moved: { pin: Pin; now?: string }[];
}

export function stateOfWork(
  jobs: readonly Job[],
  products: readonly Product[],
  documents: readonly Document[] | undefined,
): Work {
  const usable = products.filter((p) => !p.problem);
  // Jobs are listed newest first.
  const made = jobs.find(
    (job) => job.state === 'succeeded' && usable.some((p) => jobOf([job], p.path)),
  );
  const moved =
    !made || !documents
      ? []
      : made.inputs.flatMap((pin) => {
          const now = documents.find((d) => d.kind === pin.kind && d.name === pin.name)?.current;
          return now?.revision_id === pin.revision_id ? [] : [{ pin, now: now?.content_hash }];
        });
  return {
    hasRun: !!documents?.some((d) => d.kind === 'run'),
    running: jobs.find((j) => ACTIVE.has(j.state)),
    failed: jobs[0]?.state === 'failed',
    hasImage: usable.length > 0,
    moved,
  };
}
