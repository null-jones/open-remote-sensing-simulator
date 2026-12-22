/** How far the work of a project is, from what the server says: nothing here is guessed. */
import type { Schema } from '../api/client';
import { projectHref } from '../components/ui';
import { jobOf, jobTitle } from '../lib/jobs';

type Job = Schema<'JobStatus'>;
type Product = Schema<'ProductSummary'>;
type Document = Schema<'DocumentSummary'>;
type Pin = Job['inputs'][number];
type History = Schema<'HistoryResult'>;

export const ACTIVE = new Set(['queued', 'starting', 'running']);

export interface Work {
  hasRun: boolean;
  /** The job whose figure is shown: see `shownJob`. */
  running?: Job;
  /** The newest job ended badly, and nothing newer is running or done. */
  failed: boolean;
  /** There is an image to look at. */
  hasImage: boolean;
  /** The pinned documents of the newest picture that have a newer revision, or are gone. */
  moved: { pin: Pin; now?: string }[];
  /** A picture whose job is older than the jobs listed: its settings are not known. */
  lost: boolean;
}

/**
 * The job the rail speaks of while several have not ended: one that runs before one that only
 * starts or waits, and of those the oldest, so that the figure does not jump back when another
 * is started. `jobs` are newest first, as the server lists them.
 */
export function shownJob(jobs: readonly Job[]): Job | undefined {
  const oldestFirst = [...jobs].reverse();
  for (const state of ['running', 'starting', 'queued']) {
    const found = oldestFirst.find((j) => j.state === state);
    if (found) return found;
  }
  return undefined;
}

export function stateOfWork(
  jobs: readonly Job[],
  products: readonly Product[],
  documents: readonly Document[] | undefined,
  moreJobs = false,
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
    running: shownJob(jobs),
    failed: jobs[0]?.state === 'failed',
    hasImage: usable.length > 0,
    moved,
    lost: !made && moreJobs && usable.length > 0,
  };
}

/** How many pages of a document's history are read, at most, to find one revision. */
export const HISTORY_PAGES = 6;

/** What a revision said (its content hash), or null if it is not in the newest pages. */
export async function hashAt(
  revision: string,
  page: (cursor: string | undefined) => Promise<History>,
): Promise<string | null> {
  let cursor: string | undefined;
  for (let i = 0; i < HISTORY_PAGES; i += 1) {
    const history = await page(cursor);
    const found = history.revisions.find((r) => r.revision_id === revision);
    if (found) return found.content_hash;
    if (!history.next_cursor) break;
    cursor = history.next_cursor;
  }
  return null;
}

/**
 * Whether the documents say something else than when the newest picture was made; undefined
 * when that is not known. `then[i]` is what the pinned revision of `moved[i]` said: undefined
 * while asked for, null if not found. A document that is gone has changed.
 */
export function changedSince(
  work: Pick<Work, 'moved' | 'lost'>,
  then: readonly (string | null | undefined)[],
): boolean | undefined {
  let unknown = work.lost;
  for (const [i, { now }] of work.moved.entries()) {
    if (now === undefined) return true;
    if (typeof then[i] !== 'string') unknown = true;
    else if (then[i] !== now) return true;
  }
  return unknown ? undefined : false;
}

/** What the rail shows and reads out, apart from names and icons. */
export function railStates(work: Work & { changed: boolean | undefined }) {
  const running = work.running;
  const percent = running && Math.round(running.progress.fraction * 100);
  // Until there is a figure, a word: "0 %" for long looks stuck.
  const early = !running ? undefined : running.queue_position ? 'queued' : !percent && 'starting';
  return {
    setup: {
      mark: work.changed ? 'changed' : undefined,
      says: work.changed
        ? 'changed since the last picture'
        : work.changed === false && work.hasRun
          ? 'done'
          : undefined,
    },
    simulate: {
      reached: work.hasRun ? 1 : 0,
      mark: running ? early || `${percent} %` : work.failed ? 'failed' : undefined,
      calm: !!running,
      says: running
        ? early === 'queued'
          ? 'waiting in the queue'
          : early || `running, ${percent} %`
        : work.failed
          ? 'the last run failed'
          : work.hasImage
            ? 'done'
            : undefined,
    },
    look: {
      reached: running ? running.progress.fraction : work.hasImage ? 1 : 0,
      says: work.hasImage ? 'has an image' : undefined,
    },
  };
}

/**
 * The job that has just finished or failed, comparing two listings: it was under way before, or
 * it is newer than all of them. A failure is named before a success.
 */
export function endedSince(before: readonly Job[], jobs: readonly Job[]): Job | undefined {
  const was = new Map(before.map((j) => [j.job_id, j.state]));
  const newest = before[0]?.submitted_utc ?? '';
  const ended = jobs.filter((job) => {
    if (job.state !== 'succeeded' && job.state !== 'failed') return false;
    const state = was.get(job.job_id);
    return state === undefined ? job.submitted_utc > newest : ACTIVE.has(state);
  });
  return ended.find((j) => j.state === 'failed') ?? ended[0];
}

export const news = (job: Job) =>
  `${jobTitle(job)}: ${job.state === 'failed' ? 'failed' : 'finished'}`;

/** Where an earlier run leads: to its picture if it has one, else to the run. */
export function runHref(slug: string, job: Job, products: readonly Product[]) {
  const image = job.state === 'succeeded' && products.find((p) => jobOf([job], p.path));
  return image
    ? projectHref(slug, 'images', image.product_id)
    : projectHref(slug, 'runs', job.job_id);
}
