/** What the Simulate stage says, worked out from what the server says: nothing here is guessed. */
import type { Schema } from '../api/client';

type Job = Schema<'JobStatus'>;
type Live = Schema<'LiveState'>;

export type Phase = 'queued' | 'starting' | 'running' | 'stopping' | 'done' | 'stopped' | 'failed';

export const PHASE_WORDS: Record<Phase, string> = {
  queued: 'Queued',
  starting: 'Starting',
  running: 'Simulating',
  stopping: 'Stopping',
  done: 'Finished',
  stopped: 'Stopped',
  failed: 'Failed',
};

export function phaseOf(job: Job, stopAsked = false): Phase {
  if (job.state === 'succeeded') return 'done';
  if (job.state === 'failed') return 'failed';
  if (job.state === 'cancelled') return 'stopped';
  if (stopAsked || job.cancel_requested) return 'stopping';
  if (job.state === 'queued') return 'queued';
  return job.state === 'starting' ? 'starting' : 'running';
}

export const queueText = (position: number | null | undefined) =>
  !position ? '' : position === 1 ? 'next in line' : `number ${position} in line`;

/**
 * The run to show. The one in the address; else the one already shown, until a run is submitted
 * after it ended; else the one being simulated, the next in the queue, or the newest.
 * `jobs` are newest first, as the server lists them.
 */
export function chooseJob(jobs: readonly Job[], asked?: string, shown?: string) {
  if (asked) return asked;
  const held = jobs.find((j) => j.job_id === shown);
  if (held) {
    // A run that has not ended has no end for anything to come after.
    const ended = held.finished_utc ? Date.parse(held.finished_utc) : Infinity;
    const later = jobs.find((j) => Date.parse(j.submitted_utc) > ended);
    if (!later) return held.job_id;
    // Several may have been submitted since: the one at work is the one to watch.
    return (atWork(jobs) ?? later).job_id;
  }
  return (atWork(jobs) ?? jobs[0])?.job_id;
}

/** The run being simulated, else the next in the queue. */
const atWork = (jobs: readonly Job[]) =>
  jobs.find((j) => j.state === 'running' || j.state === 'starting') ??
  jobs.findLast((j) => j.state === 'queued');

export interface Figure {
  value: string;
  unit: string;
}

/** The server's estimate of the time left, rounded to what it can carry. */
export function timeLeft(seconds: number | null | undefined): Figure | undefined {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return undefined;
  if (seconds < 90) return { value: `${Math.max(1, Math.round(seconds))}`, unit: 's' };
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return { value: `${minutes}`, unit: 'min' };
  return { value: `${Math.floor(minutes / 60)} h ${minutes % 60}`, unit: 'min' };
}

/** The range the estimate gives, in the unit its upper end calls for: "15 to 75 s". */
export function timeRange(low: number, high: number): string {
  const [size, unit] = high < 90 ? [1, 's'] : high < 5400 ? [60, 'min'] : [3600, 'h'];
  const say = (s: number) =>
    unit === 'h' ? `${Math.round(s / 360) / 10}` : `${Math.max(1, Math.round(s / size))}`;
  const [a, b] = [say(low), say(high)];
  return a === b ? `about ${b} ${unit}` : `${a} to ${b} ${unit}`;
}

export interface Facts {
  left?: Figure;
  /** Light paths per pixel: the mean over the whole picture, and what a finished tile has. */
  paths?: { done: number; total: number };
  /** Estimate of the noise of the finished part, percent, and at which wavelength. */
  noise?: { percent: number; wavelength_nm: number };
}

export function factsOf(live: Live | null | undefined): Facts {
  if (!live) return {};
  const pixels = live.image_width * live.image_height;
  const done = pixels > 0 ? live.samples_done / pixels : 0;
  return {
    left: timeLeft(live.seconds_left),
    paths: done > 0 ? { done, total: live.samples_per_pixel } : undefined,
    noise: live.noise
      ? {
          percent: live.noise.relative_standard_error * 100,
          wavelength_nm: live.noise.wavelength_nm,
        }
      : undefined,
  };
}

/** The first sentence of a message, at most `limit` characters. */
export function shorten(message: string, limit = 200): string {
  let text = /^[\s\S]*?[.!?](?=\s|$)/.exec(message.trim())?.[0] ?? message.trim();
  if (text.length > limit) text = `${text.slice(0, limit).replace(/\s+\S*$/, '')}…`;
  return text;
}

export interface Failed {
  what: string;
  todo: string;
  /** The document to open, when what is missing can only be mended there. */
  mend?: Job['inputs'][number];
}

/** Codes of the server for something named that is not there: a file, a table, a spectrum. */
const MISSING = new Set(['reference_not_found', 'unknown_reference']);

const sentenceOf = (message: string) => {
  const said = shorten(message);
  const text = said.charAt(0).toUpperCase() + said.slice(1);
  return /[.!?…]$/.test(text) ? text : `${text}.`;
};

/** What went wrong and what to do about it, a sentence each, in the server's words where it has
 * them. */
export function failureText(error: Job['error'], inputs: Job['inputs'] = []): Failed {
  if (!error) return { what: 'The run failed.', todo: 'Try again from Set up.' };
  if (error.code === 'disk_full')
    return { what: 'The disk is full.', todo: 'Free some space, then try again from Set up.' };
  if (error.code === 'worker_crashed' || error.code === 'worker_start_failed')
    return { what: 'The simulation process stopped unexpectedly.', todo: 'Try again from Set up.' };
  // A document that could not be used: its first problem, and where it is (`scene:/materials`).
  const issue = error.field_errors?.find((f) => f.code);
  if (issue) {
    if (issue.code === 'missing_models')
      return { what: 'Some 3D models are not here.', todo: 'Then try again from Set up.' };
    const what = sentenceOf(issue.message);
    const kind = issue.path.split(':')[0];
    const pin = MISSING.has(issue.code!) ? inputs.find((i) => i.kind === kind) : undefined;
    if (pin) return { what, todo: `Mend it in the ${pin.kind} file.`, mend: pin };
    // Something the server itself lacks: its own message says what, and no page mends it.
    if (issue.code === 'missing_spectra') return { what, todo: 'Then try again from Set up.' };
    return { what, todo: 'Change it in Set up and try again.' };
  }
  // The exception's class name is for the log, not for the screen.
  const what = sentenceOf(error.message.replace(/^\w*(Error|Exception): /, ''));
  const todo =
    error.exception_type === 'RunResourceError'
      ? 'Choose a smaller picture in Set up.'
      : 'Change it in Set up and try again.';
  return { what, todo };
}
