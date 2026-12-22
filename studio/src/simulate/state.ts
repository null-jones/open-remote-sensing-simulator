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
    return later?.job_id ?? held.job_id;
  }
  const working = jobs.find((j) => j.state === 'running' || j.state === 'starting');
  const waiting = jobs.findLast((j) => j.state === 'queued');
  return (working ?? waiting ?? jobs[0])?.job_id;
}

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

export interface Facts {
  left?: Figure;
  /** Light paths per pixel: the mean over the whole picture, and what a finished tile has. */
  paths?: { done: number; total: number };
  /** Upper estimate of the noise of the finished part, percent, and at which wavelength. */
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

/** What went wrong and what to do about it, a sentence each, in the server's words where it has
 * them. */
export function failureText(error: Job['error']): { what: string; todo: string } {
  if (!error) return { what: 'The run failed.', todo: 'Try again from Set up.' };
  if (error.code === 'worker_crashed' || error.code === 'worker_start_failed')
    return { what: 'The simulation process stopped unexpectedly.', todo: 'Try again from Set up.' };
  // The exception's class name is for the log, not for the screen.
  const said = shorten(error.message.replace(/^\w*(Error|Exception): /, ''));
  const what = said.charAt(0).toUpperCase() + said.slice(1);
  const ended = /[.!?…]$/.test(what) ? what : `${what}.`;
  const todo =
    error.exception_type === 'RunResourceError'
      ? 'Choose a smaller picture in Set up.'
      : 'Change it in Set up and try again.';
  return { what: ended, todo };
}
