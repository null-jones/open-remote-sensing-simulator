/** The earlier runs: what each was, and what sets it apart from the others. */
import type { Schema } from '../api/client';

type Job = Schema<'JobStatus'>;
type Details = Schema<'ProductDetails'>;

export interface Settings {
  quick?: boolean;
  scene?: string;
  sensor?: string;
  air?: string;
  /** The time the sun was computed for, else how high it stood. */
  sun?: string;
}

interface Extra {
  /** What the run was made with, as products name it from WP-2.4e on. */
  settings?: { scene?: string; sensor?: string; air?: string };
  preview?: boolean;
  acquisition?: { time_utc?: string | null; solar_zenith_deg?: number | null };
}

const MONTHS = 'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(' ');

export function sunText(acquisition: Extra['acquisition']): string | undefined {
  const at = acquisition?.time_utc ? new Date(acquisition.time_utc) : undefined;
  if (at && !Number.isNaN(at.getTime())) {
    const two = (n: number) => String(n).padStart(2, '0');
    const day = `${at.getUTCDate()} ${MONTHS[at.getUTCMonth()]}`;
    return `${day} ${two(at.getUTCHours())}:${two(at.getUTCMinutes())} UTC`;
  }
  const zenith = acquisition?.solar_zenith_deg;
  return typeof zenith === 'number' ? `Sun ${Math.round(90 - zenith)}° high` : undefined;
}

/** From the run's own record: the documents its job was given, and what its product says. */
export function settingsOf(job: Job, details?: Details): Settings {
  const extra = (details?.provenance['extra'] ?? {}) as Extra;
  const named = (kind: string) => job.inputs.find((i) => i.kind === kind)?.name;
  return {
    quick: extra.preview,
    // A preset is no document of the job: only the product can name it.
    scene: extra.settings?.scene ?? named('scene'),
    sensor: extra.settings?.sensor ?? named('sensor'),
    air: extra.settings?.air ?? named('atmosphere'),
    sun: sunText(extra.acquisition),
  };
}

/** The line under a finished picture: scene, sensor, time, air; what is not known is left out. */
export const settingsLine = (s: Settings) =>
  [s.scene, s.sensor, s.sun, s.air].filter((text): text is string => !!text);

const APART = ['scene', 'sensor', 'air', 'sun'] as const;

/** For each run, the settings by which the listed runs differ; a quick one is always said. */
export function apart(all: readonly Settings[]): string[][] {
  const differs = APART.filter((key) => new Set(all.flatMap((s) => s[key] ?? [])).size > 1);
  return all.map((s) => [...(s.quick ? ['Quick'] : []), ...differs.flatMap((key) => s[key] ?? [])]);
}

/** When a run was started, on the reader's own clock: the time, with the date when it was not
 * today and the year when it was not this one. */
export function clockText(utc: string, now = new Date()): string {
  const at = new Date(utc);
  const two = (n: number) => String(n).padStart(2, '0');
  const time = `${two(at.getHours())}:${two(at.getMinutes())}`;
  if (at.toDateString() === now.toDateString()) return time;
  const year = at.getFullYear() === now.getFullYear() ? '' : ` ${at.getFullYear()}`;
  return `${at.getDate()} ${MONTHS[at.getMonth()]}${year} ${time}`;
}

/** The whole of it, for hover. */
export const fullDate = (utc: string) =>
  new Date(utc).toLocaleString(undefined, { dateStyle: 'full', timeStyle: 'medium' });

/** What stands in a thumbnail's place when there is no picture to show. */
export const stateWord = (job: Job) =>
  ({
    queued: 'Queued',
    starting: 'Starting',
    running: 'Simulating',
    succeeded: undefined,
    failed: 'Failed',
    cancelled: 'Stopped',
  })[job.state];
