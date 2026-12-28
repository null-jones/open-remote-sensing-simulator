/** Figures of a set, as they are said on the page. */
import { formatNumber } from '../ui';
import type { Kind } from './queries';

export type Control = Kind['controls'][number];
export type Range = { min: number; max: number };
export type Value = boolean | number | Range;

/** A share is shown in per cent; every other figure as it is kept. */
export const scaleOf = (control: Control) => (control.unit === 'fraction' ? 100 : 1);
export const unitOf = (control: Control) =>
  control.unit === 'fraction' ? '%' : control.unit === 'deg' ? '°' : (control.unit ?? '');

/** Where a control stands, in a few characters: the words of its ends where it spans them all. */
export function said(control: Control, value: Value): string {
  if (typeof value === 'boolean') return value ? 'on' : 'off';
  const scale = scaleOf(control);
  // as few digits as say it
  const n = (v: number) => String(Number((v * scale).toFixed(2)));
  const unit = unitOf(control);
  const tail = unit === '°' || unit === '%' ? unit : unit && ` ${unit}`;
  if (typeof value === 'number') return `${n(value)}${tail}`;
  if (control.ends && value.min <= control.min && value.max >= control.max)
    return control.ends.join(' to ');
  return value.min === value.max
    ? `${n(value.min)}${tail}`
    : `${n(value.min)}–${n(value.max)}${tail}`;
}

/** The merge patch of the document that sets the value at a control's JSON Pointer. */
export function patchAt(path: string, value: unknown): Record<string, unknown> {
  const parts = path.slice(1).split('/');
  return parts.reduceRight<unknown>((inner, key) => ({ [key]: inner }), value) as Record<
    string,
    unknown
  >;
}

export function valueAt(document: unknown, path: string): unknown {
  let at = document;
  for (const key of path.slice(1).split('/')) {
    if (!at || typeof at !== 'object') return undefined;
    at = (at as Record<string, unknown>)[key];
  }
  return at;
}

export function duration(seconds: number): string {
  if (seconds < 90) return `${Math.max(1, Math.round(seconds))} s`;
  if (seconds < 5400) return `${Math.round(seconds / 60)} min`;
  const hours = seconds / 3600;
  if (hours > 48) return `${Math.round(hours / 24)} days`;
  return `${hours < 9.95 ? formatNumber(hours, 1) : Math.round(hours)} h`;
}

/** "3–5 h", or one figure where both ends read the same. */
export function span(low: number, high: number): string {
  const [a, b] = [duration(low), duration(high)];
  if (a === b) return a;
  const [value, unit] = a.split(' ');
  return b.endsWith(` ${unit}`) ? `${value}–${b}` : `${a} – ${b}`;
}

export const size = (bytes: number) =>
  bytes < 1e9 ? `${Math.max(1, Math.round(bytes / 1e6))} MB` : `${(bytes / 1e9).toFixed(1)} GB`;

/** An error or warning without the sentences that send the reader to a terminal. */
export const forPage = (text: string) =>
  text
    .split(/(?<=[.;])\s+/)
    .filter((part) => !/`|\borss /.test(part))
    .join(' ');

/** A job's error as the page says it: without the name of the exception. */
export const why = (message: string) => forPage(message.replace(/^\w+(Error|Exception): /, ''));

/** The sun's height over the horizon, said the same wherever it is said. */
export const sunHigh = (zenithDeg: number) => `${Math.round(90 - zenithDeg)}° high`;
