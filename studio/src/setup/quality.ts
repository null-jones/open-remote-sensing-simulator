/** Quick or Full: which is chosen, what each takes, and whether a simulation can start. */
import { useQuery } from '@tanstack/react-query';
import { useState } from 'react';

import { api, unwrap } from '../api/client';
import type { Report } from '../checks/report';
import { useWork } from '../frame/useWork';

export type Quality = 'quick' | 'full';

const asked = (quality: Quality) => (quality === 'quick' ? 'preview' : 'full');

/** One rounded figure: "15 s", "4 min". */
export const span = (seconds: number) => {
  if (seconds >= 90) return `${Math.round(seconds / 60)} min`;
  return `${seconds < 10 ? Math.max(1, Math.round(seconds)) : Math.round(seconds / 5) * 5} s`;
};

/** "Quick · 15 s": the typical time, not the bounds. */
export const qualityLabel = (name: string, time?: { typical_s: number }) =>
  time ? `${name} · ${span(time.typical_s)}` : name;

export const refused = (report: Report | undefined, quality: Quality) =>
  report?.qualities[asked(quality)].can_run === false;

/** Why nothing can start, beside what the quality itself or the materials say. */
export function simulateState(
  report: Report | undefined,
  quality: Quality,
  error: boolean,
  blocked: boolean,
  /** The sun is given by its angles, not by a time. */
  angles = false,
): { off: boolean; why?: string } {
  const limit = report?.sun_limit;
  const why = error
    ? 'The documents have errors.'
    : report?.problems.some((p) => p.code === 'sun_below_horizon')
      ? 'The sun is down at this time'
      : limit
        ? angles
          ? `Zenith must be at most ${limit.max_zenith_deg}°`
          : `The sun must be at least ${90 - limit.max_zenith_deg}° high`
        : undefined;
  const off = !report || !!why || !!report.materials_problem || refused(report, quality) || blocked;
  return { off, why };
}

/** Quick until the project has its first picture; then whatever was chosen last there. What
 * cannot run is off, and the other quality is taken if that one can. */
export function useQuality(slug: string, project: string, report: Report | undefined) {
  const key = `orss.quality.${project}`;
  const hasPicture = useWork(slug).products.length > 0;
  const [chosen, setChosen] = useState<Quality>();
  const kept = localStorage.getItem(key);
  const wanted: Quality = chosen ?? (hasPicture && kept === 'full' ? 'full' : 'quick');
  const other = wanted === 'quick' ? 'full' : 'quick';
  const quality = refused(report, wanted) && !refused(report, other) ? other : wanted;
  const choose = (value: Quality) => {
    setChosen(value);
    localStorage.setItem(key, value);
  };
  return [quality, choose] as const;
}

/** The time each quality is expected to take, and the size of its pixels. */
export const useTimes = (slug: string, run: string, stamp: string) =>
  useQuery({
    queryKey: ['run-estimate', slug, run, stamp],
    placeholderData: (before) => before,
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/runs/{name}/estimate', {
          params: { path: { slug, name: run } },
        }),
      ),
  });
