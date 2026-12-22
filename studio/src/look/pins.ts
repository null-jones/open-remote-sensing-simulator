/** The pixels picked to begin with, and what is known of each picked pixel. */
import { useQueries, useQuery } from '@tanstack/react-query';
import { useEffect, useRef } from 'react';

import { api, unwrap } from '../api/client';
import type { Selection, useSelections } from '../viewer/useSelections';
import { flatLevel } from './names';

/** Three pixels on clearly different materials, chosen by the service from the run's labels. */
export function useStartPins(slug: string, id: string, picked: ReturnType<typeof useSelections>) {
  const picks = useQuery({
    queryKey: ['picks', slug, id],
    staleTime: Infinity,
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/products/{product_id}/picks', {
          params: { path: { slug, product_id: id } },
        }),
      ),
  });
  const done = useRef(false);
  const { select, selections } = picked;
  useEffect(() => {
    if (done.current || !picks.data) return;
    done.current = true;
    // Someone who has already picked keeps their own.
    if (selections.length) return;
    for (const p of picks.data.picks)
      select({ row: p.row, col: p.col, rows: 1, cols: 1 }, false, true);
  }, [picks.data, select, selections.length]);
  return picks.data;
}

export interface Share {
  material: string;
  /** Of the pixel, 0 to 1. */
  share: number;
}

export interface PinFacts {
  /** The pixel's materials with the largest shares, at most two, largest first. */
  shares: Share[];
  /** The label at the pixel, where the product does not say how it is mixed. */
  material?: string;
  shadow?: number;
  /** The reflectance, where it is the same in every band. */
  level?: number;
}

/** Below this, a material is not worth naming. */
const TRACE = 0.05;

export function usePinFacts(
  slug: string,
  id: string,
  layers: readonly { name: string }[],
  labelLayer: string | null | undefined,
  names: Record<string, string>,
  mixes: readonly string[] | undefined,
  selections: Selection[],
): PinFacts[] {
  const has = (name: string) => layers.some((l) => l.name === name);
  const wanted = [
    labelLayer === 'abundance' ? undefined : labelLayer,
    has('abundance') && mixes ? 'abundance' : undefined,
    has('shadow_fraction') ? 'shadow_fraction' : undefined,
    has('surface_reflectance') ? 'surface_reflectance' : undefined,
  ];
  const results = useQueries({
    queries: selections.flatMap((s) =>
      wanted.map((layer) => ({
        queryKey: ['pixel', slug, id, layer, s.row, s.col],
        enabled: !!layer && !s.area,
        staleTime: Infinity,
        queryFn: () =>
          unwrap(
            api.GET('/api/v1/projects/{slug}/products/{product_id}/layers/{layer}/pixel', {
              params: {
                path: { slug, product_id: id, layer: layer! },
                query: { row: s.row, col: s.col },
              },
            }),
          ),
      })),
    ),
  });
  return selections.map((_, i) => {
    const [label, abundance, shadow, reflectance] = wanted.map(
      (_, k) => results[i * wanted.length + k]?.data?.values,
    );
    const shares = (abundance ?? [])
      .map((share, k) => ({ material: mixes![k] ?? String(k), share: share ?? 0 }))
      .filter((m) => m.share >= TRACE)
      .sort((a, b) => b.share - a.share)
      .slice(0, 2);
    const value = label?.[0];
    return {
      shares,
      material:
        shares[0]?.material ??
        (value === null || value === undefined ? undefined : names[String(value)]),
      shadow: shadow?.[0] ?? undefined,
      level: flatLevel(reflectance),
    };
  });
}
