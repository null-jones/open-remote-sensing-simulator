/** The pixels picked to begin with, and what is known of each picked pixel. */
import { useQueries, useQuery } from '@tanstack/react-query';
import { useEffect, useRef } from 'react';

import { api, unwrap } from '../api/client';
import type { Selection, useSelections } from '../viewer/useSelections';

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

export interface PinFacts {
  material?: string;
  /** Of the pixel, 0 to 1. */
  share?: number;
  shadow?: number;
}

const largest = (values: (number | null)[]) =>
  values.reduce<number>((best, v, i) => ((v ?? 0) > (values[best] ?? 0) ? i : best), 0);

export function usePinFacts(
  slug: string,
  id: string,
  layers: readonly { name: string }[],
  labelLayer: string | null | undefined,
  names: Record<string, string>,
  selections: Selection[],
): PinFacts[] {
  const has = (name: string) => layers.some((l) => l.name === name);
  const wanted = [
    labelLayer,
    has('abundance') ? 'abundance' : undefined,
    has('shadow_fraction') ? 'shadow_fraction' : undefined,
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
    const [label, abundance, shadow] = [0, 1, 2].map((k) => results[i * 3 + k]?.data?.values);
    const cube = labelLayer === 'abundance';
    const value = label && (cube ? largest(label) : label[0]);
    const material = value === null || value === undefined ? undefined : names[String(value)];
    return {
      material,
      share: abundance ? (abundance[largest(abundance)] ?? undefined) : undefined,
      shadow: shadow?.[0] ?? undefined,
    };
  });
}
