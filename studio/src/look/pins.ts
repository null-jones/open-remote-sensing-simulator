/** The pixels picked to begin with, and what is known of each picked pixel. */
import { useQueries, useQuery } from '@tanstack/react-query';
import { useEffect, useRef } from 'react';

import { api, unwrap } from '../api/client';
import type { Selection, useSelections } from '../viewer/useSelections';
import { flatLevel } from './names';

/** Three pixels on clearly different materials, chosen by the service from the run's labels. */
export function useStartPins(
  slug: string,
  id: string,
  picked: ReturnType<typeof useSelections>,
  /** The person has chosen already, on another picture of the same ground. */
  settled = false,
) {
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
  const done = useRef(settled);
  const { select, selections } = picked;
  useEffect(() => {
    // Someone who has picked, even if they have cleared since, keeps what they did.
    if (selections.length) done.current = true;
    if (done.current || !picks.data) return;
    done.current = true;
    for (const p of picks.data.picks)
      select({ row: p.row, col: p.col, rows: 1, cols: 1 }, false, true);
  }, [picks.data, select, selections.length]);
  return { data: picks.data, finding: picks.isLoading };
}

/** Of a pixel or area, above this much typed-in spectrum its values are marked as estimates. */
const TYPED_LIMIT = 0.05;

/** The typed-in materials of each selection where they make up enough of it, else none. */
export function useTyped(slug: string, id: string, selections: Selection[]): (readonly string[])[] {
  const results = useQueries({
    queries: selections.map((s) => ({
      queryKey: ['typed', slug, id, s.row, s.col, s.rows, s.cols],
      staleTime: Infinity,
      queryFn: () =>
        unwrap(
          api.GET('/api/v1/projects/{slug}/products/{product_id}/typed', {
            params: {
              path: { slug, product_id: id },
              query: { row: s.row, col: s.col, rows: s.rows, cols: s.cols },
            },
          }),
        ),
    })),
  });
  return results.map((r) => ((r.data?.share ?? 0) > TYPED_LIMIT ? r.data!.materials : []));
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
  /** The water's depth straight under the pixel, metres; absent outside water. */
  depth_m?: number;
  /** The reflectance, where it is the same in every band. */
  level?: number;
}

/** Below this, a material is not worth naming. */
const TRACE = 0.05;

type Values = readonly (number | null)[] | undefined;

/** What one pixel's readings say of it. */
export function factsOf(
  read: {
    label?: Values;
    abundance?: Values;
    shadow?: Values;
    reflectance?: Values;
    depth?: Values;
  },
  mixes: readonly string[],
  names: Record<string, string>,
): PinFacts {
  const shares = (read.abundance ?? [])
    .map((share, k) => ({ material: mixes[k] ?? String(k), share: share ?? 0 }))
    .filter((m) => m.share >= TRACE)
    .sort((a, b) => b.share - a.share)
    .slice(0, 2);
  const value = read.label?.[0];
  return {
    shares,
    material:
      shares[0]?.material ??
      (value === null || value === undefined ? undefined : names[String(value)]),
    shadow: read.shadow?.[0] ?? undefined,
    level: flatLevel(read.reflectance),
    depth_m: read.depth?.[0] ?? undefined,
  };
}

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
    has('water_depth') ? 'water_depth' : undefined,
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
    const [label, abundance, shadow, reflectance, depth] = wanted.map(
      (_, k) => results[i * wanted.length + k]?.data?.values,
    );
    return factsOf({ label, abundance, shadow, reflectance, depth }, mixes ?? [], names);
  });
}
