/** The pixels and areas picked on the image, what was read there, and the value under the cursor. */
import { keepPreviousData, useQueries, useQuery } from '@tanstack/react-query';
import { useCallback, useEffect, useState } from 'react';

import { api, unwrap } from '../api/client';
import type { Rect } from './math';
import type { Curve } from './SpectrumChart';
import type { LayerInfo } from './useDisplay';
import type { Spot } from '../look/place';

/** As many pins as there are colours for them: `--series-N`, in styles.css and look.css. */
export const MAX_PINS = 8;

export const pinColor = (slot: number) => `var(--series-${slot})`;

export interface Selection extends Rect {
  slot: number;
  area: boolean;
  /** Where it was picked, when that was on another picture (look/place.ts). */
  spot?: Spot;
}

export const selectionName = (s: Selection) =>
  s.area
    ? `area ${s.slot + 1}: rows ${s.row}–${s.row + s.rows - 1}, cols ${s.col}–${s.col + s.cols - 1}`
    : `pixel ${s.slot + 1}: row ${s.row}, col ${s.col}`;

const pixelQuery = (slug: string, id: string, layer: string, row: number, col: number) => ({
  queryKey: ['pixel', slug, id, layer, row, col],
  staleTime: Infinity,
  queryFn: ({ signal }: { signal: AbortSignal }) =>
    unwrap(
      api.GET('/api/v1/projects/{slug}/products/{product_id}/layers/{layer}/pixel', {
        params: { path: { slug, product_id: id, layer }, query: { row, col } },
        signal,
      }),
    ),
});

export function useSelections(
  slug: string,
  id: string,
  layer: LayerInfo | undefined,
  initial: readonly Selection[] = [],
) {
  const [{ selections, refused }, setState] = useState<{
    selections: Selection[];
    refused: boolean;
  }>(() => ({ selections: [...initial], refused: false }));

  const select = useCallback((rect: Rect, area: boolean, add: boolean) => {
    setState(({ selections: now }) => {
      const kept = add ? now : [];
      let slot = 0;
      while (kept.some((s) => s.slot === slot)) slot += 1;
      if (slot >= MAX_PINS) return { selections: kept, refused: true };
      return { selections: [...kept, { ...rect, area, slot }], refused: false };
    });
  }, []);
  const remove = (slot: number) =>
    setState((s) => ({ selections: s.selections.filter((o) => o.slot !== slot), refused: false }));
  const clear = () => setState({ selections: [], refused: false });

  const read = useReadings(slug, id, layer, selections);
  return { selections, refused, select, remove, clear, ...read };
}

/** The curve read at each selection, from `layer`. */
export function useReadings(
  slug: string,
  id: string,
  layer: LayerInfo | undefined,
  selections: readonly Selection[],
) {
  const readings = useQueries({
    queries: selections.map((s) => ({
      queryKey: ['reading', slug, id, layer?.name, s.area, s.row, s.col, s.rows, s.cols],
      enabled: !!layer && !layer.is_label,
      staleTime: Infinity,
      queryFn: async () => {
        const path = { slug, product_id: id, layer: layer!.name };
        if (!s.area) {
          const data = await unwrap(
            api.GET('/api/v1/projects/{slug}/products/{product_id}/layers/{layer}/pixel', {
              params: { path, query: { row: s.row, col: s.col } },
            }),
          );
          return { values: data.values, std: undefined, count: undefined };
        }
        const data = await unwrap(
          api.GET('/api/v1/projects/{slug}/products/{product_id}/layers/{layer}/region', {
            params: { path, query: { row: s.row, col: s.col, rows: s.rows, cols: s.cols } },
          }),
        );
        return { values: data.mean, std: data.std, count: data.count };
      },
    })),
  });

  // Each curve carries its own pixel counts, so that a failed reading cannot shift them.
  const curves: Curve[] = selections.flatMap((s, i) => {
    const data = readings[i]?.data;
    return data
      ? [
          {
            id: String(s.slot),
            name: selectionName(s),
            color: pinColor(s.slot),
            slot: s.slot,
            ...data,
          },
        ]
      : [];
  });

  return {
    curves,
    waiting: readings.some((r) => r.isLoading),
    error: readings.find((r) => r.error)?.error,
  };
}

/** The values of `mask` at each picked pixel (not at areas: a class has no mean). */
export function useMaskAt(
  slug: string,
  id: string,
  mask: LayerInfo | undefined,
  band: number | undefined,
  selections: Selection[],
): (number | null | undefined)[] {
  const results = useQueries({
    queries: selections.map((s) => ({
      ...pixelQuery(slug, id, mask?.name ?? '', s.row, s.col),
      enabled: !!mask && !s.area,
    })),
  });
  return results.map((r) => r.data?.values[band ?? 0]);
}

/** What `layer` holds under the cursor, asked once the cursor rests for a moment. */
export function useValueAt(
  slug: string,
  id: string,
  layer: LayerInfo | undefined,
  at: { row: number; col: number } | null,
) {
  const [rest, setRest] = useState(at);
  useEffect(() => {
    const timer = setTimeout(() => setRest(at), 60);
    return () => clearTimeout(timer);
  }, [at]);
  const value = useQuery({
    ...pixelQuery(slug, id, layer?.name ?? '', rest?.row ?? 0, rest?.col ?? 0),
    enabled: !!layer && !!rest,
    gcTime: 10_000,
    placeholderData: keepPreviousData,
  });
  // Never the value of a pixel the cursor has left.
  const current = at && rest && at.row === rest.row && at.col === rest.col;
  return current && !value.isPlaceholderData ? value.data?.values : undefined;
}
