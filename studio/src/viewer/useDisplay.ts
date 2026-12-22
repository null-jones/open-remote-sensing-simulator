/** What is shown of a product: the layer, its bands and the stretch. */
import { useEffect, useMemo, useState } from 'react';

import type { Schema } from '../api/client';
import { nearestBand, presetsFor } from './math';

export type Product = Schema<'ProductDetails'>;
export type LayerInfo = Schema<'LayerInfo'>;

export interface Display {
  layer?: string;
  mode?: 'grey' | 'rgb';
  grey?: number;
  rgb?: number[];
  low: number;
  high: number;
  gamma: number;
}

function useStored<T>(key: string, initial: T) {
  const [value, setValue] = useState<T>(() => {
    try {
      return { ...initial, ...(JSON.parse(sessionStorage.getItem(key) ?? '{}') as object) };
    } catch {
      return initial;
    }
  });
  useEffect(() => sessionStorage.setItem(key, JSON.stringify(value)), [key, value]);
  return [value, setValue] as const;
}

export function useDisplay(slug: string, id: string, product: Product) {
  const [display, setDisplay] = useStored<Display>(`orss.view.${slug}.${id}`, {
    low: 2,
    high: 98,
    gamma: 1,
  });
  const set = (patch: Partial<Display>) => setDisplay((d) => ({ ...d, ...patch }));

  const images = product.layers.filter((l) => !l.is_label);
  const labels = product.layers.filter((l) => l.is_label);
  // A product of masks alone is shown as its masks.
  const masksOnly = images.length === 0;
  const layers = masksOnly ? labels : images;
  const layer = layers.find((l) => l.name === display.layer) ?? layers[0];

  const wavelengths = useMemo(() => layer?.wavelength_nm ?? [], [layer]);
  const bandCount = layer?.bands ?? 1;
  const presets = useMemo(() => presetsFor(wavelengths), [wavelengths]);
  const mode = display.mode ?? (presets.length ? 'rgb' : 'grey');
  const within = (b: number) => Math.min(bandCount - 1, Math.max(0, b));
  const grey = within(display.grey ?? (wavelengths.length ? nearestBand(wavelengths, 860) : 0));
  const rgb = (display.rgb ?? presets[0]?.bands ?? [bandCount - 1, bandCount >> 1, 0]).map(within);
  const shown = mode === 'rgb' && bandCount >= 3 ? rgb : [grey];

  return {
    display,
    set,
    layers,
    layer,
    /** Masks to lay over the image; none when the masks are the image. */
    labels: masksOnly ? [] : labels,
    masksOnly,
    wavelengths,
    bandCount,
    presets,
    mode,
    rgb,
    shown,
  };
}

export type DisplayState = ReturnType<typeof useDisplay>;
