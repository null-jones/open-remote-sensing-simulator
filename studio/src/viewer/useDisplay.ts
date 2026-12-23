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
  /** Unset: that of the quicklook where it is shown, else 1. */
  gamma?: number;
  /** Set once the person moves a contrast slider; until then a run's picture is shown as its
      quicklook.png. */
  contrast?: 'own';
}

interface Quicklook {
  bands: number[];
  radiance_white_w_m2_sr_nm: number[];
  /** The apparent reflectance shown as white. */
  white: number;
  gamma: number;
}

/** The stretch of the run's quicklook.png, where the product records it. */
export function quicklookOf(product: Product): Quicklook | undefined {
  const extra = product.provenance['extra'] as { quicklook_stretch?: Partial<Quicklook> } | null;
  const q = extra?.quicklook_stretch;
  return q?.bands && q.radiance_white_w_m2_sr_nm && q.gamma ? (q as Quicklook) : undefined;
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
  const trueColour = layer?.true_colour_bands;
  const presets = useMemo(() => presetsFor(wavelengths, trueColour), [wavelengths, trueColour]);
  const mode = display.mode ?? (presets.length ? 'rgb' : 'grey');
  const within = (b: number) => Math.min(bandCount - 1, Math.max(0, b));
  const grey = within(display.grey ?? (wavelengths.length ? nearestBand(wavelengths, 860) : 0));
  const quicklook = layer?.name === 'radiance' ? quicklookOf(product) : undefined;
  const rgb = (
    display.rgb ??
    quicklook?.bands ??
    presets[0]?.bands ?? [bandCount - 1, bandCount >> 1, 0]
  ).map(within);
  const shown = mode === 'rgb' && bandCount >= 3 ? rgb : [grey];
  const picture =
    quicklook && display.contrast !== 'own' && shown.join() === quicklook.bands.join()
      ? quicklook
      : undefined;
  const gamma = display.gamma ?? picture?.gamma ?? 1;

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
    /** Set while the image is drawn as quicklook.png is. */
    picture,
    gamma,
  };
}

export type DisplayState = ReturnType<typeof useDisplay>;
