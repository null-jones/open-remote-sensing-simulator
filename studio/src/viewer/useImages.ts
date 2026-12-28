/** Loading of the picture, the label overlay and the legend. */
import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { useEffect, useState } from 'react';

import { api, unwrap } from '../api/client';
import { fetchImage, imageUrl } from './layers';
import type { DisplayState, Product } from './useDisplay';

const PREVIEW = 768;
const MAX_IMAGE = 8192;

function useSettled<T>(value: T, ms: number): T {
  const [out, setOut] = useState(value);
  const text = JSON.stringify(value);
  useEffect(() => {
    const timer = setTimeout(() => setOut(JSON.parse(text) as T), ms);
    return () => clearTimeout(timer);
  }, [text, ms]);
  return out;
}

export function useImages(
  slug: string,
  id: string,
  product: Product,
  state: DisplayState,
  overlayName: string,
  labelBand: number,
  /** Limits of another picture to draw with; `null` while they are not known yet. */
  fixed?: { lo: number[]; hi: number[] } | null,
) {
  const { display, layer, shown, masksOnly, picture: quicklook, gamma } = state;
  // Percentiles are sent only when the person set them: the server widens nothing they chose.
  const own = display.contrast === 'own';
  const full = Math.min(MAX_IMAGE, Math.max(product.rows, product.cols));
  // The mask whose colours and classes are needed: the overlay, or the picture itself.
  const mask = masksOnly ? layer : state.labels.find((l) => l.name === overlayName);
  const maskBand = mask && mask.shape.length === 3 ? labelBand : undefined;

  const query = useSettled(
    layer && !masksOnly && fixed !== null
      ? {
          layer: layer.name,
          band: layer.bands ? shown : undefined,
          p_low: own && !fixed ? display.low : undefined,
          p_high: own && !fixed ? display.high : undefined,
          gamma,
          lo: fixed?.lo ?? quicklook?.radiance_white_w_m2_sr_nm.map(() => 0),
          hi: fixed?.hi ?? quicklook?.radiance_white_w_m2_sr_nm,
        }
      : null,
    180,
  );
  const url = (maxDim: number) =>
    imageUrl(slug, id, query!.layer, 'image.png', {
      band: query!.band,
      p_low: query!.p_low,
      p_high: query!.p_high,
      gamma: query!.gamma,
      lo: query!.lo,
      hi: query!.hi,
      max_dim: maxDim,
    });
  const imageOptions = (maxDim: number, enabled: boolean) => ({
    queryKey: ['image', query && url(maxDim)],
    enabled: !!query && enabled,
    queryFn: ({ signal }: { signal: AbortSignal }) => fetchImage(url(maxDim), signal),
    staleTime: Infinity,
    gcTime: 30_000,
    placeholderData: keepPreviousData,
  });
  // A large image is shown small first, then at full resolution.
  const large = full > PREVIEW * 2;
  const preview = useQuery(imageOptions(PREVIEW, large));
  const sharp = useQuery(imageOptions(full, true));

  const colouredMask = useQuery({
    queryKey: ['labels', slug, id, mask?.name, maskBand],
    enabled: !!mask,
    staleTime: Infinity,
    queryFn: ({ signal }) =>
      fetchImage(
        imageUrl(slug, id, mask!.name, 'labels.png', { band: maskBand, max_dim: full }),
        signal,
      ),
  });
  const legend = useQuery({
    queryKey: ['legend', slug, id, mask?.name, maskBand],
    enabled: !!mask,
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/products/{product_id}/layers/{layer}/legend', {
          params: {
            path: { slug, product_id: id, layer: mask!.name },
            query: { band: maskBand },
          },
        }),
      ),
  });

  const sharpCurrent = sharp.data && !sharp.isPlaceholderData ? sharp.data : undefined;
  const previewCurrent =
    large && preview.data && !preview.isPlaceholderData ? preview.data : undefined;
  const picture = masksOnly
    ? colouredMask.data
    : (sharpCurrent ?? previewCurrent ?? sharp.data ?? preview.data);
  const main = masksOnly ? colouredMask : sharp;

  return {
    picture,
    overlay: !masksOnly && mask ? colouredMask.data : undefined,
    overlayError: masksOnly ? null : colouredMask.error,
    sharp: masksOnly ? undefined : sharpCurrent,
    busy: masksOnly ? colouredMask.isPending : !sharpCurrent && !sharp.error,
    sharpening: !!previewCurrent,
    error: main.error,
    retry: () => void main.refetch(),
    mask,
    maskBand,
    legend,
  };
}

export type ImagesState = ReturnType<typeof useImages>;
