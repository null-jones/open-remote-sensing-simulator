import { send, failure } from '../api/client';

export interface LayerImage {
  bitmap: ImageBitmap;
  downsample: number;
  wavelengths: number[];
  stretch: [number | null, number | null][];
  /** The percentile limits were set further apart, so noise is not shown as contrast. */
  widened: boolean;
  ms: number;
}

const header = <T>(response: Response, name: string, fallback: T): T => {
  const raw = response.headers.get(name);
  return raw ? (JSON.parse(raw) as T) : fallback;
};

export async function fetchImage(url: string, signal?: AbortSignal): Promise<LayerImage> {
  const started = performance.now();
  const response = await send(url, { signal });
  if (!response.ok) throw await failure(response);
  const bitmap = await createImageBitmap(await response.blob());
  return {
    bitmap,
    downsample: header(response, 'X-Orss-Downsample', 1),
    wavelengths: header(response, 'X-Orss-Wavelengths-Nm', []),
    stretch: header(response, 'X-Orss-Stretch', []),
    widened: header(response, 'X-Orss-Widened', false),
    ms: performance.now() - started,
  };
}

export function imageUrl(
  slug: string,
  product: string,
  layer: string,
  file: 'image.png' | 'labels.png',
  query: Record<string, number | number[] | undefined>,
): string {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    for (const v of Array.isArray(value) ? value : [value])
      if (v !== undefined) params.append(key, String(v));
  }
  const at = [slug, 'products', product, 'layers', layer].map(encodeURIComponent).join('/');
  return `/api/v1/projects/${at}/${file}?${params}`;
}
