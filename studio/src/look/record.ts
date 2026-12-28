/** The line that names what a picture was made with, from the run's own record. */
import type { Schema } from '../api/client';

interface Extra {
  settings?: {
    scene?: string;
    sensor?: string;
    air?: string;
    typed_materials?: string[];
    typed_classes?: Record<string, string[]>;
  };
  acquisition?: {
    time_utc?: string | null;
    solar_zenith_deg?: number | null;
    view_zenith_deg?: number | null;
    view_azimuth_deg?: number | null;
    sensor_altitude_m?: number | null;
    scene_centre_offset_m?: number[] | null;
    image_top_azimuth_deg?: number | null;
  };
  camera?: { nadir_gsd_m?: number | null };
  labels?: { abundance?: string[] };
  assets?: {
    title?: string;
    author?: string;
    licence?: string;
    licence_url?: string;
    source_url?: string;
  }[];
  scene_data?: {
    source?: string;
    attribution?: string;
    licence?: string;
    licence_url?: string;
  } | null;
}

export const extraOf = (product: Schema<'ProductDetails'>): Extra =>
  (product.provenance['extra'] ?? {}) as Extra;

const MONTHS = 'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(' ');

/** The time the sun was computed for, else how high the sun stood. */
export function whenText(acquisition: Extra['acquisition']): string | undefined {
  const at = acquisition?.time_utc ? new Date(acquisition.time_utc) : undefined;
  if (at && !Number.isNaN(at.getTime())) {
    const two = (n: number) => String(n).padStart(2, '0');
    const day = `${at.getUTCDate()} ${MONTHS[at.getUTCMonth()]} ${at.getUTCFullYear()}`;
    return `${day} ${two(at.getUTCHours())}:${two(at.getUTCMinutes())} UTC`;
  }
  const zenith = acquisition?.solar_zenith_deg;
  return typeof zenith === 'number' && Number.isFinite(zenith)
    ? `Sun ${Math.round(90 - zenith)}° high`
    : undefined;
}

/** Scene, sensor, time, air; what a product does not say is left out. Products written before the
    names were recorded name the documents their job was given. */
export function settingsOf(
  product: Schema<'ProductDetails'>,
  inputs: readonly { kind: string; name: string }[] = [],
): string[] {
  const { settings, acquisition } = extraOf(product);
  const named = (kind: string) => inputs.find((i) => i.kind === kind)?.name;
  return [
    settings?.scene ?? named('scene'),
    settings?.sensor ?? named('sensor'),
    whenText(acquisition),
    settings?.air ?? named('atmosphere'),
  ].filter((text): text is string => typeof text === 'string' && !!text);
}

export interface Credit {
  title: string;
  author: string;
  licence: string;
  licenceUrl?: string;
  source?: string;
}

/** Records come from files: whatever is not as it should be is left out, not fatal. */
const record = (value: unknown): Record<string, unknown> | undefined =>
  value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : undefined;
const text = (value: unknown) => (typeof value === 'string' ? value : undefined);

/** The map data a scene was made from, then each model from the asset library. */
export function creditsOf(product: Schema<'ProductDetails'>): Credit[] {
  const extra = extraOf(product) as Record<string, unknown>;
  const data = record(extra['scene_data']);
  const assets = Array.isArray(extra['assets']) ? extra['assets'] : [];
  return [
    ...(data
      ? [
          {
            title: text(data['source']) ?? 'Map data',
            author: text(data['attribution']) ?? '',
            licence: text(data['licence']) ?? '',
            licenceUrl: text(data['licence_url']),
          },
        ]
      : []),
    ...assets.flatMap((item) => {
      const a = record(item);
      return a
        ? [
            {
              title: text(a['title']) ?? 'Model',
              author: text(a['author']) ?? '',
              licence: text(a['licence']) ?? '',
              licenceUrl: text(a['licence_url']),
              source: text(a['source_url']),
            },
          ]
        : [];
    }),
  ];
}
