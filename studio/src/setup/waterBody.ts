/** The water of a scene document, as Set up shows and changes it. */
import type { Schema } from '../api/client';

export type Depth =
  | number
  | { type: 'constant'; depth_m: number }
  // a sloping bottom: its depth at one place; Set up changes only that
  | { type: 'slope'; depth_m: number };

export type Preset = Schema<'WaterKind'>['preset'];
export type Content = Record<string, unknown>;

export type Water = {
  preset?: Preset;
  salinity?: string | null;
  content?: Content | null;
  bottom: {
    depth: Depth;
    material?: string;
    zones?: { depth_m: number; material?: string; areas: unknown }[];
  };
};

export const restDepthM = (depth: Depth) => (typeof depth === 'number' ? depth : depth.depth_m);

/** The bottom's material where it is one everywhere; `ground` is what a bottom with none has,
 * and '' means the zones differ. */
export function bottomMaterial({ bottom }: Water, ground: string): string {
  const rest = bottom.material ?? ground;
  const same = (bottom.zones ?? []).every((z) => (z.material ?? rest) === rest);
  return same ? rest : '';
}

/** The merge patch for one depth: `zone` undefined is the rest of the bottom. A patch replaces a
 * list whole, so the zones are all written. */
export function depthPatch(water: Water, zone: number | undefined, depth_m: number) {
  if (zone === undefined) {
    // a patch merges, so a slope keeps its other fields only if it stays a slope
    const depth = water.bottom.depth;
    const type = typeof depth === 'object' && depth.type === 'slope' ? 'slope' : 'constant';
    return { water: { bottom: { depth: { type, depth_m } } } };
  }
  const zones = water.bottom.zones!.map((z, i) => (i === zone ? { ...z, depth_m } : z));
  return { water: { bottom: { zones } } };
}

/** One material for the whole bottom. */
export function materialPatch({ bottom }: Water, material: string) {
  const zones = bottom.zones?.map(({ depth_m, areas }) => ({ depth_m, areas }));
  return { water: { bottom: zones ? { material, zones } : { material } } };
}

export const summary = ({ bottom }: Water) =>
  `${[...(bottom.zones ?? []).map((z) => z.depth_m), restDepthM(bottom.depth)].join(' · ')} m`;

/** Another kind of water: the preset alone, so that what it stands for is all there is in it. */
export const kindPatch = (preset: Preset) => ({
  water: { preset, content: null, salinity: null },
});

/** One amount of the content, by its key (`cyanobacteria.chlorophyll_mg_m3` is nested). */
export function amount(key: string, value: number): Content {
  return key
    .split('.')
    .reduceRight<unknown>((inner, part) => ({ [part]: inner }), value) as Content;
}

export const amountPatch = (key: string, value: number) => ({
  water: { content: amount(key, value) },
});

/** The content of a water with one amount changed, to ask the service about before saving. */
export function contentWith({ content }: Water, key: string, value: number): Content {
  const [part, rest] = key.split('.') as [string, string | undefined];
  if (!rest) return { ...content, [part]: value };
  return { ...content, [part]: { ...(content?.[part] as Content | null), [rest]: value } };
}

/** An amount as the document has it now, which is ahead of the service's answer while a change
 * is on its way; undefined where the document leaves it to the preset. */
export function amountIn({ content }: Water, key: string): number | undefined {
  const found = key
    .split('.')
    .reduce<unknown>((at, part) => (at as Content | null | undefined)?.[part], content);
  return typeof found === 'number' ? found : undefined;
}
