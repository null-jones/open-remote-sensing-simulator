/** The water of a scene document, as Set up shows and changes it. */
export type Depth =
  | number
  | { type: 'constant'; depth_m: number }
  // a sloping bottom: its depth at one place; Set up changes only that
  | { type: 'slope'; depth_m: number };

export type Water = {
  preset?: string;
  content?: object | null;
  bottom: {
    depth: Depth;
    material?: string;
    zones?: { depth_m: number; material?: string; areas: unknown }[];
  };
};

/** Whether the document puts anything in the water, by its content or a preset. */
export const stuffed = ({ preset, content }: Water) =>
  Boolean(content) || (preset ?? 'pure_water') !== 'pure_water';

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
