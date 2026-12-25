/** The box on the plan of a map, metres east and north of the plan's origin. Its limits are the
 * server's (`MapPlan`); this only keeps a hand on the mouse or the keys inside them. */

export type Box = { east: number; north: number; width: number; height: number };

export type Limits = {
  /** West, south, east, north: a box's middle stays within it. */
  data: readonly number[];
  min: number;
  max: number;
};

const within = (value: number, low: number, high: number) =>
  Math.min(high, Math.max(low, Math.round(value)));

export function clampBox(box: Box, { data, min, max }: Limits): Box {
  return {
    east: within(box.east, Math.floor(data[0]!), Math.ceil(data[2]!)),
    north: within(box.north, Math.floor(data[1]!), Math.ceil(data[3]!)),
    width: within(box.width, min, max),
    height: within(box.height, min, max),
  };
}

/** A corner (`sx`, `sy` are -1 or 1) dragged to a point; the opposite corner stays. */
export function cornerTo(
  box: Box,
  [sx, sy]: readonly [number, number],
  [x, y]: readonly [number, number],
  limits: Limits,
): Box {
  const fixedX = box.east - (sx * box.width) / 2;
  const fixedY = box.north - (sy * box.height) / 2;
  const width = within(sx * (x - fixedX), limits.min, limits.max);
  const height = within(sy * (y - fixedY), limits.min, limits.max);
  return clampBox(
    { east: fixedX + (sx * width) / 2, north: fixedY + (sy * height) / 2, width, height },
    limits,
  );
}

export const STEP_M = 10;
export const LONG_STEP_M = 50;

/** What a key does to the box; nothing for a key that is not the box's. */
export function keyed(box: Box, key: string, shift: boolean, limits: Limits): Box | undefined {
  const by = shift ? LONG_STEP_M : STEP_M;
  const move: Record<string, [number, number]> = {
    ArrowLeft: [-by, 0],
    ArrowRight: [by, 0],
    ArrowUp: [0, by],
    ArrowDown: [0, -by],
  };
  const grow = { '+': by, '=': by, '-': -by, _: -by }[key];
  if (grow !== undefined)
    return clampBox({ ...box, width: box.width + grow, height: box.height + grow }, limits);
  const step = move[key];
  return step && clampBox({ ...box, east: box.east + step[0], north: box.north + step[1] }, limits);
}

const side = (value: number, positive: string, negative: string) =>
  `${Math.abs(Math.round(value))} m ${value < 0 ? negative : positive}`;

/** The box and what is in it, as a sentence to be read aloud. */
export function spoken(
  box: Box,
  found: { buildings: number; road_km: number; trees: number } | undefined,
): string {
  const place =
    `Box ${Math.round(box.width)} by ${Math.round(box.height)} m, ` +
    `${side(box.east, 'east', 'west')}, ${side(box.north, 'north', 'south')} of the middle`;
  if (!found) return `${place}.`;
  return (
    `${place}: ${found.buildings} buildings, ${found.road_km} km of road, ` +
    `${found.trees} trees.`
  );
}
