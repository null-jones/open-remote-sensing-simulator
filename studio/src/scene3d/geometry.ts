// The view's frames and formulas, with no three.js objects: easy to test.
import type { Schema } from '../api/client';

export type Info = Schema<'SceneViewInfo'>;

/** Above this many lines a side, only the pixels in the middle are drawn. */
export const MOST_PIXEL_LINES = 200;
const PATCH_PIXELS = 20;

/** The edges between an image's pixels on the ground, as pairs of points. `corners` is the
 * image's footprint: top left, top right, bottom right, bottom left. Lines are placed evenly
 * between opposite edges, which is exact straight down and close at a small view angle. A large
 * image shows the 20 by 20 pixels at its centre only. */
export function pixelLines(
  corners: readonly (readonly number[])[],
  columns: number,
  rows: number,
): [number, number][] {
  const [tl, tr, br, bl] = corners as [number[], number[], number[], number[]];
  const at = (u: number, v: number): [number, number] => {
    const mix = (i: 0 | 1) =>
      (tl[i]! * (1 - u) + tr[i]! * u) * (1 - v) + (bl[i]! * (1 - u) + br[i]! * u) * v;
    return [mix(0), mix(1)];
  };
  const whole = Math.max(columns, rows) <= MOST_PIXEL_LINES;
  const span = (count: number) => {
    const shown = whole ? count : Math.min(count, PATCH_PIXELS);
    const first = Math.floor((count - shown) / 2);
    return Array.from({ length: shown + 1 }, (_, i) => (first + i) / count);
  };
  const across = span(columns);
  const down = span(rows);
  return [
    ...across.flatMap((u) => [at(u, down[0]!), at(u, down.at(-1)!)]),
    ...down.flatMap((v) => [at(across[0]!, v), at(across.at(-1)!, v)]),
  ];
}
export type ViewObject = Schema<'ViewObject'>;
export type Camera = Schema<'ViewCamera'>;
export type Vec3 = [number, number, number];

/** Scene frame (east, north, up, metres) to the GLB's (x east, y up, z south), about its origin. */
export function toWorld(enu: readonly number[], origin: readonly number[]): Vec3 {
  return [enu[0]! - origin[0]!, (enu[2] ?? 0) - origin[2]!, -(enu[1]! - origin[1]!)];
}

/** A direction (east, north, up) in the GLB's axes. */
export const direction = (enu: readonly number[]): Vec3 => [enu[0]!, enu[2]!, -enu[1]!];

export function sunDirection(zenithDeg: number, azimuthDeg: number): Vec3 {
  const zenith = (zenithDeg * Math.PI) / 180;
  const azimuth = (azimuthDeg * Math.PI) / 180;
  return direction([
    Math.sin(zenith) * Math.sin(azimuth),
    Math.sin(zenith) * Math.cos(azimuth),
    Math.cos(zenith),
  ]);
}

/** Vertical field of view of the frame camera: its image plane is at distance altitude. */
export function verticalFovDeg(camera: Camera): number {
  return (
    (2 * Math.atan((camera.rows * camera.nadir_gsd_m) / 2 / camera.altitude_m) * 180) / Math.PI
  );
}

/** The largest 1, 2 or 5 times a power of ten that is at most `limit`. */
export function niceLength(limit: number): number {
  const power = 10 ** Math.floor(Math.log10(limit));
  for (const step of [5, 2, 1]) if (step * power <= limit) return step * power;
  return power;
}

export function formatLength(metres: number): string {
  if (metres >= 1000) return `${+(metres / 1000).toPrecision(3)} km`;
  if (metres >= 1) return `${+metres.toPrecision(3)} m`;
  return `${+(metres * 100).toPrecision(3)} cm`;
}

/** Colours of the by-class and by-material views: distinct, and fixed by the sorted names. */
const PALETTE = [
  '#ffb300', '#803e75', '#ff6800', '#a6bdd7', '#c10020', '#cea262', '#817066', '#007d34',
  '#f6768e', '#00538a', '#ff7a5c', '#53377a', '#93aa00', '#59331c', '#f13a13', '#232c16',
]; // prettier-ignore

export function legend(names: readonly string[]): Map<string, string> {
  const sorted = [...new Set(names)].sort();
  return new Map(sorted.map((name, i) => [name, PALETTE[i % PALETTE.length]!]));
}

export const metres = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(1) : v.toFixed(2));

/** "15.00 m west, 10.00 m south" of the scene's origin. */
export function place(east: number, north: number): string {
  return `${metres(Math.abs(east))} m ${east < 0 ? 'west' : 'east'}, ${metres(Math.abs(north))} m ${north < 0 ? 'south' : 'north'}`;
}

/** Whether an object's only fault is being smaller than a pixel: what a coarse sensor makes of
 * small things, and no error in the scene. */
export const onlyTooSmall = (problems: readonly string[]) =>
  problems.length > 0 && problems.every((p) => p.includes('smaller than a pixel'));
