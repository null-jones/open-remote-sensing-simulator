// The view's frames and formulas, with no three.js objects: easy to test.
import type { Schema } from '../api/client';

export type Info = Schema<'SceneViewInfo'>;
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
