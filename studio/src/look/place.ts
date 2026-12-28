/** Where a picture's pixels are, so that a pixel, and the part in view, can go to another. */
import type { Schema } from '../api/client';
import type { Rect, Size, View } from '../viewer/math';
import type { Selection } from '../viewer/useSelections';
import { extraOf } from './record';

/** Positions that two places with the same `key` share: metres on the ground, or pixels. */
export interface Place {
  key: string;
  /** Point `col`, `row` of the picture (a pixel's centre is at half units) as a position. */
  toShared: (col: number, row: number) => [number, number];
  toPixel: (x: number, y: number) => [number, number];
  /** Length of one pixel, in the units of the positions. */
  perPx: number;
  rows: number;
  cols: number;
  /** The scene's title, where the run recorded it. */
  scene: string;
}

/** What a run recorded of where its camera was, as a key; nothing where any of it is missing, as
 * two pictures that leave something out cannot be said to see the same. */
function viewKey(product: Schema<'ProductDetails'>): string | undefined {
  const { settings, acquisition, camera } = extraOf(product);
  const offset = acquisition?.scene_centre_offset_m;
  const values = [
    camera?.nadir_gsd_m,
    acquisition?.view_zenith_deg,
    acquisition?.view_azimuth_deg,
    acquisition?.sensor_altitude_m,
    offset?.[0],
    offset?.[1],
    // recorded only where a run turns the picture
    acquisition?.image_top_azimuth_deg ?? 0,
  ];
  if (!settings?.scene || !settings.sensor) return undefined;
  if (!values.every((v) => typeof v === 'number' && Number.isFinite(v))) return undefined;
  return [settings.scene, settings.sensor, ...values.map((v) => v!.toPrecision(7))].join('|');
}

export function placeOf(product: Schema<'ProductDetails'>): Place {
  const settings = extraOf(product).settings;
  const scene = settings?.scene ?? '';
  const { rows, cols, ground } = product;
  if (ground) {
    const [x0, a, b, y0, d, e] = ground.transform;
    const det = a! * e! - b! * d!;
    if (det !== 0)
      return {
        key: `${scene}|${ground.crs}`,
        toShared: (u, v) => [x0! + a! * u + b! * v, y0! + d! * u + e! * v],
        toPixel: (x, y) => [
          (e! * (x - x0!) - b! * (y - y0!)) / det,
          (a! * (y - y0!) - d! * (x - x0!)) / det,
        ],
        perPx: Math.sqrt(Math.abs(det)),
        rows,
        cols,
        scene,
      };
  }
  // Where the ground is not known, only a picture from the same place with the same camera
  // shares positions.
  const view = viewKey(product);
  return {
    key: view ? `${view}|${rows}x${cols}` : `product|${product.product_id}`,
    toShared: (u, v) => [u, v],
    toPixel: (x, y) => [x, y],
    perPx: 1,
    rows,
    cols,
    scene,
  };
}

/** A picked pixel or area as positions: the centres of its first and last pixel. */
export interface Spot {
  slot: number;
  area: boolean;
  from: [number, number];
  to: [number, number];
}

export const spotOf = (s: Selection, place: Place): Spot =>
  s.spot ?? {
    slot: s.slot,
    area: s.area,
    from: place.toShared(s.col + 0.5, s.row + 0.5),
    to: place.toShared(s.col + s.cols - 0.5, s.row + s.rows - 0.5),
  };

/** The pixels of `place` at a spot, or nothing where it lies outside the picture. */
export function selectionAt(spot: Spot, place: Place): Selection | undefined {
  const a = place.toPixel(...spot.from);
  const b = place.toPixel(...spot.to);
  const inRange = (v: number, n: number) => Math.min(n - 1, Math.max(0, Math.floor(v)));
  const outside = (p: [number, number]) =>
    p[0] < 0 || p[1] < 0 || p[0] >= place.cols || p[1] >= place.rows;
  if (!spot.area) {
    if (outside(a)) return undefined;
    const rect: Rect = { row: Math.floor(a[1]), col: Math.floor(a[0]), rows: 1, cols: 1 };
    return { ...rect, slot: spot.slot, area: false, spot };
  }
  if (outside(a) && outside(b)) return undefined;
  const col = inRange(Math.min(a[0], b[0]), place.cols);
  const row = inRange(Math.min(a[1], b[1]), place.rows);
  return {
    row,
    col,
    rows: inRange(Math.max(a[1], b[1]), place.rows) - row + 1,
    cols: inRange(Math.max(a[0], b[0]), place.cols) - col + 1,
    slot: spot.slot,
    area: true,
    spot,
  };
}

/** The part of a picture in view: the position in the middle, and how much one screen pixel
 * covers. */
export interface Gaze {
  x: number;
  y: number;
  per: number;
}

export function gazeOf(view: View, stage: Size, place: Place): Gaze {
  const [x, y] = place.toShared(
    (stage.width / 2 - view.x) / view.scale,
    (stage.height / 2 - view.y) / view.scale,
  );
  return { x, y, per: place.perPx / view.scale };
}

export function viewOf(gaze: Gaze, stage: Size, place: Place): View {
  const scale = place.perPx / gaze.per;
  const [col, row] = place.toPixel(gaze.x, gaze.y);
  return { scale, x: stage.width / 2 - col * scale, y: stage.height / 2 - row * scale };
}

/** What a project's pictures carry from one to the next, while the page is open. */
export interface Carried {
  key: string;
  spots: Spot[];
  gaze: Gaze | null;
  /** The quantity of the chart, by its layer's name. */
  curvesOf?: string;
  chosen?: number;
  /** The person picked or removed pixels, so what is lost is worth a word. */
  byHand?: boolean;
}

const carried = new Map<string, Carried>();
export const recall = (slug: string) => carried.get(slug);
export const remember = (slug: string, what: Carried) => void carried.set(slug, what);
export const forget = (slug: string) => void carried.delete(slug);
