/** What part of the plan is seen: its middle, and how many metres across. */
export type View = { east: number; north: number; span: number };

export const MIN_SPAN_M = 150;
/** Wider than this, the plan asked for is an overview. */
export const DETAIL_SPAN_M = 900;
/** The server's widest window with everything in it (`PLAN_SIDE_M`). */
const WINDOW_M = 1500;

/** Zoomed by `factor` (above 1 is further out) with the point `(x, y)` staying where it is. */
export function zoomed(
  view: View,
  factor: number,
  max: number,
  x = view.east,
  y = view.north,
): View {
  const span = Math.min(Math.max(max, MIN_SPAN_M), Math.max(MIN_SPAN_M, view.span * factor));
  const by = span / view.span;
  return { east: x + (view.east - x) * by, north: y + (view.north - y) * by, span };
}

/** The view moved onto a point that it does not show well. */
export function following(view: View, east: number, north: number): View {
  const far = Math.max(Math.abs(east - view.east), Math.abs(north - view.north));
  return far > view.span * 0.4 ? { ...view, east, north } : view;
}

/** The window to ask the server for: coarse steps, so that a pan is not a request each. */
export function windowFor({ east, north, span }: View) {
  let span_m = WINDOW_M;
  if (span > DETAIL_SPAN_M) for (span_m = 3000; span_m < span * 2; span_m *= 2);
  const step = span_m / 5;
  return {
    east_m: Math.round(east / step) * step,
    north_m: Math.round(north / step) * step,
    span_m,
  };
}
