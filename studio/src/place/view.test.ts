import { describe, expect, it } from 'vitest';

import { following, MIN_SPAN_M, windowFor, zoomed } from './view';

const view = { east: 100, north: -50, span: 600 };

describe('the view of a plan', () => {
  it('zooms about a point, which stays where it is', () => {
    const next = zoomed(view, 0.5, 5000, 400, 250);
    expect(next).toEqual({ east: 250, north: 100, span: 300 });
  });

  it('stays within its limits', () => {
    expect(zoomed(view, 1e-3, 5000).span).toBe(MIN_SPAN_M);
    expect(zoomed(view, 1e3, 5000).span).toBe(5000);
  });

  it('follows a point only when that is near the edge or beyond', () => {
    expect(following(view, 150, -20)).toBe(view);
    expect(following(view, 900, -50)).toEqual({ east: 900, north: -50, span: 600 });
  });

  it('asks for detail close up and for a wide overview far out', () => {
    expect(windowFor(view)).toEqual({ east_m: 0, north_m: -0, span_m: 1500 });
    expect(windowFor({ ...view, span: 4000 }).span_m).toBe(12000);
  });
});
