import { describe, expect, it } from 'vitest';

import { along, clockOf, daylight, heightAt, timeAt } from './daylight';

/** A made-up day: up from `rise` to `set` (minutes), 45 degrees high in between. */
const day = (rise: number, set: number) =>
  Array.from({ length: 145 }, (_, i) => {
    const at = i * 10;
    const up = rise < set ? at >= rise && at <= set : at >= rise || at <= set;
    return {
      time_utc: i === 144 ? '24:00' : clockOf(at),
      zenith_deg: up ? 45 : 100,
      azimuth_deg: 0,
    };
  });

describe('the daylight of a sun path (WP-2.4d)', () => {
  it('runs from rising to setting', () => {
    const arc = daylight(day(360, 1080))!;
    expect([arc.start, arc.length]).toEqual([360, 720]);
    expect(along(arc, 720)).toBeCloseTo(0.5);
    expect(timeAt(arc, 0.25)).toBe(540);
    expect(heightAt(arc, 0.5)).toBeCloseTo(45);
  });

  it('holds a time of night at the nearer end', () => {
    const arc = daylight(day(360, 1080))!;
    expect(along(arc, 300)).toBe(0);
    expect(along(arc, 1140)).toBe(1);
  });

  it('passes midnight for a place far from Greenwich', () => {
    const arc = daylight(day(1200, 480))!;
    expect([arc.start, arc.length]).toEqual([1200, 720]);
    expect(timeAt(arc, 0.5)).toBe(120);
  });

  it('covers the whole day where the sun never sets, and is null where it never rises', () => {
    expect(daylight(day(0, 1440))!.length).toBe(1440);
    expect(daylight(day(2000, -1))).toBeNull();
  });
});
