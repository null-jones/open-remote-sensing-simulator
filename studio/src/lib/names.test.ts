import { describe, expect, it } from 'vitest';

import { namesOf, type Named } from './names';

const run = (key: string, over: Partial<Named> = {}): Named => ({
  key,
  at: `2026-01-0${key}T00:00:00Z`,
  scene: 'Car park',
  sensor: 'Drone (5 bands)',
  air: 'Summer',
  sunDeg: 23.4,
  ...over,
});
const names = (all: Named[]) => {
  const found = namesOf(all);
  return all.map((n) => found.get(n.key));
};

describe('names of runs and pictures', () => {
  it('says what sets them apart, and no more', () => {
    expect(names([run('1'), run('2', { sunDeg: 60 })])).toEqual([
      'Drone · sun 23°',
      'Drone · sun 60°',
    ]);
    expect(names([run('1'), run('2', { sensor: 'Wyvern Dragonette-003' })])).toEqual([
      'Drone',
      'Wyvern Dragonette-003',
    ]);
    expect(names([run('1'), run('2', { scene: 'Harbour', quick: true })])).toEqual([
      'Car park · Drone',
      'Harbour · Drone · Quick',
    ]);
  });

  it('never gives two the same name: the older keeps it, the next is numbered', () => {
    expect(names([run('3'), run('1'), run('2')])).toEqual(['Drone (3)', 'Drone', 'Drone (2)']);
    expect(names([run('1', { label: 'Noon' }), run('2', { label: 'Noon' })])).toEqual([
      'Noon',
      'Noon (2)',
    ]);
  });

  it('tells apart the height and the tilt of the camera', () => {
    const at = { altitudeM: 90, tiltDeg: 10, azimuthDeg: 180 };
    expect(names([run('1', at), run('2', { ...at, altitudeM: 45 })])).toEqual([
      'Drone · 90 m',
      'Drone · 45 m',
    ]);
    expect(names([run('1', at), run('2', { ...at, tiltDeg: 0 })])).toEqual([
      'Drone · tilted 10°',
      'Drone · straight down',
    ]);
    expect(names([run('1', at), run('2', { ...at, azimuthDeg: 90 })])).toEqual([
      'Drone · from 180°',
      'Drone · from 90°',
    ]);
    expect(names([run('1', { altitudeM: 786_000 }), run('2', at)])[0]).toBe('Drone · 786 km');
  });

  it('is not made longer by a run that does not say', () => {
    const bare = run('2', { air: undefined, sunDeg: undefined, scene: undefined });
    expect(names([run('1'), bare])).toEqual(['Drone', 'Drone (2)']);
  });

  it('tells apart the same height of sun at two times', () => {
    expect(
      names([
        run('1', { time: '2024-06-21T08:00:00Z' }),
        run('2', { time: '2024-06-21T16:00:00Z' }),
      ]),
    ).toEqual(['Drone · 21 Jun 08:00 UTC', 'Drone · 21 Jun 16:00 UTC']);
  });
});
