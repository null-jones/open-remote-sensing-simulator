import { describe, expect, it } from 'vitest';

import { namesOf, type Named } from './names';

const run = (key: string, over: Partial<Named> = {}): Named => ({
  key,
  at: `2026-01-0${key}T00:00:00Z`,
  scene: 'Car park',
  sensor: 'Drone camera (5 bands)',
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
      'Drone camera · sun 23°',
      'Drone camera · sun 60°',
    ]);
    expect(names([run('1'), run('2', { sensor: 'Wyvern Dragonette-003' })])).toEqual([
      'Drone camera',
      'Wyvern Dragonette-003',
    ]);
    expect(names([run('1'), run('2', { scene: 'Harbour', quick: true })])).toEqual([
      'Car park · Drone camera',
      'Harbour · Drone camera · Quick',
    ]);
  });

  it('never gives two the same name: the older keeps it, the next is numbered', () => {
    expect(names([run('3'), run('1'), run('2')])).toEqual([
      'Drone camera (3)',
      'Drone camera',
      'Drone camera (2)',
    ]);
    expect(names([run('1', { label: 'Noon' }), run('2', { label: 'Noon' })])).toEqual([
      'Noon',
      'Noon (2)',
    ]);
  });

  it('tells apart the same height of sun at two times', () => {
    expect(
      names([
        run('1', { time: '2024-06-21T08:00:00Z' }),
        run('2', { time: '2024-06-21T16:00:00Z' }),
      ]),
    ).toEqual(['Drone camera · 21 Jun 08:00 UTC', 'Drone camera · 21 Jun 16:00 UTC']);
  });
});
