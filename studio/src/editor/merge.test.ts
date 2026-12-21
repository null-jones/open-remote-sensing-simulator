import { describe, expect, it } from 'vitest';

import { merge, resolve } from './merge';

const base = 'a: 1\nb: 2\nc: 3\nd: 4\ne: 5';

describe('three-way merge', () => {
  it('keeps both edits when they do not touch', () => {
    const hunks = merge(base.replace('a: 1', 'a: 10'), base, base.replace('e: 5', 'e: 50'));
    expect(hunks.every((h) => h.type === 'same')).toBe(true);
    expect(resolve(hunks, [])).toBe('a: 10\nb: 2\nc: 3\nd: 4\ne: 50');
  });

  it('asks when both changed the same line', () => {
    const hunks = merge(base.replace('c: 3', 'c: 30'), base, base.replace('c: 3', 'c: 31'));
    expect(hunks.filter((h) => h.type === 'clash')).toHaveLength(1);
    expect(resolve(hunks, ['theirs'])).toContain('c: 31');
    expect(resolve(hunks, ['mine'])).toContain('c: 30');
  });
});
