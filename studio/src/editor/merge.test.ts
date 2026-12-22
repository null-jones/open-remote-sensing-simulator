import { describe, expect, it } from 'vitest';

import { both, merge, resolve } from './merge';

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

  it('keeps their edit of a neighbouring line when only one line clashes', () => {
    const mine = base.replace('b: 2', 'b: 20');
    const theirs = base.replace('b: 2', 'b: 21').replace('c: 3', 'c: 31');
    const hunks = merge(mine, base, theirs);
    expect(resolve(hunks, ['mine'])).toBe('a: 1\nb: 20\nc: 31\nd: 4\ne: 5');
  });

  it('can keep both additions made at the same place', () => {
    const hunks = merge(`${base}\nf: 6`, base, `${base}\ng: 7`);
    expect(hunks.filter((h) => h.type === 'clash')).toHaveLength(1);
    expect(resolve(hunks, ['both'])).toBe(`${base}\ng: 7\nf: 6`);
  });

  it('keeps a rewrite on one side and an addition on the other', () => {
    const hunks = merge(base.replace('e: 5', 'e: 5\nf: 6'), base, base.replace('e: 5', 'e: 50'));
    expect(resolve(hunks, ['both'])).toBe(`${base.replace('e: 5', 'e: 50')}\nf: 6`);
  });

  it('cannot keep both rewrites of one line', () => {
    const hunks = merge(base.replace('c: 3', 'c: 30'), base, base.replace('c: 3', 'c: 31'));
    const clash = hunks.find((h) => h.type === 'clash')!;
    expect(both(clash as Extract<typeof clash, { type: 'clash' }>)).toBeNull();
  });

  it('does not settle line by line when a side moved lines rather than rewrote them', () => {
    // As many lines as before, but "b" was deleted and "x" added below "c".
    const mine = 'a: 1\nc: 3\nx: 9\nd: 4\ne: 5';
    const theirs = base.replace('b: 2', 'b: 21').replace('c: 3', 'c: 31');
    const hunks = merge(mine, base, theirs);
    expect(hunks.some((h) => h.type === 'clash')).toBe(true);
    expect(resolve(hunks, ['theirs', 'theirs'])).not.toContain('c: 3\n');
  });
});
