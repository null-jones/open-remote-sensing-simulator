import { isValidElement } from 'react';
import { describe, expect, it } from 'vitest';

import { caveatsOf } from './caveats';
import { factsOf } from './pins';

describe('factsOf', () => {
  it('names the two largest shares, the largest first, and leaves traces out', () => {
    const facts = factsOf({ abundance: [0.04, 0.26, 0.6, 0.1] }, ['a', 'b', 'c', 'd'], {});
    expect(facts.shares.map((s) => s.material)).toEqual(['c', 'b']);
    expect(facts.material).toBe('c');
  });
  it('gives the shadowed share as it is read, and the label where nothing is mixed', () => {
    const facts = factsOf({ label: [3], shadow: [0.8] }, [], { '3': 'roof' });
    expect(facts.shadow).toBe(0.8);
    expect(facts.material).toBe('roof');
  });
});

describe('caveatsOf', () => {
  const coded = [{ code: 'synthetic_sun', severity: 'caution' as const, text: 'x' }];
  it('says first that a failed run’s product is incomplete', () => {
    expect(caveatsOf(coded, [], true).map((c) => [c.title, c.severity])).toEqual([
      ['Incomplete', 'bad'],
      ['Synthetic sun', 'caution'],
    ]);
    expect(caveatsOf([], [], false)).toEqual([]);
  });
  it('takes title and severity from the code, never from the words', () => {
    const [only] = caveatsOf(
      [{ code: 'noise', severity: 'note', text: 'The solar spectrum is synthetic' }],
      [],
      false,
    );
    expect([only!.title, only!.severity]).toEqual(['Noise', 'note']);
    expect(isValidElement(only!.detail)).toBe(true);
  });
});

describe('factsOf, water', () => {
  it('says the depth under a pixel of water, and nothing outside it', () => {
    expect(factsOf({ depth: [3] }, [], {}).depth_m).toBe(3);
    expect(factsOf({ depth: [null] }, [], {}).depth_m).toBeUndefined();
  });
});
