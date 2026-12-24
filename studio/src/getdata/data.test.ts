import { describe, expect, it } from 'vitest';

import { nameOf, type Item } from './data';

const item = (name: string, provides: Item['provides']) =>
  ({ name, provides, needed: true }) as Item;
const spectra = item('openspeclib', 'spectra');
const sun = item('solar', 'sun');
const gas = item('gas-table', 'gas');
const all = [spectra, sun, gas];

describe('WP-2.17f: what a button that fetches is called', () => {
  it('is data only when it fetches all that is missing', () => {
    expect(nameOf(all, all, false)).toBe('data');
    expect(nameOf(all, all, true)).toBe('data and models');
    expect(nameOf([sun, gas], [sun, gas], false)).toBe('data');
  });
  it('names a part, whose size differs', () => {
    expect(nameOf(all, [spectra], false)).toBe('spectra');
    expect(nameOf(all, [sun, gas], false)).toBe('sun and gas table');
    expect(nameOf(all, [sun], true)).toBe('sun and models');
    expect(nameOf(all, [], true)).toBe('models');
  });
});
