import { describe, expect, it } from 'vitest';

import { decimals, formatNumber, readNumber, snap, THIN, unitText } from './numbers';

describe('numbers', () => {
  it('writes a fixed number of digits and a real minus', () => {
    expect(formatNumber(12.5, 1)).toBe('12.5');
    expect(formatNumber(8, 2)).toBe('8.00');
    expect(formatNumber(-0.126, 2)).toBe('−0.13');
  });
  it('never writes minus zero', () => expect(formatNumber(-0.001, 1)).toBe('0.0'));
  it.each([null, undefined, NaN, Infinity])('writes a dash for %s', (v) =>
    expect(formatNumber(v, 1)).toBe('–'),
  );
  it('puts a narrow space before a unit, but none before a degree sign', () => {
    expect(unitText('nm')).toBe(`${THIN}nm`);
    expect(unitText('° N')).toBe('° N');
    expect(unitText('')).toBe('');
  });
  it('knows how many decimals a step has', () => {
    expect([1, 0.5, 0.05, 1e-7, 1.5e-7, 100].map(decimals)).toEqual([0, 1, 2, 7, 8, 0]);
  });
  it('snaps to steps counted from the lowest value, inside the limits', () => {
    const limits = { min: 0.5, max: 10, step: 2 };
    expect(snap(3, limits)).toBe(2.5);
    expect(snap(99, limits)).toBe(8.5); // 10.5 would be past the end
    expect(snap(-4, limits)).toBe(0.5);
    expect(snap(0.1 + 0.2, { min: 0, max: 1, step: 0.1 })).toBe(0.3);
  });
  it('reads what was typed', () => {
    const limits = { min: -90, max: 90 };
    expect(readNumber(' 51.37 ', limits)).toEqual({ value: 51.37 });
    expect(readNumber('−0.1', limits)).toEqual({ value: -0.1 });
    expect(readNumber('.5', limits)).toEqual({ value: 0.5 });
  });
  it('reads back what it wrote', () => {
    for (const v of [-12.5, 0, 7.25])
      expect(readNumber(formatNumber(v, 2), { min: -20, max: 20 })).toEqual({ value: v });
  });
  it.each(['', '-', '1e3', '5,1', '12 m', 'NaN', '0x10'])('refuses %j', (text) =>
    expect(readNumber(text, { min: 0, max: 100 })).toEqual({ problem: 'Enter a number' }),
  );
  it('says the limits when a value is outside them', () =>
    expect(readNumber('91', { min: -90, max: 90 })).toEqual({ problem: '−90 to 90' }));
});
