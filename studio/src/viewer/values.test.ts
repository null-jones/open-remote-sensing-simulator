import { describe, expect, it } from 'vitest';

import { unitLabel } from './math';
import { classText, valueText } from './values';

const legend = {
  layer: 'm',
  band: null,
  nodata: -1,
  classes: [{ value: 4, name: 'water', color: '#000', pixel_count: 1 }],
};

describe('single values', () => {
  it('names a class, and says when there is none', () => {
    expect(classText(4, legend)).toBe('4 water');
    expect(classText(5, legend)).toBe('5');
    expect(classText(-1, legend)).toBe('no data');
  });

  it('never writes a missing value as a number', () => {
    expect(valueText(null, 'm', 'truth')).toBe('no data');
    expect(valueText(0, 'm', 'truth')).toBe('0 m');
  });

  it('calls only reflectance with unit 1 a fraction', () => {
    expect(unitLabel('1', 'reflectance')).toBe('fraction');
    expect(unitLabel('1', 'truth')).toBe('dimensionless');
    expect(unitLabel('W m-2 sr-1 nm-1', 'radiance')).toBe('W m⁻² sr⁻¹ nm⁻¹');
  });
});
