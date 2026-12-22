import { describe, expect, it } from 'vitest';

import { fieldHelp, fieldLabel } from './labels';

describe('generated form fields', () => {
  it('have a short label, with the unit apart', () => {
    expect(fieldLabel('message')).toBe('Message');
    expect(fieldLabel('step_interval_s')).toBe('Step interval (s)');
    expect(fieldLabel('samples_per_pixel')).toBe('Samples per pixel');
    expect(fieldLabel('s')).toBe('S');
  });

  it('show a description without its markup', () => {
    expect(fieldHelp('see ``preview``')).toBe('see preview');
  });
});
