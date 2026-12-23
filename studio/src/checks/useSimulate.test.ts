import { describe, expect, it } from 'vitest';

import type { Report } from './report';
import { canPreview, canRun } from './useSimulate';

const report = (preview: boolean, full: boolean, materials_problem: string | null = null) =>
  ({
    qualities: { preview: { can_run: preview }, full: { can_run: full } },
    materials_problem,
  }) as unknown as Report;

describe('canPreview (WP-1.17a)', () => {
  it('is true for a run that is too large only at full quality', () => {
    expect(canPreview(report(true, false))).toBe(true);
  });

  it('is false when the preview cannot run, materials are missing or nothing is checked', () => {
    expect(canPreview(report(false, false))).toBe(false);
    expect(canPreview(report(true, true, 'no material pack'))).toBe(false);
    expect(canPreview(undefined)).toBe(false);
  });
});

describe('canRun', () => {
  it('asks the quality that is wanted', () => {
    expect(canRun(report(true, false), 'full')).toBe(false);
    expect(canRun(report(false, true), 'full')).toBe(true);
    expect(canRun(report(false, true, 'no material pack'), 'full')).toBe(false);
  });
});
