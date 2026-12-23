import { beforeEach, describe, expect, it, vi } from 'vitest';

import { markOpened, wasOpened } from './opened';

describe('opened pictures', () => {
  beforeEach(() => {
    const kept = new Map<string, string>();
    vi.stubGlobal('localStorage', {
      getItem: (k: string) => kept.get(k) ?? null,
      setItem: (k: string, v: string) => void kept.set(k, v),
    });
  });

  it('remembers per project, the last fifty', () => {
    markOpened('yard', 'a');
    expect(wasOpened('yard', 'a')).toBe(true);
    expect(wasOpened('other', 'a')).toBe(false);
    for (let i = 0; i < 50; i += 1) markOpened('yard', `p${i}`);
    expect(wasOpened('yard', 'a')).toBe(false);
    expect(wasOpened('yard', 'p49')).toBe(true);
  });

  it('reads anything unexpected, or no storage, as nothing opened', () => {
    localStorage.setItem('orss.opened.yard', '{"not": "a list"}');
    expect(wasOpened('yard', 'a')).toBe(false);
    localStorage.setItem('orss.opened.yard', 'not json');
    expect(wasOpened('yard', 'a')).toBe(false);
    vi.stubGlobal('localStorage', {
      getItem: () => {
        throw new Error('off');
      },
      setItem: () => {
        throw new Error('off');
      },
    });
    expect(() => markOpened('yard', 'a')).not.toThrow();
    expect(wasOpened('yard', 'a')).toBe(false);
  });
});
