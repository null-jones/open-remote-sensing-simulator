/** The frame's decisions that need no browser. */
import { describe, expect, it, vi } from 'vitest';

import { followConnection } from '../lib/reconnect';
import { opensElsewhere } from '../ui/click';
import { focusTaken } from './arrival';
import { keptTheme, nextTheme } from './theme';
import { noRenderer } from './useCannotSimulate';
import { askForImages } from './useWork';

describe('the kept theme', () => {
  it('is light or dark, and anything else follows the system', () => {
    expect(keptTheme(() => 'dark')).toBe('dark');
    expect(keptTheme(() => 'light')).toBe('light');
    expect(keptTheme(() => 'pink')).toBe('system');
    expect(keptTheme(() => null)).toBe('system');
    expect(
      keptTheme(() => {
        throw new Error('blocked');
      }),
    ).toBe('system');
  });

  it('goes from the system to what it does not show, then the other, then the system', () => {
    for (const [system, opposite] of [
      ['dark', 'light'],
      ['light', 'dark'],
    ] as const) {
      expect(nextTheme('system', system)).toBe(opposite);
      expect(nextTheme(opposite, system)).toBe(system);
      expect(nextTheme(system, system)).toBe('system');
    }
  });
});

it('leaves a click with a modifier or another button to the browser', () => {
  const plain = { metaKey: false, ctrlKey: false, shiftKey: false, button: 0 };
  expect(opensElsewhere(plain)).toBe(false);
  for (const change of [{ metaKey: true }, { ctrlKey: true }, { shiftKey: true }, { button: 1 }])
    expect(opensElsewhere({ ...plain, ...change })).toBe(true);
});

it('leaves the focus the new page took, and only that', () => {
  const element = (shown: number, inside: boolean) =>
    ({
      getClientRects: () => ({ length: shown }),
      closest: () => (inside ? {} : null),
    }) as unknown as Element;
  const body = element(1, true);
  expect(focusTaken(element(1, true), body, '#main')).toBe(true);
  expect(focusTaken(element(1, false), body, '#main')).toBe(false);
  expect(focusTaken(element(0, true), body, '#main')).toBe(false);
  expect(focusTaken(body, body, 'body')).toBe(false);
  expect(focusTaken(null, body, 'body')).toBe(false);
});

it('asks for everything again when the server is heard from', () => {
  let say: (reachable: boolean) => void = () => undefined;
  const invalidateQueries = vi.fn();
  const offline = vi.fn();
  followConnection(
    { subscribe: (listener) => (say = listener) && (() => undefined) },
    { invalidateQueries },
    offline,
  );
  say(false);
  expect(invalidateQueries).not.toHaveBeenCalled();
  say(true);
  expect(invalidateQueries).toHaveBeenCalledTimes(1);
  expect(offline.mock.calls).toEqual([[true], [false]]);
});

it('asks for images when a run has ended, once the jobs are known', () => {
  const invalidateQueries = vi.fn();
  askForImages({ invalidateQueries }, 'p', undefined);
  expect(invalidateQueries).not.toHaveBeenCalled();
  askForImages({ invalidateQueries }, 'p', 1);
  expect(invalidateQueries).toHaveBeenCalledWith({ queryKey: ['products', 'p'] });
});

it('names the missing renderer only once the operations are known', () => {
  const operations = (names: string[]) => names.map((name) => ({ name })) as never;
  expect(noRenderer(undefined)).toBeUndefined();
  expect(noRenderer(operations(['render.run']))).toBeUndefined();
  expect(noRenderer(operations(['test.fail']))).toBe('This server has no renderer.');
});
