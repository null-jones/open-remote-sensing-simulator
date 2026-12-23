import { expect, it } from 'vitest';

import { askAgain, missing } from './info';

const info = (can_simulate: boolean | null) => ({ renderer: { can_simulate } }) as never;

it('claims a missing renderer only when the server says it cannot simulate', () => {
  expect(missing(undefined)).toBeUndefined();
  expect(missing({ can_simulate: null })).toBeUndefined();
  expect(missing({ can_simulate: true })).toBeUndefined();
  expect(missing({ can_simulate: false })).toEqual({ can_simulate: false });
});

it('asks again after a second only while the server is still trying', () => {
  expect(askAgain(info(null))).toBe(1_000);
  expect(askAgain(info(true))).toBe(false);
  expect(askAgain(info(false))).toBe(false);
  expect(askAgain(undefined)).toBe(false);
});
