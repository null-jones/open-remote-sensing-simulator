import { describe, expect, it } from 'vitest';

import { hasComments } from './comments';

describe('comments in YAML', () => {
  it('finds whole-line and trailing comments', () => {
    expect(hasComments('# the site\nname: a\n')).toBe(true);
    expect(hasComments('sun:\n  zenith: 3 # low\n')).toBe(true);
  });

  it('is not fooled by a # inside a value', () => {
    expect(hasComments('name: "plot #4"\ncolour: \'#fff\'\nurl: a#b\n')).toBe(false);
    expect(hasComments('note: |\n  # part of the text\nname: a\n')).toBe(false);
  });
});
