import { readFileSync } from 'node:fs';

import { describe, expect, it } from 'vitest';

import { contextAt, suggest, type SchemaNode } from './schema';

const schema = (kind: string) =>
  JSON.parse(readFileSync(`../schemas/${kind}.schema.json`, 'utf8')) as SchemaNode;

function at(kind: string, marked: string) {
  const offset = marked.indexOf('|');
  const context = contextAt(marked.replace('|', ''), offset);
  return context ? suggest(schema(kind), context).map((s) => s.label) : [];
}

describe('schema-aware completion', () => {
  it('offers the missing top-level keys', () => {
    const found = at('scene', 'kind: scene\nschema_version: 0\n|');
    expect(found).toContain('ground');
    expect(found).toContain('materials');
    expect(found).not.toContain('kind');
  });

  it('narrows a union by its type tag, in a block', () => {
    const found = at('scene', 'sun:\n  type: angles\n  |');
    expect(found).toContain('solar_zenith_deg');
    expect(found).not.toContain('time_utc');
  });

  it('completes inside a flow mapping', () => {
    const text = 'materials:\n  grey:\n    reflectance: {type: constant, |}\n';
    expect(at('scene', text)).toEqual(['value']);
  });

  it('completes enumerated values', () => {
    expect(at('scene', 'sun:\n  type: |')).toEqual(expect.arrayContaining(['angles', 'time']));
    expect(at('run', 'outputs:\n  |')).toEqual([]);
  });

  it('follows ids chosen by the author', () => {
    expect(at('scene', 'objects:\n  my_panel:\n    |')).toContain('geometry');
  });

  it('says nothing inside a comment', () => {
    expect(at('scene', '# su|')).toEqual([]);
  });
});
