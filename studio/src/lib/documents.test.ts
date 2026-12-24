import { afterEach, describe, expect, it, vi } from 'vitest';

import { api } from '../api/client';
import { allDocuments } from './documents';

describe('the documents of a project', () => {
  afterEach(() => vi.restoreAllMocks());

  it('are read to the last page', async () => {
    const names = ['a', 'b', 'c'];
    vi.spyOn(api, 'GET').mockImplementation((async (_: string, options: unknown) => {
      const { cursor } = (options as { params: { query: { cursor?: string } } }).params.query;
      const at = Number(cursor ?? 0);
      return {
        data: {
          documents: [{ kind: 'run', name: names[at] }],
          next_cursor: at + 1 < names.length ? String(at + 1) : null,
        },
        response: new Response(),
      };
    }) as never);
    const listed = await allDocuments('p');
    expect(listed.documents.map((d) => d.name)).toEqual(names);
  });
});
