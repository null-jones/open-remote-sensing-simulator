import { api, unwrap, type Kind } from '../api/client';

export function slugify(name: string): string {
  const slug = name
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/[^a-z0-9_]+/g, '-')
    .replace(/^[-_]+|[-_]+$/g, '')
    .slice(0, 64);
  return slug || 'project';
}

export function freeSlug(wanted: string, taken: (string | null | undefined)[]): string {
  const used = new Set(taken);
  if (!used.has(wanted)) return wanted;
  for (let i = 2; ; i += 1) {
    const candidate = `${wanted.slice(0, 60)}-${i}`;
    if (!used.has(candidate)) return candidate;
  }
}

// The run refers to its scene, so the scene is saved first.
const DOCUMENTS: readonly [Kind, string][] = [
  ['scene', 'flat_site'],
  ['run', 'flat_site_sentinel2'],
];

/** A project filled with the shipped example documents. */
export async function createExample(slug: string): Promise<string> {
  await unwrap(
    api.POST('/api/v1/projects', {
      body: {
        slug,
        name: 'Example: flat calibration site',
        description: 'The shipped flat-site scene and Sentinel-2A run.',
      },
    }),
  );
  for (const [kind, name] of DOCUMENTS) {
    const example = await unwrap(
      api.GET('/api/v1/examples/{kind}/{name}', { params: { path: { kind, name } } }),
    );
    await unwrap(
      api.PUT('/api/v1/projects/{slug}/documents/{kind}/{name}', {
        params: { path: { slug, kind, name } },
        body: {
          content: example.text,
          author: 'studio',
          message: 'From the shipped example',
          dry_run: false,
          text_format: 'yaml',
        },
      }),
    );
  }
  return slug;
}
