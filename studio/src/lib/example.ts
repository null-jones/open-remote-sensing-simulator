import { queryOptions, useQuery } from '@tanstack/react-query';

import { api, ApiFailure, unwrap, type Kind, type Schema } from '../api/client';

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

export type Example = Schema<'ExampleProject'>;
export type ExampleName = 'carPark' | 'flatSite';

const KEYS: Record<ExampleName, Example['key']> = { carPark: 'car-park', flatSite: 'flat-site' };

/** The examples as the service defines them: names, documents and what each opens. */
export const examplesQuery = queryOptions({
  queryKey: ['example-projects'],
  staleTime: Infinity,
  queryFn: () => unwrap(api.GET('/api/v1/example-projects')),
});

export const exampleOf = (
  data: Schema<'ExampleProjects'> | undefined,
  which: ExampleName,
): Example | undefined => data?.examples.find((e) => e.key === KEYS[which]);

export const useExamples = () => useQuery(examplesQuery).data;

/** Makes the project under the first free name, even if someone else takes one meanwhile. */
async function createProject(example: Example, taken: string[]): Promise<string> {
  const { name, description } = example;
  for (;;) {
    const slug = freeSlug('example', taken);
    try {
      await unwrap(
        api.POST('/api/v1/projects', {
          body: { slug, name, description, distinct_name: true },
        }),
      );
      return slug;
    } catch (error) {
      if (!(error instanceof ApiFailure && error.info.code === 'project_exists')) throw error;
      taken = [...taken, slug];
    }
  }
}

/** Puts a shipped example document into the project, under its own name. */
export async function copyExample(slug: string, kind: Kind, name: string): Promise<void> {
  // the revision message is the service's: it tells an untouched example by it
  const { examples } = await unwrap(api.GET('/api/v1/example-projects'));
  const { message } = examples.find((e) => e.documents.length)!;
  const shipped = await unwrap(
    api.GET('/api/v1/examples/{kind}/{name}', { params: { path: { kind, name } } }),
  );
  await unwrap(
    api.PUT('/api/v1/projects/{slug}/documents/{kind}/{name}', {
      params: { path: { slug, kind, name } },
      body: {
        content: shipped.text,
        author: 'studio',
        message,
        dry_run: false,
        text_format: 'yaml',
      },
    }),
  );
}

/** The car park, which the server writes: its cars depend on what the server has. With
 * `sceneOnly`, just the scene, for a project that has its own sensor and run. */
export async function writeCarPark(slug: string, sceneOnly = false): Promise<void> {
  await unwrap(
    api.POST('/api/v1/projects/{slug}/examples/car-park', {
      params: { path: { slug }, query: { scene_only: sceneOnly } },
    }),
  );
}

/** A project filled with the shipped example documents; one that was made earlier and never
 * used is opened instead of making another like it. */
export async function createExample(example: Example, taken: string[]): Promise<string> {
  const { slug: unused } = await unwrap(
    api.GET('/api/v1/unused-example', { params: { query: { which: example.key } } }),
  );
  if (unused) return unused;
  const slug = await createProject(example, taken);
  if (!example.documents.length) await writeCarPark(slug);
  for (const { kind, name } of example.documents) await copyExample(slug, kind, name);
  return slug;
}
