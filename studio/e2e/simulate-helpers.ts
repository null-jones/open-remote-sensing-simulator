import type { APIRequestContext } from '@playwright/test';

import { expect, freePort, Server } from './server';

/** A server with the real operations (with --test-operations it has no renderer). */
export async function served(env: Record<string, string | undefined>) {
  const server = new Server(await freePort(), env, false);
  await server.start();
  return server;
}

/** A project holding the shipped car park, as the start page makes it. */
export async function createExample(request: APIRequestContext, url: string) {
  const slug = 'car';
  const made = await request.post(`${url}/api/v1/projects`, { data: { slug, name: 'Example' } });
  expect(made.status()).toBe(201);
  for (const [kind, name] of [
    ['sensor', 'uav_multispectral'],
    ['scene', 'car_park_demo'],
    ['run', 'car_park_demo'],
  ] as const) {
    const example = await (await request.get(`${url}/api/v1/examples/${kind}/${name}`)).json();
    // Fewer light paths than the example asks: a third of the time, the same pictures.
    const content = (example.text as string).replace(
      /samples_per_pixel: \d+/,
      'samples_per_pixel: 24',
    );
    const saved = await request.put(`${url}/api/v1/projects/${slug}/documents/${kind}/${name}`, {
      data: { content, author: 'test' },
    });
    expect(saved.ok()).toBe(true);
  }
  return slug;
}

export const FULL_RUN = {
  operation: 'render.run',
  parameters: { preview: false, live_preview: true },
  run_name: 'car_park_demo',
};
