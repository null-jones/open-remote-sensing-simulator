/** A project with nothing in it: pick a scene, and a run of it is made ready. */
import { useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';

import { api, unwrap, type Kind } from '../api/client';
import { projectHref } from '../components/ui';
import { copyExample, EXAMPLES, writeCarPark } from '../lib/example';
import { PlaceCard } from '../place/PlaceCard';
import { navigate } from '../lib/router';
import { toasts } from '../ui';
import { SCENES } from './choices';
import { saveFailure } from './documents';
import { pictureOf } from './pictures';

type Start = { run: string; documents: readonly (readonly [Kind, string])[] };

const STARTS: Record<(typeof SCENES)[number]['name'], Start> = {
  car_park: EXAMPLES.carPark,
  orchard: {
    run: 'orchard',
    documents: [
      ['sensor', 'uav_multispectral'],
      ['scene', 'orchard'],
      ['run', 'orchard'],
    ],
  },
  pool: {
    run: 'pool',
    documents: [
      ['sensor', 'uav_multispectral'],
      ['scene', 'pool'],
      ['run', 'pool'],
    ],
  },
  flat_site: EXAMPLES.flatSite,
};

export function Start({ slug }: { slug: string }) {
  const client = useQueryClient();
  const [busy, setBusy] = useState(false);
  const choose = async (start: Start) => {
    setBusy(true);
    try {
      const has = await unwrap(
        api.GET('/api/v1/projects/{slug}/documents', {
          params: { path: { slug }, query: { limit: 1000 } },
        }),
      );
      if (!start.documents.length && !has.documents.some((d) => d.kind === 'run'))
        await writeCarPark(slug);
      for (const [kind, name] of start.documents)
        if (!has.documents.some((d) => d.kind === kind && d.name === name))
          await copyExample(slug, kind, name);
      await client.invalidateQueries({ queryKey: ['documents', slug] });
      navigate(projectHref(slug, 'view3d', 'run', start.run));
    } catch (error) {
      toasts.show(saveFailure(error), { bad: true });
      setBusy(false);
    }
  };
  return (
    <section className="ui setup-start" aria-labelledby="setup-start">
      <h2 id="setup-start">Scene</h2>
      <div className="setup-cards">
        {SCENES.map((scene) => (
          <button
            key={scene.name}
            type="button"
            className="setup-card"
            disabled={busy}
            onClick={() => void choose(STARTS[scene.name])}
          >
            <img src={pictureOf(scene.name)} alt="" />
            <span>{scene.label}</span>
          </button>
        ))}
        <PlaceCard slug={slug} />
      </div>
    </section>
  );
}
