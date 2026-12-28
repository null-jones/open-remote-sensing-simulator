/** A project with nothing in it: pick a scene, and a run of it is made ready. */
import { useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';

import { type Kind } from '../api/client';
import { projectHref } from '../components/ui';
import { allDocuments } from '../lib/documents';
import {
  copyExample,
  exampleOf,
  examplesQuery,
  writeCarPark,
  type ExampleName,
} from '../lib/example';
import { PlaceCard } from '../place/PlaceCard';
import { navigate } from '../lib/router';
import { toasts } from '../ui';
import { SCENES } from './choices';
import { saveFailure } from './documents';
import { pictureOf } from './pictures';

type Start = { run: string; documents: readonly { kind: Kind; name: string }[] };

/** A scene that is also an example is set up as the service defines the example. */
const STARTS: Record<(typeof SCENES)[number]['name'], Start | ExampleName> = {
  car_park: 'carPark',
  orchard: {
    run: 'orchard',
    documents: [
      { kind: 'sensor', name: 'uav_multispectral' },
      { kind: 'scene', name: 'orchard' },
      { kind: 'run', name: 'orchard' },
    ],
  },
  pool: {
    run: 'pool',
    documents: [
      { kind: 'sensor', name: 'uav_multispectral' },
      { kind: 'scene', name: 'pool' },
      { kind: 'run', name: 'pool' },
    ],
  },
  flat_site: 'flatSite',
};

export function Start({ slug }: { slug: string }) {
  const client = useQueryClient();
  const [busy, setBusy] = useState(false);
  const choose = async (chosen: Start | ExampleName) => {
    setBusy(true);
    try {
      const start =
        typeof chosen === 'string'
          ? exampleOf(await client.fetchQuery(examplesQuery), chosen)!
          : chosen;
      const has = await allDocuments(slug);
      if (!start.documents.length && !has.documents.some((d) => d.kind === 'run'))
        await writeCarPark(slug);
      for (const { kind, name } of start.documents)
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
