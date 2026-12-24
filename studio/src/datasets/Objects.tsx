/** How many objects the set is expected to have: the class it is mainly for, and the others. */
import { useState } from 'react';

import type { Schema } from '../api/client';
import { Button, Info, Value } from '../ui';
import type { Kind } from './queries';

type Forecast = Schema<'ClassForecast'>;

const sum = (counts: Record<string, number> | null | undefined) =>
  Object.values(counts ?? {}).reduce((a, b) => a + b, 0);

export function Objects(props: {
  kind: Kind;
  classes?: readonly Forecast[];
  disabled: boolean;
  onUse: (count: number) => void;
}) {
  const { kind, classes } = props;
  const [all, setAll] = useState(false);
  const main = kind.classes.find((c) => c.id === kind.main_class);
  if (!main) return null;
  const found = classes?.find((c) => c.id === main.id);
  const others = (classes ?? []).filter((c) => c.boxes && c.id !== main.id);
  const title = (id: string) => kind.classes.find((c) => c.id === id)?.title ?? id;
  const tested = found?.objects?.['test'] ?? 0;
  return (
    <section className="datasets-part" aria-labelledby="datasets-objects">
      <div className="datasets-head">
        <h2 id="datasets-objects">Objects</h2>
        <Info title="Objects">
          <p>
            Scenes are drawn, not rendered, and an object counts when its middle is in the image.
            Those cut by the edge are left out; the finished set has the real counts.
          </p>
        </Info>
      </div>
      <p className="datasets-line">
        <span>{main.title}s</span>
        <b>
          <Value value={found ? sum(found.objects) : null} approx />
        </b>
      </p>
      {found?.few && (
        <div className="datasets-few" role="status">
          <span className="datasets-line">
            <span>{found.few === 'test' ? `Few to test on: ${tested}` : 'Few to train on'}</span>
            <Info title="Too few" severity="caution">
              <p>
                Under 100 test objects, a measured rate is uncertain by more than 5 points. Under 20
                training images with the class is our own choice of too few.
              </p>
            </Info>
          </span>
          {found.images_needed != null && (
            <Button disabled={props.disabled} onClick={() => props.onUse(found.images_needed!)}>
              Use {found.images_needed}
            </Button>
          )}
        </div>
      )}
      {others.length > 0 && (
        <>
          <button
            type="button"
            className="datasets-more"
            aria-expanded={all}
            onClick={() => setAll(!all)}
          >
            Other classes
          </button>
          {all && (
            <ul>
              {others.map((c) => (
                <li className="datasets-line" key={c.id}>
                  <span>{title(c.id)}</span>
                  {sum(c.objects) ? (
                    <Value value={sum(c.objects)} approx />
                  ) : (
                    <span>none expected</span>
                  )}
                </li>
              ))}
            </ul>
          )}
        </>
      )}
    </section>
  );
}
