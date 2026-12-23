/** About: the data that is there. Size, licence and source are behind each mark. */
import { useEffect, useRef } from 'react';

import { Info } from '../ui';
import { present, titleOf, type Item } from './data';
import { useData } from './DataContext';
import { GetData, Sources } from './GetData';
import './data.css';

export function DataList() {
  const data = useData();
  const items: readonly Item[] = data.items;
  const { job } = data;
  // The button that started a fetch is gone with it: the focus stays where it was.
  const get = useRef<HTMLDivElement>(null);
  const pressed = useRef(false);
  useEffect(() => {
    if (!job || !pressed.current) return;
    pressed.current = false;
    get.current?.focus();
  }, [job]);
  // A set that is only there for building another is listed once it is here.
  const shown = items.filter((i) => !i.optional && (present(i) || !!i.provides));
  const extras = items.filter((i) => i.optional);
  if (shown.length + extras.length === 0) return null;
  return (
    <section className="about-data" aria-labelledby="about-data">
      <h3 id="about-data">Data</h3>
      <Entries items={shown} />
      <div ref={get} tabIndex={-1} onClickCapture={() => (pressed.current = true)}>
        <GetData />
      </div>
      {extras.length > 0 && (
        <details>
          <summary>Extras</summary>
          <Entries items={extras} get />
        </details>
      )}
    </section>
  );
}

/** One line each; with `get`, a button of its own for a set that is not here. */
function Entries({ items, get }: { items: readonly Item[]; get?: boolean }) {
  return (
    <ul className="data-list">
      {items.map((item) => (
        <li key={item.name}>
          <span>
            {titleOf(item)}
            {!present(item) && <span className="ui-label"> · not here</span>}
            {item.state === 'included' && <span className="ui-label"> · included</span>}
          </span>
          <span className="ui-row">
            {get && !present(item) && !item.blocked && <GetData items={[item]} />}
            <Info title={titleOf(item)}>
              <Sources items={[item]} untitled credit />
              {item.notice && <p>{item.notice}</p>}
            </Info>
          </span>
        </li>
      ))}
    </ul>
  );
}
