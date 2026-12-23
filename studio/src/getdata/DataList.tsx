/** About: the data that is there. Size, licence and source are behind each mark. */
import { useEffect, useRef } from 'react';

import { Info } from '../ui';
import { present, titleOf } from './data';
import { useData } from './DataContext';
import { GetData, Sources } from './GetData';
import './data.css';

export function DataList() {
  const { items, job } = useData();
  // The button that started a fetch is gone with it: the focus stays where it was.
  const get = useRef<HTMLDivElement>(null);
  const pressed = useRef(false);
  useEffect(() => {
    if (!job || !pressed.current) return;
    pressed.current = false;
    get.current?.focus();
  }, [job]);
  // A set that is only there for building another (ozone) is listed once it is here.
  const shown = items.filter((i) => present(i) || !!i.provides);
  if (shown.length === 0) return null;
  return (
    <section className="about-data" aria-labelledby="about-data">
      <h3 id="about-data">Data</h3>
      <ul className="data-list">
        {shown.map((item) => (
          <li key={item.name}>
            <span>
              {titleOf(item)}
              {!present(item) && <span className="ui-label"> · not here</span>}
              {item.state === 'included' && <span className="ui-label"> · included</span>}
            </span>
            <Info title={titleOf(item)}>
              <Sources items={[item]} untitled credit />
              {item.notice && <p>{item.notice}</p>}
            </Info>
          </li>
        ))}
      </ul>
      <div ref={get} tabIndex={-1} onClickCapture={() => (pressed.current = true)}>
        <GetData />
      </div>
    </section>
  );
}
