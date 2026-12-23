/** About: the data that is there. Size, licence and source are behind each mark. */
import { Info } from '../ui';
import { present, providesOf } from './data';
import { useData } from './DataContext';
import { Sources } from './GetData';
import './data.css';

export function DataList() {
  const { items } = useData();
  // A set that is only there for building another (ozone) is listed once it is here.
  const shown = items.filter((i) => present(i) || providesOf(i) !== undefined);
  if (shown.length === 0) return null;
  return (
    <section aria-labelledby="about-data">
      <h3 id="about-data">Data</h3>
      <ul className="data-list">
        {shown.map((item) => (
          <li key={item.name}>
            <span>
              {item.title}
              {!present(item) && <span className="ui-label"> · not here</span>}
            </span>
            <Info title={item.title}>
              <Sources items={[item]} untitled />
              {item.notice && <p>{item.notice}</p>}
            </Info>
          </li>
        ))}
      </ul>
    </section>
  );
}
