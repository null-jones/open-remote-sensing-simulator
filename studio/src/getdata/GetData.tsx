/** The button that gets what is missing, with its size; and what is in it behind the mark. */
import { Button, Info } from '../ui';
import { megabytes, remaining, wanted, type Item, type Provides } from './data';
import { useData } from './DataContext';
import './data.css';

/** Nothing when there is nothing to get. While a fetch runs, the bar above says how far. */
export function GetData({ kinds, kind }: { kinds?: readonly Provides[]; kind?: 'main' | 'plain' }) {
  const data = useData();
  const chosen = wanted(data.items, kinds);
  if (chosen.length === 0) return null;
  if (data.job) return <span className="ui-label">Getting data…</span>;
  return (
    <Button
      kind={kind ?? 'plain'}
      disabled={data.starting}
      onClick={() => data.start(chosen)}
      className="data-get"
    >
      Get data · {megabytes(remaining(chosen))}
    </Button>
  );
}

/** Size, licence and source of each set, and why one cannot be got. */
export function Sources({ items }: { items: readonly Item[] }) {
  return (
    <>
      {items.map((item) => (
        <p key={item.name}>
          <strong>{item.title}</strong>
          <br />
          {item.bytes !== null && item.bytes !== undefined && <>{megabytes(item.bytes)} · </>}
          {item.licence}
          {item.blocked && (
            <>
              <br />
              {item.blocked}
            </>
          )}
          <br />
          <a href={item.page} target="_blank" rel="noreferrer">
            Source
          </a>
        </p>
      ))}
    </>
  );
}

/** The mark beside a button: what would be fetched, and what cannot be. */
export function DataInfo({ kinds }: { kinds?: readonly Provides[] }) {
  const data = useData();
  const chosen = wanted(data.items, kinds);
  const blocked = data.items.filter((i) => i.blocked);
  if (chosen.length + blocked.length === 0) return null;
  return (
    <Info title="Data">
      <Sources items={[...chosen, ...blocked]} />
    </Info>
  );
}
