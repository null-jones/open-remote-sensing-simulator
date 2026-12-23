/** The button that gets what is missing, with its size; and what is in it behind the mark. */
import { Button, Info } from '../ui';
import { megabytes, remaining, titleOf, wanted, type Item, type Provides } from './data';
import { useData } from './DataContext';
import './data.css';

/** Nothing when there is nothing to get. While a fetch runs, the bar above says how far.
 * `items` names the sets outright, for one that nothing needs and someone may still want. */
export function GetData(props: {
  kinds?: readonly Provides[];
  items?: readonly Item[];
  kind?: 'main' | 'plain';
}) {
  const { kinds, kind } = props;
  const data = useData();
  const chosen = props.items ?? wanted(data.items, kinds);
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

/** Size, licence and source of each set, and why one cannot be got; with `credit`, also whom
 * to credit for it. */
export function Sources(props: { items: readonly Item[]; untitled?: boolean; credit?: boolean }) {
  const { items, untitled, credit } = props;
  return (
    <>
      {items.map((item) => (
        <p key={item.name}>
          {!untitled && (
            <>
              <strong>{titleOf(item)}</strong>
              <br />
            </>
          )}
          {/* A blocked set's size is what building it would download: it says nothing here. */}
          {!item.blocked && item.bytes != null && <>{megabytes(item.bytes)} · </>}
          {item.licence}
          {credit &&
            [...new Set((item.files ?? []).map((f) => f.citation))].map((c) => (
              <span key={c}>
                <br />
                {c}
              </span>
            ))}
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
  const blocked = data.items.filter(
    (i) => i.blocked && (!kinds || (!!i.provides && kinds.includes(i.provides))),
  );
  if (chosen.length + blocked.length === 0) return null;
  return (
    <Info title="Data">
      <Sources items={[...chosen, ...blocked]} />
    </Info>
  );
}

/** The start page's line: something is missing, and one button gets it. */
export function StartData() {
  const data = useData();
  if (data.job || data.failure || wanted(data.items).length === 0) return null;
  return (
    <div className="start-data ui-row">
      <span>Some data is not here yet.</span>
      <GetData />
      <DataInfo />
    </div>
  );
}
