/** The button that gets what is missing, with its size; and what is in it behind the mark. */
import { Button, Info } from '../ui';
import { megabytes, nameOf, remaining, titleOf, wanted, type Item, type Provides } from './data';
import { useData } from './DataContext';
import type { Lacking } from './models';
import './data.css';

/** Nothing when there is nothing to get. While a fetch runs, the bar above says how far.
 * `items` names the sets outright, for one that nothing needs and someone may still want;
 * `lacking` is the 3D models a scene lacks, got by the same click (`kinds={[]}` asks for them
 * alone). */
export function GetData(props: {
  kinds?: readonly Provides[];
  items?: readonly Item[];
  lacking?: Lacking;
  kind?: 'main' | 'plain';
  /** The id of the sentence that says why, for the button's accessible description. */
  why?: string;
}) {
  const { kinds, kind, lacking, why } = props;
  const data = useData();
  const chosen = props.items ?? wanted(data.items, kinds);
  if (chosen.length === 0 && !lacking) return null;
  if (data.busy) return <span className="ui-label">Getting {data.busy}…</span>;
  const bytes = remaining(chosen) + (lacking?.fetch.bytes ?? 0);
  return (
    <Button
      kind={kind ?? 'plain'}
      disabled={data.starting}
      onClick={() => data.start(chosen, lacking?.fetch)}
      className="data-get"
      aria-describedby={why}
    >
      {['Get', nameOf(data.items, chosen, !!lacking)].filter(Boolean).join(' ')}
      {bytes > 0 && ` · ${megabytes(bytes)}`}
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

/** Name, licence, author and source of each model. */
function Models({ lacking }: { lacking: Lacking }) {
  return (
    <>
      {lacking.models.map((model) => (
        <p key={model.id}>
          <strong>{model.name}</strong>
          <br />
          {model.licence} · {model.author}
          <br />
          <a href={model.source_url} target="_blank" rel="noreferrer">
            Source
          </a>
        </p>
      ))}
    </>
  );
}

/** The mark beside a button: what would be fetched, and what cannot be. With `why`, a warning
 * mark that says first what is missing. */
export function DataInfo(props: { kinds?: readonly Provides[]; lacking?: Lacking; why?: string }) {
  const { kinds, lacking, why } = props;
  const data = useData();
  const chosen = wanted(data.items, kinds);
  const blocked = data.items.filter(
    (i) => i.blocked && (!kinds || (!!i.provides && kinds.includes(i.provides))),
  );
  const sets = chosen.length + blocked.length;
  if (sets === 0 && !lacking) return null;
  return (
    <Info title={sets ? 'Data' : '3D models'} severity={why ? 'caution' : 'note'}>
      {why && <p>{why}</p>}
      <Sources items={[...chosen, ...blocked]} />
      {lacking && (
        <>
          {sets > 0 && <h4>3D models</h4>}
          <Models lacking={lacking} />
        </>
      )}
    </Info>
  );
}

/** The start page's line: something is missing, and one button gets it. */
export function StartData() {
  const data = useData();
  if (data.busy || data.failure || wanted(data.items).length === 0) return null;
  return (
    <div className="start-data ui-row">
      <span>Some data is not here yet.</span>
      <GetData />
      <DataInfo />
    </div>
  );
}
