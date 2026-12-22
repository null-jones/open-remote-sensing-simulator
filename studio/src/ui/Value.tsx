import { Fragment, type ReactNode } from 'react';

import { formatNumber, unitText } from './numbers';

/** A number and its unit, which never part at the end of a line. `approx` marks a figure that rests
 * on something not measured; the note next to it says what. */
export function Value(props: {
  value: number | null | undefined;
  digits?: number;
  unit?: string;
  approx?: boolean;
}) {
  const text = formatNumber(props.value, props.digits);
  const missing = text === '–';
  return (
    <span className="ui-value">
      {props.approx && !missing && (
        <span className="ui-approx">
          <span aria-hidden="true">≈</span>
          <span className="ui-sr">about </span>
        </span>
      )}
      {missing ? (
        <>
          <span aria-hidden="true">–</span>
          <span className="ui-sr">no value</span>
        </>
      ) : (
        text
      )}
      {props.unit && !missing && <span className="ui-unit">{unitText(props.unit)}</span>}
    </span>
  );
}

/** Names on the left, values on the right. */
export function Readings({ items }: { items: readonly (readonly [string, ReactNode])[] }) {
  return (
    <dl className="ui-readings">
      {items.map(([name, value]) => (
        <Fragment key={name}>
          <dt>{name}</dt>
          <dd>{value}</dd>
        </Fragment>
      ))}
    </dl>
  );
}
