/** A run goes on without a measured sun or gas bands, but says so, with the way to get them. */
import { useId } from 'react';

import { wanted } from './data';
import { useData } from './DataContext';
import { DataInfo, GetData } from './GetData';

export function SunAndGas() {
  const missing = wanted(useData().items, ['sun', 'gas']);
  const id = useId();
  if (missing.length === 0) return null;
  const sun = missing.some((i) => i.provides === 'sun');
  const gas = missing.some((i) => i.provides === 'gas');
  const why = sun && gas ? 'Sun and gas missing.' : sun ? 'No measured sun.' : 'No gas bands.';
  return (
    <div className="notice row" role="note" aria-label="Sun and gases">
      {/* The button says it; this is for the mark and for who cannot see the two. */}
      <span id={id} hidden>
        {why}
      </span>
      <span className="ui ui-row data-actions">
        <GetData kinds={['sun', 'gas']} why={id} />
        <DataInfo kinds={['sun', 'gas']} why={why} />
      </span>
    </div>
  );
}
