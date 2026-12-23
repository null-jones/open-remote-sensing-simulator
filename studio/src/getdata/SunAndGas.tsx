/** A run goes on without a measured sun or gas bands, but says so, with the way to get them. */
import { wanted } from './data';
import { useData } from './DataContext';
import { DataInfo, GetData } from './GetData';

export function SunAndGas() {
  const missing = wanted(useData().items, ['sun', 'gas']);
  if (missing.length === 0) return null;
  const sun = missing.some((i) => i.provides === 'sun');
  const gas = missing.some((i) => i.provides === 'gas');
  return (
    <div className="notice row" role="note" aria-label="Sun and gases">
      <span>
        {sun && gas ? 'No measured sun or gas bands.' : sun ? 'No measured sun.' : 'No gas bands.'}
      </span>
      <span className="ui ui-row data-actions">
        <GetData kinds={['sun', 'gas']} />
        <DataInfo kinds={['sun', 'gas']} />
      </span>
    </div>
  );
}
