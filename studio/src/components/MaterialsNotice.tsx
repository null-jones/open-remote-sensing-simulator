import { useId } from 'react';

import { DataInfo, GetData } from '../getdata/GetData';
import { useData } from '../getdata/DataContext';
import { wanted } from '../getdata/data';
import { Button, Info } from '../ui';
import { Failure } from './ui';
import { useExample } from './useExample';

/** Said before a run that takes spectra from a material pack when none is set up. */
export function MaterialsNotice({ problem }: { problem: string }) {
  const example = useExample();
  const gettable = wanted(useData().items, ['spectra']).length > 0;
  const id = useId();
  const why = 'This scene needs material spectra.';
  return (
    <div className="notice row materials-notice" role="note" aria-label="Material spectra">
      {/* Where a button gets them it says so itself; without one the sentence is shown. */}
      <span id={id} hidden={gettable}>
        {why}
      </span>
      <span className="ui ui-row data-actions">
        <GetData kinds={['spectra']} why={id} />
        <Button disabled={example.isPending} onClick={() => example.start('flatSite')}>
          Use the flat site
        </Button>
        {gettable ? (
          <DataInfo kinds={['spectra']} why={why} />
        ) : (
          <Info title="Material spectra">
            <p>Here, {problem}.</p>
            <p>The flat site needs none.</p>
          </Info>
        )}
      </span>
      {example.error && <Failure title="The example was not created." error={example.error} />}
    </div>
  );
}
