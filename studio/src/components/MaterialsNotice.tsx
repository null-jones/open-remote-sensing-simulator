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
  return (
    <div className="notice row materials-notice" role="note" aria-label="Material spectra">
      <span>This scene needs material spectra.</span>
      <span className="ui ui-row data-actions">
        <GetData kinds={['spectra']} />
        <Button disabled={example.isPending} onClick={() => example.start('flatSite')}>
          Use the flat site
        </Button>
        {gettable ? (
          <DataInfo kinds={['spectra']} />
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
