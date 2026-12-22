import { Button, Info } from '../ui';
import { Failure } from './ui';
import { useExample } from './useExample';

/** Said before a run that takes spectra from a material pack when none is set up. */
export function MaterialsNotice({ problem }: { problem: string }) {
  const example = useExample();
  return (
    <div className="notice row" role="note" aria-label="Material spectra">
      <span>This scene needs material spectra.</span>
      <span className="ui ui-row">
        <Button disabled={example.isPending} onClick={() => example.start('flatSite')}>
          Use the flat site
        </Button>
        <Info title="Material spectra">
          <p>Here, {problem}.</p>
          <p>
            Start the server with <code>ORSS_MATERIAL_PACK</code> (a saved pack) or{' '}
            <code>ORSS_OPENSPECLIB_DIR</code> (an OpenSpecLib release). The flat site needs neither.
          </p>
        </Info>
      </span>
      {example.error && <Failure title="The example was not created." error={example.error} />}
    </div>
  );
}
