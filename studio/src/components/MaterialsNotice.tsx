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
            Get them, with the sun and the gas table (22 MB), in a terminal with{' '}
            <code>orss data get</code>. The flat site needs none.
          </p>
        </Info>
      </span>
      {example.error && <Failure title="The example was not created." error={example.error} />}
    </div>
  );
}
