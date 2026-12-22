import { Failure } from '../components/ui';
import { useExample, useServerMaterials, type ExampleName } from '../components/useExample';
import { EXAMPLES } from '../lib/example';
import { Button } from '../ui';

const LABELS: Record<ExampleName, string> = {
  carPark: 'Car park example',
  flatSite: 'Flat site example',
};

/** The two examples as buttons; the first is the next step when `main`. */
export function Examples({ taken, main }: { taken: string[]; main?: boolean }) {
  const example = useExample(taken);
  // The car park takes spectra from a material pack: without one the flat site comes first.
  const withoutSpectra = !!useServerMaterials();
  const order: ExampleName[] = withoutSpectra ? ['flatSite', 'carPark'] : ['carPark', 'flatSite'];
  return (
    <>
      {order.map((which, i) => (
        <Button
          key={which}
          kind={main && i === 0 ? 'main' : 'plain'}
          disabled={example.isPending}
          onClick={() => example.start(which)}
          title={EXAMPLES[which].description}
        >
          {LABELS[which]}
        </Button>
      ))}
      {example.error && <Failure title="The example was not created." error={example.error} />}
    </>
  );
}
