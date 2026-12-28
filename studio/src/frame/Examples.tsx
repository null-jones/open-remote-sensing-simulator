import type { ReactNode } from 'react';

import { Failure } from '../components/ui';
import { useExample, type ExampleName } from '../components/useExample';
import { Button } from '../ui';

// The one the getting-started guide uses comes first. Where its data is missing, Set up says so
// and has the button that gets it, or the flat site.
const ORDER: readonly ExampleName[] = ['carPark', 'flatSite'];

const LINES: Record<ExampleName, string> = {
  carPark: 'Parked cars, from a drone',
  flatSite: 'Plain ground, from a satellite',
};

/** A button and, under it, what it opens. */
export function Choice({ line, children }: { line?: string; children: ReactNode }) {
  return line ? (
    <div className="start-choice">
      {children}
      <span className="ui-label">{line}</span>
    </div>
  ) : (
    children
  );
}

const LABELS: Record<ExampleName, string> = {
  carPark: 'Car park example',
  flatSite: 'Flat site example',
};

/** The two examples as buttons; the first is the next step when `main`. */
export function Examples({
  taken,
  main,
  said,
}: {
  taken: string[];
  main?: boolean;
  /** Say under each what it opens. */
  said?: boolean;
}) {
  const example = useExample(taken);
  return (
    <>
      {ORDER.map((which, i) => (
        <Choice key={which} line={said ? LINES[which] : undefined}>
          <Button
            kind={main && i === 0 ? 'main' : 'plain'}
            disabled={example.isPending}
            onClick={() => example.start(which)}
          >
            {LABELS[which]}
          </Button>
        </Choice>
      ))}
      {example.error && <Failure title="The example was not created." error={example.error} />}
    </>
  );
}
