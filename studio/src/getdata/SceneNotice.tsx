/** What a run's scene lacks, said once with one button: its material spectra, the sun and the
 * gases, its 3D models. */
import { useId } from 'react';

import { MaterialsNotice } from '../components/MaterialsNotice';
import { Failure } from '../components/ui';
import { useExample } from '../components/useExample';
import { Button, Info } from '../ui';
import { wanted, type Provides } from './data';
import { useData } from './DataContext';
import { DataInfo, GetData } from './GetData';
import type { Needed } from './models';
import { SunAndGas } from './SunAndGas';

/** Said in one line, with the files behind the mark: no button can bring them. */
function Unknown({ paths }: { paths: readonly string[] }) {
  return (
    <>
      <span>Some 3D models cannot be fetched.</span>
      <span className="ui">
        <Info title="Missing files">
          {paths.map((path) => (
            <p key={path}>{path}</p>
          ))}
        </Info>
      </span>
    </>
  );
}

export function SceneNotice(props: {
  problem?: string | null;
  /** The run check has not arrived, so whether spectra are lacking is not known. */
  checking: boolean;
  needed: Needed;
}) {
  const {
    problem,
    needed: { lacking, unknown, pending },
  } = props;
  const items = useData().items;
  const example = useExample();
  const id = useId();
  // A button now could fetch only part of what turns out to be needed. Its class keeps the
  // 3D view's own button away too.
  if ((props.checking || pending) && (wanted(items).length > 0 || lacking))
    return (
      <div className="notice row models-notice" role="status">
        <span>Checking what is needed…</span>
      </div>
    );
  if (!lacking)
    return (
      <>
        {problem ? <MaterialsNotice problem={problem} /> : <SunAndGas />}
        {unknown.length > 0 && (
          <div className="notice row" role="note" aria-label="Missing files">
            <Unknown paths={unknown} />
          </div>
        )}
      </>
    );
  // no check at all (it failed): all that is missing, so that one click is enough
  const kinds: Provides[] = problem !== null ? ['spectra', 'sun', 'gas'] : ['sun', 'gas'];
  const both = !!problem || wanted(items, kinds).length > 0;
  const asked = both ? kinds : [];
  const why = both ? 'This scene needs data.' : 'Some 3D models are not here.';
  return (
    <div className="notice row models-notice" role="note" aria-label={both ? 'Data' : '3D models'}>
      <span id={id} hidden>
        {why}
      </span>
      <span className="ui ui-row data-actions">
        <GetData kinds={asked} lacking={lacking} why={id} />
        {problem && (
          <Button disabled={example.isPending} onClick={() => example.start('flatSite')}>
            Use the flat site
          </Button>
        )}
        <DataInfo kinds={asked} lacking={lacking} why={why} />
        {problem && !wanted(items, ['spectra']).length && (
          <Info title="Material spectra">
            <p>Here, {problem}.</p>
          </Info>
        )}
      </span>
      {unknown.length > 0 && <Unknown paths={unknown} />}
      {example.error && <Failure title="The example was not created." error={example.error} />}
    </div>
  );
}
